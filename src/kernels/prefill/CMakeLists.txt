# Prefill-only kernels. None is bound by src/runtime/capture.cc and
# none changes the decode list's 774 launches or 19 modules.
#
# **No `M` appears in any name or on any command line below**, and that is the
# rule rather than an accident: interfaces.md fixes the row count as a runtime
# kernel argument with grids of `ceil(M / tile)` and device-side masking, so one
# binary serves every chunk width the CLI's `--prefill-chunk` can ask for. `K`,
# `S_PREV` and the norm's group counts stay in the names because they are
# strides and grids the binary bakes -- the arrangement `prep_res_fold`'s `G`
# uses one directory up, for the same reason: a host that disagrees names a file
# that does not exist and throws instead of striding a buffer two ways.
#
# `S_PREV` is 0 or 1 and nothing else (the prefill path runs
# every linear unsplit). The decode variants of these same kernels fold 8 and 4
# slices, which is what made their first M=2048 measurement 5x too expensive.
set(PF_DEQUANT_CL ${CMAKE_CURRENT_SOURCE_DIR}/dequant.cl)

function(add_pf_dequant K N L T)
  add_ocloc_kernel(pf_dequant_tile_K${K}_N${N}_L${L}_T${T} SOURCE ${PF_DEQUANT_CL}
                   DEFINES K=${K} N=${N} LAYOUT=${L} TRANSPOSED=${T})
endfunction()

# The unit-test shape, both layouts x both output orientations.
foreach(L 0 1)
  foreach(T 0 1)
    add_pf_dequant(256 64 ${L} ${T})
  endforeach()
endforeach()

# Production dimensions: both loader layouts and both store geometries are
# built so the probe measures rather than assumes either contrast.
set(PF_SHAPES "5120 16384" "6144 5120" "5120 34816"
              "17408 5120" "5120 14336" "5120 248320")
foreach(row IN LISTS PF_SHAPES)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  foreach(L 0 1)
    foreach(T 0 1)
      add_pf_dequant(${K} ${N} ${L} ${T})
    endforeach()
  endforeach()
endforeach()

# --- The runtime-M small kernels -------------------------
# as in ../CMakeLists.txt, every binary here is at Qwen3.8's shapes and
# keeps its name; another model's pf_embed_gather / pf_ab_proj (`_D<hidden>`),
# pf_gated_head / pf_gdn_* (`_GK<k>V<v>`) and pf_attn_prep* / pf_attn /
# pf_flash_attn (`_Q<q>KV<kv>`) are named by kernels/prefill/pf_kernels.h and
# built for those models.
set(PF_PREP_CL ${CMAKE_CURRENT_SOURCE_DIR}/pf_prep.cl)
function(add_pf_res_fold K SP G)
  add_ocloc_kernel(pf_res_fold_K${K}_SP${SP}_G${G} SOURCE ${PF_PREP_CL}
                   DEFINES K=${K} S_PREV=${SP} FOLD_G=${G})
endfunction()
add_pf_res_fold(5120 0 20)   # layer 0's leading norm: nothing to fold
add_pf_res_fold(5120 1 20)   # every other norm (S = 1)
add_ocloc_kernel(pf_norm_finish_K5120_G20_W20 SOURCE ${PF_PREP_CL}
                 DEFINES K=5120 NORM_G=20 NORM_WGS=20)
# The residual fold + RMSNorm in one launch (pf_norm_fused.cl), bitwise the pair above, at
# Qwen3.8's hidden size.
foreach(SP 0 1)
  add_ocloc_kernel(pf_res_norm_K5120_SP${SP}_G20 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20)
  # the int8 prompt pass's post-attention norm with gate||up's rotation and quantisation inside, bitwise the norm
  # above then pf_quant_had_K5120 (whose FWHT_FMA it shares)
  add_ocloc_kernel(pf_res_norm_quant_K5120_SP${SP}_G20 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1)
endforeach()
# the tp unit's norm before gate||up on the int8 pass: pf_norm_finish over pf_tp_res_fold's sums, then the same
# rotation and quantisation, bitwise pf_norm_finish_K5120_G20_W20 then pf_quant_had_K5120
add_ocloc_kernel(pf_norm_finish_quant_K5120_G20 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1)
# The int8 prompt pass's operands from fp32 (runtime/prefill/fp32_operands.h): the two norms above rotating and
# quantising the norm's fp32 value (NORM_F32; tests/kernels/rotq_ref.h is the reference), and `_X` also writing the
# bf16 rows (NORM_X) - the input norm before qkv||z, whose GDN a||b reads them. Additive: the lines above keep their
# command lines. `_DUMP` is test-only (RQ_DUMP: the fp32 row the rotation starts from as a last argument).
foreach(SP 0 1)
  add_ocloc_kernel(pf_res_norm_quant_K5120_SP${SP}_G20_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1)
  add_ocloc_kernel(pf_res_norm_quant_K5120_SP${SP}_G20_F32_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1)
  add_ocloc_kernel(pf_res_norm_quant_K5120_SP${SP}_G20_F32_X_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=${SP} FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1 RQ_DUMP=1)
endforeach()
add_ocloc_kernel(pf_norm_finish_quant_K5120_G20_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1)
add_ocloc_kernel(pf_norm_finish_quant_K5120_G20_F32_X SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1)
add_ocloc_kernel(pf_norm_finish_quant_K5120_G20_F32_X_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                 DEFINES K=5120 FOLD_G=20 NORM_QUANT=1 FWHT_FMA=1 NORM_F32=1 NORM_X=1 RQ_DUMP=1)
add_ocloc_kernel(pf_silu_mul SOURCE ${PF_PREP_CL})
add_ocloc_kernel(pf_silu_mul_separate SOURCE ${PF_PREP_CL} DEFINES SILU_SEPARATE=1)
add_ocloc_kernel(pf_gemm_small_T1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_small.cl
                 DEFINES NA=1 NB=2 SN=2 TRANSB=1)
add_ocloc_kernel(pf_unpack_bf16_3bit SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_unpack_bf16_3bit.cl)
add_ocloc_kernel(pf_embed_gather SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_embed.cl
                 DEFINES HIDDEN=5120 VOCAB=248320)
add_ocloc_kernel(pf_gated_head SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl)
# CTRL_DEFINES is set in src/kernels/CMakeLists.txt, which adds this directory
# AFTER that line, so the variable is in scope (add_subdirectory inherits the
# parent scope). QNORM_OFF / KNORM_OFF are loader/small_layout.h's kFaOffQNorm
# (0 B) and kFaOffKNorm (1024 B) in floats, exactly as ATTN_DEFINES sets them.
add_ocloc_kernel(pf_attn_prep SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                 DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256)
# The bf16 `attn_q`, for the composed attention path. ONE
# `-D` apart from the binary above, which is the point: everything before the
# store is the same text, so pf_attn_test's bit-identity to `attn_prep_M1`
# covers the norm, the tree, the rstd and the RoPE of BOTH.
add_ocloc_kernel(pf_attn_prep_q16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                 DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1)
# The composed attention path's two own kernels: the causal row softmax between
# the inherited QK^T and PV GEMMs, and the output gate `attn_reduce` used to
# carry. No `C`, no `L`, no depth in the name -- every extent is a runtime
# argument or a grid dimension.
add_ocloc_kernel(pf_attn SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl)
# pf_attn_gate_had rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only.
add_ocloc_kernel(pf_attn_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl DEFINES HAD_F32=1)
add_ocloc_kernel(pf_attn_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl DEFINES HAD_F32=1 RQ_DUMP=1)
# a||b, zero-padded 96 -> 128, at the measured {16, 16} tiling
# (kernels::gemv_bf16_tiling) so that M = 1 is bit-identical to the binary
# capture.cc binds. `pf_gemv_int4_M` (temporary int4 GEMV) is
# deliberately NOT built: the real GEMM takes its place.
add_ocloc_kernel(pf_ab_proj SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemv_bf16.cl
                 DEFINES K=5120 N=128 COLS_PER_WG=16 KSPLIT=16)

# --- gdn_chunk's kernels --------------------------------
# NEGA_OFF / DTBIAS_OFF are the layer's GDN small-block offsets **in floats**,
# the same two src/kernels/CMakeLists.txt:158 passes to gdn_step and owned by
# loader/small_layout.h. No `M` and no `C`: every one of these takes the chunk
# width as a runtime argument.
add_ocloc_kernel(pf_gdn_conv SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_conv.cl
                 DEFINES NEGA_OFF=40960 DTBIAS_OFF=41008)
# Qwen3.8 on one card: a||b by pf_gemm_T0 - the weight re-laid once as a zero-padded [K][256]
# slab, and pf_gdn_gate reading the GEMM's rows at pitch 256 (Flash-Next binds the same pf_gdn_conv_AB256).
add_ocloc_kernel(pf_route_slab_K5120_N128_P256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_route.cl
                 DEFINES K=5120 N=128 ROUTE_SLAB=256)
add_ocloc_kernel(pf_gdn_conv_AB256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_conv.cl
                 DEFINES NEGA_OFF=40960 DTBIAS_OFF=41008 AB_STRIDE=256)
add_ocloc_kernel(pf_gdn_wy SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_wy.cl)
add_ocloc_kernel(pf_gdn_scan SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_scan.cl)
# Qwen3.8's one-card GDN walk on the bitwise forms (runtime/prefill/gdn.cc dense_bundle): the conv + l2norm in
# one launch with a lane's partials read first (FRONT_PRELOAD), the scan writing o as the bf16 word the head rounds
# it to with q.S beside w.S and two barriers a step (SCAN_OBF16 SCAN_QS1=2 SCAN_FOLD), the head one sub-group a
# (position, head) reading that o (HEAD_SG HEAD_OBF16), and pf_gdn_wu staging vb / kb as bf16 words (WU_B16, three
# work-groups an Xe-core; probe_gdn_arms 0.85x at 4k) - all bitwise. Additive: the binaries above keep their command
# lines.
add_ocloc_kernel(pf_gdn_wy_WB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_wy.cl DEFINES WU_B16=1)
add_ocloc_kernel(pf_gdn_front_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_front.cl DEFINES FRONT_PRELOAD=1)
# 256 GRF: at 128 this build spills 512 B a thread, and the prompt pass's immediate list keeps the scratch it first
# got - after an int8 KV decode list (attn_decode_v2_kv8, up to 1920 B) or DFlash's df_attn_part (6144 B private)
# has grown the card's scratch, the spilling scan faulted on freed scratch (DEVICE_LOST, served int8 DFlash, the
# first long prompt after a short one). Bitwise the 128-GRF build; 0.87 against 0.75 ms a 2048-row launch.
# prefill_scratch_test holds the prompt pass's binaries to no scratch.
add_ocloc_kernel(pf_gdn_scan_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_scan.cl
                 DEFINES SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_gated_head_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl DEFINES HEAD_SG=1 HEAD_OBF16=1)
# The front and the head above reading the qkv||z partials as the bf16 words they round them to (QKVZ_BF16; a chunk
# past kPfSmallMaxRows rows, gdn.cc qkvz_bf16): the GEMM stores half the bytes - bitwise.
add_ocloc_kernel(pf_gdn_front_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_front.cl DEFINES FRONT_PRELOAD=1 QKVZ_BF16=1)
add_ocloc_kernel(pf_gated_head_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1)
# pf_gated_head_had of the two heads above rotating and quantising the head's fp32 product (HAD_F32,
# fp32_operands.h; no pf_gated_head_sg in these binaries); `_DUMP` test-only.
add_ocloc_kernel(pf_gated_head_OB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1)
add_ocloc_kernel(pf_gated_head_PB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1)
add_ocloc_kernel(pf_gated_head_OB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1 RQ_DUMP=1)
add_ocloc_kernel(pf_gated_head_PB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1 RQ_DUMP=1)
# The one-launch intra-chunk kernel (A, T, W / U, A2 - pf_gdn_intra.cl) at Qwen3.8's 16 / 48 heads, judged not
# bitwise; gdn.cc binds it on the one-card l0 walk (l0-int8 keeps pf_gdn_wy_WB's four). Additive.
add_ocloc_kernel(pf_gdn_intra SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_intra.cl DEFINES INTRA_WU2=1)

# --- The execution-context probe ---------------------------
# Bound only by tests/prefill/context_test.cc; it proves the immediate list's
# in-order execution and per-launch argument binding empirically.
add_ocloc_kernel(pf_probe_chain SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_probe_chain.cl)

# the production DPAS GEMM, promoted from probe P-A. 256 GRF is
# mandatory (P2 measured a 33x loss without it) and is carried on the compile line, the
# only place an AOT build honours it. T0: B is [K][N]; T1: B is [N][K] (the KV cache).
set(PF_GEMM_CL ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm.cl)
foreach(T 0 1)
  add_ocloc_kernel(pf_gemm_T${T} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=${T}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# Parity program S2(a): the gate||up variant whose epilogue runs pf_silu_mul's
# chain out of the accumulators and stores bf16 x, so the fp32 [M][34816]
# `partials` rectangle is never written. A THIRD binary and not a replacement --
# the two above keep the exact command line and the exact source they had, which
# is what makes "every other linear is untouched" a build fact.
# SILU_SIG: the SiLU read from the table pf_silu_table (in this binary) writes on the card, bitwise (0.963-0.966x the
# launch at Qwen3.8-27B's slab, probe_hc_fin --silu).
add_ocloc_kernel(pf_gemm_T0_SILU SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 SILU_EPI=1 SILU_SIG=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the slab GEMM of a chunk wider than 2048 rows with the work-groups numbered
# N-fastest (RASTER=1: the same tiles and DPAS chain, so bit-identical).
# Additive: the binaries above keep their command lines.
add_ocloc_kernel(pf_gemm_T0_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_gemm_T0_SILU_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 SILU_EPI=1 SILU_SIG=1 RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# The bf16-C form (C_BF16: rne of each fp32 sum) for the qkv||z partials of Qwen3.8 and Qwen3.8-Flash-Next,
# whose readers (pf_gdn_front / pf_gated_head _PB) round them to those words anyway. Additive.
add_ocloc_kernel(pf_gemm_T0_B16 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 C_BF16=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# its raster form (a chunk past one wave a slab: Qwen3.8's, Qwen3.8-Flash-Next's 4096-row chunk)
add_ocloc_kernel(pf_gemm_T0_B16_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 C_BF16=1 RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# Qwen3.8-Flash-Next's hyper-connection up-mix with q4_hc_up_fin in the epilogue (HC_FIN = the hidden width), and its
# raster form, at 128 rows a work-group (WG_M 128: two work-groups a core, one's fin beside the other's DPAS), the gate
# from the table (HC_SIG: 0.65-0.74x the inline sigmoid's time at 4096-16384 rows, probe_hc_fin). Additive.
if(B70_Q4EXP)
  add_ocloc_kernel(pf_gemm_T0_HCFIN SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 WG_M=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_gemm_T0_HCFIN_R SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 RASTER=1 WG_M=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the fin also storing x's fp32 rows (FIN_F32, `_F32`), and with them each row's 64-column groups quantised from
  # that value (FIN_Q64, `_F32_Q64`: the experts' int8 rows and scales) - fp32_operands.h. Additive.
  foreach(_q "_F32;FIN_F32=1" "_F32_Q64;FIN_F32=1;FIN_Q64=1")
    list(GET _q 0 _qt)
    list(REMOVE_AT _q 0)
    add_ocloc_kernel(pf_gemm_T0_HCFIN${_qt} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 WG_M=128 ${_q}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_gemm_T0_HCFIN_R${_qt} SOURCE ${PF_GEMM_CL}
                     DEFINES TRANSB=0 HC_FIN=2560 HC_SIG=1 RASTER=1 WG_M=128 ${_q} OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # Qwen4-35B-A3B's hyper-connection down at 128 rows a work-group (a 4096-row chunk's 256 columns: 32 work-groups, not
  # 16) with the 16 inject columns past N in two more sub-groups (TAIL_ATOM 2, kernels::pf_gemm_tail_variant), and the
  # form without them (the kernels test's --bench-hc only). Additive.
  add_ocloc_kernel(pf_gemm_T0_R_M128_T2 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=128 TAIL_ATOM=2
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_gemm_T0_R_M128 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the same down at 64 rows a work-group, for a chunk whose 128-row blocks leave cores idle (kernels::pf_gemm_tail_m)
  add_ocloc_kernel(pf_gemm_T0_R_M64_T2 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=64 TAIL_ATOM=2
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # and its norm on load at q4m's hidden width (the kernels test's --bench-hc only: over xn the faster form there)
  add_ocloc_kernel(pf_gemm_T0_R_M64_T2_NA2048 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=64 TAIL_ATOM=2
                   NORM_A=2048 OPTIONS -cl-intel-256-GRF-per-thread)
  # the raster form at 64 rows a work-group over every column: Qwen3.8-Flash-Next's 512-column down slab below 4096
  # rows (kernels::pf_gemm_m64_variant)
  add_ocloc_kernel(pf_gemm_T0_R_M64 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the hyper-connection's norm folded into the loads (NORM_A = the hidden width, _NA<hidden>): the down GEMM over H
  # and the up-mix fin over H, both normalising as they load (the combine's _RS writes the row stats in xn's place)
  foreach(D 2048 2560)
    add_ocloc_kernel(pf_gemm_T0_R_M128_T2_NA${D} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 WG_M=128 TAIL_ATOM=2
                     NORM_A=${D} OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_gemm_T0_R_NA${D} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 RASTER=1 NORM_A=${D}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_gemm_T0_HCFIN_R_NA${D} SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=${D} HC_SIG=1 RASTER=1
                     WG_M=128 NORM_A=${D} OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_gemm_T0_HCFIN_R_NA${D}_F32 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=${D} HC_SIG=1 RASTER=1
                     WG_M=128 NORM_A=${D} FIN_F32=1 OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_gemm_T0_HCFIN_R_NA${D}_F32_Q64 SOURCE ${PF_GEMM_CL} DEFINES TRANSB=0 HC_FIN=${D} HC_SIG=1 RASTER=1
                     WG_M=128 NORM_A=${D} FIN_F32=1 FIN_Q64=1 OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
endif()

# pf_gemm for a short chunk (pf_gemm_small.cl), bit-identical to the two above:
# NA 8-row blocks x NB 16-column atoms a sub-group, SN sub-groups a work-group - the two tiles
# runtime::prefill::pf_small_tile binds (A2_B2_S4 to 896 rows, A4_B2_S4 to 1024;
# tools/probe/probe_small_chunk.cc). 256 GRF where the accumulators alone fill 128 (NA x NB >= 8).
# Additive: no existing binary changes. -DB70_PF_SMALL_SWEEP=ON builds the probe's whole sweep
# (NA 1/2/4 x NB 2/4 x SN 1/2/4) instead.
option(B70_PF_SMALL_SWEEP "build every pf_gemm_small tile probe_small_chunk sweeps" OFF)
set(_pf_small_tiles "2 2 4" "4 2 4")
if(B70_PF_SMALL_SWEEP)
  set(_pf_small_tiles "")
  foreach(NA 1 2 4)
    foreach(NB 2 4)
      foreach(SN 1 2 4)
        list(APPEND _pf_small_tiles "${NA} ${NB} ${SN}")
      endforeach()
    endforeach()
  endforeach()
endif()
foreach(tile IN LISTS _pf_small_tiles)
  separate_arguments(_t UNIX_COMMAND "${tile}")
  list(GET _t 0 NA)
  list(GET _t 1 NB)
  list(GET _t 2 SN)
  math(EXPR _acc "${NA} * ${NB}")
  set(_grf "")
  if(_acc GREATER_EQUAL 8)
    set(_grf OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  add_ocloc_kernel(pf_gemm_small_A${NA}_B${NB}_S${SN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_small.cl
                   DEFINES NA=${NA} NB=${NB} SN=${SN} ${_grf})
  add_ocloc_kernel(pf_gemm_small_A${NA}_B${NB}_S${SN}_SILU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_small.cl
                   DEFINES NA=${NA} NB=${NB} SN=${SN} SILU_EPI=1 ${_grf})
endforeach()

# pf_gemm_small reading the int4 weights directly (pf_gemm_q4.cl) - no bf16 slab,
# bit-identical to the slab walk. The tiles runtime::prefill::pf_q4_tile binds: plain (both
# layouts) A4_B1_S1 to 32 rows and A8_B1_S2 to 384; gate||up's SiLU form (layout 0) A1_B2_S4 to 8
# rows and A4_B2_S1 to 192 (tools/probe/probe_fused_small.cc). 256 GRF where the accumulators and
# the two groups of words fill the default 128 (NA x NB >= 4). Additive: no existing binary
# changes. -DB70_PF_Q4_SWEEP=ON builds the probe's sweep (NA 1/2/4 x NB 1/2/4 x SN 1/2/4 and NA 8
# x NB 1/2 x SN 1/2, every one plain at both layouts and, NB even, SiLU) instead.
option(B70_PF_Q4_SWEEP "build every pf_gemm_q4 tile probe_fused_small sweeps" OFF)
set(_pf_q4_plain "4 1 1" "8 1 2")
set(_pf_q4_silu "1 2 4" "4 2 1")
if(B70_PF_Q4_SWEEP)
  set(_pf_q4_plain "8 1 1" "8 2 1" "8 1 2" "8 2 2")
  foreach(NA 1 2 4)
    foreach(NB 1 2 4)
      foreach(SN 1 2 4)
        list(APPEND _pf_q4_plain "${NA} ${NB} ${SN}")
      endforeach()
    endforeach()
  endforeach()
  set(_pf_q4_silu "")
  foreach(tile IN LISTS _pf_q4_plain)
    separate_arguments(_t UNIX_COMMAND "${tile}")
    list(GET _t 1 NB)
    math(EXPR _odd "${NB} % 2")
    if(_odd EQUAL 0)
      list(APPEND _pf_q4_silu "${tile}")
    endif()
  endforeach()
endif()
function(add_pf_gemm_q4 tile suffix)   # suffix: _L0, _L1 or _L0_SILU
  separate_arguments(_t UNIX_COMMAND "${tile}")
  list(GET _t 0 NA)
  list(GET _t 1 NB)
  list(GET _t 2 SN)
  math(EXPR _acc "${NA} * ${NB}")
  set(_grf "")
  if(_acc GREATER_EQUAL 4)
    set(_grf OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  set(_defs LAYOUT=0)
  if(suffix STREQUAL "_L1")
    set(_defs LAYOUT=1)
  elseif(suffix STREQUAL "_L0_SILU")
    set(_defs LAYOUT=0 SILU_EPI=1)
  endif()
  add_ocloc_kernel(pf_gemm_q4_A${NA}_B${NB}_S${SN}${suffix} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_q4.cl
                   DEFINES NA=${NA} NB=${NB} SN=${SN} ${_defs} ${_grf})
endfunction()
foreach(tile IN LISTS _pf_q4_plain)
  add_pf_gemm_q4("${tile}" _L0)
  add_pf_gemm_q4("${tile}" _L1)
endforeach()
foreach(tile IN LISTS _pf_q4_silu)
  add_pf_gemm_q4("${tile}" _L0_SILU)
endforeach()

# Probe controls: the two-pass gate/up form loses on the real engine despite
# its isolated-linear gain. Keep these variants only for reproducing that comparison.
if(B70_PF_Q4_SWEEP)
  foreach(SN 1 2 4)
    foreach(pass GATE UP_SILU)
      if(pass STREQUAL "GATE")
        set(_split 1)
      else()
        set(_split 2)
      endif()
      add_ocloc_kernel(pf_gemm_q4_A8_B1_S${SN}_L0_${pass}
                       SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_q4.cl
                       DEFINES NA=8 NB=1 SN=${SN} LAYOUT=0 SILU_SPLIT=${_split}
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endforeach()
endif()

# Paired NB1 sub-groups exchange gate bf16 through SLM in one launch.
# S4 clears the fixed bitwise and >=5% gates at every row from 193 to 320; S2 remains a probe control.
set(_pf_q4_slm_silu 4)
if(B70_PF_Q4_SWEEP)
  set(_pf_q4_slm_silu 2 4)
endif()
foreach(SN IN LISTS _pf_q4_slm_silu)
  add_ocloc_kernel(pf_gemm_q4_A8_B1_S${SN}_L0_SLM_SILU
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_q4.cl
                   DEFINES NA=8 NB=1 SN=${SN} LAYOUT=0 SILU_SLM=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()

# the 1024-column slab dequant, one variant per production (K, N, layout)
# -- the layouts the loader actually ships (qkv||z tiled, the rest GPTQ-native).
set(PF_SLAB_CL ${CMAKE_CURRENT_SOURCE_DIR}/pf_dequant_slab.cl)
set(PF_SLAB_ROWS "5120 16384 1" "6144 5120 0" "5120 34816 0" "17408 5120 0" "5120 14336 0")
foreach(row IN LISTS PF_SLAB_ROWS)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 L)
  add_ocloc_kernel(pf_dequant_slab_K${K}_N${N}_L${L} SOURCE ${PF_SLAB_CL}
                   DEFINES K=${K} N=${N} LAYOUT=${L})
  # the same values stored as 2D block messages (BLOCK_STORE=1), for the chunks
  # wider than 2048 rows that run pf_gemm_T0_R. Additive: the binary above keeps its command line.
  add_ocloc_kernel(pf_dequant_slab_K${K}_N${N}_L${L}_BS SOURCE ${PF_SLAB_CL}
                   DEFINES K=${K} N=${N} LAYOUT=${L} BLOCK_STORE=1)
endforeach()

# the int8 prefill linears, one source, per-family defines.
# The quantiser and requant run at the default 128 GRF (probe_w8a8 measured 256
# halving their occupancy); the GEMM needs 256 for its 64 int32 accumulators.
set(PF_INT8_CL ${CMAKE_CURRENT_SOURCE_DIR}/pf_int8.cl)
set(PF_HAD_K 3072 5120 6144 17408)
foreach(K IN LISTS PF_HAD_K)
  math(EXPR NBLK "${K} / 1024")
  add_ocloc_kernel(pf_quant_had_K${K} SOURCE ${PF_INT8_CL} DEFINES PF_QUANT_HAD=1 NBLK=${NBLK} FWHT_FMA=1)
endforeach()
add_ocloc_kernel(pf_quant_had_K8704 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=9 PAD_K=1 FWHT_FMA=1)
# down's quantiser over the SiLU epilogue's fp32 rows (QUANT_F32, fp32_operands.h): one card's K 17408 and a tp
# card's 8704
add_ocloc_kernel(pf_quant_had_K17408_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=17 FWHT_FMA=1 QUANT_F32=1)
add_ocloc_kernel(pf_quant_had_K8704_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=9 PAD_K=1 FWHT_FMA=1 QUANT_F32=1)
# Qwen3.8-Flash-Next's K 2560 (hidden) zero-extended to three 1024 blocks
add_ocloc_kernel(pf_quant_had_K2560 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=3 PAD_K=1 FWHT_FMA=1)
# and over the hyper-connection fin's fp32 rows (QUANT_F32, fp32_operands.h)
add_ocloc_kernel(pf_quant_had_K2560_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_QUANT_HAD=1 NBLK=3 PAD_K=1 FWHT_FMA=1 QUANT_F32=1)
foreach(L 0 1)
  add_ocloc_kernel(pf_requant_rot_L${L}_PAD SOURCE ${PF_INT8_CL}
                   DEFINES PF_REQUANT_ROT=1 LAYOUT=${L} PAD_K=1 FWHT_FMA=1)
  add_ocloc_kernel(pf_requant_rot_L${L} SOURCE ${PF_INT8_CL} DEFINES PF_REQUANT_ROT=1 LAYOUT=${L} FWHT_FMA=1)
endforeach()
# The GEMM's 256 x 256 tile and raster order (I8_WIDE, I8_RASTER; the int32 sums and so every output
# byte are the 256 x 128 tile's): 4k gate||up + down walk 853 -> 731 ms in probe_prefill_split.
add_ocloc_kernel(pf_gemm_i8 SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
if(B70_Q4EXP)
  foreach(HC_WIDTH 2048 2560)   # a shape set's own (src/kernels/CMakeLists.txt) is built there
    if(NOT TARGET kernel_pf_gemm_i8_HCFIN_D${HC_WIDTH})
      add_ocloc_kernel(pf_gemm_i8_HCFIN_D${HC_WIDTH} SOURCE ${PF_INT8_CL}
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HC_WIDTH}
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    # the fin also storing x's fp32 rows (FIN_F32), and each row's 64-column groups quantised from them (FIN_Q64)
    if(NOT TARGET kernel_pf_gemm_i8_HCFIN_D${HC_WIDTH}_F32)
      add_ocloc_kernel(pf_gemm_i8_HCFIN_D${HC_WIDTH}_F32 SOURCE ${PF_INT8_CL}
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HC_WIDTH} FIN_F32=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
      add_ocloc_kernel(pf_gemm_i8_HCFIN_D${HC_WIDTH}_F32_Q64 SOURCE ${PF_INT8_CL}
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HC_WIDTH} FIN_F32=1 FIN_Q64=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
endif()
# The bf16 epilogues (_SILU, _RES, _B16 and their 128-row forms) round by the hardware convert (I8_CVT; the same
# words): probe_i8_tile, card 1, 1024-16384 rows, 0.97-1.00x every model's linears (Qwen3.8 out / o_proj 0.97,
# d1-Omni-2B gate||up 0.975).
add_ocloc_kernel(pf_gemm_i8_SILU SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 SILU_EPI=1 SILU_SIG=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# gate||up's SiLU epilogue storing the fp32 product for down's fp32 quantiser (SILU_F32, fp32_operands.h), and its
# 128-row form
add_ocloc_kernel(pf_gemm_i8_SILU_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 SILU_EPI=1 SILU_SIG=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1 SILU_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_gemm_i8_M128_SILU_F32 SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_WG_M=128 I8_B_PF_ALL=1 SILU_EPI=1 SILU_SIG=1 I8_CVT=1
                         SILU_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# out_proj / o_proj / down folding their scaled sums into the bf16 residual in the store (RESID_EPI).
add_ocloc_kernel(pf_gemm_i8_RES SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 RESID_EPI=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the kernels test's per-group form (qwen4exp_pf_kernels_test --bench-hc: the hyper-connection up linear in int8)
add_ocloc_kernel(pf_gemm_i8_G SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 I8_GROUP=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_gemm_i8_GN SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 I8_GROUP=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# The qkv||z rows past 1024 as bf16 (B16_EPI, pf_gemm_T0_B16's contract): Qwen3.8's and Qwen3.8-Flash-Next's.
add_ocloc_kernel(pf_gemm_i8_B16 SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8=1 B16_EPI=1 I8_CVT=1 I8_WIDE=1 I8_RASTER=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# Each of the four in 128-row work-groups with every weight column prefetched (I8_WG_M, I8_B_PF_ALL; the same sums in
# the same order, so the 256-row form's bytes): kernels::pf_gemm_i8_wg_m binds them at the linears and row counts
# where tools/probe/probe_i8_tile timed them faster (Qwen3.8-Flash-Next gdn out at 2048 rows 0.310 -> 0.268 ms, most
# linears at 1024 rows or fewer 0.55-0.70x).
foreach(epi "" _B16 _RES _SILU)
  set(_epi_def "")
  if(epi STREQUAL _B16)
    set(_epi_def B16_EPI=1 I8_CVT=1)
  elseif(epi STREQUAL _RES)
    set(_epi_def RESID_EPI=1 I8_CVT=1)
  elseif(epi STREQUAL _SILU)
    set(_epi_def SILU_EPI=1 SILU_SIG=1 I8_CVT=1)
  endif()
  add_ocloc_kernel(pf_gemm_i8_M128${epi} SOURCE ${PF_INT8_CL}
                   DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_WG_M=128 I8_B_PF_ALL=1 ${_epi_def}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# The 128-row form with the raster order over groups of 8 row blocks (I8_RASTER_G; the same sums): d1-Omni-2B's
# launches over more than 8 column blocks (in_proj 6144, q||k||v||gate 3328, gate||up 15360 columns; 4096 rows
# gate||up 1.059 -> 0.998 ms). The other models' slabs of 2-12 column blocks: 1.000-1.017x, not used there.
# _B16: d1's in_proj and q||k||v||gate stored as bf16 for the conv and the attention prep.
foreach(epi "" _B16 _SILU)
  set(_epi_def "")
  if(epi STREQUAL _B16)
    set(_epi_def B16_EPI=1 I8_CVT=1)
  elseif(epi STREQUAL _SILU)
    set(_epi_def SILU_EPI=1 SILU_SIG=1 I8_CVT=1)
  endif()
  add_ocloc_kernel(pf_gemm_i8_M128_RG8${epi} SOURCE ${PF_INT8_CL}
                   DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_RASTER_G=8 I8_WG_M=128 I8_B_PF_ALL=1 ${_epi_def}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# The 128-row form with K split over the grid's z (I8_SPLITK: int32 slices) and the plain epilogue on their sum
# (pf_gemm_i8_skred): the same bytes, for a grid of fewer work-groups than cores.
add_ocloc_kernel(pf_gemm_i8_M128_SK SOURCE ${PF_INT8_CL}
                 DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_WG_M=128 I8_B_PF_ALL=1 I8_SPLITK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_gemm_i8_skred SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8_SKRED=1)
add_ocloc_kernel(pf_gemm_i8_skred_B16 SOURCE ${PF_INT8_CL} DEFINES PF_GEMM_I8_SKRED=1 B16_EPI=1)

# the fused flash attention, winner pfa_KT64_R16_H6_Q0;
# RPW 8 (6 sub-groups per work-group) and EXP2=1 (exp2 with the scale folded):
# exp2 enabled on 2026-09-27 accepting its 7.6e-6 K3a miss on l0.
add_ocloc_kernel(pf_flash_attn SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 OPTIONS -cl-intel-256-GRF-per-thread)
# The PAIR form (two sub-groups share 16 rows of a head, so each K / V operand feeds two row blocks; bitwise the line
# above): 0.62-0.75x of it at 2k-128k keys (tools/probe/probe_pf_attn_long, HPW 2 the best of 1 / 2 / 3 / 6). attn_chunk
# binds it for whole chunks; the split and paged forms stay on the line above.
add_ocloc_kernel(pf_flash_attn_pair SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 PAIR=1 HEAVY_FIRST=1 OPTIONS -cl-intel-256-GRF-per-thread)
# The split-K form for short chunks deep in the cache (SPLIT=1: spans of the key range into
# their own scratch, PrefillScratch::pf_split_buffer) and the merge that folds the spans into pf_o. Additive: pf_flash_attn's
# command line and token stream are unchanged.
add_ocloc_kernel(pf_flash_attn_split SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_flash_merge SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1)
# The span-fold builds (pf_flash_fold.h, FOLD=1, names `_FOLD`): a row's keys in fixed absolute spans, each span from
# fresh accumulators, one fold - the pair walk folds at every span boundary, the split runs a work-group a span and the
# merge folds them the same way, so a row's output is bitwise the same in a whole chunk and in a short one
# (flash_split_test --fold). Additive: every line above keeps its command line and token stream.
add_ocloc_kernel(pf_flash_attn_pair_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 PAIR=1 HEAVY_FIRST=1 FOLD=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_flash_attn_split_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pf_flash_merge_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                 DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1 FOLD=1)

# the MTP head's KV fill during prefill. The two pre-fc norms
# write the two halves of one [C][10240] row (X_STRIDE), fc's output starts the head's
# residual stream (ZERO_RESID), and the head's bf16 linears reach pf_gemm through an
# untiling slab kernel (pf_bf16_slab) instead of pf_dequant_slab. All additive: no
# existing binary's command line changes.
if(B70_MTP)
  add_ocloc_kernel(pf_res_fold_K5120_SP1_G20_Z SOURCE ${PF_PREP_CL}
                   DEFINES K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
  add_ocloc_kernel(pf_norm_finish_K5120_G20_W20_X10240 SOURCE ${PF_PREP_CL}
                   DEFINES K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240)
  foreach(K 10240 5120)
    add_ocloc_kernel(pf_bf16_slab_K${K} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_bf16_slab.cl
                     DEFINES K=${K})
  endforeach()
  # the head's pass in fewer launches, bitwise - the gather and both pre-fc norms in one (MTP_FRONT), the
  # input norm's fold + finish in one (ZERO_RESID), and attn_prep over the kv heads only (KV_ONLY).
  add_ocloc_kernel(pf_mtp_front_K5120_G20 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=0 FOLD_G=20 MTP_FRONT=1)
  add_ocloc_kernel(pf_res_norm_K5120_SP1_G20_Z SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_norm_fused.cl
                   DEFINES K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
  add_ocloc_kernel(pf_attn_prep_q16_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 KV_ONLY=1)
endif()

# `--kv-cache int8`: the prefill path over the int8 KV cache, from the same
# kv8.cl as the decode variants (KV8_CL, set in the parent directory): the writer
# (pf_attn_prep_q16's chain, PF = 1, then rotate + quantise), the flash attention reading
# int8 + scales (pf_flash_attn's tiling and exp2, 256 GRF), and the gate that un-rotates
# each head first. Additive: a bf16 engine binds none of them; the composed path and
# sycl-tla have no int8 form and refuse --kv-cache int8 (runtime/prefill/attn.cc).
if(B70_KV8)
  add_ocloc_kernel(pf_attn_prep_kv8 SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1)
  add_ocloc_kernel(pf_flash_attn_kv8 SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The raw form's pair (KV8_PAIR, pf_flash_attn_pair's structure with each key atom's scales in its own sub-group;
  # bitwise the line above): attn_chunk_kv8 binds it for whole chunks over the widened rows.
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 HEAVY_FIRST=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The split forms over int8 (in place, and raw after kv8_widen); pf_flash_merge folds them.
  add_ocloc_kernel(pf_flash_attn_kv8_split SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_attn_gate_kv8 SOURCE ${KV8_CL} DEFINES KV8_GATE=1)
  # pf_attn_gate_kv8_had rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(pf_attn_gate_kv8_F32 SOURCE ${KV8_CL} DEFINES KV8_GATE=1 HAD_F32=1)
  add_ocloc_kernel(pf_attn_gate_kv8_F32_DUMP SOURCE ${KV8_CL} DEFINES KV8_GATE=1 HAD_F32=1 RQ_DUMP=1)
  # the int8 prompt pass, kv8.cl KV8_I8S: int8 attention scores in the prompt pass - the writer with int8 q and its
  # fp32 scales, and the pair flash (with its kv8_widen, K kept int8) scoring by int8 DPAS. Additive only.
  add_ocloc_kernel(pf_attn_prep_kv8_I8S SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_I8S SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 HEAVY_FIRST=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The span-fold builds over int8 (FOLD=1, as pf_flash_attn's above; pf_flash_merge_FOLD folds the splits): the
  # bf16-score pair and splits, and the int8 pass's int8-score pair with its splits (KV8_I8S with KV8_SPLIT: a short
  # chunk scores as a whole one does). Additive only.
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 HEAVY_FIRST=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_split_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_I8S_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 HEAVY_FIRST=1
                   FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_split_I8S_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split_I8S_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# src/kernels/CMakeLists.txt's block of that name: a slot's prefill over its paged KV - the writers
# and the flash forms Qwen3.8's slots run, each its unpaged twin's command line plus KV_PAGED (the name `_PG<page>`).
# The merge and the gates read no KV. Additive only.
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_ocloc_kernel(pf_attn_prep_q16_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 KV_PAGED=${KV_PAGE})
  add_ocloc_kernel(pf_attn_prep_q16_PG${KV_PAGE}_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 KV_PAGED=${KV_PAGE} KV_ONLY=1)
  add_ocloc_kernel(pf_flash_attn_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_split_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_attn_prep_kv8_PG${KV_PAGE} SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1 KV_PAGED=${KV_PAGE})
  add_ocloc_kernel(pf_flash_attn_kv8_raw_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_split_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the int8-score writer and pair over a slot's paged KV (the pair reads the widened rows, its scales by page).
  add_ocloc_kernel(pf_attn_prep_kv8_I8S_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1 KV_PAGED=${KV_PAGE})
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_I8S_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1
                   KV_PAGED=${KV_PAGE} OPTIONS -cl-intel-256-GRF-per-thread)
  # the span-fold builds over a slot's paged KV (FOLD=1; names `_PG<page>_FOLD`): the r8 walk, the splits, and over
  # int8 the raw r8 walk, both splits and the int8-score pair with its splits.
  add_ocloc_kernel(pf_flash_attn_PG${KV_PAGE}_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_split_PG${KV_PAGE}_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_split_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_I8S_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1
                   KV_PAGED=${KV_PAGE} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_split_I8S_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE} FOLD=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split_I8S_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV_PAGED=${KV_PAGE}
                   FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# --- hidden 2048, 16 q / 2 kv heads, GDN 16 k / 32 v: the q4m shape set's reused prompt-pass binaries ----------
# Qwen4-35B-A3B (the q4m shape set, B70_Q4M) reuses these generic prompt-pass kernels at its widths, each with the
# command line it always had (src/kernels/CMakeLists.txt binds them through B70_Q4_SET_q4m):
#   embed     pf_embed_gather at hidden 2048; a||b pf_ab_proj at K 2048 ({16, 16}); the router and a||b slabs at the
#             GEMM's row pitch (pf_route.cl)
#   linears   the slab dequant of q||k||v 2048 x 9216 L0 (and its block-store form) and o_proj 4096 x 2048 L0; the h8
#             quantiser at K 2048 / 4096
#   GDN       pf_gdn_conv (and its AB_STRIDE 256 form), pf_gdn_intra at 16 k / 32 v heads; negA / dt_bias at
#             32768 / 32800 floats (loader::make_small_layout(2048, 8192, 32))
#   FA        pf_attn_prep_q16 (and the MTP head's KV_ONLY form, the paged writer), pf_attn and pf_flash_attn at 16 q /
#             2 kv heads; flash at HPW 8 = the GQA group, so its grid.z stays 1; the int8 cache's paged writer
#   MoE       the router GEMV over the chunk (N 272, {16, 16}), pf_moe_sort_mw.cl and the grouped GEMMs read straight
#             from the int4 blocks (kernels::pf_moe::kQ4WgN columns a work-group, kItemM rows a work item - the sort's
#             MI) at the spill-free register plan E1 (no register double buffer, the weights 2 groups and A one step
#             ahead prefetched into L1, A read per k16 half; probe_moe_prefill q4.c, 0.746x / 0.745x at C 4096 / 2048,
#             bitwise); l0-int8's W4A8 gate||up (per-token-and-group int8 rows x the s4 blocks).
if(B70_Q4M)
  set(PF_Q4M_GDN GDN_K_HEADS=16 GDN_V_HEADS=32)
  set(PF_Q4M_FA FA_Q_HEADS=16 FA_KV_HEADS=2)
  add_ocloc_kernel(pf_embed_gather_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_embed.cl
                   DEFINES HIDDEN=2048 VOCAB=248320)
  add_ocloc_kernel(pf_ab_proj_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemv_bf16.cl
                   DEFINES K=2048 N=128 COLS_PER_WG=16 KSPLIT=16)
  add_ocloc_kernel(pf_dequant_slab_K2048_N9216_L0 SOURCE ${PF_SLAB_CL} DEFINES K=2048 N=9216 LAYOUT=0)
  add_ocloc_kernel(pf_dequant_slab_K2048_N9216_L0_BS SOURCE ${PF_SLAB_CL} DEFINES K=2048 N=9216 LAYOUT=0 BLOCK_STORE=1)
  add_ocloc_kernel(pf_dequant_slab_K4096_N2048_L0 SOURCE ${PF_SLAB_CL} DEFINES K=4096 N=2048 LAYOUT=0)
  add_ocloc_kernel(pf_dequant_slab_K4096_N2048_L0_BS SOURCE ${PF_SLAB_CL} DEFINES K=4096 N=2048 LAYOUT=0 BLOCK_STORE=1)
  foreach(K 2048 4096)
    math(EXPR NBLK "${K} / 1024")
    add_ocloc_kernel(pf_quant_had_K${K} SOURCE ${PF_INT8_CL} DEFINES PF_QUANT_HAD=1 NBLK=${NBLK})
  endforeach()
  # the hidden's over the hyper-connection fin's fp32 rows (QUANT_F32, fp32_operands.h)
  add_ocloc_kernel(pf_quant_had_K2048_F32 SOURCE ${PF_INT8_CL} DEFINES PF_QUANT_HAD=1 NBLK=2 QUANT_F32=1)
  add_ocloc_kernel(pf_gdn_conv_GK16V32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_conv.cl
                   DEFINES NEGA_OFF=32768 DTBIAS_OFF=32800 ${PF_Q4M_GDN})
  add_ocloc_kernel(pf_route_slab_K2048_N272_P512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_route.cl
                   DEFINES K=2048 N=272 ROUTE_SLAB=512)
  add_ocloc_kernel(pf_route_slab_K2048_N128_P256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_route.cl
                   DEFINES K=2048 N=128 ROUTE_SLAB=256)
  add_ocloc_kernel(pf_gdn_conv_GK16V32_AB256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_conv.cl
                   DEFINES NEGA_OFF=32768 DTBIAS_OFF=32800 ${PF_Q4M_GDN} AB_STRIDE=256)
  # the GDN intra-chunk stages in one launch (A, T, W / U, A2), judged.
  # INTRA_WU2: the W / U stage with lanes = channels (VNNI block loads of v / k, block writes of u / w), bitwise.
  add_ocloc_kernel(pf_gdn_intra_GK16V32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_intra.cl
                   DEFINES ${PF_Q4M_GDN} INTRA_WU2=1)
  add_ocloc_kernel(pf_attn_prep_q16_Q16KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_Q4M_FA})
  add_ocloc_kernel(pf_attn_Q16KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl
                   DEFINES ${PF_Q4M_FA})
  # pf_attn_gate_had rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(pf_attn_Q16KV2_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl DEFINES ${PF_Q4M_FA} HAD_F32=1)
  add_ocloc_kernel(pf_attn_Q16KV2_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl
                   DEFINES ${PF_Q4M_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(pf_flash_attn_Q16KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=8 QREG=0 EXP2=1 ${PF_Q4M_FA}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_router_K2048_N272 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemv_bf16.cl
                   DEFINES K=2048 N=272 COLS_PER_WG=16 KSPLIT=16)
  # The multi-work-group sort (blocks of TB = 64 tokens; no chunk cap of its own).
  add_ocloc_kernel(pf_moe_sort_mw_E256_T8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_sort_mw.cl
                   DEFINES EXPERTS=256 TOP_K=8 TM=32 TB=64 MI=64)
  set(PF_MOE_Q4_E1 NODB=1 PF_W=2 PF_A=1 AK16=1)
  # The gate||up: the shared expert's rows read from x itself (SH_X), the gather skipping them; the SiLU from
  # pf_gemm.cl's table (SILU_SIG).
  add_ocloc_kernel(pf_moe_q4gemm_K2048_N1024_SILU_SHX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm.cl
                   DEFINES K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 SH_X=1 ${PF_MOE_Q4_E1}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The same gate||up with every A row read from x through row_tok (A_IDX, staged in local memory; one work-group
  # over all 1024 columns): no gather.
  add_ocloc_kernel(pf_moe_q4gemm_K2048_N1024_SILU_AIX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm.cl
                   DEFINES K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 A_IDX=1 WGN=32 ${PF_MOE_Q4_E1}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_q4gemm_K512_N2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_q4gemm.cl
                   DEFINES K=512 N=2048 EXPERTS=256 ${PF_MOE_Q4_E1} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_w4a8_K2048_N1024 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_moe_w4a8.cl
                   DEFINES K=2048 N=1024 EXPERTS=256 SILU_SIG=1 OPTIONS -cl-intel-256-GRF-per-thread)
  if(B70_MTP)
    # the MTP head's KV fill: attn_prep over the kv heads only (KV_ONLY)
    add_ocloc_kernel(pf_attn_prep_q16_Q16KV2_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_Q4M_FA} KV_ONLY=1)
  endif()
  if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
    # the paged writer (its unpaged twin's command line plus KV_PAGED)
    add_ocloc_kernel(pf_attn_prep_q16_Q16KV2_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_Q4M_FA} KV_PAGED=${KV_PAGE})
  endif()
  if(B70_KV8 AND B70_MTP AND B70_VERIFY_M8)
    # the int8 cache's paged writer
    add_ocloc_kernel(pf_attn_prep_kv8_Q16KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} PF=1 ${PF_Q4M_FA} KV_PAGED=${KV_PAGE})
  endif()
endif()

# ==== tensor parallel PREFILL over two cards (`--parallel tp --prefill`, Qwen3.8) ======== (begin) ====
# Additive only: new names (every binary above keeps its name and command line) and one new source, pf_tp.cl (the
# fold of the two cards' halves). What a card's chunk binds (runtime/prefill/step.cc step_tp_unit / step_tp_head) at
# model::tp_card_desc's shapes - GDN 8 k / 24 v heads (NEGA_OFF / DTBIAS_OFF 20480 / 20504 floats, as the tensor-parallel
# gdn_step_M1_GK8V24), FA 12 q / 2 kv heads (GQA 6: pf_flash_attn's HPW 6 as one card's), MLP 8704:
#   linears  the slab dequant at the card's (K, N, layout): qkv||z 5120 x 8192 L1, q||k||v 5120 x 7168 L0, gate||up
#            5120 x 17408 L0 (column-parallel), out_proj / o_proj 3072 x 5120 and down 8704 x 5120 L0 (row-parallel);
#            pf_gemm / pf_gemm_small / pf_gemm_q4 are shape-free
#   GDN, FA  the pf_gdn_* chain and pf_gated_head at 8 / 24; pf_attn_prep_q16, pf_attn (the gate) and pf_flash_attn at
#            12 / 2; with B70_KV8 the int8 cache's writer, widening flash and gate at 12 / 2
#   fold     pf_tp_res_fold at K 5120, FOLD_G 20 (pf_res_fold's grid) over the halves' bf16 words, pf_tp_pack_bf16
# Reused: pf_embed_gather, pf_res_fold SP0 (layer 0), pf_norm_finish, pf_ab_proj (a||b zero-padded to 128 columns, 48
# real), and the head's tensor-parallel binaries (gemv_i8w_M1_K5120_N124160, tp_argmax_M1_*). The l0-int8 backend adds
# the 3072/8704 quantisers and zero-padded requant variants below.
if(B70_TP)
  set(PF_TP_GDN GDN_K_HEADS=8 GDN_V_HEADS=24)
  set(PF_TP_FA FA_Q_HEADS=12 FA_KV_HEADS=2)
  foreach(n pf_quant_had_K3072 pf_quant_had_K8704 pf_requant_rot_L0_PAD)   # the int8 walk's, built above
    b70_variant(tp NAME ${n})
  endforeach()
  foreach(row "5120 8192 1" "5120 7168 0" "5120 17408 0" "3072 5120 0" "8704 5120 0")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    list(GET f 2 L)
    b70_variant(tp NAME pf_dequant_slab_K${K}_N${N}_L${L} SOURCE ${PF_SLAB_CL} DEFINES K=${K} N=${N} LAYOUT=${L})
    # the block-store form a sub-chunk wider than 2048 rows walks with (linear_l0).
    b70_variant(tp NAME pf_dequant_slab_K${K}_N${N}_L${L}_BS SOURCE ${PF_SLAB_CL}
                DEFINES K=${K} N=${N} LAYOUT=${L} BLOCK_STORE=1)
  endforeach()
  b70_variant(tp NAME pf_gdn_conv_GK8V24 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_conv.cl
              DEFINES NEGA_OFF=20480 DTBIAS_OFF=20504 ${PF_TP_GDN})
  b70_variant(tp NAME pf_gdn_wy_GK8V24 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_wy.cl DEFINES ${PF_TP_GDN})
  b70_variant(tp NAME pf_gdn_scan_GK8V24 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_scan.cl DEFINES ${PF_TP_GDN})
  # the card's scan at 16 state columns a work-group (SCAN_V16: 192 work-groups a chunk for 96 on 32 Xe-cores) on the
  # one-card bitwise form it is built for (o as bf16 words, SCAN_OBF16 SCAN_QS1=2 SCAN_FOLD), and the sub-group head
  # reading that o (HEAD_SG HEAD_OBF16) - bitwise the plain pair. Qwen3.8-Flash-Next's tp card walks the scan too.
  b70_variant(tp NAME pf_gdn_scan_GK8V24_OB_V16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gdn_scan.cl
              DEFINES ${PF_TP_GDN} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 SCAN_V16=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_gated_head_GK8V24_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
              DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1)
  b70_variant(tp NAME pf_attn_prep_q16_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
              DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_TP_FA})
  b70_variant(tp NAME pf_attn_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl DEFINES ${PF_TP_FA})
  # The card's head and gate rotating and quantising their fp32 products (HAD_F32, fp32_operands.h; the tp lists bind
  # them under fp32_operands()). `_DUMP` test-only.
  add_ocloc_kernel(pf_gated_head_GK8V24_OB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                   DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1)
  add_ocloc_kernel(pf_gated_head_GK8V24_OB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gated_head.cl
                   DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(pf_attn_Q12KV2_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl DEFINES ${PF_TP_FA} HAD_F32=1)
  add_ocloc_kernel(pf_attn_Q12KV2_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn.cl
                   DEFINES ${PF_TP_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(pf_flash_attn_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} OPTIONS -cl-intel-256-GRF-per-thread)
  # The short-chunk split and its merge at the card's heads.
  add_ocloc_kernel(pf_flash_attn_split_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_merge_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1 ${PF_TP_FA})
  b70_variant(tp NAME pf_tp_res_fold_K5120_G20 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_tp.cl DEFINES K=5120 FOLD_G=20)
  if(B70_KV8)
    b70_variant(tp NAME pf_attn_prep_kv8_Q12KV2 SOURCE ${KV8_CL} DEFINES ${KV8_PREP_DEFINES} PF=1 ${PF_TP_FA})
    add_ocloc_kernel(pf_flash_attn_kv8_raw_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(tp NAME pf_attn_gate_kv8_Q12KV2 SOURCE ${KV8_CL} DEFINES KV8_GATE=1 ${PF_TP_FA})
    add_ocloc_kernel(pf_attn_gate_kv8_Q12KV2_F32 SOURCE ${KV8_CL} DEFINES KV8_GATE=1 ${PF_TP_FA} HAD_F32=1)
    add_ocloc_kernel(pf_attn_gate_kv8_Q12KV2_F32_DUMP SOURCE ${KV8_CL}
                     DEFINES KV8_GATE=1 ${PF_TP_FA} HAD_F32=1 RQ_DUMP=1)
    add_ocloc_kernel(pf_flash_attn_kv8_split_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_flash_attn_kv8_raw_split_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the int8 pass's int8 attention scores at the card's 12 / 2 heads (kv8.cl KV8_I8S, the pair form).
    b70_variant(tp NAME pf_attn_prep_kv8_I8S_Q12KV2 SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1 ${PF_TP_FA})
    add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_I8S_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the bf16-score split chunk reading its own rows as bf16 (kv8.cl KV8_OWN): the writer's and the raw split reader's
    # twins, which the engine bound before the span fold (an l0-int8 split chunk now scores by int8 with every other
    # chunk). Plain builds: pf_attn_prep_sg_test runs the writer.
    add_ocloc_kernel(pf_attn_prep_kv8_own_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_OWN=1 ${PF_TP_FA})
    add_ocloc_kernel(pf_flash_attn_kv8_raw_split_own_Q12KV2 SOURCE ${KV8_CL}
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 KV8_OWN=1 ${PF_TP_FA}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the span-fold builds over int8 at the card's heads (FOLD=1, the one-card block's), the forms a tp card's prompt
    # pass binds (runtime/prefill/attn.cc): the raw r8 walk, both splits, the int8-score pair and its splits. No fold
    # twin of the own-rows split above: under the fold a split chunk reads the rows and scores a whole chunk does. The
    # plain builds above stay as flash_split_test's references.
    b70_variant(tp NAME pf_flash_attn_kv8_raw_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(tp NAME pf_flash_attn_kv8_split_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(tp NAME pf_flash_attn_kv8_raw_split_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(tp NAME pf_flash_attn_kv8_raw_pair_I8S_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA}
                FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(tp NAME pf_flash_attn_kv8_split_I8S_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(tp NAME pf_flash_attn_kv8_raw_split_I8S_Q12KV2_FOLD SOURCE ${KV8_CL}
                DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA}
                FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  # the span-fold builds at the card's heads (FOLD=1), the forms a tp card's prompt pass binds: the r8 walk, the split
  # and its merge (the plain builds above stay as flash_split_test's references).
  b70_variant(tp NAME pf_flash_attn_Q12KV2_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_split_Q12KV2_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_merge_Q12KV2_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 FLASH_MERGE=1 ${PF_TP_FA} FOLD=1)
endif()
# ==== tensor parallel PREFILL over two cards (`--parallel tp --prefill`, Qwen3.8) ==== (end) ====

# ==== a tp sequence slot's prompt pass (`--parallel tp --max-num-seqs`, Qwen3.8) ==== (begin) ====
# Additive only: the writers and flash forms over a slot's paged KV at a tp card's 12 / 2 heads, each its unpaged tp
# twin's command line (block above) plus KV_PAGED (the name `_PG<page>`); the merge and the gates read no KV. The MTP
# head's writers at its own 24 / 4 heads are the one-card paged block's.
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(_tpg KV_PAGED=${KV_PAGE})
  b70_variant(tp NAME pf_attn_prep_q16_Q12KV2_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_attn_prep.cl
              DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${PF_TP_FA} ${_tpg})
  add_ocloc_kernel(pf_flash_attn_Q12KV2_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_split_Q12KV2_PG${KV_PAGE} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} ${_tpg} OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_attn_prep_kv8_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
              DEFINES ${KV8_PREP_DEFINES} PF=1 ${PF_TP_FA} ${_tpg})
  add_ocloc_kernel(pf_flash_attn_kv8_raw_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_split_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_flash_attn_kv8_raw_split_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_attn_prep_kv8_I8S_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
              DEFINES ${KV8_PREP_DEFINES} PF=1 KV8_I8S=1 ${PF_TP_FA} ${_tpg})
  add_ocloc_kernel(pf_flash_attn_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE} SOURCE ${KV8_CL}
                   DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA} ${_tpg}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the span-fold builds over a tp slot's paged KV (FOLD=1; the one-card paged block's set at 12 / 2), the forms a tp
  # slot's prompt pass binds (the plain paged flash builds above stay as flash_split_test's references).
  b70_variant(tp NAME pf_flash_attn_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_split_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_flash_attn.cl
              DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 SPLIT=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_kv8_raw_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_kv8_split_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_kv8_raw_split_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_kv8_raw_pair_I8S_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=2 QREG=0 EXP2=1 KV8_PAIR=1 KV8_I8S=1 ${PF_TP_FA} ${_tpg}
              FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_kv8_split_I8S_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg} FOLD=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME pf_flash_attn_kv8_raw_split_I8S_Q12KV2_PG${KV_PAGE}_FOLD SOURCE ${KV8_CL}
              DEFINES KV8_FLASH=1 KV8_RAW=1 KV8_SPLIT=1 KV8_I8S=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${PF_TP_FA} ${_tpg}
              FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
endif()
# ==== a tp sequence slot's prompt pass ==== (end) ====

# ==== the M-RoPE builds of the Qwen3.8 prompt-pass writers ==== (begin) ====
# Additive only: the decode block's rule (src/kernels/CMakeLists.txt) for the prompt pass: pf_attn_prep_q16 and
# pf_attn_prep_kv8 (and their `_I8S` and `_own` forms) at 24 / 4, 16 / 2 and a tensor-parallel card's 12 / 2 heads
# and their paged twins, each also as `_MR` after the shape suffix with -DMROPE_ROWS: a last argument holds the chunk's
# (t, h, w) rotary positions. The MTP head's kv-only writers (`_KVO`) are not twinned: the head keeps index positions.
get_property(_mr_pf DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER _mr_pf INCLUDE REGEX "^kernel_pf_attn_prep_(q16|kv8)(_I8S|_own)?(_Q16KV2|_Q12KV2)?(_PG[0-9]+)?$")
foreach(_t IN LISTS _mr_pf)
  string(REGEX REPLACE "^kernel_" "" _n "${_t}")
  string(REGEX REPLACE "^(pf_attn_prep_(q16|kv8)(_I8S|_own)?(_Q16KV2|_Q12KV2)?)(.*)$" "\\1_MR\\5" _mr "${_n}")
  add_mr_twin(${_n} ${_mr} 1)
endforeach()
# ==== the M-RoPE builds of the Qwen3.8 prompt-pass writers ==== (end) ====
