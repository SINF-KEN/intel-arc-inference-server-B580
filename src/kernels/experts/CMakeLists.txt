# The binaries of experts/: the mixture of experts: routes, the experts' products and their sums.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

function(add_experts_decode_rows MM)
  # experts/step_table.cl: the 512-expert softmax route (two experts a lane), the 11-slot block by the shared expert's form:
  # int4 (_SH4) for the model's layers, bf16 (_SHB) for the MTP head's layer (its draft step, M = 1, direct).
  # UP_KS / DN_KS: kernels::kFlashNext.moe_up_ks / kDnKs.
  add_ocloc_kernel(experts_step_table_route_M${MM}_E512_T10_N528_L256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
  # the CPU route's layers: the hand-off's host copies of x and the route written by the route (experts/step_table.cl ROUTE_HANDOFF)
  add_ocloc_kernel(experts_step_table_route_M${MM}_E512_T10_N528_L256_HO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
  add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
  if(MM EQUAL 1)   # the kernels test's --bench-moe flash-next: the K splits that divide 40 / 10 k-groups
    foreach(_ks "2;2" "8;2" "4;1" "2;1" "8;1" "1;1")
      list(GET _ks 0 _uk)
      list(GET _ks 1 _dk)
      add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I640_SH4_UK${_uk}_DK${_dk} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=${_uk} DN_KS=${_dk} SHARED_BF16=0)
      set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_experts_step_table_M1_E512_T10_D2560_I640_SH4_UK${_uk}_DK${_dk})
    endforeach()
  endif()
  # the MTP head's bf16 shared expert: one row (a draft step), 2..4 rows (one draft step over several requests)
  add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I640_SHB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=1)
  # the expert tier's form - a routed expert's blocks through the layer's u64 table row
  add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0
                           Q4_EXPERT_TABLE=1)
  if(MM EQUAL 1)   # the host-RAM experts the CPU computes (experts/step_table.cl CPU_ROUTE; M >= 2: the union's)
    add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I640_SH4_TBL_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                     DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0
                             Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
  endif()
endfunction()
if(B70_Q4EXP)
  add_experts_decode_rows(1)
  # the expert tier's load check (sampled block words through the table, once at construction)
  add_ocloc_kernel(experts_load_check SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/load_check.cl)
  # the int3 routed experts (_X3: EXP_BITS 3, their inputs rotated - experts/rotate_int3.cl): the one-card row for the kernels
  # test's host twin and --bench-moe (an int3 export runs under tp only), and the rotations
  add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I640_SH4_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(experts_rotate_int3_x_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl DEFINES ROT_X=1 HIDDEN=2560)
  # the rotation ending in the rotated rows' 64-k group quantiser, from the hyper-connection fin's fp32 x (ROT_Q64)
  add_ocloc_kernel(experts_rotate_int3_x_quant_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl DEFINES ROT_X=1 HIDDEN=2560 ROT_Q64=1)
  add_ocloc_kernel(experts_rotate_int3_h_M1_I640 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl DEFINES ROT_H=1 ROT_ROWS=0 M=1 MOE_K=10 INTER=640)
endif()

# --- Qwen3.8-Flash-Next tensor parallel decode (`--parallel tp`) ---
# A card's M = 1 decode list at model::q4_tp_card's shapes (model/qwen4/record.cc, tp;
# sparse_attention/step.cl's Q4_Q_HEADS / Q4_KV_HEADS, experts/step_table.cl's MOE_TP_PART):
#   linears  qkv||z 2560 x 8192 S1, q||gate||k||v 2560 x 6656 S2, out_proj / o_proj 3072 x 2560 (the card's K rows),
#            all int4 L0; the int8 head's vocabulary half 2560 x 124160 - bound on linear_rows (the linear_rows block's
#            GEMM_SM_Q4EXP_TP16 and GEMM_SM_Q4_TP_HEAD rows), as at every row count of the card's lists, out_proj /
#            o_proj with the send and cards_step_sum over its one slice (_S1 _W32); a||b, the HCs, router, indexer, PLE one card's
#   GDN      delta_step_M1_GK8V24 (Qwen3.8's card: the same 8 / 24 heads and conv 5120) and residual_step_gated_head _SIG at 8 / 24
#   QSA      attention_step_prep at 12 q / 1 kv heads (S2), sparse_attention_step + _reduce at 12 / 1
#   MoE      experts_step_table at the half width 320 (DN_KS 1: 5 groups), each slot's fp32 partial (MOE_TP_PART), direct and _TBL,
#            a card each (RANK): the down sends its slots to the peer, experts_step_table_finish waits, sums and runs the epilogue
#   cards/step.cl    cards_step_send + cards_step_sum at hidden 2560 per rank, both cards' one row of out_proj / o_proj summed,
#            card 0's first, into one row (the combine's _S1). cards_step_argmax per vocabulary half is Qwen3.8's
if(B70_Q4EXP AND B70_TP)
  foreach(R 0 1)
    if(R EQUAL 0)   # the card's slots (MOE_TP_PART, _TP_L) and experts_step_table_finish_mail's crossing of its combine
      set(_tl M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1)
      add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I320_SH4_TP_L SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES ${_tl})
      add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I320_SH4_TBL_TP_L SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1)
      # under tp: the card's host-RAM half experts computed on the CPU (experts/step_table.cl CPU_ROUTE; M >= 2: the union's)
      add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I320_SH4_TBL_TP_L_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
      # an int3 layer's (_X3; no CPU route): the card's half experts and the SwiGLU rows' rotation, its block across the
      # cut finished through the MoE crossing's box (experts/rotate_int3.cl ROT_TP)
      add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I320_SH4_TP_L_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(experts_step_table_M1_E512_T10_D2560_I320_SH4_TBL_TP_L_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(experts_rotate_int3_h_M1_I320_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
                       DEFINES ROT_H=1 ROT_ROWS=0 M=1 MOE_K=10 INTER=320 ROT_TP=1)
    endif()
  endforeach()
endif()

# --- Qwen3.8-Flash-Next MTP under tensor parallel ---
# A card's verify list at M = 1..4 (model/qwen4/record.cc, tp + Verify) at
# model::q4_tp_card's shapes beyond the M = 1 decode list's: the GDN step's DEFERRED build at 8 / 24 heads (one
# layer's pending rows a parity, layer-major as delta_step_defer_M<M>_G1), and at M = 2..4 (the card's linears: the linear_rows
# block's rows, every row the M = 1 step's arithmetic) residual_step_gated_head _SIG, attention_step_prep and sparse_attention_step at 12 / 1 heads, the MoE's halves
# and the crossing. cards_step_argmax at M = 2..4 is Qwen3.8's (the same vocabulary halves); the MTP head
# runs whole on card 1 with binaries.
if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      # the card's slots (MOE_TP_PART, _TP_L; the union read _U, experts_step_table_finish_mail the per-row binary's)
      set(_tl M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TP_L SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES ${_tl})
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TP_L_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_tl})
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
      # an int3 layer's verify rows: the per-row and union binaries (_X3) and the SwiGLU rows' rotation at M rows
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TP_L_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TP_L_U_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                       DEFINES ${_tl} EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(experts_rotate_int3_h_M${MM}_I320_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
                       DEFINES ROT_H=1 ROT_ROWS=0 M=${MM} MOE_K=10 INTER=320 ROT_TP=1)
    endif()
  endforeach()
  add_ocloc_kernel(experts_step_table_M4_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CNT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES M=4 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1
                           Q4_EXPERT_TABLE=1 UNION_COUNT=1)
endif()

# --- Qwen3.8-Flash-Next prefill ---
# Three sources shared with decode take one define each:
#   delta/prompt_head.cl  GDN_GATE_SIGMOID (delta_prompt_head_SIG: the sigmoid gate, residual/step.cl's _SIG twin)
#   sparse_attention/select.cl        QSA_PF (the prep at M = 2048 without its in-launch ring write, + sparse_attention_select_ring; the indexer
#                             rows at the GEMM's pitch 768)
#   embedding/ngram_step.cl        PLE_PF (the gather's tokens from the chunk's id buffer, no ring write)
# New family sources (kernels::qwen4exp's block is the host half):
#   experts/prompt_table.cl    the 512-expert ushort sort, gather, a weight batch's dequant (block 512 = the shared expert: int4
#                   dequantised, or a bf16-tiled one copied), the combine in decode's order
#   sparse_attention/prompt.cl   the sparse flash over each row's own list (rows past 2050; DPAS; flash and eager forms)
#   embedding/ngram_prompt.cl    the PLE block over a chunk in three launches (gate, conv, the rings)
# Reused at this family's shapes: residual/hyper.cl at M = 2048 (combine _E / _S1 / _Y / _X / _Y_NN, up-mix _I at the
# GEMM's pitch 512 in the _R4C64 form), embedding/prompt.cl and linear/prompt_rows_bf16.cl (a||b, the router at decode's {16, 16} tiling) at hidden
# 2560, linear/unpack_int4_1024.cl (qkv||z, q||gate||k||v int4 layout 0), linear/unpack_bf16.cl's bf16 slab (q4_ prefix),
# attention/prompt_prep.cl (q16), attention/prompt_composed.cl (the gate) and attention/prompt.cl at 24 q / 2 kv heads (HPW 6 of GQA 12, KT 64, RPW
# 8, EXP2 as the existing binary, 256 GRF), experts/prompt_bf16.cl (gate||up 2560 x 1280 SiLU, down 640 x 2560); bound by
# name, nothing built here: Qwen3.8's delta_prompt_conv / _intra / _scan_OB / _front_PL (the GDN shape is Qwen3.8's), linear_prompt_bf16_T0, the decode block's
# experts_step_table_route_M1 (grid (1, C)). What a chunk binds: model/qwen4/prompt.cc (launch counts in
# model/qwen4/sizes.cc: they depend on the chunk's dense / sparse rows).
if(B70_Q4EXP)
  # one sub-group a token (ROUTE_SG; the name kept, the walk launches it by its reqd_work_group_size)
  add_ocloc_kernel(experts_step_table_route_M1_E512_T10_N528_L256_P768 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=1 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=768 ROUTE_SG=1)
  # the MoE: the sort / gather / dequant / combine (TM and KC: kernels::kPfTm / kPfC), the grouped GEMMs
  add_ocloc_kernel(experts_prompt_table_E512_T10_D2560_I640_L256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_table.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048)
  # test-only (tests/kernels/qwen4exp_pf_glue_test.cc): the combine one column a lane, the comparison's form
  add_ocloc_kernel(experts_prompt_table_E512_T10_D2560_I640_L256_C1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_table.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048 PF_COMBINE_C1=1)
  add_ocloc_kernel(experts_prompt_bf16_K2560_N1280_SILU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_bf16.cl
                   DEFINES K=2560 N=1280 TM=32 SILU_EPI=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_prompt_bf16_K640_N2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_bf16.cl
                   DEFINES K=640 N=2560 TM=32 OPTIONS -cl-intel-256-GRF-per-thread)
  # The multi-work-group sort at this family's 512 experts, top 10 (bound)
  add_ocloc_kernel(experts_prompt_sort_E512_T10 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_sort.cl
                   DEFINES EXPERTS=512 TOP_K=10 TM=32 TB=64 MI=64)
  # the grouped GEMMs read straight from the int4 blocks, at this family's shapes
  add_ocloc_kernel(experts_prompt_int4_K2560_N1280_SILU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 OPTIONS -cl-intel-256-GRF-per-thread)
  # the direct expert GEMMs (the down here, the _SHX gate||up below; a tp card's further down) at a
  # spill-free register plan (E1: no register double buffer, the weights two groups and A
  # one step ahead prefetched into L1, A read per k16 half - the same DPAS chain, bitwise).
  # Each one's _DB twin has the register double buffer, for qwen4exp_pf_glue_test's comparison only.
  # The _TBL binaries take the plan too: a long prompt's host experts are staged into VRAM by the read ahead before
  # the GEMM reads them (the plan is slower on host memory read in place).
  set(Q4_PF_E1 NODB=1 PF_W=2 PF_A=1 AK16=1)
  set(Q4_PF_E1_0 ${Q4_PF_E1})   # by Q4_EXPERT_TABLE: direct and _TBL alike
  set(Q4_PF_E1_1 ${Q4_PF_E1})
  add_ocloc_kernel(experts_prompt_int4_K640_N2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=640 N=2560 EXPERTS=512 ${Q4_PF_E1} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_prompt_int4_K640_N2560_DB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=640 N=2560 EXPERTS=512 OPTIONS -cl-intel-256-GRF-per-thread)
  # the same through the expert tier's table rows (Q4_EXPERT_TABLE, _TBL)
  add_ocloc_kernel(experts_prompt_int4_K2560_N1280_SILU_TBL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 Q4_EXPERT_TABLE=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_prompt_int4_K640_N2560_TBL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=640 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=1 OPTIONS -cl-intel-256-GRF-per-thread)
  # l0-int8's experts on the int8 DPAS (experts/prompt_int8.cl): gate||up + SiLU + int8 h (256 columns a work-group, two row
  # sub-groups of 32 rows: 128 GRF), the down; direct and _TBL (through the expert tier's table row). The down
  # as Qwen4-35B-A3B's (64 columns a work-group, NB 4, WGR 2)
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N1280${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=1280 EXPERTS=512 SILU_SIG=1 WGN=8 WGR=2 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-128-GRF-per-thread)
    # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
    # fp32_operands.h); `_DUMP` test-only
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N1280${_t}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=1280 EXPERTS=512 SILU_SIG=1 WGN=8 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N1280${_t}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=1280 EXPERTS=512 SILU_SIG=1 WGN=8 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1 RQ_DUMP=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int8_down_K640_N2560${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_DN=1 K=640 N=2560 EXPERTS=512 NB=4 WGN=1 WGR=2 WGM=2 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # the walk's gate||up - the shared expert's rows read from x itself (SH_X), experts_prompt_table_gather_routed skipping
  # them, the SiLU from linear/prompt_bf16.cl's table (SILU_SIG); direct and _TBL. The two plain gate||up above (the inline SiLU)
  # stay for the kernel test's comparison.
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(experts_prompt_int4_K2560_N1280_SILU${_t}_SHX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=${TB} SH_X=1 ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the same gate||up with every row read from x through row_tok (A_IDX, WGN 8: 256 columns a work-group), no gather
    add_ocloc_kernel(experts_prompt_int4_K2560_N1280_SILU${_t}_AIX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=${TB} A_IDX=1 WGN=8 ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(NOT TB)
      add_ocloc_kernel(experts_prompt_int4_K2560_N1280_SILU_SHX_DB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                       DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=0 SH_X=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
endif()

# --- Qwen3.8-Flash-Next tensor parallel prefill ---
# Three sources take a define here (sparse_attention/prompt.cl Q4_Q_HEADS /
# Q4_KV_HEADS, experts/prompt_table.cl PF_COMBINE_TP, residual/hyper.cl HC_SRC 4). A card's prefill chunk at model::q4_tp_card's
# shapes (model/qwen4/prompt.cc, tp):
#   linears  qkv||z 2560 x 8192 (whole slabs), q||gate||k||v 2560 x 6656 and out_proj / o_proj 3072 x 2560 (a tail):
#            int4 layout 0
#   GDN      delta_prompt_front _PL, the gate at the GEMM's pitch 256 (the card's small block: negA / dt_bias at 20480 / 20504,
#            as Qwen3.8's card), delta_prompt_scan _OB, delta_prompt_head _SIG_OB and delta_prompt_intra at 8 / 24 heads;
#            delta_prompt_conv _GK8V24 is Qwen3.8's
#   QSA      attention_prompt_prep_q16, attention_prompt_composed (the gate), attention_prompt and sparse_attention_prompt at 12 q / 1 kv heads
#   MoE      experts_prompt_int4 gate||up 2560 x 640 (WGN 4: 128 columns a work-group; the walk's _SHX) and down 320 x 2560
#            (bf16 rows), direct and _TBL; experts_prompt_table_combine_tp: the card's bf16 partial of the block's output
#   the fold residual_hyper_combine_norm _S2 (the mixers' fp32 partials) and _B2 (the MoE's bf16 partials) at M = 2048 (and
#            _NN) and M = 1 (the head's row, _B2: the last unit is a MoE block): the two cards' partials, card 0's
#            first, one rounding - both cards fold the same two rows, so both hold the same H
if(B70_Q4EXP AND B70_TP)
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(experts_prompt_int4_K2560_N640_SILU${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 WGN=4 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the walk's (the shared expert's rows from x, SH_X); the one above stays for the kernel test
    # the two bound ones as one card's - direct and _TBL on Q4_PF_E1 (their _DB twins test-only)
    add_ocloc_kernel(experts_prompt_int4_K2560_N640_SILU${_t}_SHX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                             ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int4_K320_N2560${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=${TB} ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # an int3 layer's (_X3, experts/prompt_int4.cl EXP_BITS 3): the routed items' int3 tiles over the rotated rows, the
    # shared expert's int4; the E1 plan without its tile-strided prefetch
    add_ocloc_kernel(experts_prompt_int4_K2560_N640_SILU${_t}_SHX_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                             NODB=1 PF_A=1 AK16=1 EXP_BITS=3
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int4_K320_N2560${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=${TB} NODB=1 PF_A=1 AK16=1 EXP_BITS=3
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(NOT TB)
      add_ocloc_kernel(experts_prompt_int4_K2560_N640_SILU_SHX_DB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                       DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=0 SH_X=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
      add_ocloc_kernel(experts_prompt_int4_K320_N2560_DB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                       DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=0
                       OPTIONS -cl-intel-256-GRF-per-thread)
      # test-only (qwen4exp_pf_glue_test --tp-combine): the shared expert's down with the card's combine as its epilogue
      add_ocloc_kernel(experts_prompt_int4_K320_N2560_CMB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                       DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=0 ${Q4_PF_E1} COMBINE_TP=1 COMBINE_K=10
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  # l0-int8's experts on the int8 DPAS (experts/prompt_int8.cl): gate||up + SiLU + int8 h (128 columns a work-group, two row
  # sub-groups of 32 rows: 128 GRF; 256 does not divide 640), the down; direct and _TBL. The down as Qwen4-35B-A3B's tp
  # card's (NB 4, WGR 2, DN_A8)
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N640${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-128-GRF-per-thread)
    # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
    # fp32_operands.h); `_DUMP` test-only
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N640${_t}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N640${_t}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1 RQ_DUMP=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int8_down_K320_N2560${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_DN=1 K=320 N=2560 EXPERTS=512 NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # an int3 layer's (_X3, EXP_BITS 3): the routed items' int3 tiles over the rotated rows' int8, h bf16 then
    # experts_prompt_int8_hquant after the SwiGLU rotation
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N640${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB} EXP_BITS=3
                     OPTIONS -cl-intel-128-GRF-per-thread)
    # the routed items' h as fp32 rows for experts_rotate_int3_h_quant (H_F32; the shared expert's as the int4 layers')
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N640${_t}_X3_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB} EXP_BITS=3
                             QUANT_F32=1 H_F32=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int8_gate_up_K2560_N640${_t}_X3_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB} EXP_BITS=3
                             QUANT_F32=1 H_F32=1 RQ_DUMP=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(experts_prompt_int8_down_K320_N2560${_t}_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                     DEFINES PF_MOE_I8_DN=1 K=320 N=2560 EXPERTS=512 NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1 Q4_EXPERT_TABLE=${TB}
                             EXP_BITS=3
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # an int3 layer's SwiGLU rows rotated in place before the down, the block across the cut through the prompt box
  add_ocloc_kernel(experts_rotate_int3_h_I320_TP_P SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl DEFINES ROT_H=1 ROT_ROWS=1 INTER=320 ROT_TP=1)
  # the rotation of the SwiGLU rows' fp32 values ending in their 64-column group quantiser (ROT_Q64)
  add_ocloc_kernel(experts_rotate_int3_h_quant_I320_TP_P SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
                   DEFINES ROT_H=1 ROT_ROWS=1 INTER=320 ROT_TP=1 ROT_Q64=1)
  add_ocloc_kernel(experts_prompt_table_combine_tp_E512_T10_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_table.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048 PF_COMBINE_TP=1)
  # test-only (qwen4exp_pf_glue_test): the tp combine one column a lane
  add_ocloc_kernel(experts_prompt_table_combine_tp_E512_T10_D2560_C1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_table.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048 PF_COMBINE_TP=1
                           PF_COMBINE_C1=1)
endif()

# --- Qwen3.8-Flash-Next MTP (B70_Q4EXP and B70_MTP) ---
# Additions only; no existing source changes. kernels::qwen4exp's block is the host half
# (verify_variants / draft_variants / mtp_prefill_variants). What the lists bind (model/qwen4/record.cc):
#   verify at M = k + 1 (lists): every decode kernel at M = 2..4 - the q4_ sources (combine _E / _S1 /
#     _S4 / _Y / _Y_NN / _X, up-mix, the PLE gather, sparse_attention_select, the attention (flash, eager), the route and the 11-slot
#     MoE), attention_step_prep _Q24KV2 / _S1, residual_step_gated_head _SIG, embedding_step D2560, the GEMVs at this family's shapes (linear_step_int4
#     int4 S1 / S2 / S4 layout 0, linear_step_bf16 for the MTP head's q||gate||k||v, the HC downs, the indexer, the router, a||b, the PLE
#     key||value, lm_head bf16 and int8); Qwen3.8's head_argmax_stage1_M<M> by name (vocab 248077 used);
#     delta_step_defer_M<1..4>_G1 (delta_step_slots_M<M>_G1 and its three state slots a layer before) -
#     delta/step.cl's DEFERRED (verify-cost-m8's: no per-row state, the committed rows replayed by the next launch) with
#     PEND_PAR = ONE layer's pending rows, 64 rows x (16 + 48) x 128 bf16 + 64 x 48 x 2 fp32 (kernels::
#     gdn_pend_layer_bytes): the engine lays a layer's two parities side by side, layer-major, so no layer count is
#     baked (a device holds its part's GDN layers; Qwen3.8's delta_step_defer_M<M> bakes 48 layers a parity);
#     embedding_ngram_prompt_C4 - three-launch PLE block at C = 4 (embedding_ngram_step_block is M = 1 only);
#   the MTP head (draft at M = 1, its KV pass in every verify at M = 1..4, the prefill's pass at M = 2048):
#     drafter/mtp_fuse.cl (drafter_mtp_fuse_norm: the gather of t, gemma_rms of the embedding and the one RMS over the row
#     4-stream R; drafter_mtp_fuse: + e on every stream) at M = 1..4 and _PF at 2048; fc_embedding / fc_hidden linear_step_bf16
#     {2560, 2560} at M = 1..4 (fc_hidden at M = 4 a row: its 4 streams) and the bf16 slab {2560, 2560} for prefill.
#     The head's own layer is bf16 dense / bf16 shared (model::qwen4::q4_mtp_desc) with int4 experts: bf16 binaries
#     at M = 1 (experts_step_table _SHB, linear_step_bf16, attention_step_prep _S1, combine _S1) and bf16 slabs serve it.
if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    if(MM GREATER 1)
      add_experts_decode_rows(${MM})
      # The union-read MoE (experts/rows_once.cl) - each distinct expert read once a verify; the verify
      # lists bind it at M >= 2 (kernels::experts::moe_table_variant's _U), the per-row experts_step_table_M<M> stays its reference.
      set(_ud M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud})
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                       DEFINES ${_ud} Q4_EXPERT_TABLE=1)
      add_ocloc_kernel(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL_U_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                       DEFINES ${_ud} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
    endif()
  endforeach()
  # the union's counting build (test-only: tests/kernels/qwen4exp_moe_union_test.cc)
  add_ocloc_kernel(experts_step_table_M4_E512_T10_D2560_I640_SH4_TBL_U_CNT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES M=4 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0 Q4_EXPERT_TABLE=1
                           UNION_COUNT=1)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(experts_step_table_route_M16_E512_T10_N528_L256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=16 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
  add_ocloc_kernel(experts_step_table_route_M16_E512_T10_N528_L256_HO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=16 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
  set(_ud M=16 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
  # the union read with its schedule written once a layer (UNION_PLAN: _PL), each pair's gate||up the scalar chain in
  # the rows form's chunks (PL_ROWS, kernels::experts::wide_moe_scalar): the plain step's and the CPU route's bits
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I640_SH4_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} UNION_PLAN=1 PL_ROWS=1)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I640_SH4_TBL_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I640_SH4_TBL_U_PL_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 CPU_ROUTE=1)   # the host-RAM experts the CPU computes
  # the finish with the next gated residual's combine and norm (HC_TAIL: residual/hyper_tail.h)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I640_SH4_U_PL_HCT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} ${CTRL_DEFINES} UNION_PLAN=1 HC_TAIL=1)
  # the copy on one card (several requests' 4-row verifies in one list): the union read at 16 rows with its
  # schedule and each pair's scalar gate||up (PL_ROWS: _PLR), bitwise each request's own verify's (the 4-row _U); at 8
  # rows the list of two requests' 4-row verifies beside the drafter
  foreach(MR 16 8)
    set(_ud M=${MR} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
    add_ocloc_kernel(experts_step_table_M${MR}_E512_T10_D2560_I640_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                     DEFINES ${_ud} UNION_PLAN=1 PL_ROWS=1)
    add_ocloc_kernel(experts_step_table_M${MR}_E512_T10_D2560_I640_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                     DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1)
  endforeach()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(experts_step_table_route_M${MM}_E512_T10_N528_L256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
             DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
    _q4e_add(experts_step_table_route_M${MM}_E512_T10_N528_L256_HO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
             DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
    set(_ud M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
    # the 16-row list's scalar gate||up in the rows form's chunks (PL_ROWS), as there
    _q4e_add(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
             DEFINES ${_ud} UNION_PLAN=1 PL_ROWS=1)
    _q4e_add(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
             DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1)
    _q4e_add(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_TBL_U_PL_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
             DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 CPU_ROUTE=1)   # the host-RAM experts the CPU computes
    _q4e_add(experts_step_table_M${MM}_E512_T10_D2560_I640_SH4_U_PL_HCT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
             DEFINES ${_ud} ${CTRL_DEFINES} UNION_PLAN=1 HC_TAIL=1)   # the finish with the next combine and norm
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

# --- Qwen3.8-Flash-Next: the 16-row verify list under tensor parallel ---
# A card's 16-row list (model/qwen4/record.cc, tp + Wide) at model::q4_tp_card's
# shapes, beside the one-card 16-row binaries it shares (the replicated rows: embedding, HCs, a||b, router, indexer, PLE,
# the QSA prep / score / select, the head's pass) and the tp verify lists' at M <= 4:
#   linears  linear_rows at 16 rows for qkv||z 2560 x 8192 S1, q||gate||k||v 2560 x 6656 S2 and out_proj / o_proj
#            3072 x 2560 (kSmallMTuning's kSmWide16 rows, built beside the one-card rows below), out_proj / o_proj's on
#            the in-work-group split-K (one slice) with cards_step_send folded in (_tp, TP_MROWS 16: the list's own 16-row
#            landing, a chunk a work-group's 32 columns); linear_step_int8 at 16 rows for the int8 head's vocabulary half
#            2560 x 124160
#   GDN      delta_step_defer_M16_GK8V24_G1, residual_step_gated_head _SIG at 8 / 24 heads
#   QSA      attention_step_prep and sparse_attention_step + _reduce at 12 q / 1 kv heads (and their int8 KV builds)
#   MoE      the union read with its schedule written once a layer (UNION_PLAN, the scalar gate||up: PL_ROWS) at the
#            half width 320 (DN_KS 1): each card's fp32 partials [16][11][2560], each card's combine of its own
#            (MOE_TP_FIN: experts_step_table_finish_part, the routed sum and the shared partial [16][2][2560]), then cards_step_send +
#            cards_step_sum over them as one [16][5120] row block (S 1, fold groups 40, TP_MROWS 16; card 0's first) and
#            experts_step_table_finish_sum the epilogue's roundings
#   cards/step.cl    cards_step_sum at 16 rows over the send-folded linear_rows's one slice (S1 _W32, TP_MROWS 16); cards_step_argmax at 16 rows per
#            vocabulary half, ids into Control::wide_out (CTRL_OUT 48), the winners' values into deep_out (CTRL_OUTV 128)
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_ud M=16 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1)
  # gate||up the scalar chain in the rows form's chunks (PL_ROWS), as one card's 16-row list
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I320_SH4_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud} PL_ROWS=1)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I320_SH4_TBL_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I320_SH4_TBL_U_PL_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 CPU_ROUTE=1)   # the card's host-RAM half experts on the CPU
  # an int3 layer's (_X3: the routed experts' int3 tiles over the rotated rows) and its SwiGLU rows' rotation
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I320_SH4_U_PL_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I320_SH4_TBL_U_PL_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(experts_rotate_int3_h_M16_I320_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
                   DEFINES ROT_H=1 ROT_ROWS=0 M=16 MOE_K=10 INTER=320 ROT_TP=1)
  # the 32-row list's (two groups of requests in one list): the same chunks of 4 pairs, the rows past 16 a second pass
  set(_ud32 M=32 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1
            PL_ROWS=1)
  add_ocloc_kernel(experts_step_table_M32_E512_T10_D2560_I320_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud32})
  add_ocloc_kernel(experts_step_table_M32_E512_T10_D2560_I320_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud32} Q4_EXPERT_TABLE=1)
  add_ocloc_kernel(experts_step_table_M32_E512_T10_D2560_I320_SH4_TBL_U_PLR_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud32} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
  add_ocloc_kernel(experts_step_table_M32_E512_T10_D2560_I320_SH4_U_PLR_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud32} EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(experts_step_table_M32_E512_T10_D2560_I320_SH4_TBL_U_PLR_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud32} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
  # the 64-row list's (nine to sixteen requests in one list): the same chunks, the rows past 16 three more passes; its
  # plan a work-group of 1024 (640 routed pairs) and the cut rows two Control words
  set(_ud64 M=64 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1
            PL_ROWS=1)
  add_ocloc_kernel(experts_step_table_M64_E512_T10_D2560_I320_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud64})
  add_ocloc_kernel(experts_step_table_M64_E512_T10_D2560_I320_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud64} Q4_EXPERT_TABLE=1)
  add_ocloc_kernel(experts_step_table_M64_E512_T10_D2560_I320_SH4_TBL_U_PLR_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud64} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
  add_ocloc_kernel(experts_step_table_M64_E512_T10_D2560_I320_SH4_U_PLR_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud64} EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(experts_step_table_M64_E512_T10_D2560_I320_SH4_TBL_U_PLR_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud64} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(experts_rotate_int3_h_M64_I320_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
                   DEFINES ROT_H=1 ROT_ROWS=0 M=64 MOE_K=10 INTER=320 ROT_TP=1)
  # the finish's crossing and cards_step_sum, each with the next gated residual's combine and norm (HC_TAIL: residual/hyper_tail.h)
  add_ocloc_kernel(experts_step_table_M16_E512_T10_D2560_I320_SH4_U_PL_HCT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(experts_rotate_int3_h_M32_I320_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
                   DEFINES ROT_H=1 ROT_ROWS=0 M=32 MOE_K=10 INTER=320 ROT_TP=1)
  add_ocloc_kernel(experts_step_table_route_M32_E512_T10_N528_L256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=32 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(experts_step_table_route_M64_E512_T10_N528_L256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=64 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    set(_ud M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1)
    _q4te_add(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud} PL_ROWS=1)
    _q4te_add(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
              DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1)
    _q4te_add(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_U_PL_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
              DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 CPU_ROUTE=1)   # the card's host-RAM half experts on the CPU
    _q4te_add(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_U_PL_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl   # an int3 layer's
              DEFINES ${_ud} PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
    _q4te_add(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_TBL_U_PL_X3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
              DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
    _q4te_add(experts_rotate_int3_h_M${MM}_I320_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rotate_int3.cl
              DEFINES ROT_H=1 ROT_ROWS=0 M=${MM} MOE_K=10 INTER=320 ROT_TP=1)
    _q4te_add(experts_step_table_M${MM}_E512_T10_D2560_I320_SH4_U_PL_HCT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
              DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)   # the finish with the next combine and norm
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()

# The 16-row list's planned MoE (experts/rows_once.cl UNION_PLAN, _U_PL) at a shape set's widths: its DPAS gate||up holds
# both 8-row halves' four k16 steps and spills at 128 GRF a thread, at 256 not. Flash-Next's own blocks stay at 128:
# eight threads a vector engine matter more there than the spill.
set(Q4_PL_GRF OPTIONS -cl-intel-256-GRF-per-thread)

function(add_experts_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    # the route and the MoE block: one row experts/step_table.cl (the MTP head's bf16 shared expert _SHB), more the union read
    # (experts/rows_once.cl _U), the 16-row list's with its schedule (_U_PL)
    if(E GREATER 0)
      set(_sched)
      if(E EQUAL 256)   # Qwen4-35B-A3B's route: the pre-RA scheduler off, bitwise
        set(_sched INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endif()
      q4_set_kernel(experts_step_table_route_M${MM}_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                    DEFINES M=${MM} ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl} ${_sched})
      if(MM LESS_EQUAL 4)   # the MTP head's bf16 shared expert: a draft step, or one over 2..4 requests (one row each)
        q4_set_kernel(experts_step_table_M${MM}_${_moe}_SHB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES M=${MM} ${_md} SHARED_BF16=1)
      endif()
      if(MM EQUAL 1)
        # one row: the union read with the 2..4-row lists' DPAS gate||up (kernels::experts::moe_union_one_row), so a
        # row's bits do not depend on the list; the per-row experts/step_table.cl the kernels test's reference
        q4_set_kernel(experts_step_table_M1_${_moe}_SH4_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES M=1 ${_md} SHARED_BF16=0 U_DPAS=1)
        q4_set_kernel(experts_step_table_M1_${_moe}_SH4_TBL_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                      DEFINES M=1 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 U_DPAS=1)
        q4_set_test_kernel(experts_step_table_M1_${_moe}_SH4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES M=1 ${_md} SHARED_BF16=0)
        q4_set_test_kernel(experts_step_table_M1_${_moe}_SH4_TBL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                           DEFINES M=1 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1)
        q4_set_bind(experts_load_check)
        # the kernels test's --bench-moe: the one-row block at other in-work-group K splits (_UK<up>_DK<down>)
        if(E GREATER 0)
          foreach(_ks "4;2" "2;2" "8;2" "16;2" "4;1" "4;4" "8;4" "8;1" "1;1" "1;2")
            list(GET _ks 0 _uk)
            list(GET _ks 1 _dk)
            math(EXPR _ru "${HIDDEN} / 64 % ${_uk}")
            math(EXPR _rd "${INTER} / 64 % ${_dk}")
            if(NOT _ru EQUAL 0 OR NOT _rd EQUAL 0)   # a split that does not divide the k-groups (Flash-Next's 40 / 10)
              continue()
            endif()
            q4_set_test_kernel(experts_step_table_M1_${_moe}_SH4_UK${_uk}_DK${_dk} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                               DEFINES M=1 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=${_uk}
                                       DN_KS=${_dk} SHARED_BF16=0)
            set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_experts_step_table_M1_${_moe}_SH4_UK${_uk}_DK${_dk})
          endforeach()
        endif()
      elseif(MM GREATER 4)
        set(_ug "")
        if(MM EQUAL 16)
          set(_ug ${Q4_PL_GRF})
        endif()
        q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 UNION_PLAN=1 ${_ug})
        q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 ${_ug})
        # the finish with the next gated residual's combine and norm (HC_TAIL: residual/hyper_tail.h)
        q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PL_HCT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                      DEFINES M=${MM} ${_md} ${CTRL_DEFINES} SHARED_BF16=0 UNION_PLAN=1 HC_TAIL=1)
        if(MM EQUAL 16 OR MM EQUAL 8)
          # verify_rows' (several requests' 4-row verifies in one list; at 8 rows two requests beside the drafter):
          # the schedule with each pair's gate||up the 4-row _U's DPAS (U_DPAS below)
          q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                        DEFINES M=${MM} ${_md} SHARED_BF16=0 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
          q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                        DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
        endif()
      else()
        # the verify's 2..4 rows with the gate||up on the DPAS (U_DPAS: each row's sums whatever rows share the
        # launch, so the rows list's PL_DPAS form is each request's own verify bitwise); 5..8 rows the scalar chain
        set(_ud4 "")
        if(MM LESS_EQUAL 4)
          set(_ud4 U_DPAS=1)
        endif()
        q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 ${_ud4})
        q4_set_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 ${_ud4})
      endif()
    endif()
  endforeach()
  # --- q4m's one-card 32-row list over five to eight requests beside the drafter (the tp card's 32-row list at one
  # card's shapes): every request's 4 rows at slot x 4, the embedding from Control::deep_cur, the per-request launches
  # over up to 8 runs (RUNS 8, src/kernels/runs_table.h; the attention's and the indexer's are the pool block's twins),
  # the MoE the rows form on the 16-row list's 8-row DPAS chunks (PL_ROWS PL_DPAS; its plan's work-group 512 past 255
  # routed pairs). Each is its 16-row list's form at 32 rows, so a row's bits do not depend on the list. The linears
  # are the small-M block's (linear_rows_wide's row chunk, the int8 head's linear_rows_int8 at 256 GRF), the bf16 GEMVs the
  # 16-row list's row groups, the PLE gather and block each request's own 4 rows' ------------------------------------
  if(Q4_SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    q4_set_kernel(experts_step_table_route_M32_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                  DEFINES M=32 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                  INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    q4_set_kernel(experts_step_table_M32_${_moe}_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                  DEFINES M=32 ${_md} SHARED_BF16=0 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
    q4_set_kernel(experts_step_table_M32_${_moe}_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                  DEFINES M=32 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
  endif()
  if(E GREATER 0)   # the router and the route at the GEMM's pitch, the sort, the grouped GEMMs (direct: the folders' CMakeLists.txt's)
    math(EXPR _rp "(${_rn} + 255) / 256 * 256")   # kernels::linear::pf_route_slab_pitch
    math(EXPR _gu "2 * ${INTER}")
    math(EXPR _pf_lanes "${E} / 2")   # the prefill sort: two experts a lane
    q4_set_bind(experts_prompt_sort_E${E}_T${K})
    q4_set_bind(experts_prompt_int4_K${HIDDEN}_N${_gu}_SILU_SHX)
    if(HIDDEN EQUAL 2048 AND E EQUAL 256 AND INTER EQUAL 512)   # the gate||up reading x through row_tok (q4m's widths)
      q4_set_bind(experts_prompt_int4_K2048_N1024_SILU_AIX)
      q4_set_kernel(experts_prompt_int4_K2048_N1024_SILU_TBL_AIX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                    DEFINES K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=1 A_IDX=1 WGN=32 ${Q4_PF_E1}
                    OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    q4_set_bind(experts_prompt_int4_K${INTER}_N${HIDDEN})
    # the _P route one sub-group a token (ROUTE_SG, as the Q4EXP family's _P768: no SLM, no barrier; bitwise the
    # decode form below, which qwen4exp_pf_glue_test's --glue-against checks at every row count)
    q4_set_kernel(experts_step_table_route_M1_E${E}_T${K}_N${_rn}_L${_lanes}_P${_rp} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                  DEFINES M=1 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rp} ${_epl} ROUTE_SG=1)
    q4_set_kernel(experts_prompt_table_${_moe}_L${_pf_lanes} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_table.cl
                  DEFINES PF_E=${E} PF_K=${K} PF_WG=${_pf_lanes} PF_EPL=2 PF_D=${HIDDEN} PF_INTER=${INTER} TM=32 KC=2048)
    # the expert tier's table forms of the walk's two grouped GEMMs (the spill-free plan, as Flash-Next's)
    q4_set_kernel(experts_prompt_int4_K${HIDDEN}_N${_gu}_SILU_TBL_SHX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                  DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=1 SH_X=1 ${Q4_PF_E1}
                  OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(experts_prompt_int4_K${INTER}_N${HIDDEN}_TBL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                  DEFINES K=${INTER} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=1 ${Q4_PF_E1}
                  OPTIONS -cl-intel-256-GRF-per-thread)
    # l0-int8's experts on the int8 DPAS (experts/prompt_int8.cl): gate||up + SiLU + int8 h (up to 1024 columns a work-group),
    # the down; direct and _TBL. The down: 64 columns a work-group (NB 4), each item's rows
    # two sub-groups of 32 (WGR 2, 256 GRF), the hardware's bf16 rounding (one mov a register against five for
    # rne_bf16's).
    math(EXPR _i8wgn "${_gu} / 32")
    if(_i8wgn GREATER 32)
      set(_i8wgn 20)
    elseif(_gu EQUAL 1024)
      set(_i8wgn 16)   # 512 columns a work-group
    endif()
    foreach(TB 0 1)
      set(_t "")
      if(TB)
        set(_t _TBL)
      endif()
      q4_set_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                    DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                            Q4_EXPERT_TABLE=${TB} OPTIONS -cl-intel-256-GRF-per-thread)
      # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
      # fp32_operands.h); `_DUMP` test-only
      q4_set_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                    DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                            Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 OPTIONS -cl-intel-256-GRF-per-thread)
      q4_set_test_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                         DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                                 Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 RQ_DUMP=1
                         OPTIONS -cl-intel-256-GRF-per-thread)
      q4_set_kernel(experts_prompt_int8_down_K${INTER}_N${HIDDEN}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                    DEFINES PF_MOE_I8_DN=1 K=${INTER} N=${HIDDEN} EXPERTS=${E} NB=4 WGN=1 WGR=2 WGM=2 Q4_EXPERT_TABLE=${TB}
                    OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
endfunction()

function(add_experts_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    # the MoE's halves: each slot's fp32 partial kept on the card (MOE_TP_PART, _TP_L), experts_step_table_finish_mail's crossing
    # of each card's combine (the per-row binary at every M), the union read at every M with the gate||up on the DPAS
    # (U_DPAS, as one card's: each row's sums those of the 8- and 16-row lists' plan form, so a verified row is the
    # plain step's bits; with the scalar chain the 8-row lists' rows parted from the plain steps' up to 0.09 cosine
    # distance); _TBL through the expert tier's table, _CPU its host-RAM half experts on the CPU
    q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TP_L SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES M=${MM} ${_md})
    q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_TP_L SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1)
    q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TP_L_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES M=${MM} ${_md} U_DPAS=1)
    q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_TP_L_U SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                 DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 U_DPAS=1)
    q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_TP_L_U_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                 DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 CPU_ROUTE=1 U_DPAS=1)
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(MM 5 6 7 8 16)
      set(_ud M=${MM} MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
              MOE_TP_FIN=1)
      set(_ug "")
      if(MM EQUAL 16)
        set(_ug ${Q4_PL_GRF})
      endif()
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud} ${_ug})
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_U_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud} Q4_EXPERT_TABLE=1
                   ${_ug})
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_U_PL_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 CPU_ROUTE=1 ${_ug})
      if(MM EQUAL 16)   # the 32-row list: the rows form's 8-row DPAS chunks (PL_ROWS PL_DPAS), each row the 16's bitwise
        set(_ud32 M=32 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                  MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1)
        q4_tp_kernel(experts_step_table_M32_${_moe}_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud32})
        q4_tp_kernel(experts_step_table_M32_${_moe}_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud32} Q4_EXPERT_TABLE=1)
        # the 64-row list: the same 8-row DPAS chunks, the rows past 32 a second pass; the plan a work-group of 1024
        set(_ud64 M=64 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                  MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1)
        q4_tp_kernel(experts_step_table_M64_${_moe}_SH4_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud64})
        q4_tp_kernel(experts_step_table_M64_${_moe}_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud64} Q4_EXPERT_TABLE=1)
        q4_set_test_kernel(experts_step_table_M16_${_moe}_SH4_TBL_U_PLR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl   # the test's 16-row arm
                           DEFINES ${_ud} PL_ROWS=1 PL_DPAS=1 Q4_EXPERT_TABLE=1)
      endif()
      # the finish's crossing and cards_step_sum, each with the next gated residual's combine and norm (HC_TAIL)
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PL_HCT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      math(EXPR _rn "(${E} + 1 + 15) / 16 * 16")   # experts_step_table_route's lanes as add_q4_shape_set's
      math(EXPR _lanes "${E} / 2")
      math(EXPR _route_ng "${_lanes} / 16")
      set(_epl "")
      if(NOT _route_ng GREATER K)
        set(_lanes ${E})
        set(_epl ROUTE_EPL=1)
      endif()
      q4_tp_kernel(experts_step_table_route_M32_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=32 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      q4_tp_kernel(experts_step_table_route_M64_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=64 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    endif()
  endif()
  # the MoE at the half width: gate||up (128 columns a work-group: kTpPfGuWgN; the shared expert's rows from x, the
  # SiLU from the table as one card's), down into bf16 rows, direct and _TBL; l0-int8's W4A8 gate||up as one card's;
  # the card's combine
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    q4_tp_kernel(experts_prompt_int4_K${HIDDEN}_N${_gu}_SILU${_t}_SHX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                 DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                         ${Q4_PF_E1}
                 OPTIONS -cl-intel-256-GRF-per-thread)
    # the gate||up with every row read from x through row_tok (A_IDX, no gather; WGN 16: all of the card's 512 columns
    # a work-group), from kQ4AixMinRows rows at q4m's widths: model/qwen4/sizes.h pf_moe_aix
    if(HIDDEN EQUAL 2048 AND E EQUAL 256 AND INTER EQUAL 512)
      q4_tp_kernel(experts_prompt_int4_K${HIDDEN}_N${_gu}_SILU${_t}_AIX SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=16 Q4_EXPERT_TABLE=${TB} A_IDX=1
                           ${Q4_PF_E1}
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    q4_tp_kernel(experts_prompt_int4_K${_i}_N${HIDDEN}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                 DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=${TB} ${Q4_PF_E1}
                 OPTIONS -cl-intel-256-GRF-per-thread)
    # the shared expert's down with the card's combine as its epilogue (q4m's widths: kernels::experts::tp_pf_moe_cmb;
    # the shared block is read directly in both expert tiers)
    if(NOT TB AND HIDDEN EQUAL 2048 AND E EQUAL 256 AND INTER EQUAL 512)
      q4_tp_kernel(experts_prompt_int4_K${_i}_N${HIDDEN}_CMB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=0 ${Q4_PF_E1} COMBINE_TP=1 COMBINE_K=${K}
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    # l0-int8's experts on the int8 DPAS (experts/prompt_int8.cl): gate||up + SiLU + int8 h (all the card's columns a
    # work-group), the down. The down as
    # one card's with each 8-row block's A a message straight into the DPAS operands (DN_A8, no fragment copies)
    math(EXPR _i8wgn "${_gu} / 32")
    q4_tp_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                 DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn} Q4_EXPERT_TABLE=${TB}
                 OPTIONS -cl-intel-256-GRF-per-thread)
    # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
    # fp32_operands.h); `_DUMP` test-only
    q4_tp_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                 DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                         Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_test_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                       DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                               Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 RQ_DUMP=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
    q4_tp_kernel(experts_prompt_int8_down_K${_i}_N${HIDDEN}${_t} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                 DEFINES PF_MOE_I8_DN=1 K=${_i} N=${HIDDEN} EXPERTS=${E} NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1 Q4_EXPERT_TABLE=${TB}
                 OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  math(EXPR _pf_lanes "${E} / 2")
  q4_tp_kernel(experts_prompt_table_combine_tp_E${E}_T${K}_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_table.cl
               DEFINES PF_E=${E} PF_K=${K} PF_WG=${_pf_lanes} PF_EPL=2 PF_D=${HIDDEN} PF_INTER=${INTER} TM=32 KC=2048
                       PF_COMBINE_TP=1)

  # --- the W8A16 export (int8 g64 GPTQ everywhere the int4 export is int4; two or four cards only) --------------------
  # kernels::experts::x8_variant's names: the expert binaries of every list and pass above + _X8 (EXP_BITS 8), the
  # dense linears at layout 4 (linear_step_int4 / linear_rows / linear_rows_wide / the slabs _L4, the 16-, 32- and 64-row lists' linear_rows rows
  # kSmallMTuning's layout-4 copies of the card's), the MTP head's experts (one card's width, its bf16 shared expert)
  if(Q4_SET STREQUAL "q4m")
    set(_x8 EXP_BITS=8)
    if(E EQUAL 256 AND HIDDEN EQUAL 2048)   # the head's one-card MoE: add_q4_shape_set's K splits
      set(_hmd MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=2 DN_KS=1)
    else()
      set(_hmd MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=4 DN_KS=2)
    endif()
    foreach(MM IN LISTS ROWS)
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TP_L_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl DEFINES M=${MM} ${_md} ${_x8})
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_TP_L_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                   DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 ${_x8})
      # the union read at every M with the gate||up on the DPAS (U_DPAS), as the int4 card's
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TP_L_U_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES M=${MM} ${_md} U_DPAS=1 ${_x8})
      q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_TP_L_U_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                   DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 U_DPAS=1 ${_x8})
      if(B70_MTP)   # the MTP head on its card: a draft step, or one over 2..4 requests
        q4_tp_kernel(experts_step_table_M${MM}_E${E}_T${K}_D${HIDDEN}_I${INTER}_SHB_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_table.cl
                     DEFINES M=${MM} ${_hmd} SHARED_BF16=1 ${_x8})
      endif()
    endforeach()
    if(B70_MTP AND B70_VERIFY_M8)
      foreach(MM 5 6 7 8 16)
        set(_ud M=${MM} MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                MOE_TP_FIN=1 ${_x8})
        set(_ug "")
        if(MM EQUAL 16)
          set(_ug ${Q4_PL_GRF})
        endif()
        q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PL_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud} ${_ug})
        q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_TBL_U_PL_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                     DEFINES ${_ud} Q4_EXPERT_TABLE=1 ${_ug})
        q4_tp_kernel(experts_step_table_M${MM}_${_moe}_SH4_U_PL_HCT_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl
                     DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)
      endforeach()
      set(_ud32 M=32 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1 ${_x8})
      q4_tp_kernel(experts_step_table_M32_${_moe}_SH4_U_PLR_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud32})
      q4_tp_kernel(experts_step_table_M32_${_moe}_SH4_TBL_U_PLR_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud32} Q4_EXPERT_TABLE=1)
      # the 64-row list over nine to sixteen requests: the int4 card's 64-row builds _X8 / at layout 4
      set(_ud64 M=64 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1 ${_x8})
      q4_tp_kernel(experts_step_table_M64_${_moe}_SH4_U_PLR_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud64})
      q4_tp_kernel(experts_step_table_M64_${_moe}_SH4_TBL_U_PLR_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/rows_once.cl DEFINES ${_ud64} Q4_EXPERT_TABLE=1)
    endif()
    foreach(TB 0 1)
      set(_t "")
      if(TB)
        set(_t _TBL)
      endif()
      q4_tp_kernel(experts_prompt_int4_K${HIDDEN}_N${_gu}_SILU${_t}_SHX_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                           ${Q4_PF_E1} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(experts_prompt_int4_K${HIDDEN}_N${_gu}_SILU${_t}_AIX_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=16 Q4_EXPERT_TABLE=${TB} A_IDX=1
                           ${Q4_PF_E1} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(experts_prompt_int4_K${_i}_N${HIDDEN}${_t}_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=${TB} ${Q4_PF_E1} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      if(NOT TB)
        q4_tp_kernel(experts_prompt_int4_K${_i}_N${HIDDEN}_CMB_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                     DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=0 ${Q4_PF_E1} COMBINE_TP=1 COMBINE_K=${K}
                             ${_x8}
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      math(EXPR _i8wgn "${_gu} / 32")
      q4_tp_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t}_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                   DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn} Q4_EXPERT_TABLE=${TB}
                           ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(experts_prompt_int8_gate_up_K${HIDDEN}_N${_gu}${_t}_F32_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                   DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn} Q4_EXPERT_TABLE=${TB}
                           QUANT_F32=1 H_F32=1 ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(experts_prompt_int8_down_K${_i}_N${HIDDEN}${_t}_X8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
                   DEFINES PF_MOE_I8_DN=1 K=${_i} N=${HIDDEN} EXPERTS=${E} NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1
                           Q4_EXPERT_TABLE=${TB} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_experts_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_experts_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_experts_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()

if(B70_Q4M)
  # The multi-work-group sort (blocks of TB = 64 tokens; no chunk cap of its own).
  add_ocloc_kernel(experts_prompt_sort_E256_T8 SOURCE ${B70_KERNEL_SRC_DIR}/experts/prompt_sort.cl
                   DEFINES EXPERTS=256 TOP_K=8 TM=32 TB=64 MI=64)
  set(PF_MOE_Q4_E1 NODB=1 PF_W=2 PF_A=1 AK16=1)
  # The gate||up: the shared expert's rows read from x itself (SH_X), the gather skipping them; the SiLU from
  # linear/prompt_bf16.cl's table (SILU_SIG).
  add_ocloc_kernel(experts_prompt_int4_K2048_N1024_SILU_SHX SOURCE ${B70_KERNEL_SRC_DIR}/experts/prompt_int4.cl
                   DEFINES K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 SH_X=1 ${PF_MOE_Q4_E1}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The same gate||up with every A row read from x through row_tok (A_IDX, staged in local memory; one work-group
  # over all 1024 columns): no gather.
  add_ocloc_kernel(experts_prompt_int4_K2048_N1024_SILU_AIX SOURCE ${B70_KERNEL_SRC_DIR}/experts/prompt_int4.cl
                   DEFINES K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 A_IDX=1 WGN=32 ${PF_MOE_Q4_E1}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_prompt_int4_K512_N2048 SOURCE ${B70_KERNEL_SRC_DIR}/experts/prompt_int4.cl
                   DEFINES K=512 N=2048 EXPERTS=256 ${PF_MOE_Q4_E1} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_prompt_int8_shared_K2048_N1024 SOURCE ${B70_KERNEL_SRC_DIR}/experts/prompt_int8_shared.cl
                   DEFINES K=2048 N=1024 EXPERTS=256 SILU_SIG=1 OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# Release-format expert linears at Inkling's shapes. The route and activation
# variants are selected separately by the model runtime.
foreach(fmt NVFP4 MXFP8)
  if(fmt STREQUAL "NVFP4")
    set(wfmt 1)
  else()
    set(wfmt 2)
  endif()
  add_ocloc_kernel(experts_step_fp4_E128_T8_D2304_I1152_${fmt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                   DEFINES WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1 MOE_SHARED=0)
  add_ocloc_kernel(experts_prompt_int4_K2304_N2304_SILU_${fmt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES WFMT=${wfmt} K=2304 N=2304 EXPERTS=128 SILU_EPI=1 WGN=4
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_prompt_int4_K1152_N2304_${fmt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
                   DEFINES WFMT=${wfmt} K=1152 N=2304 EXPERTS=128 WGN=4
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The prompt pass's expert GEMMs: their sums stored rounded once to bf16.
  b70_variant(experts SET inkling_prompt ROLE prefill_expert ${wfmt} 1 NAME experts_prompt_int4_K2304_N2304_BF16_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
              DEFINES WFMT=${wfmt} K=2304 N=2304 EXPERTS=128 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1 OUT_BF16_LANES=1
                           INK_PREFILL=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(experts SET inkling_prompt ROLE prefill_expert ${wfmt} 0 NAME experts_prompt_int4_K1152_N2304_BF16_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
              DEFINES WFMT=${wfmt} K=1152 N=2304 EXPERTS=128 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1 OUT_BF16_LANES=1
                           INK_PREFILL=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(expert_fp_bytes_${fmt} SOURCE ${CMAKE_SOURCE_DIR}/tests/kernels/expert_fp_bytes.cl
                   DEFINES WFMT=${wfmt} DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/experts/fp4.h)
endforeach()
b70_variant(experts SET inkling_prompt ROLE prefill_sort NAME experts_prompt_sort_E128_T8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_sort.cl
            DEFINES EXPERTS=128 TOP_K=8 TM=32 TB=32 MI=256 INK_PREFILL=1)
b70_variant(experts SET inkling_prompt ROLE prefill_moe NAME experts_prompt_fp4_E128_T8_D2304_I1152_BF16
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_fp4.cl
            DEFINES PF_E=128 PF_K=8 PF_WG=128 PF_EPL=1 PF_D=2304 PF_INTER=1152 TM=32 KC=2048 INK_PREFILL=1)
# Two cards' int8 prompt pass: the NVFP4 gate||up on its rotated s4 copy (linear/prompt_int8_rot256.cl's linear_prompt_int8_rot256_weight_int4 at load) and
# the rows rotated and quantised a row (linear_prompt_int8_rot256_quant; experts/prompt_int8_shared.cl INK_S4, its gather in the same binary) -
# whole experts (2,304 columns) and `tp`'s 1,152. A work item's 256 rows on 8 sub-groups along m (WGM), 2 x 32 columns
# along n; the copy has a step every 256 k.
foreach(n 2304 1152)
  b70_variant(experts SET inkling_prompt ROLE prefill_expert_s4 ${n} NAME experts_prompt_int8_shared_K2304_N${n}_S4
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8_shared.cl
              DEFINES K=2304 N=${n} EXPERTS=128 INK_S4=1 S4_GK=256 NB=2 WGM=8 WGN=2
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# `tp`'s int8 gate||up: experts/prompt_int8.cl's fused form (INK_S4: the rows read in place, rotated and quantised a 64-k group by
# linear_prompt_int8_rot256_quant_g64, the softcapped SwiGLU in the epilogue, bf16 h), 9 sub-groups of 32 columns a work-group.
# `tp`'s chunks are at most 4,096 rows. Each 32 columns two sub-groups of 32 rows (WGR 2, 128 GRF: 18
# threads a work-group, three an Xe-core's 64).
b70_variant(experts SET inkling_prompt ROLE tp_prefill_expert_i8 NAME experts_prompt_int8_gate_up_K2304_N1152_S4
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int8.cl
            DEFINES PF_MOE_I8_GU=1 K=2304 N=1152 EXPERTS=128 INK_S4=1 WGN=9 WGR=2
            OPTIONS -cl-intel-128-GRF-per-thread)

foreach(M RANGE 1 8)

  set(ink_union)
  if(M GREATER 1)
    set(ink_union MOE_UNION=1 INK_MOE_FINISH_RSPLIT=1)   # the finish a work-group a row (bitwise)
  endif()
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    set(name experts_step_fp4_M${M}_E128_T8_D2304_I1152_CAP_${fmt})
    set(g256 "")
    if(M EQUAL 1 AND fmt STREQUAL "MXFP8")   # 256 registers: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(experts SET inkling ROLE moe ${M} ${wfmt} NAME ${name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 ${ink_union}
                ${g256})
    if(M EQUAL 1)
      b70_variant(experts SET inkling NAME ${name}_POST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                  DEFINES M=1 WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                          MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f INK_MOE_POST=1
                          EXPERT_DPAS=1 ${g256})
    endif()
  endforeach()
  if(M GREATER 1)
    foreach(row "NVFP4;1" "MXFP8;2")
      list(GET row 0 fmt)
      list(GET row 1 wfmt)
      b70_variant(experts SET inkling ROLE moe_rows ${M} ${wfmt} NAME experts_step_fp4_M${M}_E128_T8_D2304_I1152_CAP_${fmt}_ROWS
                  SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                  DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                          MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 ${ink_union}
                          ${INK_BROW_DEFINES})
    endforeach()
  endif()
endforeach()

foreach(M RANGE 9 16)
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    b70_variant(experts SET inkling ROLE moe_rows ${M} ${wfmt} NAME experts_step_fp4_M${M}_E128_T8_D2304_I1152_CAP_${fmt}_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 MOE_UNION=1
                        INK_MOE_FINISH_RSPLIT=1 ${INK_BROW_DEFINES})
  endforeach()
endforeach()

b70_variant(experts SET inkling ROLE route NAME experts_step_fp4_route_E128_T8_N128_L128_RENORM
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
            DEFINES ROUTE_E=128 ROUTE_K=8 ROUTE_WG=128 ROUTE_EPL=1 ROUTE_LN=128 ROUTE_RENORM=1 ROUTE_SCALE=8.0f)
# only the candidates ranked (ROUTE_CAND), bitwise experts_step_fp4_route_E128_T8_N128_L128_RENORM.
b70_variant(experts SET inkling ROLE route_select NAME experts_step_fp4_route_E128_T8_N128_L128_RENORM_CAND
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
            DEFINES ROUTE_E=128 ROUTE_K=8 ROUTE_WG=128 ROUTE_EPL=1 ROUTE_LN=128 ROUTE_RENORM=1 ROUTE_SCALE=8.0f
                    ROUTE_CAND=1)
b70_variant(experts SET inkling NAME experts_step_fp4_route_E128_T8_N128_L128_RENORM_M1_FUSED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
            DEFINES ROUTE_E=128 ROUTE_K=8 ROUTE_WG=128 ROUTE_EPL=1 ROUTE_LN=128
                    ROUTE_RENORM=1 ROUTE_SCALE=8.0f INK_ROUTE_M1=1 ROUTE_KS=8)

foreach(M RANGE 1 8)
  set(ink_tp_union)
  if(M GREATER 1)
    set(ink_tp_union MOE_UNION=1 INK_MOE_TP_SUM=1)
  endif()
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    set(g256 "")
    if(M EQUAL 1 AND fmt STREQUAL "MXFP8")   # 256 registers: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(experts SET inkling ROLE tp_moe ${M} ${wfmt} NAME experts_step_fp4_M${M}_E128_T8_D2304_I576_CAP_${fmt}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=576 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 ${ink_tp_union}
                ${g256})
  endforeach()
endforeach()

foreach(M RANGE 9 16)
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    b70_variant(experts SET inkling ROLE tp_moe ${M} ${wfmt} NAME experts_step_fp4_M${M}_E128_T8_D2304_I576_CAP_${fmt}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/step_fp4.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=576 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 MOE_UNION=1
                        INK_MOE_TP_SUM=1)
  endforeach()
endforeach()
foreach(fmt NVFP4 MXFP8)
  if(fmt STREQUAL "NVFP4")
    set(wfmt 1)
  else()
    set(wfmt 2)
  endif()
  b70_variant(experts SET inkling_prompt ROLE tp_prefill_expert ${wfmt} 1 NAME experts_prompt_int4_K2304_N1152_BF16_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
              DEFINES WFMT=${wfmt} K=2304 N=1152 EXPERTS=128 OUT_BF16_LANES=1 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1
                      INK_PREFILL=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(experts SET inkling_prompt ROLE tp_prefill_expert ${wfmt} 0 NAME experts_prompt_int4_K576_N2304_BF16_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_int4.cl
              DEFINES WFMT=${wfmt} K=576 N=2304 EXPERTS=128 OUT_BF16_LANES=1 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1
                      INK_PREFILL=1
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(experts SET inkling_prompt ROLE tp_prefill_moe NAME experts_prompt_fp4_E128_T8_D2304_I576_TP_BF16
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/prompt_fp4.cl
            DEFINES PF_E=128 PF_K=8 PF_WG=128 PF_EPL=1 PF_D=2304 PF_INTER=576 TM=32 KC=2048 INK_PREFILL=1
                    SWIGLU_WG=48 INK_MOE_TP_SUM=1)

# Any number of rows in one binary
foreach(inter 2048 4096)   # a card's half of an expert, and a whole one
  set(_latent EXPERTS=512 TOP=10 LATENT=768 INTER=${inter} ROUTE_SCALE=3.16f)
  set(_name experts_latent_E512_T10_L768_I${inter})
  add_ocloc_kernel(${_name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/latent.cl DEFINES ${_latent}
                   DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(${_name}_CPU SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/latent.cl
                   DEFINES ${_latent} CPU=1 DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(experts_latent_prompt_E512_T10_L768_I${inter} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/experts/latent_prompt.cl
                   DEFINES ${_latent} DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
