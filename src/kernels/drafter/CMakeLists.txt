# The binaries of drafter/: the drafters' own blocks: preparation, attention, candidates and the selector.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

if(B70_MTP)

  # the draft's probability (drafter/mtp_confidence.cl, both stages in one binary) after the draft list's argmax -
  # drafter_mtp_confidence_N<row length>_U<real ids> (kernels::drafter::draft_prob_variant): the whole head's row here, a TP card's half in
  # the TP block. CTRL_DSTAT = mqb::blocks::Control::draft_stat (kernels::ctrl_index::kDraftStat).
  set(DRAFT_PROB_CL ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_confidence.cl)
  add_ocloc_kernel(drafter_mtp_confidence_N248320_U248077 SOURCE ${DRAFT_PROB_CL} DEFINES CTRL_DSTAT=28 VOCAB=248320 VOCAB_USED=248077)
endif()
set(DCTL_DEFINES DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5)
b70_variant(drafter SET dflash ROLE prep 5120 32 8 0 NAME drafter_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE prep 5120 32 8 1 NAME drafter_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048)
# DSpine's 16-row builds (kQwen38Spine: hidden 5120, code 1024, rank 512, a block of 16 rows) read the anchor and write
# the drafts in the wide control words (Control::wide_cur, the 16-row lists'): the code bridge after every layer (the
# anchor's TSV row from the 248320-row serial table) and the serial refinement walk (drafter_select's DSPINE build).
set(DS_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
b70_variant(drafter SET dflash ROLE bridge 5120 512 16 NAME drafter_dspine_bridge_M16_H5120_C1024_R512_V248320 BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/dspine_bridge.cl
                 DEFINES ${DS_CTRL_DEFINES} M=16 H=5120 WG=256 EPS=1e-06f BEPS=1e-06f CODE=1024 RANK=512 VROWS=248320)
b70_variant(drafter SET dflash ROLE select_dspine 248320 512 16 NAME drafter_select_dspine_M16_K16_Q16_RK512_V248320 BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} CTRL_CUR8=2 DSPINE=1 V2=0 MAXR=16 TOPK=16 QS=16 RANK=512
                         VROWS=248320)
# The rest of DSpine's 16-row draft list (kernels::drafter::spine_draft_variants): drafter_prep at its block (no
# convolutions, the 8192-slot ring, the int4 export's FOLD reads), the causal attention over the 8192 ring (the
# H1 / B4 part and reduce); drafter_rerank at C 16 below.
b70_variant(drafter SET dflash ROLE prep 5120 32 16 1 NAME drafter_prep_M16_H5120_I17408_Q32KV8_D128_R8192_V248320_F8Q4R4U8C16H16K8_DS
                 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320
                         INTER=17408 NH=32 NKV=8 HD=128 RING=8192)
b70_variant(drafter SET dflash ROLE attn_causal 32 8 1 4 NAME drafter_attn_M16_Q32KV8_D128_R8192_W8192_P64_H1_B4_C BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=64 WGA=128
                         CAUSAL=1 HPW=1 RPW=4)
# its part tiled (drafter/attn_rows.cl TILE, bitwise the H1 / B4 part, which stays as dflash_head_kernels_test's twin): a
# work-group of 64 lanes over a block's 64 keys and a kv head's 4 q heads x 4 rows, the blocks no row sees written and
# skipped - production (dflash_head_kernels_test --bench-spine-attn)
b70_variant(drafter SET dflash ROLE attn_causal 32 8 4 4 NAME drafter_attn_M16_Q32KV8_D128_R8192_W8192_P64_H4_B4_C BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=64 WGA=64
                         CAUSAL=1 HPW=4 RPW=4 TILE=1)
# its part on DPAS (drafter/attn_dpas.cl at M 16: a work-group a kv head's 4 q heads over 128 ring keys, grid z the row
# block of 8 rows; q and p as three bf16 terms, the sums in another order: a cosine bar against the tiled part,
# dflash_head_kernels_test) with 2D K / V reads at 256 GRF, and its reduce at 128 keys a block (the H1 / B4 build at
# PB 128) - production (dflash_head_kernels_test --bench-spine-attn, part + reduce a layer against the tiled 402 / 728
# us at position 4096 / 32768: PB 64 KS 1 195 / 322, KS 2 205 / 326, KS 4 228 / 370; PB 128 KS 1 117 / 226, KS 2 160 /
# 298; PB 256 KS 1 146 / 289; at PB 128 KS 1 without the 2D reads 131 / 253, at 128 GRF 113 / 236)
b70_variant(drafter SET dflash ROLE attn_dpas 32 1 0 16 NAME drafter_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk
                 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the part with both 8-row blocks of a kv head in one work-group (drafter/attn_dpas.cl RB2: grid (NKV, TGT), WG 128,
# the second block's K / V reads on the first's Xe core), bitwise the grid-z part above - one card binds it
# (kernels::drafter::spine_attn_rb2; dflash_head_kernels_test --bench-spine-rb2); the grid-z part stays as the bench's
# reference and spine_attn's DPAS arm
b70_variant(drafter SET dflash ROLE attn_dpas_rb2 32 8 NAME drafter_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
                 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_dpas_reduce 32 8 NAME drafter_attn_M16_Q32KV8_D128_R8192_W8192_P128_H1_B4_C BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=128 WGA=128
                         CAUSAL=1 HPW=1 RPW=4)
# The prompt's staged rows projected at prefill width (the block drafter's wide projection): slabs for linear_prompt_bf16, the norm
# and the ring store at any row count.
b70_variant(drafter SET dflash ROLE proj_wide 5120 8 NAME drafter_project_wide_H5120_KV8_D128_R2048 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl
                 DEFINES H=5120 WG=256 EPS=1e-06f NKV=8 HD=128 RING=2048)
# DSpine's (kQwen38Spine): the store into its 8192-slot ring (the R2048 build wrote slot pos % 2048 there)
b70_variant(drafter SET dflash ROLE proj_wide 5120 8 8192 NAME drafter_project_wide_H5120_KV8_D128_R8192 BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl DEFINES H=5120 WG=256 EPS=1e-06f NKV=8 HD=128 RING=8192)
b70_variant(drafter SET dflash ROLE attn 8 32 0 0 NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0)
foreach(RPW 1 2 4)
  b70_variant(drafter SET dflash ROLE attn 8 32 1 ${RPW} NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_H1_B${RPW} BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                           CAUSAL=0 HPW=1 RPW=${RPW})
endforeach()
# drafter_attn_part on DPAS (drafter/attn_dpas.cl); its reduce is the _H1_B4 binary's.
b70_variant(drafter SET dflash ROLE attn_dpas 32 1 NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64)
# the occupancy form: the block's keys split 4 ways a head (KS 2: the 2D-read build below)
b70_variant(drafter SET dflash NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=4)
# the KS 4 DPAS part at 256 GRF a thread (-cl-intel-256-GRF-per-thread: the same arithmetic, bitwise the
# 128-GRF binary above) - production; and the row-table forms of the batched draft
# (SEQS: up to 4 blocks of rows, each its own slot's ring and position) - the part at KS 1 (fastest at 2 and 4
# blocks), its one-ring twin (tests) and the H1 B4 reduce.
b70_variant(drafter SET dflash ROLE attn_dpas 32 4 NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4_g256 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the KS 2 part with each key atom's K / V by 2D block reads (BLK2D), 256 GRF - one wave of work-groups
# where KS 4 takes two; KS 2's slice merge in
# another order than KS 4's (cosine 1 - 1e-8), the 2D reads bitwise the per-lane loads.
# attn_dpas_variant's KS 2 at this shape; Inkling's drafter binds it. Without SLMKV: K / V staged in SLM
# (bitwise) is slower at this shape's 4 q heads a KV head.
b70_variant(drafter SET dflash ROLE attn_dpas 32 2 NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_g256_blk BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=2 BLK2D=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_g256 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_part 8 NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 8 NAME drafter_attn_M8_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
b70_variant(drafter SET dflash ROLE topk 248320 248077 NAME drafter_topk_R7_N248320_U248077 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/topk.cl DEFINES R=7 N=248320 USED=248077 TOPK=16
                 CH=4096 COMPACT=0)
b70_variant(drafter SET dflash ROLE candidate 248320 248077 64 NAME drafter_candidate_R7_N248320_U248077_K64 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                 DEFINES R=7 N=248320 USED=248077)
i8_order_defs(248320 _rr_km)
b70_variant(drafter SET dflash ROLE rerank 5120 248077 64 0 NAME drafter_rerank_R7_K5120_U248077_C64_Q4 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                 DEFINES K=5120 USED=248077 N=248320 ${_rr_km})
# 80 candidates a row - the 2-bit head's default (64: the int4 head's)
b70_variant(drafter SET dflash ROLE candidate 248320 248077 80 NAME drafter_candidate_R7_N248320_U248077_K80 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                 DEFINES R=7 N=248320 USED=248077 C=80)
b70_variant(drafter SET dflash ROLE rerank 5120 248077 80 0 NAME drafter_rerank_R7_K5120_U248077_C80_Q4 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                 DEFINES K=5120 USED=248077 C=80 N=248320 ${_rr_km})
# DSpine: the 16 picks a row rescored on raw x norm_w (the serial walk's base logits; drafter_rerank alone, no rerank_top)
b70_variant(drafter SET dflash ROLE rerank 5120 248077 16 0 NAME drafter_rerank_R15_K5120_U248077_C16_Q4 BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=5120 USED=248077 C=16 N=248320 ${_rr_km})
b70_variant(drafter SET dflash ROLE select 248320 0 0 8 NAME drafter_select_M8_K16_Q16_RK256_V248320 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320)
b70_variant(drafter SET dflash ROLE select 248320 1 0 8 NAME drafter_select_M8_K16_Q16_RK256_V248320_H16 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320)
# the batched draft's row-table forms (SEQS) of the block-aware kernels - drafter_prep (embed, the
# convolutions, qkv prep; both forms) and the DFlash 2 selector walk (both forms).
b70_variant(drafter SET dflash ROLE prep_seqs 8 0 NAME drafter_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE prep_seqs 8 1 NAME drafter_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 8 0 NAME drafter_select_M8_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 8 1 NAME drafter_select_M8_K16_Q16_RK256_V248320_H16_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
# the batched draft at four blocks of up to 8 rows (M 32, kernels::drafter::kSeqsRows) for the int4
# drafter with the candidate head - drafter_prep, the DPAS part (a block's DPAS rows at its row0) and its reduce, the
# selector walk (MAXR the readback's 8, ROWS the table's 32). The candidate select / rerank are row-wise (their R
# is the grid's): the R 7 binaries at 31 rows.
b70_variant(drafter SET dflash ROLE prep_seqs 32 1 NAME drafter_prep_M32_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=32 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 32 NAME drafter_attn_M32_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 32 NAME drafter_attn_M32_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 32 1 NAME drafter_select_M32_K16_Q16_RK256_V248320_H16_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320
                         SEQS=4)
# the same at 16 rows (kernels::drafter::kSeqsRowsHalf): up to four blocks packed into two 8-row DPAS row blocks, a
# block's DPAS rows the 8-row block that holds its row0 (the linears at 16 and the 2-bit head at 15 are kSmallMTuning's)
b70_variant(drafter SET dflash ROLE prep_seqs 16 1 NAME drafter_prep_M16_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 16 NAME drafter_attn_M16_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 16 NAME drafter_attn_M16_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 16 1 NAME drafter_select_M16_K16_Q16_RK256_V248320_H16_SEQS BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 ROWS=16 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320
                         SEQS=4)
# past four requests on one card (two session groups, the block drafter): the pass over every request -
# eight blocks in the 32 rows, the DPAS part over eight rings and the selector walk over eight Controls (SEQS 8; the
# prep and the reduce read only the table: the four-block builds) - and the rows projection's store into eight rings
# (drafter_prep_context_store at SEQS 8) at the 8-row list (both forms) and the 32-row one
b70_variant(drafter SET dflash ROLE attn_seqs_part 32 0 0 8 NAME drafter_attn_M32_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=8
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE select_seqs 32 1 8 NAME drafter_select_M32_K16_Q16_RK256_V248320_H16_SEQS8 BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320
                         SEQS=8)
b70_variant(drafter SET dflash ROLE prep_seqs8 8 0 NAME drafter_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_SEQS8 BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=8)
foreach(_m 8 32)
  b70_variant(drafter SET dflash ROLE prep_seqs8 ${_m} 1
                   NAME drafter_prep_M${_m}_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS8 BUILD_IF DFLASH_BUILT
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=${_m} H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                           CTAPS=2 INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=8)
endforeach()
b70_variant(drafter SET dflash ROLE select_v1 NAME drafter_select_v1_M8_K16 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=0)

if(B70_MTP AND B70_VERIFY_M8)
  # A draft tree's commit: the path's rows to the chain's places (drafter/tree_move.cl; CTRL_TREE = Control::tree).
  add_ocloc_kernel(drafter_tree_move SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/tree_move.cl DEFINES CTRL_POS=0 CTRL_PEND=30 CTRL_TREE=64)
endif()

if(B70_TP AND B70_MTP)
  # each card's draft probability over its vocabulary half (drafter/mtp_confidence.cl; the B70_MTP block has the
  # whole row's).
  b70_variant(drafter SET tp NAME drafter_mtp_confidence_N124160_U124160 SOURCE ${DRAFT_PROB_CL} DEFINES CTRL_DSTAT=28 VOCAB=124160 VOCAB_USED=124160)
  b70_variant(drafter SET tp NAME drafter_mtp_confidence_N124160_U123917 SOURCE ${DRAFT_PROB_CL} DEFINES CTRL_DSTAT=28 VOCAB=124160 VOCAB_USED=123917)
endif()
set(DF_TP_SHAPE M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE prep 5120 16 8 0 NAME drafter_prep_M8_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${DF_TP_SHAPE})
b70_variant(drafter SET dflash ROLE prep 5120 16 8 1 NAME drafter_prep_M8_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 ${DF_TP_SHAPE})
b70_variant(drafter SET dflash ROLE proj_wide 5120 4 NAME drafter_project_wide_H5120_KV4_D128_R2048 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl
                 DEFINES H=5120 WG=256 EPS=1e-06f NKV=4 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE attn 8 16 1 4 NAME drafter_attn_M8_Q16KV4_D128_R2048_W2048_P64_H1_B4 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4)
# without SLMKV: staged K / V is slower at 4 q heads a KV head
b70_variant(drafter SET dflash ROLE attn_dpas 16 4 NAME drafter_attn_M8_Q16KV4_D128_R2048_W2048_P64_dpas_k4 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=4)
i8_order_defs(124160 _rr_km)
foreach(CC 64 80)
  b70_variant(drafter SET dflash ROLE candidate 124160 124160 ${CC} NAME drafter_candidate_R7_N124160_U124160_K${CC} BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                   DEFINES R=7 N=124160 USED=124160 C=${CC})
  b70_variant(drafter SET dflash ROLE candidate 124160 123917 ${CC} NAME drafter_candidate_R7_N124160_U123917_K${CC} BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                   DEFINES R=7 N=124160 USED=123917 C=${CC})
  b70_variant(drafter SET dflash ROLE rerank 5120 124160 ${CC} 0 NAME drafter_rerank_R7_K5120_U124160_C${CC}_Q4_B0 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                   DEFINES K=5120 USED=124160 C=${CC} ID_BASE=0u N=124160 ${_rr_km})
  b70_variant(drafter SET dflash ROLE rerank 5120 123917 ${CC} 124160 NAME drafter_rerank_R7_K5120_U123917_C${CC}_Q4_B124160 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                   DEFINES K=5120 USED=123917 C=${CC} ID_BASE=124160u N=124160 ${_rr_km})
endforeach()
# the batched draft of several requests under tp - four blocks of up to 8 rows (M 32, kernels::drafter::kSeqsRows) for
# the int4 drafter with the 2-bit candidate head, each the one-card SEQS line at the half's 16 / 4 heads and 8704 MLP:
# drafter_prep, the DPAS part and its reduce; the crossing after o and down at 32 rows on the target's 32-row landing
# (TP_MROWS 32, `_MR32`, a flag a chunk: TP_CHUNK_FLAG). The selector walk is the whole drafter's
# (drafter_select_M32_..._SEQS above).
b70_variant(drafter SET dflash ROLE prep_seqs 32 1 16 NAME drafter_prep_M32_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=32 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048 SEQS=4)
# past four requests the rows projection's context store over eight sessions' rings (the batched draft runs two
# groups of four blocks)
b70_variant(drafter SET dflash ROLE prep_seqs8 32 1 16
                 NAME drafter_prep_M32_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS8
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=32 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048 SEQS=8)
b70_variant(drafter SET dflash ROLE attn_seqs_part 32 16 NAME drafter_attn_M32_Q16KV4_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 32 16 NAME drafter_attn_M32_Q16KV4_D128_R2048_W2048_P64_H1_B4_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
# and at 16 rows (kernels::drafter::kSeqsRowsHalf: up to four blocks in two 8-row DPAS row blocks); its crossing is
# DSpine's 16-row one below, the selector walk the whole drafter's drafter_select_M16_..._SEQS
b70_variant(drafter SET dflash ROLE prep_seqs 16 1 16 NAME drafter_prep_M16_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 16 16 NAME drafter_attn_M16_Q16KV4_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 16 16 NAME drafter_attn_M16_Q16KV4_D128_R2048_W2048_P64_H1_B4_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
# DSpine's halves under tp (kernels::drafter::tp_spine_draft_variants, kQwen38SpineTp): the one-card 16-row builds at
# the card's 16 q / 4 kv heads and 8704 MLP (drafter_prep FOLD, the causal DPAS part at PB 128 KS 1 and its reduce), the
# crossing after o and down at 16 rows on the 32-row landing (a flag a chunk, TP_CHUNK_FLAG: the target's 16-row lists'
# one-flag form on the drafter's fp32 sums; the 8-row drafter crossing keeps a flag a row), the base logits of a half's 16 picks (drafter_rerank at C 16, its global ids
# less the half's first: IN_BASE). The bridge and the serial walk are the one-card binaries.
b70_variant(drafter SET dflash ROLE prep 5120 16 16 1 NAME drafter_prep_M16_H5120_I8704_Q16KV4_D128_R8192_V248320_F8Q4R4U8C16H16K8_DS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320
                         INTER=8704 NH=16 NKV=4 HD=128 RING=8192)
b70_variant(drafter SET dflash ROLE proj_wide 5120 4 8192 NAME drafter_project_wide_H5120_KV4_D128_R8192 BUILD_IF DFLASH_TP_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl DEFINES H=5120 WG=256 EPS=1e-06f NKV=4 HD=128 RING=8192)
b70_variant(drafter SET dflash ROLE attn_dpas 16 1 0 16 NAME drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# its RB2 twin (one card's binding, bitwise): bench only - at a tp card's 4 kv heads the grid-z part above is faster
# (dflash_head_kernels_test --bench-spine-rb2)
b70_variant(drafter SET dflash NAME drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_dpas_reduce 16 4 NAME drafter_attn_M16_Q16KV4_D128_R8192_W8192_P128_H1_B4_C
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=8192 WIN=8192 PB=128 WGA=128
                         CAUSAL=1 HPW=1 RPW=4)
i8_order_defs(124160 _rr_km)
b70_variant(drafter SET dflash ROLE rerank 5120 124160 16 0 NAME drafter_rerank_R15_K5120_U124160_C16_Q4_B0 BUILD_IF DFLASH_TP_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=5120 USED=124160 C=16 IN_BASE=0u N=124160 ${_rr_km})
b70_variant(drafter SET dflash ROLE rerank 5120 123917 16 124160 NAME drafter_rerank_R15_K5120_U123917_C16_Q4_B124160
                 BUILD_IF DFLASH_TP_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=5120 USED=123917 C=16 IN_BASE=124160u N=124160 ${_rr_km})
add_ocloc_kernel(drafter_prep_H6656_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 H=6656 WG=256 EPS=1e-05f VOCAB=202048 GROUP=16
                         CTAPS=2 INTER=19968 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1)
add_ocloc_kernel(drafter_attn_part_H6656_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(drafter_attn_reduce_H6656_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4)
add_ocloc_kernel(drafter_project_wide_H6656 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl
                 DEFINES H=6656 WG=256 EPS=1e-05f NKV=8 HD=128 RING=2048 ROPE_INV=1)
add_ocloc_kernel(drafter_topk SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/topk.cl
                 DEFINES N=202048 USED=202048 R=15 TOPK=16)
add_ocloc_kernel(drafter_select_H6656_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} CTRL_CUR8=2 MAXR=16 TOPK=16 QS=16 V2=1 RANK=256 VROWS=202048)
# a logits row's 64 best ids with their values, what a sampler reads of it: a row of one card, and a card's half of two
add_ocloc_kernel(drafter_candidate_K64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                 DEFINES N=202048 USED=202048 C=64)
add_ocloc_kernel(drafter_candidate_K64_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                 DEFINES N=101024 USED=101024 C=64)
set_property(GLOBAL APPEND PROPERTY B70_MUSE_VERIFY_KERNELS kernel_drafter_candidate_K64)
list(APPEND _muse_tp_kernels kernel_drafter_candidate_K64_TP)
set_property(GLOBAL APPEND PROPERTY B70_MUSE_DFLASH_KERNELS kernel_drafter_prep_H6656_M16
                                                            kernel_drafter_attn_part_H6656_M16
                                                            kernel_drafter_attn_reduce_H6656_M16
                                                            kernel_drafter_project_wide_H6656 kernel_drafter_topk
                                                            kernel_drafter_select_H6656_M16)

foreach(_b 0 101024)
  add_ocloc_kernel(drafter_topk_B${_b} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/topk.cl
                   DEFINES N=101024 USED=101024 R=15 TOPK=16 ID_BASE=${_b}u)
  list(APPEND _muse_tp_kernels kernel_drafter_topk_B${_b})
endforeach()
add_ocloc_kernel(drafter_prep_H6656_M16_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 H=6656 WG=256 EPS=1e-05f VOCAB=202048 GROUP=16
                         CTAPS=2 INTER=9984 NH=16 NKV=4 HD=128 RING=2048 ROPE_INV=1)
add_ocloc_kernel(drafter_attn_part_H6656_M16_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(drafter_attn_reduce_H6656_M16_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4)
add_ocloc_kernel(drafter_project_wide_H6656_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl
                 DEFINES H=6656 WG=256 EPS=1e-05f NKV=4 HD=128 RING=2048 ROPE_INV=1)

list(APPEND _muse_tp_kernels kernel_drafter_prep_H6656_M16_TP kernel_drafter_attn_part_H6656_M16_TP
                             kernel_drafter_attn_reduce_H6656_M16_TP kernel_drafter_project_wide_H6656_TP)

set_property(GLOBAL APPEND PROPERTY B70_MUSE_TP_KERNELS ${_muse_tp_kernels})

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(drafter_mtp_fuse_M${MM}_SINGLE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl DEFINES ${CTRL_DEFINES} M=${MM} MTP_NORM_SINGLE=1)
  endforeach()
  add_ocloc_kernel(drafter_mtp_fuse_M2048_SINGLE_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl
                   DEFINES ${CTRL_DEFINES} M=2048 MTP_NORM_SINGLE=1 MTP_PF=1)
  # the head pass at the wide chunks (M only bounds the rows)
  foreach(MM 4096 8192 16384)
    add_ocloc_kernel(drafter_mtp_fuse_M${MM}_SINGLE_PF SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} MTP_NORM_SINGLE=1 MTP_PF=1)
  endforeach()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(drafter_mtp_fuse_M16_SINGLE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl DEFINES ${_wc} M=16 MTP_NORM_SINGLE=1)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(drafter_mtp_fuse_M${MM}_SINGLE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl DEFINES ${CTRL_DEFINES} M=${MM} MTP_NORM_SINGLE=1)
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()
b70_variant(drafter SET dflash ROLE prep 2560 32 8 0 NAME drafter_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2560 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=7680 NH=32 NKV=8 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE proj_wide 2560 8 NAME drafter_project_wide_H2560_KV8_D128_R2048 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl
                 DEFINES H=2560 WG=256 EPS=1e-06f NKV=8 HD=128 RING=2048)

if(DFLASH_Q4_BUILT)
  # the taps kernel (drafter/tap_mean.cl) - the mean of H's four hyper-connection streams into tap
  # row l after the combine that materialises layer l's output; the grid carries the row count and the out stride a
  # launch argument, so one binary serves the verify lists and the prompt chunks.
  add_ocloc_kernel(drafter_tap_mean_H2560_HC4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/tap_mean.cl DEFINES H=2560 HC=4)
endif()
# the exact int8 rescore of the 2-bit pass's 64 candidates a row at hidden 2560 (Qwen3.8's drafter_rerank at K 2560)
i8_order_defs(248320 _fn_rr_km)
b70_variant(drafter SET dflash ROLE rerank 2560 248077 64 0 NAME drafter_rerank_R7_K2560_U248077_C64_Q4 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                 DEFINES K=2560 USED=248077 C=64 N=248320 ${_fn_rr_km})
# `--parallel tp`: the rescore of a card's 64 candidates a row on its int8 head half (rows [124160 r, + 124160), ids
# offset by the half's first), and the merge of the two cards' top 16 a row on card 1 (the block drafter's split head)
i8_order_defs(124160 _tp_rr_km)
b70_variant(drafter SET dflash ROLE rerank 2560 124160 64 0 NAME drafter_rerank_R7_K2560_U124160_C64_Q4_B0 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=2560 USED=124160 C=64 ID_BASE=0u N=124160 ${_tp_rr_km})
b70_variant(drafter SET dflash ROLE rerank 2560 123917 64 124160 NAME drafter_rerank_R7_K2560_U123917_C64_Q4_B124160 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=2560 USED=123917 C=64 ID_BASE=124160u N=124160 ${_tp_rr_km})
b70_variant(drafter SET dflash ROLE rerank_merge 7 NAME drafter_rerank_merge_R7 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                 DEFINES DF_MERGE=1 R=7)
# the batched draft of several requests under tp (kernels::drafter::seqs_variants at kFlashNext; the drafter's layers on
# card 0): drafter_prep's SEQS form at its hidden and MLP at the passes' 8, 16, 32 and 64 rows, its eight-ring store (SEQS 8) for
# the rows projection at 8 and 32; the DPAS part and its reduce at 64 rows over eight rings (the 16- and 32-row forms,
# four rings and eight, are Qwen3.8's drafter's, the same 32 / 8 x 128 attention); the selector walk is Qwen4-35B-A3B's
# drafter block's (drafter_select reads no hidden: built there with DFLASH_Q4_BUILT)
foreach(_m 8 16 32 64)
  b70_variant(drafter SET dflash ROLE prep_seqs ${_m} 0 32 2560 NAME drafter_prep_M${_m}_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320_SEQS
                   BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=${_m} H=2560 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                           INTER=7680 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
endforeach()
foreach(_m 8 32)
  b70_variant(drafter SET dflash ROLE prep_seqs8 ${_m} 0 32 2560 NAME drafter_prep_M${_m}_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320_SEQS8
                   BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=${_m} H=2560 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                           INTER=7680 NH=32 NKV=8 HD=128 RING=2048 SEQS=8)
endforeach()
b70_variant(drafter SET dflash ROLE attn_seqs_part 64 NAME drafter_attn_M64_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=8
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 64 NAME drafter_attn_M64_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS
                 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=8)
# the DPAS part of those 64 rows over sixteen rings (more than eight requests in one pass, kernels::drafter::kSeqsMost):
# 128 registers, K and V by 2D block reads (BLK2D's default)
b70_variant(drafter SET dflash ROLE attn_seqs_part 64 0 0 16 NAME drafter_attn_M64_Q32KV8_D128_R2048_W2048_P64_dpas_SEQS16
                 BUILD_IF DFLASH_Q4_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_seqs16.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=16)

if(B70_Q4EXP)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()

if(B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  add_ocloc_kernel(drafter_candidate_R7_N248320_U248077_K64_gate2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                   DEFINES R=7 N=248320 USED=248077 GATE=2)
endif()
set(KDS_DCTL DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5)
b70_variant(drafter SET dflash ROLE prep 2560 20 8 0 NAME drafter_prep_M8_H2560_I6144_Q20KV4_D128_G16T2_R2048_V128000 BUILD_IF DSPARK_DRAFTER SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${KDS_DCTL} M=8 H=2560 WG=256 EPS=1e-06f VOCAB=128000 GROUP=16 CTAPS=2
                         INTER=6144 NH=20 NKV=4 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE dspark_attn NAME drafter_attn_M8_Q20KV4_D128_R2048_W2048_P64_C BUILD_IF DSPARK_DRAFTER SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn.cl
                 DEFINES ${CTRL_DEFINES} ${KDS_DCTL} M=8 NH=20 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128 CAUSAL=1)
b70_variant(drafter SET dflash ROLE topk 128000 127998 NAME drafter_topk_R7_N128000_U127998 BUILD_IF DSPARK_DRAFTER SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/topk.cl
                 DEFINES R=7 N=128000 USED=127998 TOPK=16 CH=4096 COMPACT=0)
b70_variant(drafter SET dflash ROLE select 128000 0 0 8 NAME drafter_select_M8_K16_Q16_RK256_V128000 BUILD_IF DSPARK_DRAFTER SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${KDS_DCTL} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=128000)

function(add_drafter_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    if(MM EQUAL 16)
      set(_c ${_wc})
    else()
      set(_c ${CTRL_DEFINES})
    endif()
    # q4_hc: the combine + norm by what it folds, the int8 up-mix (one row: UP_KSL sub-groups; more: three k-groups
    # read ahead) and the down||inject / final mixer's down
    if(NOT _h STREQUAL "")
      q4_set_kernel(drafter_mtp_fuse_M${MM}_SINGLE${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl DEFINES ${_c} M=${MM} ${_hd} MTP_NORM_SINGLE=1)
    endif()
  endforeach()
  q4_set_bind(drafter_mtp_confidence_N248320_U248077)

  # --- the prompt pass (one card, `l0` and `l0-int8`) and its head pass at the chunk widths ---------------------------
  foreach(C IN LISTS CHUNKS)
    if(NOT _h STREQUAL "")
      q4_set_kernel(drafter_mtp_fuse_M${C}_SINGLE_PF${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/mtp_fuse.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} MTP_NORM_SINGLE=1 MTP_PF=1)
    endif()
  endforeach()
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_drafter_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_drafter_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
  endif()
endif()
set(INKLING_DCTL DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5)
b70_variant(drafter SET inkling ROLE draft_prep NAME drafter_prep_M8_H2304_I9216_Q24KV8_D128_R2048
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=9216 NH=24 NKV=8 HD=128 RING=2048 INK_CONTEXT=1)
b70_variant(drafter SET inkling ROLE draft_window NAME drafter_attn_M8_Q24KV8_D128_R2048_W1024_P64
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=24 NKV=8 HD=128 RING=2048 WIN=1024 PB=64 WGA=128 FIXED_DRAFT_WINDOW=1)
b70_variant(drafter SET inkling_prompt ROLE draft_context_prefill NAME drafter_prep_H2304_CONTEXT_PREFILL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=9216 NH=24
                    NKV=8 HD=128 RING=2048 INK_CONTEXT=1 INK_PREFILL=1)
b70_variant(drafter SET inkling ROLE draft_global NAME drafter_attn_M8_Q24KV8_D128_FULL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=24 NKV=8 HD=128 RING=0 WIN=0 PB=128 WGA=128
            FULL_TARGETS=128)   # the key blocks of the full layer
# Its part on DPAS; the reduce stays the scalar binary's.
b70_variant(drafter SET inkling ROLE draft_global_dpas NAME drafter_attn_M8_Q24KV8_D128_FULL_dpas
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=24 NKV=8 HD=128 RING=0 WIN=0 PB=128 FULL_TARGETS=128)
b70_variant(drafter SET inkling ROLE head_candidates NAME drafter_candidate_R7_N200064_U200058_K64
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl DEFINES R=7 N=200064 USED=200058)
b70_variant(drafter SET inkling ROLE draft_recurrent NAME drafter_dspark_H2304_R256
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/dspark.cl DEFINES ${CTRL_DEFINES} ${INKLING_DCTL})
# Several requests' batched draft: the block embedding over the draft row table (four blocks of 8 rows).
b70_variant(drafter SET inkling NAME drafter_dspark_H2304_R256_SEQS
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/dspark.cl DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=32 SEQS=4)
b70_variant(drafter SET inkling ROLE tp_draft_prep NAME drafter_prep_M8_H2304_I4608_Q12KV4_D128_R2048
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=4608 NH=12 NKV=4 HD=128 RING=2048 INK_CONTEXT=1)
b70_variant(drafter SET inkling ROLE tp_draft_window NAME drafter_attn_M8_Q12KV4_D128_R2048_W1024_P64
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=12 NKV=4 HD=128 RING=2048 WIN=1024 PB=64 WGA=128 FIXED_DRAFT_WINDOW=1)
b70_variant(drafter SET inkling ROLE tp_draft_global NAME drafter_attn_M8_Q12KV4_D128_FULL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=12 NKV=4 HD=128 RING=0 WIN=0 PB=128 WGA=128
            FULL_TARGETS=128)   # the key blocks of the full layer
b70_variant(drafter SET inkling ROLE tp_draft_global_dpas NAME drafter_attn_M8_Q12KV4_D128_FULL_dpas
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=12 NKV=4 HD=128 RING=0 WIN=0 PB=128 FULL_TARGETS=128)
foreach(R 0 1)
  b70_variant(drafter SET inkling ROLE tp_draft_recurrent ${R} NAME drafter_dspark_H2304_R256_TP${R}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/dspark.cl
              DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} TP_RANK=${R} TP_HALF=100032)
  # the batched draft's candidate merge over its 31 rows (two cards' [31][16] lists in the all-reduce row)
  b70_variant(drafter SET inkling ROLE tp_draft_recurrent_seqs ${R} NAME drafter_dspark_H2304_R256_TP${R}_R31
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/dspark.cl
              DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} TP_RANK=${R} TP_HALF=100032 DF_ROWS=31)
endforeach()
b70_variant(drafter SET inkling_prompt ROLE tp_draft_context_prefill NAME drafter_prep_H2304_CONTEXT_PREFILL_Q12KV4
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=4608 NH=12
                    NKV=4 HD=128 RING=2048 INK_CONTEXT=1 INK_PREFILL=1)
# --- Inkling 2 Mini's DFlash 2 drafter ---
# incoai/Inkling-2-Mini-DFlash2 (kernels::drafter::kInkling): hidden 2304, 32 / 8 heads x 128,
# FF 6912, block 8, the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256 with the softcap 30
# after the correction, four taps (fc K 9216). Built here: drafter_prep and drafter_project_wide at its hidden and MLP, drafter_select's
# capped walk over its 201024 codebook rows, drafter_rerank over the target head's 200064 rows (200058 live), the drafter's
# int8 linears at M 8 and the context projection's (fc, k||v) at every committed width; bound by name from the DFlash drafter's
# block: drafter_attn (Qwen3.8's drafter has the same 32 / 8 x 128 attention). The int8 head at the 7 draft rows is the
# DSpark drafter's.
b70_variant(drafter SET dflash ROLE prep 2304 32 8 0 NAME drafter_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2304 WG=256 EPS=1e-06f VOCAB=201024 GROUP=16 CTAPS=2
                         INTER=6912 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1)
b70_variant(drafter SET dflash ROLE prep 2304 32 8 1 NAME drafter_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024_F8Q4R4U4C12H12K4 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2304 WG=256 EPS=1e-06f VOCAB=201024 GROUP=16 CTAPS=2
                         INTER=6912 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1
                         FOLD=1 FOLD_GATE=4 FOLD_CO=12 FOLD_KV=4 CTX_DYNAMIC_ROWS=1)
# L5: both take the RoPE angles on the card from inv_freq (ROPE_INV), no per-position table
b70_variant(drafter SET dflash ROLE proj_wide 2304 8 NAME drafter_project_wide_H2304_KV8_D128_R2048 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl
                 DEFINES H=2304 WG=256 EPS=1e-06f NKV=8 HD=128 RING=2048 ROPE_INV=1)
b70_variant(drafter SET dflash ROLE select 201024 0 30 8 NAME drafter_select_M8_K16_Q16_RK256_V201024_CAP30 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=201024
                         SEL_CAP=30.0f)
b70_variant(drafter SET dflash ROLE select 201024 1 30 8 NAME drafter_select_M8_K16_Q16_RK256_V201024_H12_CAP30 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=201024
                         SEL_CAP=30.0f FOLD=1 FOLD_HID=12)
# Several requests' batched draft (the packed int4 drafter): every drafting
# request its own block of 8 rows, up to four (M 32) - drafter_prep and the selector walk in their SEQS forms at Inkling's
# shapes and folds, the linears at 32 rows by linear_rows_wide's row chunk, the 2-bit head's pass at 31 at 256 GRF (linear_rows
# spills at 128 GRF there); the attention's SEQS part and reduce are Qwen3.8's
# drafter's (the same 32 / 8 x 128 heads over a 2048 ring); the candidate select and rerank are row-wise (the R 7 builds).
b70_variant(drafter SET dflash ROLE prep_seqs 32 1 32 2304 NAME drafter_prep_M32_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024_F8Q4R4U4C12H12K4_SEQS
                 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 H=2304 WG=256 EPS=1e-06f VOCAB=201024 GROUP=16 CTAPS=2
                         INTER=6912 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1
                         FOLD=1 FOLD_GATE=4 FOLD_CO=12 FOLD_KV=4 CTX_DYNAMIC_ROWS=1 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 32 1 0 30 NAME drafter_select_M32_K16_Q16_RK256_V201024_H12_CAP30_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=201024
                         SEL_CAP=30.0f FOLD=1 FOLD_HID=12 SEQS=4)
# L3: the 2-bit head's 64 candidates a row (drafter_candidate_R7_N200064_U200058_K64) rescored on the int8 head's tiles
i8_order_defs(200064 _ink_rr_km)
b70_variant(drafter SET dflash ROLE rerank 2304 200058 64 0 NAME drafter_rerank_R7_K2304_U200058_C64_Q4 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                 DEFINES K=2304 USED=200058 N=200064 ${_ink_rr_km})
# The target's binaries a draft binds: its head's candidates, the embedding with a norm behind it (one block, or a row
# table's), the cards' lists merged at a draft's rows and the row they cross in.
if(DFLASH_BUILT)
  b70_variant(drafter SET dflash ROLE candidate 200064 200058 64 NAME drafter_candidate_R7_N200064_U200058_K64)
  b70_variant(drafter SET dflash ROLE embed_norm 2304 8 NAME drafter_dspark_H2304_R256)
  b70_variant(drafter SET dflash ROLE embed_norm 2304 32 NAME drafter_dspark_H2304_R256_SEQS)
  foreach(R 0 1)
    b70_variant(drafter SET dflash ROLE merge 2304 7 ${R} NAME drafter_dspark_H2304_R256_TP${R})
    b70_variant(drafter SET dflash ROLE merge 2304 31 ${R} NAME drafter_dspark_H2304_R256_TP${R}_R31)
  endforeach()
endif()
foreach(U 100032 100026)
  b70_variant(drafter SET dflash ROLE candidate 100032 ${U} 64 NAME drafter_candidate_R7_N100032_U${U}_K64 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl DEFINES R=7 N=100032 USED=${U})
  b70_variant(drafter SET dflash ROLE rerank 2304 ${U} 64 0 NAME drafter_rerank_R7_K2304_U${U}_C64_Q4 BUILD_IF DFLASH_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl
                   DEFINES K=2304 USED=${U} N=200064 ${_ink_rr_km})
endforeach()
set(_q4m_df M=8 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(drafter SET dflash ROLE prep 2048 16 8 0 NAME drafter_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE proj_wide 2048 2 NAME drafter_project_wide_H2048_KV2_D128_R2048 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/project_wide.cl DEFINES H=2048 WG=256 EPS=1e-06f NKV=2 HD=128 RING=2048)
b70_variant(drafter SET dflash ROLE attn_causal 16 2 1 4 NAME drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} WGA=128 CAUSAL=1 HPW=1 RPW=4)
# SLMKV: the 8 q heads of a KV head read its block's K / V once from SLM, not 8 times from the ring (bitwise;
# slower at 4 q heads a KV head, Qwen3.8's and tp's).
b70_variant(drafter SET dflash ROLE attn_dpas 16 2 2 NAME drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} KS=2 BLK2D=1 SLMKV=1 OPTIONS -cl-intel-256-GRF-per-thread)
# the batched draft of several requests (one card, the blocks packed into the 8 rows; kernels::dflash::
# qwen4_moe_seqs_variants): drafter_prep's SEQS form, the DPAS part at KS 1 over the four rings and its causal H1 / B4
# reduce (Qwen3.8's SEQS lines at its hidden, MLP and heads); the selector walk is Qwen3.8's.
b70_variant(drafter SET dflash ROLE prep_seqs 8 0 16 2048 NAME drafter_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 8 16 2 NAME drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} KS=1 SEQS=4 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 8 16 2 NAME drafter_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=4)
# the same at 16 rows (kernels::drafter::kSeqsRowsHalf) for the packed int4 drafter: up to four blocks in two 8-row DPAS
# row blocks, a block's DPAS rows the 8-row block that holds its row0, the selector walk over the 16-row table
set(_q4m_df16 M=16 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(drafter SET dflash ROLE prep_seqs 16 0 16 2048 NAME drafter_prep_M16_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 16 16 2 NAME drafter_attn_M16_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df16} KS=1 SEQS=4 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 16 16 2 NAME drafter_attn_M16_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df16} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 16 0 NAME drafter_select_M16_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=16 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
# the same at four blocks of up to 8 rows (M 32, kernels::drafter::kSeqsRows) for the packed int4 drafter: a block's DPAS
# rows the 8-row block that holds its row0, the selector walk over the 32-row table (MAXR the readback's 8)
set(_q4m_df32 M=32 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(drafter SET dflash ROLE prep_seqs 32 0 16 2048 NAME drafter_prep_M32_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 32 16 2 NAME drafter_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df32} KS=1 SEQS=4 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 32 16 2 NAME drafter_attn_M32_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df32} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=4)
b70_variant(drafter SET dflash ROLE select_seqs 32 0 NAME drafter_select_M32_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
# and eight blocks in those 32 rows (a tp card's up to eight requests in one pass, kernels::drafter::kSeqsWide): the DPAS
# part over eight rings and the selector walk over eight Controls (SEQS 8; the prep and the reduce read only the table)
b70_variant(drafter SET dflash ROLE attn_seqs_part 32 16 2 8 NAME drafter_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df32} KS=1 SEQS=8 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE select_seqs 32 0 8 NAME drafter_select_M32_K16_Q16_RK256_V248320_SEQS8 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=8)
# the rows projection over eight requests' rings (drafter_prep_context_store at SEQS 8; a committed row's bits are the four-ring
# build's): at the 8-row list and the 32-row one, whose table then holds eight blocks
foreach(_m 8 32)
  b70_variant(drafter SET dflash ROLE prep_seqs8 ${_m} 0 16 2048 NAME drafter_prep_M${_m}_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS8
                   BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=${_m} H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                           INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=8)
endforeach()
# the same at eight blocks (M 64, kernels::drafter::kSeqsRowsWide): a tp card's eight requests in one pass of the int4
# drafter, the DPAS part over eight rings and the selector walk over eight Controls (SEQS 8)
set(_q4m_df64 M=64 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(drafter SET dflash ROLE prep_seqs 64 0 16 2048 NAME drafter_prep_M64_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(drafter SET dflash ROLE attn_seqs_part 64 16 2 NAME drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df64} KS=1 SEQS=8 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(drafter SET dflash ROLE attn_seqs_reduce 64 16 2 NAME drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df64} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=8)
b70_variant(drafter SET dflash ROLE select_seqs 64 0 NAME drafter_select_M64_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=64 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=8)
# and up to sixteen blocks in those 64 rows (kernels::drafter::kSeqsMost: more than eight requests on two cards in one
# pass): the DPAS part over sixteen rings - 128 registers, K and V by 2D block reads (BLK2D's default) - and the selector
# walk over sixteen Controls; the prep and the reduce read only the table
b70_variant(drafter SET dflash ROLE attn_seqs_part 64 16 2 16 NAME drafter_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_SEQS16
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/attn_seqs16.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df64} KS=1 SEQS=16)
b70_variant(drafter SET dflash ROLE select_seqs 64 0 16 NAME drafter_select_M64_K16_Q16_RK256_V248320_SEQS16 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/select_seqs16.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=64 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=16)
i8_order_defs(248320 _q4m_rr_km)
b70_variant(drafter SET dflash ROLE rerank 2048 248077 64 0 NAME drafter_rerank_R7_K2048_U248077_C64_Q4 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=2048 USED=248077 C=64 N=248320 ${_q4m_rr_km})
# `--parallel tp`: a card's half (Qwen3.8-Flash-Next's block has the merge)
b70_variant(drafter SET dflash ROLE rerank 2048 124160 64 0 NAME drafter_rerank_R7_K2048_U124160_C64_Q4_B0 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=2048 USED=124160 C=64 ID_BASE=0u N=124160 ${_tp_rr_km})
b70_variant(drafter SET dflash ROLE rerank 2048 123917 64 124160 NAME drafter_rerank_R7_K2048_U123917_C64_Q4_B124160 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/rerank.cl DEFINES K=2048 USED=123917 C=64 ID_BASE=124160u N=124160 ${_tp_rr_km})

if(DFLASH_Q4M_BUILT)
  add_ocloc_kernel(drafter_tap_mean_H2048_HC4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/tap_mean.cl DEFINES H=2048 HC=4)
  # its drafter's taps are the next layer's attention read (kernels::drafter::taps_at_read): one row copied
  add_ocloc_kernel(drafter_tap_mean_H2048_HC1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/tap_mean.cl DEFINES H=2048 HC=1)
endif()

# Half or all of 262,144 ids
foreach(width 131072 262144)
  add_ocloc_kernel(drafter_candidate_R7_N${width}_U${width}_K64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/drafter/candidate.cl
                   DEFINES R=7 N=${width} USED=${width})
endforeach()
