# The binaries of delta/: the gated delta network: decode steps, row lists and the prompt pass.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

# delta_step: the GDN decode step (conv1d update + SiLU, l2norm, gated delta-rule
# recurrence) - 48 of the model's 64 layers. `M` is its whole variant space:
# every other dimension is the model's and is baked into the source.
#
# NEGA_OFF / DTBIAS_OFF are the layer's GDN small-block offsets **in floats**,
# i.e. DeltaBlock's decay (163840 B) and bias (164032 B), mqb/blocks/delta_block.h,
# divided by 4. The kernel takes the block base as a `const float*`
# and indexes with these, so the byte offsets stay in the one header that owns
# them; its static_assert is what keeps this line honest.
set(GDN_DEFINES ${CTRL_DEFINES} NEGA_OFF=40960 DTBIAS_OFF=41008)
set(GDN_CL ${CMAKE_CURRENT_SOURCE_DIR}/delta/step.cl)
add_ocloc_kernel(delta_step_M1 SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=1)
# the one-row step before GDN_ROW1 (delta/step.cl; qwen4exp_kernels_test --bench-gdn-row1 flash-next): B70_GDN_ROW1_T0_KERNELS
# lists it and the shape sets' and tp cards' twins
add_ocloc_kernel(delta_step_M1_T0 SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=1 GDN_ROW1=0)
set_property(GLOBAL APPEND PROPERTY B70_GDN_ROW1_T0_KERNELS kernel_delta_step_M1_T0)
# M=2 is compiled per (the M loop must compile); it is also RUN by
# gdn_step_test, as the only cover for the conv window's intra-step path.
add_ocloc_kernel(delta_step_M2 SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=2)

if(B70_MTP)
  foreach(MM 2 3 4)
    if(NOT MM EQUAL 2)   # the M = 2 ones already exist above
      add_ocloc_kernel(delta_step_M${MM} SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=${MM})
    endif()
  endforeach()
endif()

if(B70_MTP)
  set(GDN_SLOT_DEFINES ${GDN_DEFINES} SPEC_SLOTS=1 CTRL_LIVE=19 SPEC_SLOT_STRIDE=37748736)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(delta_step_slots_M${MM} SOURCE ${GDN_CL} DEFINES ${GDN_SLOT_DEFINES} M=${MM})
  endforeach()
endif()

if(B70_VERIFY_M8 AND B70_MTP)
  set(VM8_SLOT_DEFINES ${GDN_DEFINES} SPEC_SLOTS=1 CTRL_LIVE=19 SPEC_SLOT_STRIDE=37748736 N_SLOTS=8)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    if(MM LESS 16)
      # the verify list's own 8-slot delta_step
      add_ocloc_kernel(delta_step_slots_M${MM}_N8 SOURCE ${GDN_CL} DEFINES ${VM8_SLOT_DEFINES} M=${MM})
    endif()
  endforeach()
endif()

# --- DFlash in the decode loop ---
# No engine binds any of these without a drafter (`--spec dflash`). With a drafter the Engine's
# verify lists (src/model/qwen38/record.cc) run M = 1..8 rows over 8 GDN state slots, so:
#   delta_step_slots_M<M>_N8, M = 1..4   the per-row slot build at the rows lists had at 4 slots (B70_VERIFY_M8
#                                      built M = 5..8 at 8)
#   linear_step_bf16_M<M>_K5120_N248320       the bf16 lm_head at M = 5, 6, 8 (7 is DFlash's draft head) - `--lm-head bf16`
# Every other binary the lists bind is (M = 1..4) or B70_VERIFY_M8's (M = 5..8).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(delta_step_slots_M${MM}_N8 SOURCE ${GDN_CL} DEFINES ${VM8_SLOT_DEFINES} M=${MM})
  endforeach()
  # verify-cost-m8: the one-card verify lists' DEFERRED build (delta/step.cl): no per-row state, the committed rows
  # replayed by the next launch. CTRL_PEND = Control::gdn_pend; PEND_PAR = one parity of the pending rows, 48 layers x
  # (64 rows x (16 + 48) x 128 bf16 + 64 x 48 x 2 fp32) bytes (kernels::delta::kGdnPendParityBytes; 64 rows for the deep lists, 16 for the wide list).
  # Qwen3.8's shapes only. M = 16: the wide verify list. GDN_COLS 128: a work-item a state column, grid (48, 1) - one
  # wave of the 256-register file its 128 k-rows need (kernels::delta::gdn_defer_cols); _C64 the 64-column build, grid (48, 2),
  # and _BAND the band-tree build before it, bitwise the same (gdn_step_slots_test, its --bench-cols times _C64)
  foreach(MM 1 2 3 4 5 6 7 8 16)
    add_ocloc_kernel(delta_step_defer_M${MM} SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=${MM} GDN_COLS=128
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  foreach(MM 4 8 16)
    add_ocloc_kernel(delta_step_defer_M${MM}_C64 SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=${MM} GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # a draft tree in the 16-row list (delta/step.cl, TREE; CTRL_TREE = Control::tree): the rows in the tree's schedule,
  # the saved states in a ninth argument; _C64 the 64-column twin (gdn_step_slots_test --tree checks both)
  add_ocloc_kernel(delta_step_defer_M16_TREE SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=16 GDN_COLS=128 TREE=1 CTRL_TREE=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(delta_step_defer_M16_C64_TREE SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=16 GDN_COLS=64 TREE=1 CTRL_TREE=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(delta_step_defer_M8_BAND SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=8)
endif()
set(Q4M_GDN_HEADS GDN_K_HEADS=16 GDN_V_HEADS=32)

if(B70_Q4M)
  add_ocloc_kernel(delta_step_M1_GK16V32 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=32768 DTBIAS_OFF=32800 ${Q4M_GDN_HEADS} M=1)
endif()

if(B70_TP)
  set(TP_GDN_HEADS GDN_K_HEADS=8 GDN_V_HEADS=24)
  b70_variant(delta SET tp NAME delta_step_M1_GK8V24 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} M=1)
endif()

if(B70_MTP AND B70_VERIFY_M8)
  # The delta-net step at W rows: W / 16 links of the 16-row deferred build (delta/step.cl, ROW0), and the ring copy a
  # commit of rows 16.. runs (delta/ring_commit.cl; CTRL_RC = Control::ring_commit).
  if(B70_DFLASH)
    foreach(R0 0 16 32 48)
      add_ocloc_kernel(delta_step_defer_M16_R${R0} SOURCE ${GDN_CL}
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=16 ROW0=${R0})
    endforeach()
  endif()
  add_ocloc_kernel(delta_ring_commit SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/ring_commit.cl DEFINES CTRL_POS=0 CTRL_RC=31)
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8)
  # a sequence's own verify lists (the MTP head's at M = 1..4, the drafter's at 1..8) keep its committed delta-net rows
  # pending, as one card's do: delta_step_defer_M<M> at the card's 8 / 24 heads (GDN_COLS 64, grid (24, 2), 256
  # registers; PEND_PAR one parity of the card's 48 layers' pending rows). M = 1 is the flush of those rows and of the
  # row lists' too (n_active 0)
  foreach(MM 1 2 3 4 5 6 7 8)
    b70_variant(delta SET tp NAME delta_step_defer_M${MM}_GK8V24 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} DEFERRED=1 CTRL_PEND=30
                        PEND_PAR=25755648 M=${MM} GDN_COLS=64
                OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # A drafter's block of 16 (DSpine) on one sequence: the tap verify list at 16 rows on its pending delta-net rows, bf16
  # KV - the one-card 16-row tap list's binaries at the card's heads: the deferred step, the KV writer, and the
  # attention in the one form (the 8-row line at 8 key blocks in row chunks of 8, its reduce alone). The rest are the
  # 16-row row list's (residual_step_gated_head, residual_step_silu_mul, the crossing on the 32-row landing, cards_step_argmax_M16 into
  # wide_out), the linears linear_rows's M 16 rows, a||b the ROWG build.
  b70_variant(delta SET tp NAME delta_step_defer_M16_GK8V24 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} DEFERRED=1 CTRL_PEND=30
                      PEND_PAR=25755648 M=16 GDN_COLS=64
              OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    # the verify lists' DEFERRED build at the card's 8 / 24 heads, layer-major as delta_step_defer_M<M>_G1 (it
    # replaces delta_step_slots_M<M>_GK8V24_G1): PEND_PAR = ONE layer's pending rows, 64 rows x (8 + 24) x 128 bf16 +
    # 64 x 24 x 2 fp32 (kernels::delta::gdn_pend_layer_bytes)
    add_ocloc_kernel(delta_step_defer_M${MM}_GK8V24_G1 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                             CTRL_PEND=30 PEND_PAR=536576 M=${MM} GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 4)   # the list over several requests' verifies: every request's step in one launch
      add_ocloc_kernel(delta_step_defer_M4_GK8V24_G1_RUNS4 SOURCE ${GDN_CL}
                       DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                               CTRL_PEND=30 PEND_PAR=536576 M=4 RUNS=4 GDN_COLS=64
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
endif()

if(B70_Q4EXP)
  # the GDN walk on Qwen3.8's one-card bitwise forms (the folders' CMakeLists.txt: delta_prompt_front_PL, the
  # conv + l2norm with a lane's partials read first; delta_prompt_scan_OB, o written as bf16 words with q.S beside w.S and two
  # barriers a step) and the gated head one sub-group a (position, head) on that bf16 o (HEAD_SG HEAD_OBF16). The plain
  # delta_prompt_head_SIG and delta_prompt_front stay, test-only: qwen4exp_pf_gdn_bundle_test's old walk.
  add_ocloc_kernel(delta_prompt_head_SIG SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl DEFINES GDN_GATE_SIGMOID=1)
  add_ocloc_kernel(delta_prompt_head_SIG_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1)
  # MoE-model prefill phase 2: the GDN front at Qwen3.8's GDN shape, which this family shares.
  add_ocloc_kernel(delta_prompt_front SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl)
  # The qkv||z partials as the bf16 words the front and the head round them to (a chunk past kPfSmallMaxRows rows:
  # linear_prompt_bf16_T0_B16, the folders' CMakeLists.txt): the front / head forms reading them (QKVZ_BF16, the _PB builds) - bitwise.
  add_ocloc_kernel(delta_prompt_head_SIG_OB_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1)
  # delta_prompt_head_quant of the two heads rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h);
  # `_DUMP` test-only
  add_ocloc_kernel(delta_prompt_head_SIG_OB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1)
  add_ocloc_kernel(delta_prompt_head_SIG_OB_PB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1)
  add_ocloc_kernel(delta_prompt_head_SIG_OB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(delta_prompt_front_PL_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl DEFINES FRONT_PRELOAD=1 QKVZ_BF16=1)
endif()

if(B70_Q4EXP AND B70_TP)
  set(Q4_TP_GDN GDN_K_HEADS=8 GDN_V_HEADS=24)
  # the card's walk on one card's bitwise forms at its heads (_PL / _OB / _SIG_OB). The plain front and head stay,
  # test-only (qwen4exp_pf_gdn_bundle_test). delta_prompt_front_GK8V24_PL / _PL_PB, delta_prompt_intra_GK8V24 and
  # delta_prompt_conv_GK8V24_AB256 are built with Qwen3.8's tp binaries (the folders' CMakeLists.txt), whose card walks them too.
  add_ocloc_kernel(delta_prompt_front_GK8V24 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl DEFINES ${Q4_TP_GDN})
  # 256 GRF as prefill's delta_prompt_scan_OB (no spill, so no scratch on the prompt pass's list).
  add_ocloc_kernel(delta_prompt_scan_GK8V24_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_scan.cl
                   DEFINES ${Q4_TP_GDN} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  # the card's walk: delta_prompt_scan_GK8V24_OB_V16, 16 state columns a work-group (SCAN_V16: 192 work-groups a chunk for
  # 96), bitwise _OB - built with Qwen3.8's tp binaries (the folders' CMakeLists.txt), whose card walks it too
  add_ocloc_kernel(delta_prompt_head_GK8V24_SIG SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 ${Q4_TP_GDN})
  add_ocloc_kernel(delta_prompt_head_GK8V24_SIG_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 ${Q4_TP_GDN})
  add_ocloc_kernel(delta_prompt_head_GK8V24_SIG_OB_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${Q4_TP_GDN})
  # the card's heads rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(delta_prompt_head_GK8V24_SIG_OB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 ${Q4_TP_GDN} HAD_F32=1)
  add_ocloc_kernel(delta_prompt_head_GK8V24_SIG_OB_PB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${Q4_TP_GDN} HAD_F32=1)
  add_ocloc_kernel(delta_prompt_head_GK8V24_SIG_OB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 ${Q4_TP_GDN} HAD_F32=1 RQ_DUMP=1)
endif()

if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    # the verify lists' DEFERRED build (header above)
    add_ocloc_kernel(delta_step_defer_M${MM}_G1 SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=${MM} GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 4)   # the list over several requests' verifies: every request's step in one launch
      add_ocloc_kernel(delta_step_defer_M4_G1_RUNS4 SOURCE ${GDN_CL}
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=4 RUNS=4 GDN_COLS=64
                       OPTIONS -cl-intel-256-GRF-per-thread)
      add_ocloc_kernel(delta_step_defer_M4_G1_RUNS4_C128 SOURCE ${GDN_CL}   # --bench-gdn-runs' 128-column arm
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=4 RUNS=4 GDN_COLS=128
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(delta_step_defer_M16_G1 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(delta_step_defer_M${MM}_G1 SOURCE ${GDN_CL}
             DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=${MM} GDN_COLS=64
             OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 8)   # the band-tree build GDN_COLS replaced (qwen4exp_kernels_test --bench-gdn-cols flash-next)
      add_ocloc_kernel(delta_step_defer_M8_G1_BAND SOURCE ${GDN_CL}
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=8)
      # beside the drafter, the list over several requests' 8- and 4-row runs: every request's step in one launch
      _q4e_add(delta_step_defer_M8_G1_RUNS4 SOURCE ${GDN_CL}
               DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=8 RUNS=4 GDN_COLS=64
               OPTIONS -cl-intel-256-GRF-per-thread)
      # two requests at 8 rows: 128 columns a work-group (kernels::delta::gdn_runs_cols)
      _q4e_add(delta_step_defer_M8_G1_RUNS4_C128 SOURCE ${GDN_CL}
               DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=8 RUNS=4 GDN_COLS=128
               OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(delta_step_defer_M16_GK8V24_G1 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                           CTRL_PEND=30 PEND_PAR=536576 M=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  add_ocloc_kernel(delta_step_defer_M4_GK8V24_G1_RUNS8 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                           CTRL_PEND=30 PEND_PAR=536576 M=4 RUNS=8 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the 64-row list's (nine to sixteen requests): up to 16 runs of 4 rows
  add_ocloc_kernel(delta_step_defer_M4_GK8V24_G1_RUNS16 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                           CTRL_PEND=30 PEND_PAR=536576 M=4 RUNS=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
endif()

# --- Qwen3.8-Flash-Next: the 8-row verify lists under tensor parallel (the DFlash drafter's up to 7 drafts) ---
# The tp 16-row list's form (the block above) at M = 5..8 rows (model::qwen4::kDfRows), at
# model::q4_tp_card's shapes, beside the one-card 8-row binaries of the replicated rows (the one-card 8-row block):
#   linears  linear_rows at 5..8 rows for qkv||z, q||gate||k||v and out_proj / o_proj's _tp send (kSmallMTuning's kSmWide16
#            rows, the linear_rows block below); linear_step_int8 at 5..8 rows for the int8 head's vocabulary half
#   GDN      delta_step_defer_M<M>_GK8V24_G1, residual_step_gated_head _SIG at 8 / 24 heads
#   QSA      attention_step_prep and sparse_attention_step at 12 q / 1 kv heads (and their int8 KV builds)
#   MoE      the union read with its schedule once a layer at the half width (UNION_PLAN, MOE_TP_FIN), the card's
#            combine, cards_step_send + cards_step_sum over [M][5120] and experts_step_table_finish_sum, as at 16 rows; _CPU with the CPU route
#   cards/step.cl    cards_step_sum over the send-folded one slice (S1 _W32) and the MoE's crossing (K5120 G40) - both over the 16-row
#            lists' landings (TP_MROWS 16: a list of fewer rows advances the counters of the rows it skips); cards_step_argmax
#            at 5..8 is Qwen3.8's (the same vocabulary halves, ids into out_token, values into out_value)
# B70_Q4EXP_TP_EIGHT_KERNELS lists them.
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4te_add(delta_step_defer_M${MM}_GK8V24_G1 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                      CTRL_PEND=30 PEND_PAR=536576 M=${MM} GDN_COLS=64
              OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 8)   # the band-tree build GDN_COLS replaced (qwen4exp_kernels_test --bench-gdn-cols flash-next)
      add_ocloc_kernel(delta_step_defer_M8_GK8V24_G1_BAND SOURCE ${GDN_CL}
                       DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                               CTRL_PEND=30 PEND_PAR=536576 M=8)
      # beside the drafter, the list over several requests' 8- and 4-row runs: every request's step in one launch;
      # two requests at 8 rows: 128 columns a work-group (kernels::delta::gdn_runs_cols)
      _q4te_add(delta_step_defer_M8_GK8V24_G1_RUNS4 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                        CTRL_PEND=30 PEND_PAR=536576 M=8 RUNS=4 GDN_COLS=64
                OPTIONS -cl-intel-256-GRF-per-thread)
      _q4te_add(delta_step_defer_M8_GK8V24_G1_RUNS4_C128 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                        CTRL_PEND=30 PEND_PAR=536576 M=8 RUNS=4 GDN_COLS=128
                OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()

# --- rows of different sequences (the batched engine) ---
# src/model/qwen38/record.cc binds them for the lists of several requests.
#   delta_step_rows_M<M>                  delta/step.cl BATCH_ROWS: per row its position, slot (conv ring) and GDN state
#                                       indices (src at a slot's first row, dst after every row); the strides of one
#                                       whole-model state and one whole-model ring baked (48 GDN layers)
#   attention_step_prep_M<M>[_S1][_KV8]_ROWS      attention/step.cl / attention/cache_int8.cl's writer: RoPE at the row's position, K / V at its slot's
#                                       KV base + position (_S1: the MTP head's bf16 q||k||v, QKV_S 1)
#   attention_step_walk_M<M>_T32[_KV8]_ROWS         attention v2 / its kv8 twin: groups = a slot's rows at one stride, each over
#                                       its own slot's keys
# at M = 1..8 (the 8-row budget). Every other
# binary a row list binds is B70_MTP's (M = 1..4) or B70_VERIFY_M8's (M = 5..8).
# BROW_DEFINES is the row table's word layout (mqb::blocks::BatchRow, kernels::batch_row - the host mirror).
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(BROW_DEFINES BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SRC=2 BROW_DST=3 BROW_SLOT=4)
  # One whole-model GDN state (gdn_layers x 48 x 128 x 128 floats) and conv ring (gdn_layers x 32 x 10240 ushorts).
  set(BR_GDN_QWEN SPEC_SLOT_STRIDE=37748736 RING_SLOT_STRIDE=15728640)
  foreach(MM 1 2 3 4 5 6 7 8)
    add_ocloc_kernel(delta_step_rows_M${MM} SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} M=${MM})
  endforeach()
  # the row lists' delta-net step in the DEFERRED form (delta/step.cl, BATCH_ROWS with DEFERRED) - each
  # run replays its sequence's committed rows and writes no per-row state. BROW_PEND: the row word with the sequence's
  # pending count and parity; PEND_SEQ: one sequence's pending rows, two parities (EngineSizes::gdn_pend / sequences).
  # GDN_COLS 128: a work-item a state column, grid (48, 1), the 256-register file its 128 k-rows need (the one-sequence
  # verify lists' build, kernels::delta::gdn_defer_cols); _C64 the 64-column build (grid (48, 2)) and _BAND the band-tree
  # build, bitwise the same (gdn_step_slots_test rows)
  foreach(MM 2 3 4 5 6 7 8)
    add_ocloc_kernel(delta_step_rows_defer_M${MM} SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=51511296 PEND_SEQ=103022592 M=${MM} GDN_COLS=128
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  add_ocloc_kernel(delta_step_rows_defer_M8_C64 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(delta_step_rows_defer_M8_BAND SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8)
  # the 16- and 32-row lists' delta-net step - the M 8 build over chunks of whole runs (WIDE_ROWS:
  # the list's rows at most; grid dimension 2 the chunk, a run a work-group).
  add_ocloc_kernel(delta_step_rows_defer_M8_W32 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1 GDN_COLS=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(delta_step_rows_defer_M8_W32_C64 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # its delta_rows_prep launch's binary (kernels::delta::gdn_rows_prep_variant: the 256 registers slowed it) and the band twin
  add_ocloc_kernel(delta_step_rows_defer_M8_W32_PREP SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1)
  add_ocloc_kernel(delta_step_rows_defer_M8_W32_BAND SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1)
endif()

if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(BR_GDN_TP SPEC_SLOT_STRIDE=18874368 RING_SLOT_STRIDE=7864320)
  foreach(MM 2 3 4 5 6 7 8)
    b70_variant(delta SET tp NAME delta_step_rows_M${MM}_GK8V24 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                        M=${MM})
  endforeach()
  # The 16- and 32-row lists across requests (with the MTP head), each the one-card row block's line at the card's
  # shapes:
  #   delta_step_rows_defer_M8_W32_GK8V24   their delta-net step, deferred over chunks of whole runs (WIDE_ROWS):
  #                                       PEND_PAR one parity of the card's 48 layers' pending rows at 8 / 24 heads,
  #                                       PEND_SEQ a sequence's two parities; the 2..8-row lists' deferred builds
  #                                       beside them (delta_step_rows_defer_M<M>_GK8V24)
  #   delta_step_defer_M1_GK8V24            the flush of a sequence's pending rows into its state (n_active 0; built
  #                                       in the DFlash under tensor parallel block)
  #   residual_step_gated_head / residual_step_silu_mul     at 16 / 32 rows, the card's heads and MLP half (gate||up at S 8)
  #   attention_step_prep_M16|32_Q12KV2[_KV8]_ROWS_PG2048, and the attention on DPAS: attention_rows' row build at 8 key
  #                                       blocks a run writing the partials of 8-row groups, attention_step_walk's 8-row reduce
  #   cards_step_M16|32_..._MR32_BF16       the crossings on their own landing laid out for 32 rows (TP_MROWS 32: a
  #                                       16-row list advances the counters of the rows it skips), the wire bf16
  #   cards_step_argmax_M16 / _M32                ids into wide_out / deep_out[0..31], values into deep_out[0..15] /
  #                                       deep_out[32..63] (the 16-row build is Flash-Next's tp line, the same command)
  # and the row draft lists at 5..8 requests: the MTP head's o, gate||up and down at 5..8 rows (bf16) and its
  # post-attention fold.
  set(_tp_pend DEFERRED=1 CTRL_PEND=30 PEND_PAR=25755648)
  foreach(MM 2 3 4 5 6 7 8)   # the 2..8-row lists beside them keep the runs' rows pending too (GDN_COLS, as one card's)
    b70_variant(delta SET tp NAME delta_step_rows_defer_M${MM}_GK8V24 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                        BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=${MM} GDN_COLS=64
                OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  add_ocloc_kernel(delta_step_rows_defer_M8_GK8V24_BAND SOURCE ${GDN_CL}   # the band-tree twin (gdn_step_slots_test rows)
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                           BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8)
  b70_variant(delta SET tp NAME delta_step_rows_defer_M8_W32_GK8V24 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                      BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8 WIDE_ROWS=32 GDN_PREP=1 GDN_COLS=64
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(delta SET tp NAME delta_step_rows_defer_M8_W32_GK8V24_PREP SOURCE ${GDN_CL}   # its delta_rows_prep launch's
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                      BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8 WIDE_ROWS=32 GDN_PREP=1)
  add_ocloc_kernel(delta_step_rows_defer_M8_W32_GK8V24_BAND SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                           BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8 WIDE_ROWS=32 GDN_PREP=1)
endif()

function(add_delta_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    # the GDN step (Qwen3.8's / the hidden-2048 block's at M 1) and the verify lists' DEFERRED build at one layer's pending rows
    if(MM EQUAL 1)
      q4_set_bind(delta_step_M1${_gs})
      q4_set_test_kernel(delta_step_M1${_gs}_T0 SOURCE ${GDN_CL} DEFINES ${_gdn} M=1 GDN_ROW1=0)   # --bench-gdn-row1
      set_property(GLOBAL APPEND PROPERTY B70_GDN_ROW1_T0_KERNELS kernel_delta_step_M1${_gs}_T0)
    endif()
    # (GDN_COLS 64: a work-item a state column, grid (heads, 2), the 256-register file its 128 k-rows need; _BAND the
    # band-tree build it replaced, for qwen4exp_kernels_test --bench-gdn-cols)
    q4_set_kernel(delta_step_defer_M${MM}${_gs}_G1 SOURCE ${GDN_CL}
                  DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=${MM} GDN_COLS=64
                  OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)
      q4_set_test_kernel(delta_step_defer_M${MM}${_gs}_G1_BAND SOURCE ${GDN_CL}
                         DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=${MM})
    endif()
    if((MM EQUAL 4 OR MM EQUAL 8) AND E GREATER 0)   # the list over several requests' verifies: every request's step
      # in one launch, its runs at 4 rows (M 4), or beside the drafter one or two at 8 (M 8)
      q4_set_kernel(delta_step_defer_M${MM}${_gs}_G1_RUNS4 SOURCE ${GDN_CL}
                    DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=${MM} RUNS=4 GDN_COLS=64
                    OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 8)   # two requests at 8 rows: 128 columns a work-group (kernels::delta::gdn_runs_cols)
        q4_set_kernel(delta_step_defer_M8${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}
                      DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=8 RUNS=4 GDN_COLS=128
                      OPTIONS -cl-intel-256-GRF-per-thread)
      else()   # --bench-gdn-runs' 128-column arm
        q4_set_test_kernel(delta_step_defer_M4${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}
                           DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=4 RUNS=4 GDN_COLS=128
                           OPTIONS -cl-intel-256-GRF-per-thread)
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
    # every request's DEFERRED GDN step in one launch, up to 8 runs of 4 rows (64 columns a work-group:
    # kernels::delta::gdn_runs_cols), and the gated head at the list's rows
    q4_set_kernel(delta_step_defer_M4${_gs}_G1_RUNS8 SOURCE ${GDN_CL}
                  DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=4 RUNS=8 GDN_COLS=64
                  OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  q4_set_bind(delta_prompt_conv${_gs})
  q4_set_bind(delta_prompt_intra${_gs})
  q4_set_bind(delta_prompt_conv${_gs}_AB256)
  # the GDN chain's one-card forms (Flash-Next's at 16 / 48: the GDN block's; another set's built here)
  if(GK EQUAL 16 AND GV EQUAL 48)
    foreach(n delta_prompt_front_PL delta_prompt_front_PL_PB delta_prompt_scan_OB)
      q4_set_bind(${n})
    endforeach()
  else()
    set(_g GDN_K_HEADS=${GK} GDN_V_HEADS=${GV})
    q4_set_kernel(delta_prompt_front${_gs}_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl DEFINES ${_g} FRONT_PRELOAD=1)
    q4_set_kernel(delta_prompt_front${_gs}_PL_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl DEFINES ${_g} FRONT_PRELOAD=1 QKVZ_BF16=1)
    q4_set_kernel(delta_prompt_scan${_gs}_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_scan.cl
                  DEFINES ${_g} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  # the gated head one sub-group a (position, head) on the scan's bf16 o, by the set's output gate (_PB: the qkv||z
  # partials as bf16 words)
  if(SILU AND _gs STREQUAL "")   # Qwen3.8-27B's (the folders' CMakeLists.txt)
    q4_set_bind(delta_prompt_head_OB)
  else()
    q4_set_kernel(delta_prompt_head${_gs}${_sig}_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                  DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh})
    # rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
    q4_set_moe_kernel(delta_prompt_head${_gs}${_sig}_OB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                      DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1)
    q4_set_test_kernel(delta_prompt_head${_gs}${_sig}_OB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                       DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1 RQ_DUMP=1)
  endif()
  q4_set_kernel(delta_prompt_head${_gs}${_sig}_OB_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh})
  q4_set_moe_kernel(delta_prompt_head${_gs}${_sig}_OB_PB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                    DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh} HAD_F32=1)
endfunction()

function(add_delta_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  q4_shape_set_tp_widths()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on linear_rows at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the linear_rows block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    if(MM EQUAL 1)
      q4_tp_kernel(delta_step_M1${_gs} SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} M=1)
      q4_set_test_kernel(delta_step_M1${_gs}_T0 SOURCE ${GDN_CL}   # --bench-gdn-row1's tp card arm
                         DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} M=1 GDN_ROW1=0)
      set_property(GLOBAL APPEND PROPERTY B70_GDN_ROW1_T0_KERNELS kernel_delta_step_M1${_gs}_T0)
    endif()
    if(B70_MTP)
      q4_tp_kernel(delta_step_defer_M${MM}${_gs}_G1 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=${MM} GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)
        q4_set_test_kernel(delta_step_defer_M${MM}${_gs}_G1_BAND SOURCE ${GDN_CL}
                           DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                                   PEND_PAR=${_pend} M=${MM})
      endif()
      if(MM EQUAL 4 AND E GREATER 0)   # the drafter's list over several requests: every request's step in one launch
        q4_tp_kernel(delta_step_defer_M4${_gs}_G1_RUNS4 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=${_pend} M=4 RUNS=4 GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
        q4_set_test_kernel(delta_step_defer_M4${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}   # --bench-gdn-runs' 128 columns
                           DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                                   PEND_PAR=${_pend} M=4 RUNS=4 GDN_COLS=128
                           OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
    endif()
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), cards_step_sum over the
  # send-folded linear_rows's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the linear_rows rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::linear::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(MM 5 6 7 8 16)
      q4_tp_kernel(delta_step_defer_M${MM}${_gs}_G1 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=${MM} GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)
        q4_set_test_kernel(delta_step_defer_M${MM}${_gs}_G1_BAND SOURCE ${GDN_CL}
                           DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                                   PEND_PAR=${_pend} M=${MM})
      endif()
      if(MM EQUAL 8 AND E GREATER 0)   # the drafter's list over several requests' 8- and 4-row runs: one launch
        q4_tp_kernel(delta_step_defer_M8${_gs}_G1_RUNS4 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=${_pend} M=8 RUNS=4 GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
        # two requests at 8 rows: 128 columns a work-group (kernels::delta::gdn_runs_cols)
        q4_tp_kernel(delta_step_defer_M8${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=${_pend} M=8 RUNS=4 GDN_COLS=128
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears linear_rows_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      q4_tp_kernel(delta_step_defer_M4${_gs}_G1_RUNS8 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=4 RUNS=8 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(delta_step_defer_M4${_gs}_G1_RUNS16 SOURCE ${GDN_CL}   # the 64-row list: up to 16 runs of 4 rows
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=4 RUNS=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endif()
  # the GDN chain at the card's heads (one card's bitwise forms: _PL / _OB / _SIG_OB, the gate at the GEMM's pitch 256)
  q4_tp_kernel(delta_prompt_conv${_gs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_conv.cl DEFINES NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh})
  q4_tp_kernel(delta_prompt_conv${_gs}_AB256 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_conv.cl
               DEFINES NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} AB_STRIDE=256 ${_gh})
  q4_tp_kernel(delta_prompt_front${_gs}_PL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl DEFINES ${_gh} FRONT_PRELOAD=1)
  q4_tp_kernel(delta_prompt_front${_gs}_PL_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_front.cl DEFINES ${_gh} FRONT_PRELOAD=1 QKVZ_BF16=1)
  q4_tp_kernel(delta_prompt_intra${_gs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_intra.cl DEFINES ${_gh} INTRA_WU2=1)
  q4_tp_kernel(delta_prompt_scan${_gs}_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_scan.cl
               DEFINES ${_gh} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  q4_tp_kernel(delta_prompt_head${_gs}${_sig}_OB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh})
  q4_tp_kernel(delta_prompt_head${_gs}${_sig}_OB_PB SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh})
  # the card's heads rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  q4_tp_kernel(delta_prompt_head${_gs}${_sig}_OB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1)
  q4_tp_kernel(delta_prompt_head${_gs}${_sig}_OB_PB_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh} HAD_F32=1)
  q4_set_test_kernel(delta_prompt_head${_gs}${_sig}_OB_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/prompt_head.cl
                     DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1 RQ_DUMP=1)
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_delta_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_delta_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_delta_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()
add_ocloc_kernel(delta_prompt_head SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl)

# --- gdn_chunk's kernels --------------------------------
# NEGA_OFF / DTBIAS_OFF are the layer's GDN small-block offsets **in floats**,
# the same two src/kernels/CMakeLists.txt:158 passes to delta_step and owned by
# mqb/blocks/delta_block.h. No `M` and no `C`: every one of these takes the chunk
# width as a runtime argument.
add_ocloc_kernel(delta_prompt_conv SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_conv.cl
                 DEFINES NEGA_OFF=40960 DTBIAS_OFF=41008)
add_ocloc_kernel(delta_prompt_conv_AB256 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_conv.cl
                 DEFINES NEGA_OFF=40960 DTBIAS_OFF=41008 AB_STRIDE=256)
add_ocloc_kernel(delta_prompt_wy SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_wy.cl)
add_ocloc_kernel(delta_prompt_scan SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_scan.cl)
# Qwen3.8's one-card GDN walk on the bitwise forms (mqb/prefill/gdn.cc dense_bundle): the conv + l2norm in
# one launch with a lane's partials read first (FRONT_PRELOAD), the scan writing o as the bf16 word the head rounds
# it to with q.S beside w.S and two barriers a step (SCAN_OBF16 SCAN_QS1=2 SCAN_FOLD), the head one sub-group a
# (position, head) reading that o (HEAD_SG HEAD_OBF16), and delta_prompt_wu staging vb / kb as bf16 words (WU_B16, three
# work-groups an Xe-core) - all bitwise. Additive: the binaries above keep their command
# lines.
add_ocloc_kernel(delta_prompt_wy_WB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_wy.cl DEFINES WU_B16=1)
add_ocloc_kernel(delta_prompt_front_PL SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_front.cl DEFINES FRONT_PRELOAD=1)
# 256 GRF: at 128 this build spills 512 B a thread, and the prompt pass's immediate list keeps the scratch it first
# got, so a decode kernel that grows the card's scratch would leave a spilling scan on freed memory (DEVICE_LOST).
# Bitwise the 128-GRF build. prefill_scratch_test holds the prompt pass's binaries to no scratch.
add_ocloc_kernel(delta_prompt_scan_OB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_scan.cl
                 DEFINES SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(delta_prompt_head_OB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl DEFINES HEAD_SG=1 HEAD_OBF16=1)
# The front and the head above reading the qkv||z partials as the bf16 words they round them to (QKVZ_BF16; a chunk
# past kPfSmallMaxRows rows, gdn.cc qkvz_bf16): the GEMM stores half the bytes - bitwise.
add_ocloc_kernel(delta_prompt_front_PB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_front.cl DEFINES FRONT_PRELOAD=1 QKVZ_BF16=1)
add_ocloc_kernel(delta_prompt_head_PB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1)
# delta_prompt_head_quant of the two heads above rotating and quantising the head's fp32 product (HAD_F32,
# fp32_operands.h; no delta_prompt_head_sg in these binaries); `_DUMP` test-only.
add_ocloc_kernel(delta_prompt_head_OB_F32 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1)
add_ocloc_kernel(delta_prompt_head_PB_F32 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1)
add_ocloc_kernel(delta_prompt_head_OB_F32_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1 RQ_DUMP=1)
add_ocloc_kernel(delta_prompt_head_PB_F32_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                 DEFINES HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1 RQ_DUMP=1)
# The one-launch intra-chunk kernel (A, T, W / U, A2 - delta/prompt_intra.cl) at Qwen3.8's 16 / 48 heads, judged not
# bitwise; gdn.cc binds it on the one-card l0 walk (l0-int8 keeps delta_prompt_wy_WB's four). Additive.
add_ocloc_kernel(delta_prompt_intra SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_intra.cl DEFINES INTRA_WU2=1)

if(B70_Q4M)
  set(PF_Q4M_GDN GDN_K_HEADS=16 GDN_V_HEADS=32)
  add_ocloc_kernel(delta_prompt_conv_GK16V32 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_conv.cl
                   DEFINES NEGA_OFF=32768 DTBIAS_OFF=32800 ${PF_Q4M_GDN})
  add_ocloc_kernel(delta_prompt_conv_GK16V32_AB256 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_conv.cl
                   DEFINES NEGA_OFF=32768 DTBIAS_OFF=32800 ${PF_Q4M_GDN} AB_STRIDE=256)
  # the GDN intra-chunk stages in one launch (A, T, W / U, A2), judged.
  # INTRA_WU2: the W / U stage with lanes = channels (VNNI block loads of v / k, block writes of u / w), bitwise.
  add_ocloc_kernel(delta_prompt_intra_GK16V32 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_intra.cl
                   DEFINES ${PF_Q4M_GDN} INTRA_WU2=1)
endif()

if(B70_TP)
  set(PF_TP_GDN GDN_K_HEADS=8 GDN_V_HEADS=24)
  b70_variant(delta SET tp NAME delta_prompt_conv_GK8V24 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_conv.cl
              DEFINES NEGA_OFF=20480 DTBIAS_OFF=20504 ${PF_TP_GDN})
  # the one-card walk's bundled forms at the card's heads: the conv + l2norm in one launch (over fp32 or bf16 qkv||z
  # rows), the intra-chunk stages in one, the gate at the a||b GEMM's pitch. Qwen4-35B-A3B's and Qwen3.8-Flash-Next's
  # tp cards walk them too.
  b70_variant(delta SET tp NAME delta_prompt_front_GK8V24_PL SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_front.cl
              DEFINES ${PF_TP_GDN} FRONT_PRELOAD=1)
  b70_variant(delta SET tp NAME delta_prompt_front_GK8V24_PL_PB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_front.cl
              DEFINES ${PF_TP_GDN} FRONT_PRELOAD=1 QKVZ_BF16=1)
  b70_variant(delta SET tp NAME delta_prompt_intra_GK8V24 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_intra.cl
              DEFINES ${PF_TP_GDN} INTRA_WU2=1)
  b70_variant(delta SET tp NAME delta_prompt_conv_GK8V24_AB256 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_conv.cl
              DEFINES NEGA_OFF=20480 DTBIAS_OFF=20504 AB_STRIDE=256 ${PF_TP_GDN})
  # the four intra-chunk launches delta_prompt_intra replaces: probe_gdn_intra's reference
  add_ocloc_kernel(delta_prompt_wy_GK8V24 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_wy.cl DEFINES ${PF_TP_GDN})
  b70_variant(delta SET tp NAME delta_prompt_scan_GK8V24 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_scan.cl DEFINES ${PF_TP_GDN})
  # the card's scan at 16 state columns a work-group (SCAN_V16: 192 work-groups a chunk for 96 on 32 Xe-cores) on the
  # one-card bitwise form it is built for (o as bf16 words, SCAN_OBF16 SCAN_QS1=2 SCAN_FOLD), and the sub-group head
  # reading that o (HEAD_SG HEAD_OBF16) - bitwise the plain pair. Qwen3.8-Flash-Next's tp card walks the scan too.
  b70_variant(delta SET tp NAME delta_prompt_scan_GK8V24_OB_V16 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_scan.cl
              DEFINES ${PF_TP_GDN} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 SCAN_V16=1 OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(delta SET tp NAME delta_prompt_head_GK8V24_OB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
              DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1)
  b70_variant(delta SET tp NAME delta_prompt_head_GK8V24_PB SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
              DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1)
  # The card's head and gate rotating and quantising their fp32 products (HAD_F32, fp32_operands.h; the tp lists bind
  # them under fp32_operands()). `_DUMP` test-only.
  add_ocloc_kernel(delta_prompt_head_GK8V24_OB_F32 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                   DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1)
  add_ocloc_kernel(delta_prompt_head_GK8V24_PB_F32 SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                   DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1)
  add_ocloc_kernel(delta_prompt_head_GK8V24_OB_F32_DUMP SOURCE ${B70_KERNEL_SRC_DIR}/delta/prompt_head.cl
                   DEFINES ${PF_TP_GDN} HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1 RQ_DUMP=1)
endif()

# Any number of rows in one binary
foreach(width 12 24)
  add_ocloc_kernel(delta_product_H${width}_KD128_VD64_U3 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/delta/product.cl
                   DEFINES H=${width} KD=128 VD=64 UPS=3 DEPENDS ${_any_rows_h} OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
