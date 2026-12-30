# The binaries of head/: the output head's candidates and argmax.
# Included by src/kernels/CMakeLists.txt, whose builders and shared settings it uses.

# VOCAB_USED = model::Qwen35::kVocabUsed: `lm_head` has 248320 rows because the
# tiling wants a round number, but only the first 248077 are real tokens.
set(ARGMAX_DEFINES ${CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077)
set(ARGMAX_CL ${CMAKE_CURRENT_SOURCE_DIR}/head/argmax.cl)
add_ocloc_kernel(head_argmax_stage1_M1 SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES} M=1)
# Stage 2 has no shape to vary: it loops m < ctrl.n_active internally, so its
# binary name is the entry-point name (both entry points are in both binaries).
add_ocloc_kernel(head_argmax_stage2 SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES})

if(B70_MTP)
  foreach(MM 2 3 4)
    add_ocloc_kernel(head_argmax_stage1_M${MM} SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES} M=${MM})
  endforeach()
endif()

if(B70_VERIFY_M8 AND B70_MTP)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    if(MM LESS 16)
      add_ocloc_kernel(head_argmax_stage1_M${MM} SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES} M=${MM})
    endif()
  endforeach()
endif()

if(B70_MTP AND B70_VERIFY_M8)
  set(WIDE_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(head_argmax_stage1_M16 SOURCE ${ARGMAX_CL} DEFINES ${WIDE_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=16)
  add_ocloc_kernel(head_argmax_stage2_W16 SOURCE ${ARGMAX_CL} DEFINES ${WIDE_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=16)
endif()

if(B70_MTP AND B70_VERIFY_M8)
  set(DEEP_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  foreach(MM ${DEEP_W})
    add_ocloc_kernel(head_argmax_stage1_M${MM} SOURCE ${ARGMAX_CL} DEFINES ${DEEP_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=${MM})
    add_ocloc_kernel(head_argmax_stage2_W${MM} SOURCE ${ARGMAX_CL} DEFINES ${DEEP_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=${MM})
  endforeach()
endif()
# head/argmax.cl over the 202,048 logits (every id a token)
add_ocloc_kernel(head_argmax_stage1_V202048_M1 SOURCE ${ARGMAX_CL} DEFINES ${CTRL_DEFINES} VOCAB=202048 VOCAB_USED=202048 M=1)
add_ocloc_kernel(head_argmax_stage2_V202048 SOURCE ${ARGMAX_CL} DEFINES ${CTRL_DEFINES} VOCAB=202048 VOCAB_USED=202048)
add_ocloc_kernel(head_argmax_stage2_V202048_W16 SOURCE ${ARGMAX_CL}
                 DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 VOCAB=202048 VOCAB_USED=202048)

set_property(GLOBAL APPEND PROPERTY B70_MUSE_DFLASH_KERNELS kernel_head_argmax_stage2_V202048_W16)

if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  foreach(MM 5 6 7 8)
    list(APPEND _q4e kernel_head_argmax_stage1_M${MM})
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()

if(B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  i8_order_defs(248320 _hc_km)
  add_ocloc_kernel(head_candidates_K5120_C64_NC512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head/candidates.cl
                   DEFINES K=5120 C=64 NC=512 GATE=2 N=248320 ${_hc_km})
endif()

if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  i8_order_defs(248320 _hc_km)
  add_ocloc_kernel(head_candidates_K2048_C64_NC512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head/candidates.cl
                   DEFINES K=2048 C=64 NC=512 GATE=2 N=248320 ${_hc_km})
endif()

function(add_head_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  q4_shape_set_widths()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    # the int4 dense rows at one row - linear_rows, the small-M block's rows built at M = 1 (the plain step binds the row
    # lists' form), their linear_step_int4 the linear_step_int4 arm's - and the bf16 GEMVs
    if(MM EQUAL 1)
    else()
      q4_set_bind(head_argmax_stage1_M${MM})
    endif()
    # the indexer: the int4 form; the 8- and 16-row lists' prefill form at the GEMV's pitch (its ring write at the commit)
    if(MM GREATER 4)
      if(MM EQUAL 16)
        q4_set_bind(head_argmax_stage2_W16)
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
    q4_set_bind(head_argmax_stage1_M32)
  endif()
  q4_set_bind(head_argmax_stage1_M1)
  q4_set_bind(head_argmax_stage2)
endfunction()

if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_head_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_head_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
  endif()
endif()

foreach(M RANGE 1 8)
  b70_variant(head SET inkling ROLE argmax ${M} NAME head_argmax_stage1_M${M}_N200064_V200058
              SOURCE ${ARGMAX_CL} DEFINES ${CTRL_DEFINES} M=${M} VOCAB=200064 VOCAB_USED=200058)
endforeach()

foreach(M RANGE 9 16)
  b70_variant(head SET inkling ROLE argmax ${M} NAME head_argmax_stage1_M${M}_N200064_V200058
              SOURCE ${ARGMAX_CL} DEFINES ${INK_WIDE_CTRL_DEFINES} M=${M} VOCAB=200064 VOCAB_USED=200058)
endforeach()
i8_order_defs(200064 _ink_hc_km)   # the head's tile order (k-major at a head width)
b70_variant(head SET inkling NAME head_candidates_K2304_C64_NC512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head/candidates.cl
            DEFINES K=2304 C=64 NC=512 N=200064 GROUPS=196 ${_ink_hc_km})

# Any number of rows in one binary
foreach(width 131072 262144)
  add_ocloc_kernel(head_rows_best_V${width} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head/rows_best.cl DEFINES VOCAB=${width}
                   DEPENDS ${_any_rows_h})
endforeach()
