add_ocloc_kernel(noop SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/noop.cl)
# launched once a context, before any other kernel (l0::Context::reserve_scratch)
add_ocloc_kernel(scratch_reserve SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/scratch_reserve.cl)
add_ocloc_kernel(bw_sum SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/bw_sum.cl)
add_ocloc_kernel(bw_sum_sweep SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/bw_sum.cl DEFINES BW_SWEEP=1)
add_ocloc_kernel(bw_sum_lsc SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/bw_sum.cl DEFINES BW_LSC=1)
add_ocloc_kernel(ctrl_read SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/ctrl_read.cl)
add_ocloc_kernel(host_read SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/host_read.cl)
add_ocloc_kernel(rt_probe SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/rt_probe.cl)

set(GEMV_CL ${CMAKE_CURRENT_SOURCE_DIR}/gemv.cl)
# gemv_ko_suffix(M K N S L OUT): _KO<n> where kernels::gemv_ksl_ordered splits the shape's K over n sub-groups in
# order (up to 4 rows), else empty - add_gemv_variant's name and every list that binds the name
function(gemv_ko_suffix M K N S L OUT)
  set(_s "")
  if(L EQUAL 0 AND K EQUAL 2048 AND S EQUAL 1 AND M LESS_EQUAL 4 AND N EQUAL 6144)
    set(_s _KO4)
  elseif(L EQUAL 0 AND K EQUAL 2048 AND S EQUAL 1 AND M LESS_EQUAL 4 AND N EQUAL 12288)
    set(_s _KO2)
  endif()
  set(${OUT} ${_s} PARENT_SCOPE)
endfunction()
function(add_gemv_variant M K N S L)
  set(extra_defs)
  # Every M, not just M = 1: the cells are per shape, and the M loop is independent of the load geometry.
  # The variant names stay shape-only, so capture's module topology does not depend on the tuning.
  if(L EQUAL 0 AND K EQUAL 6144 AND N EQUAL 5120 AND S EQUAL 4)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 14336 AND S EQUAL 2)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 34816 AND S EQUAL 8)
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 17408 AND N EQUAL 5120 AND S EQUAL 4)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 1 AND K EQUAL 5120 AND N EQUAL 248320 AND S EQUAL 1)
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1)
  # a TP card's halves take their one-card cell's defines (the probe_tp step's ptp_gemv_* cells).
  elseif(L EQUAL 0 AND N EQUAL 5120 AND (K EQUAL 3072 OR K EQUAL 8704) AND (S EQUAL 2 OR S EQUAL 4) AND M EQUAL 1)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 7168 AND S EQUAL 2 AND M EQUAL 1)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(L EQUAL 0 AND K EQUAL 5120 AND N EQUAL 17408 AND S EQUAL 8 AND M EQUAL 1)
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1)
  # Qwen3.8-Flash-Next's M = 1 linears, at one card's width and a tp card's halves - few work-groups
  # with long K chains, latency bound: two k-groups in flight (bitwise the one-group build), a tp card's qkv||z five.
  elseif(L EQUAL 0 AND M EQUAL 1 AND K EQUAL 2560 AND N EQUAL 8192 AND S EQUAL 1)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_AHEAD=5)
  # Qwen3.8 tp's qkv||z (layout 1, the K split over 4 sub-groups): the same five k-groups in flight (byte-identical)
  elseif(L EQUAL 1 AND M EQUAL 1 AND K EQUAL 5120 AND N EQUAL 8192 AND S EQUAL 1)
    list(APPEND extra_defs GEMV_AHEAD=5)
  elseif(L EQUAL 0 AND M EQUAL 1 AND ((K EQUAL 2560 AND (N EQUAL 8192 OR N EQUAL 16384) AND S EQUAL 1) OR
                                      (K EQUAL 2560 AND (N EQUAL 6656 OR N EQUAL 13312) AND S EQUAL 2) OR
                                      (K EQUAL 3072 AND N EQUAL 2560 AND (S EQUAL 2 OR S EQUAL 4)) OR
                                      (K EQUAL 6144 AND N EQUAL 2560 AND (S EQUAL 4 OR S EQUAL 8))))
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_AHEAD=2)
  # Qwen4-35B-A3B's one-card M = 1 linears (bitwise): out_proj / o_proj take the 2D read, q||gate||k||v also two
  # k-groups in flight (qkv||z: the ordered K split below)
  elseif(L EQUAL 0 AND M EQUAL 1 AND K EQUAL 4096 AND N EQUAL 2048 AND S EQUAL 8)
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  # and its tp card's halves (bitwise): the same for q||gate||k||v and out_proj / o_proj (before its send)
  elseif(L EQUAL 0 AND M EQUAL 1 AND K EQUAL 2048 AND ((N EQUAL 9216 AND S EQUAL 2) OR (N EQUAL 4608 AND S EQUAL 2) OR
                                                      (N EQUAL 2048 AND S EQUAL 4)))
    list(APPEND extra_defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_AHEAD=2)
  # Qwen3-8B layout-1 M=1 linears (bitwise identical): shift-dequant + 2 k-groups in flight.
  elseif(L EQUAL 1 AND M EQUAL 1 AND ((K EQUAL 4096 AND (N EQUAL 6144 OR N EQUAL 4096 OR N EQUAL 24576 OR N EQUAL 151936)) OR
                                      (K EQUAL 12288 AND N EQUAL 4096)))
    list(APPEND extra_defs GEMV_DEQ_SHIFT=1 GEMV_AHEAD=2)
  endif()
  # Qwen3-8B down projection, every batch width.
  if(L EQUAL 1 AND K EQUAL 12288 AND N EQUAL 4096 AND S EQUAL 8)
    list(APPEND extra_defs GEMV_SLICE_FIRST=1)
  endif()
  # every one-row cell takes its activations by sub_group_broadcast (GEMV_XBCAST, bitwise), but Qwen3.8's one-card
  # qkv||z (5120 x 16384 L1), which is faster without it.
  if(M EQUAL 1 AND NOT (L EQUAL 1 AND K EQUAL 5120 AND N EQUAL 16384))
    list(APPEND extra_defs GEMV_XBCAST=1)
  endif()
  # an optional TP builds the shape's cell with tp_send folded in (GEMV_TP_SEND), named _TP.
  set(suffix)
  # a tensor parallel card's qkv||z at every M splits each tile's K over 4 sub-groups of the work-group
  # (GEMV_KSL; kernels::gemv_ksl names it _KS4)
  if(N EQUAL 8192 AND S EQUAL 1 AND ((K EQUAL 5120 AND L EQUAL 1) OR (K EQUAL 2560 AND L EQUAL 0)))
    set(suffix _KS4)
    list(APPEND extra_defs GEMV_KSL=4)
  endif()
  # Qwen4-35B-A3B's qkv||z: the same split in the unsplit chain's order (GEMV_KSL_ORDER, bitwise), with the 2D read
  # and the shift dequant, one k-group in flight (kernels::gemv_ksl_ordered: _KO4 on a tp card, _KO2 on one card)
  gemv_ko_suffix(${M} ${K} ${N} ${S} ${L} _ko)
  if(_ko)
    set(suffix ${_ko})
    string(SUBSTRING ${_ko} 3 -1 _q)
    list(APPEND extra_defs GEMV_KSL=${_q} GEMV_KSL_ORDER=1 GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  endif()
  if(ARGN STREQUAL "TP")
    set(suffix _TP)
    list(APPEND extra_defs GEMV_TP_SEND=1)
    if(M GREATER 8)   # the 16-row verify list's own landing (16 rows)
      list(APPEND extra_defs TP_MROWS=16)
    endif()
  # on Qwen3.8 tp: an optional TF builds it with the folded crossing's tp_send as its tail (TP_FOLD_SEND), _TF.
  elseif(ARGN STREQUAL "TF")
    set(suffix _TF)
    list(APPEND extra_defs TP_FOLD_SEND=1 TP_FOLD_G=20)
  endif()
  add_ocloc_kernel(gemv_M${M}_K${K}_N${N}_S${S}_L${L}${suffix} SOURCE ${GEMV_CL}
                   DEFINES M=${M} K=${K} N=${N} S=${S} LAYOUT=${L} ${extra_defs})
endfunction()
# Muse Glimmer 1.5's M = 1 linears (gemv.cl's GEMV_FQ4: the release's scale and offset made into each bf16 weight in
# registers; loader/muse15_layout.h): q|k|v|g, o_proj, gate|up, down and lm_head, each at every split S of 1, 2, 4, 8
# that divides K / 64, plus the winning tuned variants per shape (GEMV_BLOCK2D=8, GEMV_AHEAD=2/4, GEMV_NCOL=2 on wide
# N: q|k|v|g S2 b2da4 56.6 us / 528 GB/s, o_proj S4 b2da2 26.1 us / 538 GB/s, gate|up S1 nc2a2 242.6 us / 565 GB/s,
# down S4 b2da2 121.9 us / 562 GB/s, lm_head S4 nc2a2 1266.7 us / 547 GB/s; bitwise gemv_fq4 in muse_gemv_test).
set(B70_MUSE_GEMV_SHAPES 6656:8704 4096:6656 6656:39936 19968:6656 6656:202048)
set(B70_MUSE_GEMV_KERNELS)
foreach(_shape IN LISTS B70_MUSE_GEMV_SHAPES)
  string(REPLACE ":" ";" _kn ${_shape})
  list(GET _kn 0 _k)
  list(GET _kn 1 _n)
  math(EXPR _g "${_k} / 64")
  foreach(_s 1 2 4 8)
    math(EXPR _r "${_g} % ${_s}")
    if(_r EQUAL 0)
      math(EXPR _gp "${_g} / ${_s}")
      set(_extra GEMV_BLOCK2D=8)
      math(EXPR _a2 "${_gp} % 2")
      math(EXPR _a4 "${_gp} % 4")
      if(_k EQUAL 6656 AND _n EQUAL 8704 AND _s EQUAL 2)
        list(APPEND _extra GEMV_AHEAD=4)
      elseif(_a2 EQUAL 0)
        list(APPEND _extra GEMV_AHEAD=2)
      endif()
      add_ocloc_kernel(gemv_fq4_M1_K${_k}_N${_n}_S${_s} SOURCE ${GEMV_CL}
                       DEFINES M=1 K=${_k} N=${_n} S=${_s} LAYOUT=0 GEMV_FQ4=1 FQ4_SIGNED=1 GEMV_XBCAST=1 ${_extra})
      list(APPEND B70_MUSE_GEMV_KERNELS kernel_gemv_fq4_M1_K${_k}_N${_n}_S${_s})
      if((_k EQUAL 6656 AND _n EQUAL 39936 AND _s EQUAL 1) OR (_k EQUAL 6656 AND _n EQUAL 202048 AND _s EQUAL 4))
        add_ocloc_kernel(gemv_fq4_nc2_M1_K${_k}_N${_n}_S${_s} SOURCE ${GEMV_CL}
                         DEFINES M=1 K=${_k} N=${_n} S=${_s} LAYOUT=0 GEMV_FQ4=1 FQ4_SIGNED=1 GEMV_XBCAST=1
                                 GEMV_BLOCK2D=8 GEMV_AHEAD=2 GEMV_NCOL=2)
        list(APPEND B70_MUSE_GEMV_KERNELS kernel_gemv_fq4_nc2_M1_K${_k}_N${_n}_S${_s})
      endif()
    endif()
  endforeach()
endforeach()
set(B70_MUSE_GEMV_KERNELS ${B70_MUSE_GEMV_KERNELS} PARENT_SCOPE)
# Probe matrix: the five int4 shapes the 27B runs after load-time
# fusion, both layouts, S in {1,2,4,8,16}. All S divide K/64 (96, 80 and 272).
foreach(L 0 1)
  foreach(S 1 2 4 8 16)
    add_gemv_variant(1 6144 5120  ${S} ${L})
    add_gemv_variant(1 5120 14336 ${S} ${L})
    add_gemv_variant(1 5120 16384 ${S} ${L})
    add_gemv_variant(1 5120 34816 ${S} ${L})
    add_gemv_variant(1 17408 5120 ${S} ${L})
  endforeach()
endforeach()
add_gemv_variant(2 6144 5120 1 0)   # the M loop must compile at M=2
# Test-only arithmetic/load control for tuned out/o_proj cell. It is
# never loaded by capture and therefore does not affect the runtime module
# count; gemv_test compares all 16 signed nibbles against it bit-for-bit.
add_ocloc_kernel(gemv_control_M1_K6144_N5120_S4_L0 SOURCE ${GEMV_CL}
                 DEFINES M=1 K=6144 N=5120 S=4 LAYOUT=0 GEMV_BLOCK2D=0 GEMV_DEQ_SHIFT=0)
# The sixth int4 shape, and the only one that is not per-layer: `lm_head` at
# 5120x248320, when the checkpoint ships it packed. Exactly one
# variant is built because exactly one is bindable: layout 1 is the fastest at large N, and S must be 1 for
# the capture to write straight into `logits` (model/qwen35.h argues both).
add_gemv_variant(1 5120 248320 1 1)  # lm_head int4: 3880 work-groups, device full
# probe_gemv --tiles' cells, never bound by the engine - the production layout-1 cells (qkv||z, the int4
# head) with the tiles k-group-major (GEMV_KMAJOR), alone and with two k-groups in flight. `_KM` / `_KM_A2`.
add_ocloc_kernel(gemv_M1_K5120_N16384_S1_L1_KM SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=16384 S=1 LAYOUT=1 GEMV_KMAJOR=1)
add_ocloc_kernel(gemv_M1_K5120_N16384_S1_L1_KM_A2 SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=16384 S=1 LAYOUT=1 GEMV_KMAJOR=1 GEMV_AHEAD=2)
add_ocloc_kernel(gemv_M1_K5120_N248320_S1_L1_KM SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=248320 S=1 LAYOUT=1 GEMV_DEQ_SHIFT=1 GEMV_KMAJOR=1)
add_ocloc_kernel(gemv_M1_K5120_N248320_S1_L1_KM_A2 SOURCE ${GEMV_CL}
                 DEFINES M=1 K=5120 N=248320 S=1 LAYOUT=1 GEMV_DEQ_SHIFT=1 GEMV_KMAJOR=1 GEMV_AHEAD=2)

set(GEMV_BF16_CL ${CMAKE_CURRENT_SOURCE_DIR}/gemv_bf16.cl)
# `C` and `S` are the kernel's COLS_PER_WG (output columns per work-group) and
# KSPLIT (subgroups splitting one tile's K, merged in SLM). Both are suppressed
# from the name AND from the command line at their defaults, exactly as
# `kernels::gemv_bf16_variant` suppresses them from the name -- so the two
# cannot drift. Further arguments are extra defines (BF16_DPAS=1: the dots on
# the DPAS, 8 rows an operand at every M - a verify row's sums the one-row build's; gemv_bf16.cl).
function(add_gemv_bf16_variant M K N C S)
  set(name gemv_bf16_M${M}_K${K}_N${N})
  set(defs M=${M} K=${K} N=${N})
  if(NOT C EQUAL 64)
    set(name ${name}_C${C})
    list(APPEND defs COLS_PER_WG=${C})
  endif()
  if(NOT S EQUAL 1)
    set(name ${name}_S${S})
    list(APPEND defs KSPLIT=${S})
  endif()
  add_ocloc_kernel(${name} SOURCE ${GEMV_BF16_CL} DEFINES ${defs} ${ARGN})
endfunction()
# The Qwen4 family's 16-row lists' bf16 GEMV at {K, N} (kernels::gemv_bf16_tiling's {C, S}) as ROWG groups of G rows on
# the scalar chain, every row bitwise the 16-row build's: G so a launch holds about 64 work-groups - 2 rows at <= 8
# column work-groups, 4 at <= 20, else 8 (kernels::qwen4exp::bf16_rowg_rows). Its name (`_RGS`: the
# scalar chain's; the `_RG` builds are on the DPAS) into OUT.
function(add_gemv_bf16_rowg K N OUT)
  math(EXPR _wgs "${N} / 64")
  if(_wgs GREATER_EQUAL 32)
    set(_t "")
    set(_d "")
  else()
    math(EXPR _wgs "${N} / 16")
    set(_t _C16_S16)
    set(_d COLS_PER_WG=16 KSPLIT=16)
  endif()
  if(_wgs LESS_EQUAL 8)
    set(G 2)
  elseif(_wgs LESS_EQUAL 20)
    set(G 4)
  else()
    set(G 8)
  endif()
  set(name gemv_bf16_M${G}_K${K}_N${N}${_t}_RGS)
  if(NOT TARGET kernel_${name})
    add_ocloc_kernel(${name} SOURCE ${GEMV_BF16_CL} DEFINES M=${G} K=${K} N=${N} ${_d} ROWG=1)
  endif()
  set(${OUT} ${name} PARENT_SCOPE)
endfunction()
add_gemv_bf16_variant(1 5120 248320 64 1)  # lm_head: 3880 work-groups, device full
add_gemv_bf16_variant(1 5120 128 64 1)     # a‖b (zero-padded 96 -> 128), 64 columns a work-group
# the int8 lm_head (W8A16, quantised at load; gemv_i8w.cl). gemv_bf16's
# lm_head tiling, fixed in the source; M is the whole variant space (M = 2..4 below).
set(GEMV_I8W_CL ${CMAKE_CURRENT_SOURCE_DIR}/gemv_i8w.cl)
# the int8 output heads' tiles in k-major order. ONE switch for the loader and every reader:
# loader::kInt8HeadKMajor and loader::kInt8HeadWidths (src/loader/lm_head_int8.h), read here, so a build reading a
# tensor of a head width gets GEMV_KMAJOR=1 exactly when the loader writes that tensor k-major (gemv_i8w,
# gemm_sm_i8w, df_rerank; every other int8 tiled tensor stays n-major). Global properties: tools/probe calls
# add_gemm_sm_variant from its own directory scope.
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../loader/lm_head_int8.h _i8_km_line
     REGEX "^inline constexpr bool kInt8HeadKMajor = (true|false);")
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../loader/lm_head_int8.h _i8_widths_line
     REGEX "^inline constexpr uint32_t kInt8HeadWidths\\[\\] = {[0-9, ]+};")
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../loader/lm_head_int8.h _i8_block_line
     REGEX "^inline constexpr uint32_t kInt8HeadKBlock = [0-9]+;")
if(NOT _i8_km_line OR NOT _i8_widths_line OR NOT _i8_block_line)
  message(FATAL_ERROR
          "src/loader/lm_head_int8.h: kInt8HeadKMajor / kInt8HeadWidths / kInt8HeadKBlock not found")
endif()
string(REGEX REPLACE "^.*= {" "" _i8_widths "${_i8_widths_line}")   # past "uint32_t"
string(REGEX MATCHALL "[0-9]+" _i8_widths "${_i8_widths}")
string(REGEX REPLACE "^.*= ([0-9]+).*$" "\\1" _i8_block "${_i8_block_line}")
if(_i8_km_line MATCHES "true")
  set_property(GLOBAL PROPERTY B70_I8_KMAJOR_WIDTHS ${_i8_widths})
  set_property(GLOBAL PROPERTY B70_I8_KMAJOR_BLOCK ${_i8_block})
endif()
# i8_order_defs(N OUT): GEMV_KMAJOR=1 GEMV_KMAJOR_B=<kInt8HeadKBlock> when the loader writes an int8 tensor of width N
# k-major, else nothing.
function(i8_order_defs N OUT)
  get_property(widths GLOBAL PROPERTY B70_I8_KMAJOR_WIDTHS)
  get_property(block GLOBAL PROPERTY B70_I8_KMAJOR_BLOCK)
  if(N IN_LIST widths)
    set(${OUT} GEMV_KMAJOR=1 GEMV_KMAJOR_B=${block} PARENT_SCOPE)
  else()
    set(${OUT} "" PARENT_SCOPE)
  endif()
endfunction()
# Extra arguments are further defines of the one variant (Inkling's reads ahead below).
function(add_gemv_i8w_variant M K N)
  i8_order_defs(${N} km)
  add_ocloc_kernel(gemv_i8w_M${M}_K${K}_N${N} SOURCE ${GEMV_I8W_CL} DEFINES M=${M} K=${K} N=${N} ${km} ${ARGN})
endfunction()
add_gemv_i8w_variant(1 5120 248320)
# probe_gemv --tiles' head cells, never bound by the engine: steps k-major (_KM), with four reads in flight
# (_KM_A4), and four in flight in the n-major order (_A4) to tell the two apart. The same three for gemv_bf16's head.
foreach(v "KM;GEMV_KMAJOR=1" "KM_A4;GEMV_KMAJOR=1;GEMV_AHEAD=4" "A4;GEMV_AHEAD=4")
  list(GET v 0 tag)
  list(SUBLIST v 1 -1 defs)
  add_ocloc_kernel(gemv_i8w_M1_K5120_N248320_${tag} SOURCE ${GEMV_I8W_CL} DEFINES M=1 K=5120 N=248320 ${defs})
  add_ocloc_kernel(gemv_bf16_M1_K5120_N248320_${tag} SOURCE ${GEMV_BF16_CL} DEFINES M=1 K=5120 N=248320 ${defs})
endforeach()
# a‖b as the runtime binds it (kernels::gemv_bf16_tiling): 8 work-groups of 16 K-slice subgroups = 128 threads, so the
# launch fills enough of the card to read its 1.31 MB in about 5 us. The `{64, 1}` build above is its reference --
# gemv_bf16_test runs both over one set of inputs and holds their outputs to the
# reference tolerance, which is the bar a reordered sum gets. On the DPAS like its verify-row twins (M = 2..8 below).
add_gemv_bf16_variant(1 5120 128 16 16 BF16_DPAS=1)

# The between-GEMV kernels: three entry points in one file (prep.cl), so each
# binary carries all three and the runtime loads the one it asked for. Only
# prep_res_norm has a shape to vary; the other two bake the model's dimensions.
#
# `-cl-fp32-correctly-rounded-divide-sqrt` is the project-wide default in cmake/ocloc.cmake -- prep's references are
# compared bit-exactly, and OpenCL's default 2.5 ulp on `/` and `sqrt` breaks
# that (docs/12-kernels.md, "Rounding discipline").
set(PREP_CL ${CMAKE_CURRENT_SOURCE_DIR}/prep.cl)
function(add_prep_res_norm M K SP)
  add_ocloc_kernel(prep_res_norm_M${M}_K${K}_SP${SP} SOURCE ${PREP_CL}
                   DEFINES M=${M} K=${K} S_PREV=${SP})
endfunction()
add_prep_res_norm(1 5120 0)    # first norm of a layer: no mixer partials to fold in
add_prep_res_norm(1 5120 4)    # after out_proj / o_proj / down (S = 4)

# The two-stage split of prep_res_norm. The runtime binds
# THIS pair at all 129 sites; the single-WG `prep_res_norm` above stays compiled
# and stays run by prep_test, which grades the pair against it (`resid`
# bit-identical, `x` to the ulp bar for the reordered Sigma). That is the same
# arrangement the bf16 GEMV retiling left behind for `gemv_bf16`'s two tilings.
#
# G is in the NAME on both sides: stage A's FOLD_G is how many fp32 partial
# sums-of-squares it writes and stage B's NORM_G is how many it folds, so a host
# that pairs mismatched grids names a binary that does not exist and throws at
# capture instead of reducing the wrong number of slices. `W` is stage B's own
# work-group count, and W=1 is the plan's literal single-work-group finish, kept
# compiled as the measurement control for W=20.
function(add_prep_res_fold M K SP G)
  add_ocloc_kernel(prep_res_fold_M${M}_K${K}_SP${SP}_G${G} SOURCE ${PREP_CL}
                   DEFINES M=${M} K=${K} S_PREV=${SP} FOLD_G=${G})
endfunction()
function(add_prep_norm_finish M K G W)
  add_ocloc_kernel(prep_norm_finish_M${M}_K${K}_G${G}_W${W} SOURCE ${PREP_CL}
                   DEFINES M=${M} K=${K} NORM_G=${G} NORM_WGS=${W})
endfunction()
# G = 20 at K = 5120 is one element per lane in a 256-lane work-group, which is
# 320 subgroups against the single-WG kernel's 16.
add_prep_res_fold(1 5120 0 20)
add_prep_res_fold(1 5120 4 20)     # production mixer/down split
add_prep_res_fold(1 5120 16 20)
# Test-only: prefill path folds ONE slice, and
# tests/prefill/pf_prep_test.cc grades `pf_res_fold` bit-identical to a decode
# binary at M = 1. That control has to exist at S_PREV = 1, which no decode site
# binds; capture.cc names none.
add_prep_res_fold(1 5120 1 20)
add_prep_res_fold(2 5120 16 20)    # the M loop must compile at M=2
add_prep_norm_finish(1 5120 20 20)
add_prep_norm_finish(1 5120 20 1)  # the single-work-group finish
add_prep_norm_finish(2 5120 20 20)
add_ocloc_kernel(prep_silu_mul_M1 SOURCE ${PREP_CL} DEFINES M=1)
add_ocloc_kernel(prep_gated_head_M1 SOURCE ${PREP_CL} DEFINES M=1)

# The control block (runtime::Control, src/runtime/control.h) seen as a flat
# `uint` array - the kernels that touch it index it with these. This ONE line is
# where the device side's field indices live: no `.cl` file spells a number.
# The host mirror is `kernels::ctrl_index` (src/kernels/kernels.h), which
# argmax_test static_asserts against `offsetof(runtime::Control, …)`; that the
# numbers below match is proved end to end by argmax_test / embed_gather_test,
# whose every assertion reads or writes a *named struct field*.
set(CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18)
# Qwen4's M-RoPE (src/kernels/mrope.h; a shape set built with MR below): the section ends over the 32 rotary frequencies
# (mrope_section [11, 11, 10]: h at i % 3 == 1 below 33, w at i % 3 == 2 below 30), the indexer's block, and
# runtime::Control::rope_shift's word (the decode forms' shift; control.h's static_assert on offsetof(Control,
# rope_shift) holds it at 192). MROPE_DECODE_DEFINES: the decode, verify and wide forms; MROPE_ROWS_DEFINES: the prompt
# pass's, which read each row's positions from a last argument.
set(MROPE_DECODE_DEFINES MROPE=1 CTRL_SHIFT=192 MROPE_H_END=33 MROPE_W_END=30 MROPE_BLK=4)
set(MROPE_ROWS_DEFINES MROPE=1 MROPE_ROWS=1 MROPE_H_END=33 MROPE_W_END=30 MROPE_BLK=4)
# BROW_SHIFT: the row table's shift word (runtime::BatchRow::shift; kernels::batch_row::kShift), what the `_ROWS` builds with
# MROPE rope each row at beside its position.
set(MROPE_BROW_DEFINES BROW_SHIFT=7)
# add_mr_twin(NAME MR_NAME ROWS_FORM): the M-RoPE build of kernel NAME, named MR_NAME, from NAME's command line (as
# add_ocloc_kernel recorded it) plus the MROPE defines of the form it is: ROWS_FORM 0 the decode, verify and wide builds
# (MROPE_DECODE_DEFINES, and with `_ROWS` the row table's shift word), 1 the prompt pass's (MROPE_ROWS_DEFINES). A twin
# another block builds (q4_set_kernel's, the same command line) is that block's. Where NAME is a row of a kernel table
# (b70_variant) the twin is a row of it too: an engine binds NAME without a vision tower and MR_NAME with one.
function(add_mr_twin NAME MR_NAME ROWS_FORM)
  if(NOT TARGET kernel_${MR_NAME})
    get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
    if(NOT _a)
      message(FATAL_ERROR "add_mr_twin(${NAME}): no add_ocloc_kernel line builds it")
    endif()
    cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS" ${_a})
    if(ROWS_FORM)
      set(_d ${MROPE_ROWS_DEFINES})
    else()
      set(_d ${MROPE_DECODE_DEFINES})
      if(NAME MATCHES "_ROWS")
        list(APPEND _d ${MROPE_BROW_DEFINES})
      endif()
    endif()
    add_ocloc_kernel(${MR_NAME} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} ${_d}
                     DEPENDS ${P_DEPENDS} ${B70_KERNEL_SRC_DIR}/mrope.h OPTIONS ${P_OPTIONS})
  endif()
  get_property(_t GLOBAL PROPERTY B70_VARIANT_TABLE_OF_${NAME})
  get_property(_tm GLOBAL PROPERTY B70_VARIANT_TABLE_OF_${MR_NAME})
  if(_t AND NOT _tm)
    b70_variant(${_t} NAME ${MR_NAME})
  endif()
endfunction()
# Inkling's row steps (several requests): the row table's words (runtime::BatchRow) its kernels read - BROW_ACC a run's
# accepted rows at its commit (BatchRow::pad[0]).
set(INK_BROW_DEFINES BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SLOT=4 BROW_ACC=6)

# gdn_step: the GDN decode step (conv1d update + SiLU, l2norm, gated delta-rule
# recurrence) - 48 of the model's 64 layers. `M` is its whole variant space:
# every other dimension is the model's and is baked into the source.
#
# NEGA_OFF / DTBIAS_OFF are the layer's GDN small-block offsets **in floats**,
# i.e. loader/small_layout.h's kGdnOffNegA (163840 B) and kGdnOffDtBias
# (164032 B) divided by 4. The kernel takes the block base as a `const float*`
# and indexes with these, so the byte offsets stay in the one header that owns
# them; small_layout.h's static_asserts are what keeps this line honest.
set(GDN_DEFINES ${CTRL_DEFINES} NEGA_OFF=40960 DTBIAS_OFF=41008)
set(GDN_CL ${CMAKE_CURRENT_SOURCE_DIR}/gdn_step.cl)
add_ocloc_kernel(gdn_step_M1 SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=1)
# the one-row step before GDN_ROW1 (gdn_step.cl; qwen4exp_kernels_test --bench-gdn-row1 flash-next): B70_GDN_ROW1_T0_KERNELS
# lists it and the shape sets' and tp cards' twins
add_ocloc_kernel(gdn_step_M1_T0 SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=1 GDN_ROW1=0)
set_property(GLOBAL APPEND PROPERTY B70_GDN_ROW1_T0_KERNELS kernel_gdn_step_M1_T0)
# M=2 is compiled per (the M loop must compile); it is also RUN by
# gdn_step_test, as the only cover for the conv window's intra-step path.
add_ocloc_kernel(gdn_step_M2 SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=2)

# embed_gather and argmax are pure compare-and-copy: no divide, no sqrt, no
# rounding, so the project-wide correctly-rounded flag changes nothing in
# their code -- which is what keeps the flag safe as a default.
add_ocloc_kernel(embed_gather_M1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                 DEFINES ${CTRL_DEFINES} M=1 HIDDEN=5120 VOCAB=248320)

# VOCAB_USED = model::Qwen35::kVocabUsed: `lm_head` has 248320 rows because the
# tiling wants a round number, but only the first 248077 are real tokens.
set(ARGMAX_DEFINES ${CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077)
set(ARGMAX_CL ${CMAKE_CURRENT_SOURCE_DIR}/argmax.cl)
add_ocloc_kernel(argmax_stage1_M1 SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES} M=1)
# Stage 2 has no shape to vary: it loops m < ctrl.n_active internally, so its
# binary name is the entry-point name (both entry points are in both binaries).
add_ocloc_kernel(argmax_stage2 SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES})

# attn: the decode-attention trio (attn_prep / attn_decode / attn_reduce) - the
# 16 full-attention layers. Three entry points in one file, so each binary
# carries all three and the runtime loads the one it asked for (prep.cl's
# pattern). Two things vary:
#
#   * `M`, as everywhere - the tokens in flight;
#   * `MAXLEN`, which `attn_decode` and `attn_reduce` need because
#     `attn_part` is strided `[24][MAXLEN/ATTN_BLOCK][M][258]` (the *grid* comes
#     from `buffers.max_len` at capture, but the stride has to be a compile-time
#     constant). `attn_prep` touches no `max_len`-shaped array - it indexes the
#     KV caches by absolute position - so its variants carry no `L`.
#
# ATTN_BLOCK - KV positions per `attn_decode` work-group - is the third, and it
# is here rather than as a literal in attn.cl because the HOST has to know it
# too: `runtime::DecodeBuffers::kAttnBlock` sizes `attn_part` and sets
# `attn_decode`'s grid, and nothing can check the two against each other. So it
# goes in the NAME on both sides (`attn_decode_M1_L16384_B64`,
# `kernels::attn_decode_variant`) exactly as `prep_res_fold`'s `G` does above:
# a host that disagrees names a binary that does not exist and throws at
# capture, instead of striding `attn_part` at one size while the kernel writes
# it at another. `attn_prep` does not block, so it carries no `B` either.
#
# 64 positions a block: a smaller block shortens a work-group's serial walk, but doubles `attn_part` and
# `attn_reduce`'s merge steps each time it halves, which takes back the gain below 64.
#
# Both compiled lengths use it; there is no mixed-block build, because
# `kAttnBlock` is one number for the whole engine.
#
# `CACHE INTERNAL` (which implies FORCE, so editing the line still takes effect
# on the next configure) rather than a plain `set`: tests/CMakeLists.txt is a
# SIBLING directory scope and would not otherwise see it, and it must, because
# attn_test's `add_dependencies` names the very binaries this number names.
#
# **This is one of THREE homes for the number** -- here,
# `runtime::DecodeBuffers::kAttnBlock` (src/runtime/buffers.h) and
# `attn_ref::kBlock` (tests/kernels/attn_ref.h) -- and nothing checks them
# against each other at compile time. The guard is the missing-binary throw at
# capture, which needs a device and a loaded model to fire, so a CPU-only build
# never sees a disagreement. Same arrangement for FOLD_G / NORM_G above and
# `runtime::DecodeBuffers::kNormGroups`.
set(ATTN_BLOCK 64 CACHE INTERNAL
    "KV positions per attn_decode work-group; must equal runtime::DecodeBuffers::kAttnBlock")
#
# QNORM_OFF / KNORM_OFF are the FA small block's offsets **in floats**, i.e.
# loader/small_layout.h's kFaOffQNorm (0 B) and kFaOffKNorm (1024 B) divided by
# 4. The kernel takes the block base as a `const float*` and indexes with these,
# so the byte offsets stay in the one header that owns them; small_layout.h's
# static_asserts are what keeps this line honest - exactly as GDN_DEFINES does.
# ATTN_BLOCK is in the SHARED define list, not in add_attn_decode/_reduce
# alone, because all three entry points live in one .cl file: `attn_prep`'s
# compile would otherwise trip the `#ifndef ATTN_BLOCK / #error` guard that is
# there to stop a build from silently taking a default. It is inert in that
# binary - `attn_prep` expands neither ATTN_BLOCK nor NBLOCKS nor WAVES, so an
# unused `-D` cannot reach its codegen - which is why `attn_prep` carries no
# `_B` in its name while the two kernels whose behaviour and buffer stride DO
# depend on the value carry it in theirs.
set(ATTN_DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 ATTN_BLOCK=${ATTN_BLOCK})
set(ATTN_CL ${CMAKE_CURRENT_SOURCE_DIR}/attn.cl)
function(add_attn_prep MM)
  add_ocloc_kernel(attn_prep_M${MM} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM})
endfunction()
function(add_attn_decode MM LL)
  add_ocloc_kernel(attn_decode_M${MM}_L${LL}_B${ATTN_BLOCK} SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} MAXLEN=${LL})
endfunction()
function(add_attn_reduce MM LL)
  add_ocloc_kernel(attn_reduce_M${MM}_L${LL}_B${ATTN_BLOCK} SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} MAXLEN=${LL})
endfunction()
# Decode attention v1 (attn_decode / attn_reduce) is bound by no engine: v2 below is the only decode attention.
# These three lengths are test-only: attn_v2_test grades v2 against v1 (L4096 synthetic, L131072 on the real capture)
# and attn_test grades v1 against its host reference (L4096, M = 1 and 2). attn_prep is shared.
add_attn_prep(1)
add_attn_decode(1 131072)  # attn_v2_test part D's reference
add_attn_reduce(1 131072)
add_attn_decode(1 4096)    # attn_test's buffers: 64 blocks, cheap to fill
add_attn_reduce(1 4096)
# M = 2 is compiled per (the M loop must compile); all three are also
# RUN by attn_test, as the only cover for per-m causal masking (a position valid
# for m = 1 and masked for m = 0, both inside one block and across a block edge).
#
add_attn_prep(2)
add_attn_decode(2 4096)
add_attn_reduce(2 4096)

# decode attention v2 (attn_v2.cl), M = 1..4, one binary per M
# holding attn_decode_v2 + attn_reduce_v2. No MAXLEN (the grid is (4, TGT) and the
# partials [24][TGT][M][258] at every max_len); TGT is the host's
# runtime::DecodeScratch::kAttnV2Blocks and is in the name (`_T32`), as ATTN_BLOCK is.
set(ATTN_V2_TGT 32 CACHE INTERNAL
    "work-groups per kv head of attn_decode_v2; must equal runtime::DecodeScratch::kAttnV2Blocks")
# v2 runs attn.cl's `exp` and 1/16 scale. EXP2=0 is on the command lines, inert.
set(ATTN_V2_EXP2 0)
# the positions a KV page of the sequence slots holds (the _PG<page> twins, below and in prefill/).
set(KV_PAGE 2048 CACHE INTERNAL "positions a KV page holds; must equal runtime::kKvPage and kernels::kKvPage")
# the key blocks a row of a several-request server's attention, in every list (runtime/verify_attn.h, kPoolAttnBlocks)
set(POOL_ATTN_TGT 8 CACHE INTERNAL "key blocks of the sequence slots' attention; must equal runtime::kPoolAttnBlocks")
foreach(MM 1 2 3 4)
  add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2})
endforeach()

# MTP speculative decoding. ON by default - it only ADDS binaries
# (the M = 2..4 verify lists at max_len 16384, the per-row GDN slot variants, the MTP
# head's own); every existing binary's command line is unchanged, and an engine without
# `--spec mtp` binds none of them.
option(B70_MTP "build the MTP verify / draft variants" ON)
if(B70_MTP)
  foreach(MM 2 3 4)
    add_gemv_variant(${MM} 5120 16384 1 1)     # qkv||z
    add_gemv_variant(${MM} 6144 5120 4 0)      # out_proj, o_proj
    add_gemv_variant(${MM} 5120 34816 8 0)     # gate||up
    add_gemv_variant(${MM} 17408 5120 4 0)     # down
    add_gemv_variant(${MM} 5120 14336 2 0)     # qkv
    add_gemv_bf16_variant(${MM} 5120 248320 64 1)  # lm_head (bf16)
    add_gemv_i8w_variant(${MM} 5120 248320)        # lm_head (int8)
    add_gemv_bf16_variant(${MM} 5120 128 16 16 BF16_DPAS=1)    # a||b
    add_prep_res_fold(${MM} 5120 0 20)
    add_prep_res_fold(${MM} 5120 4 20)
    add_ocloc_kernel(prep_silu_mul_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_ocloc_kernel(prep_gated_head_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_ocloc_kernel(embed_gather_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=5120 VOCAB=248320)
    add_ocloc_kernel(argmax_stage1_M${MM} SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES} M=${MM})
    if(NOT MM EQUAL 2)   # the M = 2 ones already exist above
      add_prep_norm_finish(${MM} 5120 20 20)
      add_ocloc_kernel(gdn_step_M${MM} SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} M=${MM})
      add_attn_prep(${MM})
    endif()
  endforeach()
  # The MTP head's own linears at M = 1, bf16 (draft-step cost, timed in
  # isolation by probe_verify_m): fc, q||k||v, o, gate||up, down. All N >= 2048,
  # so the default {64, 1} tiling (kernels::gemv_bf16_tiling). fc and q||k||v on the DPAS, as their KV-fill rows.
  add_gemv_bf16_variant(1 10240 5120 64 1 BF16_DPAS=1)
  add_gemv_bf16_variant(1 5120 14336 64 1 BF16_DPAS=1)
  add_gemv_bf16_variant(1 6144 5120 64 1)
  add_gemv_bf16_variant(1 5120 34816 64 1)
  add_gemv_bf16_variant(1 17408 5120 64 1)
endif()

# what the MTP lists bind beyond the M = 2..4 decode list above.
#   gdn_step_slots_M<M>   gdn_step with SPEC_SLOTS: the state after row m into slot
#                         (live + m) % 4 (gdn_step.cl), M = 1..4. SPEC_SLOT_STRIDE is one
#                         slot of MtpBuffers::gdn_spec in floats, 48 x 48 x 128 x 128.
#   the head (draft at M = 1, the verify list's KV fill at M = 1..4): fc and q||k||v at
#   every M; the two pre-fc norms into one [M][10240] row (X_STRIDE); the fold that starts
#   the head's residual at fc's output (ZERO_RESID); attn_prep over an S = 1 bf16 qkv;
#   and, at M = 1 only, the draft's o / gate||up (SILU_S = 1) / down.
if(B70_MTP)
  set(GDN_SLOT_DEFINES ${GDN_DEFINES} SPEC_SLOTS=1 CTRL_LIVE=19 SPEC_SLOT_STRIDE=37748736)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(gdn_step_slots_M${MM} SOURCE ${GDN_CL} DEFINES ${GDN_SLOT_DEFINES} M=${MM})
    if(NOT MM EQUAL 1)
      add_gemv_bf16_variant(${MM} 10240 5120 64 1 BF16_DPAS=1)   # fc
      add_gemv_bf16_variant(${MM} 5120 14336 64 1 BF16_DPAS=1)   # q||k||v
    endif()
    # the head's two pre-fc norms, one fold and one finish over both sources
    add_ocloc_kernel(prep_res_fold_M${MM}_K5120_SP0_G20_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=0 FOLD_G=20 PRE_FC_PAIR=1)
    add_ocloc_kernel(prep_norm_finish_M${MM}_K5120_G20_W20_X10240_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240 PRE_FC_PAIR=1)
    add_ocloc_kernel(prep_res_fold_M${MM}_K5120_SP1_G20_Z SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
    add_ocloc_kernel(attn_prep_M${MM}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1)
  endforeach()
  add_ocloc_kernel(prep_silu_mul_M1_S1 SOURCE ${PREP_CL} DEFINES M=1 SILU_S=1)

  # the draft's probability (draft_prob.cl, both stages in one binary) after the draft list's argmax -
  # draft_prob_N<row length>_U<real ids> (kernels::draft_prob_variant): the whole head's row here, a TP card's half in
  # the TP block. CTRL_DSTAT = runtime::Control::draft_stat (kernels::ctrl_index::kDraftStat).
  set(DRAFT_PROB_CL ${CMAKE_CURRENT_SOURCE_DIR}/draft_prob.cl)
  add_ocloc_kernel(draft_prob_N248320_U248077 SOURCE ${DRAFT_PROB_CL} DEFINES CTRL_DSTAT=28 VOCAB=248320 VOCAB_USED=248077)
endif()

# ==== the verify cost at M = 5..8 and DFlash's draft cost ==== (begin) ==
# Bound by two probes:
#   tools/probe/probe_mtp_steps <snap> ... <max_m = 8>   Qwen3.8's verify list at M = 5..8
#       (runtime::build_verify over an 8-slot MtpBuffers the probe allocates), int8 lm_head, bf16 KV, attention v2.
#   tools/probe/probe_draft_cost                          DFlash2's drafter linears at M = 8
#       rows, int8 / bf16 / int4 g64, random weights of the checkpoint's shapes, and the
#       int8 head's K = 7 rows.
# gdn_step.cl takes N_SLOTS (`_N8` here: the state after row m into slot (live + m) % 8, SPEC_SLOT_STRIDE one
# gdn_state) and attn_v2.cl M <= 8.
# The int4 GEMV cells at M = 5..8 take add_gemv_variant's per-shape cells (the
# M loop is independent of the load geometry); attention v2 at M = 8 holds 48 (q head,
# row) pairs per lane and may spill.
option(B70_VERIFY_M8 "build the M = 5..8 verify and DFlash draft-cost probe variants" ON)
if(B70_VERIFY_M8 AND B70_MTP)
  set(VM8_SLOT_DEFINES ${GDN_DEFINES} SPEC_SLOTS=1 CTRL_LIVE=19 SPEC_SLOT_STRIDE=37748736 N_SLOTS=8)
  # M = 16: wide list (its own ids, argmax and attention in its block below) shares the rest.
  foreach(MM 5 6 7 8 16)
    if(MM LESS 16)
      # the decode list at M rows (B70_MTP's M = 2..4 block's rows, int8 lm_head only)
      add_gemv_variant(${MM} 5120 16384 1 1)     # qkv||z
      add_gemv_variant(${MM} 6144 5120 4 0)      # out_proj, o_proj
      add_gemv_variant(${MM} 5120 34816 8 0)     # gate||up (and the drafter's, M = 8)
      add_gemv_variant(${MM} 17408 5120 4 0)     # down (and the drafter's, M = 8)
      add_gemv_variant(${MM} 5120 14336 2 0)     # qkv
      add_gemv_i8w_variant(${MM} 5120 248320)    # lm_head (int8; at M = 7 also the draft head)
      add_ocloc_kernel(embed_gather_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=5120 VOCAB=248320)
      add_ocloc_kernel(argmax_stage1_M${MM} SOURCE ${ARGMAX_CL} DEFINES ${ARGMAX_DEFINES} M=${MM})
      # the verify list's own 8-slot gdn_step
      add_ocloc_kernel(gdn_step_slots_M${MM}_N8 SOURCE ${GDN_CL} DEFINES ${VM8_SLOT_DEFINES} M=${MM})
    endif()
    # the DPAS takes up to 8 rows: the 16-row builds keep the scalar chain (the 16-row lists bind ROWG's 8-row groups)
    if(MM LESS 16)
      set(_dpas BF16_DPAS=1)
    else()
      set(_dpas "")
    endif()
    add_gemv_bf16_variant(${MM} 5120 128 16 16 ${_dpas})    # a||b
    add_prep_res_fold(${MM} 5120 0 20)
    add_prep_res_fold(${MM} 5120 4 20)
    add_prep_norm_finish(${MM} 5120 20 20)
    add_ocloc_kernel(prep_silu_mul_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_ocloc_kernel(prep_gated_head_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_attn_prep(${MM})
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2})
    # the MTP head's KV fill of M rows
    add_gemv_bf16_variant(${MM} 10240 5120 64 1 ${_dpas})   # fc
    add_gemv_bf16_variant(${MM} 5120 14336 64 1 ${_dpas})   # q||k||v
    # the head's two pre-fc norms, one fold and one finish over both sources
    add_ocloc_kernel(prep_res_fold_M${MM}_K5120_SP0_G20_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=0 FOLD_G=20 PRE_FC_PAIR=1)
    add_ocloc_kernel(prep_norm_finish_M${MM}_K5120_G20_W20_X10240_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240 PRE_FC_PAIR=1)
    add_ocloc_kernel(prep_res_fold_M${MM}_K5120_SP1_G20_Z SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
    add_ocloc_kernel(attn_prep_M${MM}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1)
  endforeach()
  # DFlash2's drafter (z-lab/Qwen3.8-27B-DFlash2's config / safetensors header: 5 layers,
  # hidden 5120, 32 q / 8 kv heads x 128, intermediate 17408, fc 25600 -> 5120, two
  # 5120 -> 1280 conv kernel projections per layer, the selector's 5120 -> 256) at M = 8
  # rows (the block of 8), in the three formats; the shapes are probe_draft_cost's table
  # (tools/probe/draft_cost_shapes.h). int4 {S, layout}: gate||up and down are Qwen3.8's
  # production cells (built above at M = 8).
  foreach(KN "5120 6144" "4096 5120" "5120 34816" "17408 5120" "5120 1280" "5120 2048"
             "25600 5120" "5120 256")
    separate_arguments(KN)
    list(GET KN 0 _k)
    list(GET KN 1 _n)
    add_gemv_i8w_variant(8 ${_k} ${_n})
    if(_n LESS 2048)   # kernels::gemv_bf16_tiling: N / 64 < 32 work-groups -> {16, 16}
      add_gemv_bf16_variant(8 ${_k} ${_n} 16 16)
    else()
      add_gemv_bf16_variant(8 ${_k} ${_n} 64 1)
    endif()
  endforeach()
  add_gemv_variant(8 5120 6144 4 0)     # q||k||v        S4 L0
  add_gemv_variant(8 4096 5120 4 0)     # o_proj         S4 L0
  add_gemv_variant(8 5120 1280 16 0)    # conv kernel projections  S16 L0
  add_gemv_variant(8 5120 2048 8 0)     # the commit's k||v of the context rows  S8 L0
  add_gemv_variant(8 25600 5120 8 0)    # fc             S8 L0
  add_gemv_variant(8 5120 256 16 0)     # the selector's hidden projection  S16 L0
endif()
# ==== the verify cost at M = 5..8 and DFlash's draft cost ==== (end) ====

# ==== the DFlash drafter on the card ==== (begin) ====
# No engine binds any of these without a drafter (DFlash's --spec dflash). The draft list and
# the projection list (runtime/dflash/dflash_capture.cc) bind, at z-lab/Qwen3.8-27B-DFlash2's shapes beside Qwen3.8
# (kernels::dflash::kQwen38, src/kernels/dflash_kernels.h):
#   df_prep.cl    df_embed, df_norm, df_conv_prep / df_conv_add, df_add, df_silu_mul, df_qkv_prep, df_ctx_store
#   df_attn.cl    df_attn_part (grid (8 kv heads, 32 blocks of 64 ring offsets)) + df_attn_reduce
#   df_topk.cl    the 16 best head logits per draft row, two stages; ids >= 248077 are masked
#   df_select.cl  DFlash 2's candidate-selector walk (V2), or v1's per-row pick
#   ds_bridge.cl  DSpine's code bridge between layers: ds_bridge_in, ds_codes, ds_message, ds_bridge_out
#   df_proj_wide.cl  the projection at prefill width: df_w_slab_i8 / df_w_slab_bf16, df_w_norm, df_w_ctx_store
# and the reused GEMVs: the drafter's linears at M = 8 (B70_VERIFY_M8's drafter shapes - built there - plus the
# context k||v at N 2048), the target's head at M = 7 rows (int8 from B70_VERIFY_M8; the bf16 head and the compact
# heads at 64k / 128k / bf16 added here). The block reads the ring (the projection's bf16 rows) and its own fp32 K / V.
option(B70_DFLASH "build the DFlash drafter variants" ON)
set(DFLASH_BUILT OFF)
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DFLASH_BUILT ON)
endif()
set(DCTL_DEFINES DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5)
set(DF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dflash)
b70_variant(dflash ROLE prep 5120 32 8 0 NAME df_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048)
b70_variant(dflash ROLE prep 5120 32 8 1 NAME df_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048)
# DSpine's 16-row builds (kQwen38Spine: hidden 5120, code 1024, rank 512, a block of 16 rows) read the anchor and write
# the drafts in the wide control words (Control::wide_cur, the 16-row lists'): the code bridge after every layer (the
# anchor's TSV row from the 248320-row serial table) and the serial refinement walk (df_select's DSPINE build).
set(DS_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
b70_variant(dflash ROLE bridge 5120 512 16 NAME ds_bridge_M16_H5120_C1024_R512_V248320 BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/ds_bridge.cl
                 DEFINES ${DS_CTRL_DEFINES} M=16 H=5120 WG=256 EPS=1e-06f BEPS=1e-06f CODE=1024 RANK=512 VROWS=248320)
b70_variant(dflash ROLE select_dspine 248320 512 16 NAME df_select_dspine_M16_K16_Q16_RK512_V248320 BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} CTRL_CUR8=2 DSPINE=1 V2=0 MAXR=16 TOPK=16 QS=16 RANK=512
                         VROWS=248320)
# The rest of DSpine's 16-row draft list (kernels::dflash::spine_draft_variants): df_prep at its block (no
# convolutions, the 8192-slot ring, the int4 export's FOLD reads), the causal attention over the 8192 ring (the
# H1 / B4 part and reduce); df_rerank at C 16 below.
b70_variant(dflash ROLE prep 5120 32 16 1 NAME df_prep_M16_H5120_I17408_Q32KV8_D128_R8192_V248320_F8Q4R4U8C16H16K8_DS
                 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320
                         INTER=17408 NH=32 NKV=8 HD=128 RING=8192)
b70_variant(dflash ROLE attn_causal 32 8 1 4 NAME df_attn_M16_Q32KV8_D128_R8192_W8192_P64_H1_B4_C BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=64 WGA=128
                         CAUSAL=1 HPW=1 RPW=4)
# its part tiled (df_attn_rows.cl TILE, bitwise the H1 / B4 part, which stays as dflash_head_kernels_test's twin): a
# work-group of 64 lanes over a block's 64 keys and a kv head's 4 q heads x 4 rows, the blocks no row sees written and
# skipped - production (dflash_head_kernels_test --bench-spine-attn)
b70_variant(dflash ROLE attn_causal 32 8 4 4 NAME df_attn_M16_Q32KV8_D128_R8192_W8192_P64_H4_B4_C BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=64 WGA=64
                         CAUSAL=1 HPW=4 RPW=4 TILE=1)
# its part on DPAS (df_attn_dpas.cl at M 16: a work-group a kv head's 4 q heads over 128 ring keys, grid z the row
# block of 8 rows; q and p as three bf16 terms, the sums in another order: a cosine bar against the tiled part,
# dflash_head_kernels_test) with 2D K / V reads at 256 GRF, and its reduce at 128 keys a block (the H1 / B4 build at
# PB 128) - production (dflash_head_kernels_test --bench-spine-attn, part + reduce a layer against the tiled 402 / 728
# us at position 4096 / 32768: PB 64 KS 1 195 / 322, KS 2 205 / 326, KS 4 228 / 370; PB 128 KS 1 117 / 226, KS 2 160 /
# 298; PB 256 KS 1 146 / 289; at PB 128 KS 1 without the 2D reads 131 / 253, at 128 GRF 113 / 236)
b70_variant(dflash ROLE attn_dpas 32 1 0 16 NAME df_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk
                 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the part with both 8-row blocks of a kv head in one work-group (df_attn_dpas.cl RB2: grid (NKV, TGT), WG 128,
# the second block's K / V reads on the first's Xe core), bitwise the grid-z part above - one card binds it
# (kernels::dflash::spine_attn_rb2; dflash_head_kernels_test --bench-spine-rb2); the grid-z part stays as the bench's
# reference and spine_attn's DPAS arm
b70_variant(dflash ROLE attn_dpas_rb2 32 8 NAME df_attn_M16_Q32KV8_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
                 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_dpas_reduce 32 8 NAME df_attn_M16_Q32KV8_D128_R8192_W8192_P128_H1_B4_C BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=8192 WIN=8192 PB=128 WGA=128
                         CAUSAL=1 HPW=1 RPW=4)
# The prompt's staged rows projected at prefill width (DFlashDrafter::project_wide): slabs for pf_gemm, the norm
# and the ring store at any row count.
b70_variant(dflash ROLE proj_wide 5120 8 NAME df_proj_wide_H5120_KV8_D128_R2048 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_proj_wide.cl
                 DEFINES H=5120 WG=256 EPS=1e-06f NKV=8 HD=128 RING=2048)
# DSpine's (kQwen38Spine): the store into its 8192-slot ring (the R2048 build wrote slot pos % 2048 there)
b70_variant(dflash ROLE proj_wide 5120 8 8192 NAME df_proj_wide_H5120_KV8_D128_R8192 BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_proj_wide.cl DEFINES H=5120 WG=256 EPS=1e-06f NKV=8 HD=128 RING=8192)
b70_variant(dflash ROLE attn 8 32 0 0 NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0)
foreach(RPW 1 2 4)
  b70_variant(dflash ROLE attn 8 32 1 ${RPW} NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_H1_B${RPW} BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                           CAUSAL=0 HPW=1 RPW=${RPW})
endforeach()
# df_attn_part on DPAS (df_attn_dpas.cl); its reduce is the _H1_B4 binary's.
b70_variant(dflash ROLE attn_dpas 32 1 NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64)
# the occupancy form: the block's keys split 4 ways a head (KS 2: the 2D-read build below)
b70_variant(dflash NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=4)
# the KS 4 DPAS part at 256 GRF a thread (-cl-intel-256-GRF-per-thread: the same arithmetic, bitwise the
# 128-GRF binary above) - production; and the row-table forms of the batched draft
# (SEQS: up to 4 blocks of rows, each its own slot's ring and position) - the part at KS 1 (fastest at 2 and 4
# blocks), its one-ring twin (tests) and the H1 B4 reduce.
b70_variant(dflash ROLE attn_dpas 32 4 NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4_g256 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the KS 2 part with each key atom's K / V by 2D block reads (BLK2D), 256 GRF - one wave of work-groups
# where KS 4 takes two; KS 2's slice merge in
# another order than KS 4's (cosine 1 - 1e-8), the 2D reads bitwise the per-lane loads.
# attn_dpas_variant's KS 2 at this shape; Inkling's drafter binds it. Without SLMKV: K / V staged in SLM
# (bitwise) is slower at this shape's 4 q heads a KV head.
b70_variant(dflash ROLE attn_dpas 32 2 NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_g256_blk BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=2 BLK2D=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_g256 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_part 8 NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 8 NAME df_attn_M8_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
b70_variant(dflash ROLE topk 248320 248077 NAME df_topk_R7_N248320_U248077 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_topk.cl DEFINES R=7 N=248320 USED=248077 TOPK=16
                 CH=4096 COMPACT=0)
b70_variant(dflash ROLE candidate 248320 248077 64 NAME df_candidate_R7_N248320_U248077_K64 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_candidate.cl
                 DEFINES R=7 N=248320 USED=248077)
i8_order_defs(248320 _rr_km)
b70_variant(dflash ROLE rerank 5120 248077 64 0 NAME df_rerank_R7_K5120_U248077_C64_Q4 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                 DEFINES K=5120 USED=248077 N=248320 ${_rr_km})
# 80 candidates a row - the 2-bit head's default (64: the int4 head's)
b70_variant(dflash ROLE candidate 248320 248077 80 NAME df_candidate_R7_N248320_U248077_K80 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_candidate.cl
                 DEFINES R=7 N=248320 USED=248077 C=80)
b70_variant(dflash ROLE rerank 5120 248077 80 0 NAME df_rerank_R7_K5120_U248077_C80_Q4 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                 DEFINES K=5120 USED=248077 C=80 N=248320 ${_rr_km})
# DSpine: the 16 picks a row rescored on raw x norm_w (the serial walk's base logits; df_rerank alone, no rerank_top)
b70_variant(dflash ROLE rerank 5120 248077 16 0 NAME df_rerank_R15_K5120_U248077_C16_Q4 BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=5120 USED=248077 C=16 N=248320 ${_rr_km})
b70_variant(dflash ROLE select 248320 0 0 8 NAME df_select_M8_K16_Q16_RK256_V248320 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320)
b70_variant(dflash ROLE select 248320 1 0 8 NAME df_select_M8_K16_Q16_RK256_V248320_H16 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320)
# the batched draft's row-table forms (SEQS) of the block-aware kernels - df_prep (embed, the
# convolutions, qkv prep; both forms) and the DFlash 2 selector walk (both forms).
b70_variant(dflash ROLE prep_seqs 8 0 NAME df_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE prep_seqs 8 1 NAME df_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE select_seqs 8 0 NAME df_select_M8_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
b70_variant(dflash ROLE select_seqs 8 1 NAME df_select_M8_K16_Q16_RK256_V248320_H16_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
# the batched draft at four blocks of up to 8 rows (M 32, kernels::dflash::kSeqsRows) for the int4
# drafter with the candidate head - df_prep, the DPAS part (a block's DPAS rows at its row0) and its reduce, the
# selector walk (MAXR the readback's 8, ROWS the table's 32). The candidate select / rerank are row-wise (their R
# is the grid's): the R 7 binaries at 31 rows.
b70_variant(dflash ROLE prep_seqs 32 1 NAME df_prep_M32_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=32 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 32 NAME df_attn_M32_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 32 NAME df_attn_M32_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
b70_variant(dflash ROLE select_seqs 32 1 NAME df_select_M32_K16_Q16_RK256_V248320_H16_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320
                         SEQS=4)
# the same at 16 rows (kernels::dflash::kSeqsRowsHalf): up to four blocks packed into two 8-row DPAS row blocks, a
# block's DPAS rows the 8-row block that holds its row0 (the linears at 16 and the 2-bit head at 15 are kSmallMTuning's)
b70_variant(dflash ROLE prep_seqs 16 1 NAME df_prep_M16_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 16 NAME df_attn_M16_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 16 NAME df_attn_M16_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
b70_variant(dflash ROLE select_seqs 16 1 NAME df_select_M16_K16_Q16_RK256_V248320_H16_SEQS BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 ROWS=16 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320
                         SEQS=4)
# past four requests on one card (two session groups, runtime::dflash::DFlashDrafter): the pass over every request -
# eight blocks in the 32 rows, the DPAS part over eight rings and the selector walk over eight Controls (SEQS 8; the
# prep and the reduce read only the table: the four-block builds) - and the rows projection's store into eight rings
# (df_ctx_store at SEQS 8) at the 8-row list (both forms) and the 32-row one
b70_variant(dflash ROLE attn_seqs_part 32 0 0 8 NAME df_attn_M32_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=8
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE select_seqs 32 1 8 NAME df_select_M32_K16_Q16_RK256_V248320_H16_SEQS8 BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320
                         SEQS=8)
b70_variant(dflash ROLE prep_seqs8 8 0 NAME df_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_SEQS8 BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=8)
foreach(_m 8 32)
  b70_variant(dflash ROLE prep_seqs8 ${_m} 1
                   NAME df_prep_M${_m}_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS8 BUILD_IF DFLASH_BUILT
                   SOURCE ${DF_DIR}/df_prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=${_m} H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                           CTAPS=2 INTER=17408 NH=32 NKV=8 HD=128 RING=2048 SEQS=8)
endforeach()
b70_variant(dflash ROLE select_v1 NAME df_select_v1_M8_K16 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=0)
if(DFLASH_BUILT)
  add_gemv_bf16_variant(7 5120 248320 64 1)           # the full bf16 head at 7 rows
endif()
# ==== the DFlash drafter on the card ==== (end) ====

# ==== DFlash in the decode loop ==== (begin) ====
# No engine binds any of these without a drafter (`--spec dflash`). With a drafter the Engine's
# verify lists (runtime::build_verify_taps) run M = 1..8 rows over 8 GDN state slots, so:
#   gdn_step_slots_M<M>_N8, M = 1..4   the per-row slot build at the rows lists had at 4 slots (B70_VERIFY_M8
#                                      built M = 5..8 at 8)
#   gemv_bf16_M<M>_K5120_N248320       the bf16 lm_head at M = 5, 6, 8 (7 is DFlash's draft head) - `--lm-head bf16`
# Every other binary the lists bind is (M = 1..4) or B70_VERIFY_M8's (M = 5..8).
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(gdn_step_slots_M${MM}_N8 SOURCE ${GDN_CL} DEFINES ${VM8_SLOT_DEFINES} M=${MM})
  endforeach()
  # verify-cost-m8: the one-card verify lists' DEFERRED build (gdn_step.cl): no per-row state, the committed rows
  # replayed by the next launch. CTRL_PEND = Control::gdn_pend; PEND_PAR = one parity of the pending rows, 48 layers x
  # (64 rows x (16 + 48) x 128 bf16 + 64 x 48 x 2 fp32) bytes (kernels::kGdnPendParityBytes; 64 rows for the deep lists, 16 for the wide list).
  # Qwen3.8's shapes only. M = 16: the wide verify list. GDN_COLS 128: a work-item a state column, grid (48, 1) - one
  # wave of the 256-register file its 128 k-rows need (kernels::gdn_defer_cols); _C64 the 64-column build, grid (48, 2),
  # and _BAND the band-tree build before it, bitwise the same (gdn_step_slots_test, its --bench-cols times _C64)
  foreach(MM 1 2 3 4 5 6 7 8 16)
    add_ocloc_kernel(gdn_step_defer_M${MM} SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=${MM} GDN_COLS=128
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  foreach(MM 4 8 16)
    add_ocloc_kernel(gdn_step_defer_M${MM}_C64 SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=${MM} GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # a draft tree in the 16-row list (gdn_step.cl, TREE; CTRL_TREE = Control::tree): the rows in the tree's schedule,
  # the saved states in a ninth argument; _C64 the 64-column twin (gdn_step_slots_test --tree checks both)
  add_ocloc_kernel(gdn_step_defer_M16_TREE SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=16 GDN_COLS=128 TREE=1 CTRL_TREE=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(gdn_step_defer_M16_C64_TREE SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=16 GDN_COLS=64 TREE=1 CTRL_TREE=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(gdn_step_defer_M8_BAND SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=8)
  # verify-cost-m8 probe: a||b at M = 2..8 with a wider in-work-group K split (CaptureOptions::probe_ab_ksplit)
  foreach(MM 2 3 4 5 6 7 8)
    foreach(SS 32 64)
      add_gemv_bf16_variant(${MM} 5120 128 16 ${SS})
    endforeach()
  endforeach()
  # verify-cost-m8 probe only: the slot build storing row 0's state alone (PROBE_ONE_STORE); no engine binds it
  foreach(MM 1 2 3 4 5 6 7 8)
    add_ocloc_kernel(gdn_step_slots_M${MM}_N8_P1 SOURCE ${GDN_CL} DEFINES ${VM8_SLOT_DEFINES} M=${MM} PROBE_ONE_STORE=1)
  endforeach()
  foreach(MM 5 6 8)
    add_gemv_bf16_variant(${MM} 5120 248320 64 1)
  endforeach()
endif()
# ==== DFlash in the decode loop ==== (end) ====

# --- other models' shapes ------------------------------------------
# Every binary above is built at Qwen3.8's shapes - hidden 5120, FA 24 q / 4 kv
# heads, GDN 16 k / 48 v heads - which the .cl sources bake by default. The
# host names a binary from the model descriptor (src/kernels/shape_suffix.h):
# Qwen3.8's shapes carry no suffix, so every name and
# command line here is unchanged. Another model's kernels that bake a shape
# their name does not otherwise carry are suffixed `_D<hidden>` (embed_gather),
# `_GK<k>V<v>` (gdn_step*, prep_gated_head) and `_Q<q>KV<kv>` (attn_prep,
# attn_decode / attn_reduce, attn_v2); GEMV / prep_res_* names carry K and N
# already. The .cl defines make those constants overridable (GDN_K_HEADS /
# GDN_V_HEADS, FA_Q_HEADS / FA_KV_HEADS); any other shape's missing binary throws
# at capture, as for any unbuilt variant.
#
# --- hidden 2048, 16 q / 2 kv heads, GDN 16 k / 32 v: the q4m shape set's reused binaries ------
# Qwen4-35B-A3B (the q4m shape set, kernels::qwen4exp::kQwen4Moe) reuses these generic kernels at its widths: the
# blocks marked B70_Q4M build exactly the names its lists bind (B70_Q4_SET_q4m and its pool, GEMV and small-M lists;
# tests/kernels/qwen4exp_variant_names_test.cc holds the two together).
# Here the M = 1 rows: the bf16 GEMVs (a||b and the router || shared gate at {16, 16}, the bf16 head), the int8 head,
# q||k||v int4 at S2 L0, embed_gather, the GDN step and attn_prep at its heads.
option(B70_Q4EXP "build the Qwen3.8-Flash-Next decode variants" ON)
set(B70_Q4_SHAPES "q4d;q4m" CACHE STRING "the qwen4_exp shape sets built beside Flash-Next")
set(B70_Q4M OFF)
if(B70_Q4EXP AND "q4m" IN_LIST B70_Q4_SHAPES)
  set(B70_Q4M ON)
endif()
set(Q4M_GDN_HEADS GDN_K_HEADS=16 GDN_V_HEADS=32)
set(Q4M_FA_HEADS FA_Q_HEADS=16 FA_KV_HEADS=2)
if(B70_Q4M)
  add_gemv_variant(1 2048 9216 2 0)     # q||k||v int4  S2 L0
  add_gemv_bf16_variant(1 2048 128 16 16)
  add_gemv_bf16_variant(1 2048 272 16 16)
  add_gemv_bf16_variant(1 2048 248320 64 1)
  add_gemv_i8w_variant(1 2048 248320)
  add_ocloc_kernel(embed_gather_M1_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${CTRL_DEFINES} M=1 HIDDEN=2048 VOCAB=248320)
  add_ocloc_kernel(gdn_step_M1_GK16V32 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=32768 DTBIAS_OFF=32800 ${Q4M_GDN_HEADS} M=1)
  add_ocloc_kernel(attn_prep_M1_Q16KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=1 ${Q4M_FA_HEADS})
endif()

# --- the int8 KV cache (`--kv-cache int8`) -------------------------
# The rotkv scheme: every binary that writes or reads the int8
# cache, from one source (kv8.cl, per-family defines as pf_int8.cl).
# A `--kv-cache bf16` engine (the default) binds none of these.
#   attn_prep_M<M>_KV8        the decode writer at M = 1..8 (QKV_S = 2: the main FA layers)
#   attn_prep_M<M>_S1_KV8     the MTP head's writer (its bf16 qkv: QKV_S = 1), B70_MTP
#   attn_v2_M<M>_T<TGT>_KV8   decode attention v2 over int8 + scales, the un-rotating reduce
# The prefill three are in prefill/CMakeLists.txt. Shapes are Qwen3.8's;
# another model's FA heads name a `_Q<q>KV<kv>` binary nothing builds yet.
option(B70_KV8 "build the --kv-cache int8 variants" ON)
if(B70_KV8)
  set(KV8_CL ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl)
  set(KV8_PREP_DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attn_prep_M${MM}_KV8 SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2)
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT})
    if(B70_MTP)
      add_ocloc_kernel(attn_prep_M${MM}_S1_KV8 SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1)
    endif()
  endforeach()
  if(B70_VERIFY_M8)
    foreach(MM 5 6 7 8)
      add_ocloc_kernel(attn_prep_M${MM}_KV8 SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2)
      add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${KV8_CL}
                       DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT})
    endforeach()
  endif()
endif()

# ==== tensor parallel decode over two cards (`--parallel tp`, Qwen3.8) ============= (begin) ====
# What a card's M = 1 decode list binds (runtime::build_tp, capture.cc) at
# model::tp_card_desc's shapes - GDN 8 k / 24 v heads (conv 5120: NEGA_OFF / DTBIAS_OFF = make_small_layout(5120, 5120,
# 24)'s 81920 / 82016 B), FA 12 q / 2 kv heads, MLP 8704, the head's 124160 rows:
#   linears  qkv||z 5120 x 8192 S1 L1, q||k||v 5120 x 7168 S2 L0, gate||up 5120 x 17408 S8 L0 (column-parallel: the
#            one-card cells' S, layout and GEMV_* defines); out_proj / o_proj 3072 x 5120 and down 8704 x 5120 at S2
#            (slices: the one-card S / 2) and S4 (folded), L0 with the one-card cells' defines (add_gemv_variant);
#            the int8 head 5120 x 124160; a||b is the one-card binary (128 columns, 48 real)
#   prep     prep_silu_mul_M1_I8704, prep_gated_head_M1_GK8V24; the norm pair's SP0 fold and finish are one card's
#   GDN, FA  gdn_step_M1_GK8V24, attn_prep_M1_Q12KV2 / attn_v2_M1_T32_Q12KV2 and their _KV8 twins
#   tp.cl    tp_cross (tp_send + tp_res_fold) per rank and form, tp_argmax per vocabulary half
#   folded   the folded form's lists bind out_proj / o_proj / down with tp_send as their tail (gemv _TF, gemm_sm _tf at
#            the verify rows: TP_FOLD_SEND, tp_fold_send.h - the last work-group under a chunk sends it); tp_send is
#            left to the slices form and the DFlash drafter
option(B70_TP "build the tensor-parallel decode variants" ON)
if(B70_TP)
  set(TP_CL ${CMAKE_CURRENT_SOURCE_DIR}/tp.cl)
  add_gemv_variant(1 5120 8192 1 1)     # qkv||z, a card's heads (the decode lists' one row: gemm_sm, gemv_test's)
  add_gemv_variant(1 5120 7168 2 0)     # q||k||v
  add_gemv_variant(1 5120 17408 8 0)    # gate||up, the card's half
  foreach(S 2 4)                        # slices (S2) / folded (S4)
    add_gemv_variant(1 3072 5120 ${S} 0)    # out_proj, o_proj: the card's K rows
    add_gemv_variant(1 8704 5120 ${S} 0)    # down
  endforeach()
  # what the folded lists bind - out_proj / o_proj with the folded tp_send as its tail (the plain S4 pair is
  # tp_fold_send_test's control; down binds gemm_sm's _tf at one row, kernels::pool_plain_tuning)
  add_gemv_variant(1 3072 5120 4 0 TF)
  add_gemv_i8w_variant(1 5120 124160)   # the int8 head's vocabulary half (the prompt pass's last row)
  foreach(n gemv_M1_K5120_N8192_S1_L1_KS4 gemv_M1_K5120_N7168_S2_L0 gemv_M1_K5120_N17408_S8_L0 gemv_M1_K3072_N5120_S2_L0
          gemv_M1_K8704_N5120_S2_L0 gemv_M1_K3072_N5120_S4_L0 gemv_M1_K8704_N5120_S4_L0 gemv_M1_K3072_N5120_S4_L0_TF
          gemv_i8w_M1_K5120_N124160)
    b70_variant(tp NAME ${n})
  endforeach()
  b70_variant(tp NAME prep_silu_mul_M1_I8704 SOURCE ${PREP_CL} DEFINES M=1 INTERMEDIATE=8704)
  set(TP_GDN_HEADS GDN_K_HEADS=8 GDN_V_HEADS=24)
  b70_variant(tp NAME prep_gated_head_M1_GK8V24 SOURCE ${PREP_CL} DEFINES M=1 ${TP_GDN_HEADS})
  b70_variant(tp NAME gdn_step_M1_GK8V24 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} M=1)
  set(TP_FA_HEADS FA_Q_HEADS=12 FA_KV_HEADS=2)
  b70_variant(tp NAME attn_prep_M1_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=1 ${TP_FA_HEADS})
  b70_variant(tp NAME attn_v2_M1_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
              DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
  if(B70_KV8)
    b70_variant(tp NAME attn_prep_M1_Q12KV2_KV8 SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} M=1 QKV_S=2 ${TP_FA_HEADS})
    b70_variant(tp NAME attn_v2_M1_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=1 TGT=${ATTN_V2_TGT} ${TP_FA_HEADS})
  endif()
  # tp_cross_M<M>_K<hidden>_G<fold groups>_S<local slices>_{X slices|F folded}_R<rank> (kernels::tp_cross_variant).
  foreach(R 0 1)
    b70_variant(tp NAME tp_cross_M1_K5120_G20_S2_X_R${R} SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=1 K=5120 FOLD_G=20 S_LOC=2 FOLDED=0 RANK=${R})
    b70_variant(tp NAME tp_cross_M1_K5120_G20_S4_F_R${R} SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=1 K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R})
  endforeach()
  # tp_argmax_M<M>_N<rows>_U<real rows>_B<first id> (kernels::tp_argmax_variant): card 0 ids 0..124159 (all real),
  # card 1 ids 124160..248319 of which 248077 - 124160 = 123917 real (argmax.cl's VOCAB_USED mask, per half).
  set(TP_ARGMAX_DEFINES ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 M=1 VOCAB=124160)
  b70_variant(tp NAME tp_argmax_M1_N124160_U124160_B0 SOURCE ${TP_CL}
              DEFINES ${TP_ARGMAX_DEFINES} VOCAB_USED=124160 ID_BASE=0)
  b70_variant(tp NAME tp_argmax_M1_N124160_U123917_B124160 SOURCE ${TP_CL}
              DEFINES ${TP_ARGMAX_DEFINES} VOCAB_USED=123917 ID_BASE=124160)
endif()
# ==== tensor parallel decode over two cards (`--parallel tp`, Qwen3.8) ==== (end) ====

# the verify step's attention on DPAS (attn_verify_dpas.cl), in v2's blocking
# and partials, so the reduce is the attn_v2_M<M>_T32[_KV8] binary's attn_reduce_v2[_kv8] (no new reduce).
#   attn_verify_dpas_M<M>_T<TGT>       bf16 KV at the verify lists' M = 2..4 (B70_MTP) and 5..8 (B70_VERIFY_M8)
#   attn_verify_dpas_M<M>_T<TGT>_KV8   int8 KV at M = 2..8 (5..8 with B70_VERIFY_M8)
# One setting per KV form for every M (property R, the kernel's header). The capture's rule
# (src/runtime/verify_attn.h) says where they bind.
option(B70_VERIFY_DPAS "build the DPAS verify attention" ON)
if(B70_VERIFY_DPAS AND B70_MTP)
  set(VDPAS_CL ${CMAKE_CURRENT_SOURCE_DIR}/attn_verify_dpas.cl)
  # KT=32 PACK=g KS=4 QSPLIT=1, 256 GRF for both KV forms.
  # PSPLIT=1 (P as bf16 hi + lo): P in bf16 alone moves verify rows off the f32 reference's top id
  # (attn_verify_dpas.cl's header).
  set(VDPAS_OPTIONS -cl-intel-256-GRF-per-thread)
  # The MTP verify rows M = 2..4, both KV forms, split the same
  # values over the work-group differently - PAIR (S by key atom in each row block's two sub-groups, P V by dim
  # atom over every row block) and, at M = 3 / 4 (three row blocks), PVX = 2 P V-only sub-groups a slice: 32
  # sub-groups, a whole core. Bitwise the plain split (tests/kernels/attn_verify_bitwise_test.cc). M = 5..8's
  # 4-6 row blocks exceed 32 sub-groups (and 128 KB of SLM) in the PAIR split, so both KV forms take SOLO there (PAIR at
  # DSPLIT 256: S by key atom over two row blocks a sub-group, one softmax owner a row block, P V as PAIR's; PVX to
  # 8 sub-groups a slice), bitwise the same; the plain split (one
  # sub-group a row block owning all 256 dims) spills registers at 5..8 rows.
  set(VDPAS_LEVERS_PAIR KT=32 PACK_H=0 KS=4 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1)
  set(VDPAS_LEVERS_SOLO KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1 PAIR=1 SRB=2)
  set(_vdpas_pvx_2 0)
  set(_vdpas_pvx_3 2)
  set(_vdpas_pvx_4 2)
  set(_vdpas_pvx_5 4)
  set(_vdpas_pvx_6 3)
  set(_vdpas_pvx_7 2)
  set(_vdpas_pvx_8 2)
  set(_vdpas_m 2 3 4)
  if(B70_VERIFY_M8)
    list(APPEND _vdpas_m 5 6 7 8)
  endif()
  foreach(MM ${_vdpas_m})
    if(MM LESS_EQUAL 4)
      set(_vdpas_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
    else()
      set(_vdpas_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
    endif()
    add_ocloc_kernel(attn_verify_dpas_M${MM}_T${ATTN_V2_TGT} SOURCE ${VDPAS_CL}
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${_vdpas_lv} KV8=0
                     OPTIONS ${VDPAS_OPTIONS})
  endforeach()
  if(B70_KV8)
    foreach(MM 2 3 4)
      add_ocloc_kernel(attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${VDPAS_CL}
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}}
                               KV8=1
                       OPTIONS ${VDPAS_OPTIONS})
    endforeach()
    if(B70_VERIFY_M8)
      foreach(MM 5 6 7 8)
        add_ocloc_kernel(attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_KV8 SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}}
                                 KV8=1
                         OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endif()
  endif()
  # the paged twins (several requests' lists, block above) of the MTP verify lists' M = 2..4, both KV forms.
  if(B70_VERIFY_M8 AND B70_KV8)
    foreach(MM 2 3 4 5 6 7 8)   # M = 5..8: DFlash's verify lists, the one-card lines' values
      foreach(KV8 0 1)
        if(MM LESS_EQUAL 4)
          set(_pg_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
        else()
          set(_pg_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
        endif()
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        add_ocloc_kernel(attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}${_kv}_PG${KV_PAGE} SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${_pg_lv} KV8=${KV8} KV_PAGED=${KV_PAGE}
                         OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endforeach()
  endif()
  if(B70_VERIFY_M8)
    # verify-cost-m8 probe: the DPAS verify attention (and its v2 reduce) at 8 / 16 key blocks a row
    # (CaptureOptions::probe_attn_tgt); M = 2..4 at the PAIR levers, 5..8 at SOLO's - the production lines' levers
    foreach(TT 2 4 8 16)   # 2 and 4 too
      foreach(MM 2 3 4 5 6 7 8)
        if(MM EQUAL 8 AND TT EQUAL 8)
          continue()   # the production 8-row lines below
        endif()
        add_ocloc_kernel(attn_v2_M${MM}_T${TT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${TT} EXP2=${ATTN_V2_EXP2})
        if(MM LESS_EQUAL 4)
          set(_pvx 2)
          if(MM EQUAL 2)
            set(_pvx 0)
          endif()
          set(_lv KT=32 PACK_H=0 KS=4 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1 PVX=${_pvx})
        else()
          set(_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
        endif()
        add_ocloc_kernel(attn_verify_dpas_M${MM}_T${TT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_verify_dpas.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${TT} ${_lv} KV8=0 OPTIONS -cl-intel-256-GRF-per-thread)
        if(B70_KV8)
          add_ocloc_kernel(attn_v2_M${MM}_T${TT}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                           DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${TT})
          add_ocloc_kernel(attn_verify_dpas_M${MM}_T${TT}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_verify_dpas.cl
                           DEFINES ${CTRL_DEFINES} M=${MM} TGT=${TT} ${_lv} KV8=1 OPTIONS -cl-intel-256-GRF-per-thread)
        endif()
      endforeach()
    endforeach()
    # the one-sequence 8-row verify (DFlash K 7) at 8 key blocks a row
    # (runtime::verify_attn_blocks): attn_verify_dpas_M8_T8[_KV8][_PG<page>] at the M = 8 lines' levers above (SOLO)
    # and their reduce attn_v2_M8_T8[_KV8][_PG<page>]; the per-card 12 / 2 twins are in the TP block. -2.6 % at depth
    # 4k, -5.6 % at 30k on the bf16 verify against 32 blocks.
    foreach(PG "" _PG${KV_PAGE})
      set(_pgd "")
      if(PG)
        set(_pgd KV_PAGED=${KV_PAGE})
      endif()
      add_ocloc_kernel(attn_v2_M8_T8${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                       DEFINES ${CTRL_DEFINES} M=8 TGT=8 EXP2=${ATTN_V2_EXP2} ${_pgd})
      add_ocloc_kernel(attn_verify_dpas_M8_T8${PG} SOURCE ${VDPAS_CL}
                       DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=0 ${_pgd}
                       OPTIONS ${VDPAS_OPTIONS})
      if(B70_KV8)
        add_ocloc_kernel(attn_v2_M8_T8_KV8${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                         DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=8 TGT=8 ${_pgd})
        add_ocloc_kernel(attn_verify_dpas_M8_T8_KV8${PG} SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=1 ${_pgd}
                         OPTIONS ${VDPAS_OPTIONS})
      endif()
    endforeach()
  endif()
endif()

# ==== the one-card 16-row verify list (long prompt-lookup runs), bf16 KV ==== (begin) ====
# The one-card Engine binds them in its one wide list (runtime::Engine::verify at
# kWideK). Ids through Control::wide_cur / wide_out (CTRL_CUR 32 / CTRL_OUT 48: embed_gather, argmax and
# argmax_stage2_W16 only - no other kernel reads the ids). The linears are gemm_sm's M = 16 rows (built below),
# the GDN step gdn_step_defer_M16 (above), the attention attn_verify_dpas at 16 rows with the key split
# across work-groups (KS 1, DSPLIT 128: the production KS 4 needs 768 lanes at 16 rows) and attn_v2_M16's reduce. The same values split as the
# 2-4-row lines split them - PAIR (each row block's scores once, by key atom) at KS 1, PVX 8 (32 sub-groups) and
# PVR 2 (P V by dim atom over half the row blocks: V read twice a work-group, not twelve times); bitwise the KS 1
# DSPLIT 128 line (attn_verify_bitwise_test).
if(B70_MTP AND B70_VERIFY_M8)
  set(WIDE_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(embed_gather_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${WIDE_CTRL_DEFINES} M=16 HIDDEN=5120 VOCAB=248320)
  add_ocloc_kernel(argmax_stage1_M16 SOURCE ${ARGMAX_CL} DEFINES ${WIDE_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=16)
  add_ocloc_kernel(argmax_stage2_W16 SOURCE ${ARGMAX_CL} DEFINES ${WIDE_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=16)
  # the rest of the list's per-row binaries (the norms, the MLP's, attn_prep / attn_v2, the head's KV fill) come
  # from the M = 5..8 loop above, at M = 16
  add_ocloc_kernel(attn_verify_dpas_M16_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_verify_dpas.cl
                   DEFINES ${CTRL_DEFINES} M=16 TGT=${ATTN_V2_TGT} KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1
                           PVX=8 PVR=2 KV8=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_gemv_bf16_variant(16 5120 128 16 64)       # a||b, the K split of the lists at M >= 5
  # a draft tree in the 16-row tap list (src/kernels/tree_desc.h at CTRL_TREE = Control::tree): RoPE at pos + the
  # row's depth; a chain's tree is attn_prep_M16 bit for bit (its attention: the one form's block below)
  add_ocloc_kernel(attn_prep_M16_TREE SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 TREE=1 CTRL_TREE=64)
endif()
# ==== the one-card 16-row verify list (long prompt-lookup runs), bf16 KV ==== (end) ====

# One sequence's lists on one card at one form (runtime/verify_attn.h, one_form_attn): attn_verify_dpas at the
# pool's key blocks, unpaged, at one row (the plain step and verify(0): the pool's M 1 levers; 2..7 rows: the 8-block lines of the
# block above, 8 rows: the 8-row line) and, bf16, at 16 / 32 / 64 rows as the 8-row line in row chunks of 8 (RCHUNK),
# each with attn_v2's reduce at the list's rows. The levers move who computes a value, not the value (property R).
if(B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8)
  foreach(KV8 0 1)
    set(_kv "")
    if(KV8)
      set(_kv _KV8)
    endif()
    add_ocloc_kernel(attn_verify_dpas_M1_T${POOL_ATTN_TGT}${_kv} SOURCE ${VDPAS_CL}
                     DEFINES ${CTRL_DEFINES} M=1 TGT=${POOL_ATTN_TGT} KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1
                             KV8=${KV8}
                     OPTIONS ${VDPAS_OPTIONS})
  endforeach()
  add_ocloc_kernel(attn_v2_M1_T${POOL_ATTN_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                   DEFINES ${CTRL_DEFINES} M=1 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2})
  if(B70_KV8)
    add_ocloc_kernel(attn_v2_M1_T${POOL_ATTN_TGT}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=1 TGT=${POOL_ATTN_TGT})
  endif()
  foreach(MM 16 32 64)
    add_ocloc_kernel(attn_verify_dpas_M${MM}_T${POOL_ATTN_TGT} SOURCE ${VDPAS_CL}
                     DEFINES ${CTRL_DEFINES} M=8 RCHUNK=${MM} TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO}
                             PVX=${_vdpas_pvx_8} KV8=0
                     OPTIONS ${VDPAS_OPTIONS})
    add_ocloc_kernel(attn_v2_M${MM}_T${POOL_ATTN_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1)
  endforeach()
  # a draft tree in the 16-row tap list: the 16-row build's chunks with a row's list keys its ancestors in depth order,
  # and its reduce over each row's blocks at pos + its depth; a chain's tree is the two 16-row binaries bit for bit
  add_ocloc_kernel(attn_verify_dpas_M16_T${POOL_ATTN_TGT}_TREE SOURCE ${VDPAS_CL}
                   DEFINES ${CTRL_DEFINES} M=8 RCHUNK=16 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8}
                           KV8=0 TREE=1 CTRL_TREE=64
                   OPTIONS ${VDPAS_OPTIONS})
  add_ocloc_kernel(attn_v2_M16_T${POOL_ATTN_TGT}_TREE SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                   DEFINES ${CTRL_DEFINES} M=16 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1 TREE=1
                           CTRL_TREE=64)
endif()

# ==== the one-card 32- and 64-row verify lists (deep prompt-lookup runs), bf16 KV ==== (begin) ====
# Ids through Control::deep_cur / deep_out (CTRL_CUR 64 / CTRL_OUT 128). The attention is
# the 16-row line (PAIR PVX 8 PVR 2) in row chunks of 16 (RCHUNK: grid dimension 0, a block's
# chunks side by side) with attn_v2's reduce alone at the
# list's rows; the linears are gemm_sm_wide's rows at 32 / 64; the rest the 16-row list's per-row builds at W.
set(DEEP_W 32 64)
if(B70_MTP AND B70_VERIFY_M8)
  set(DEEP_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  foreach(MM ${DEEP_W})
    add_ocloc_kernel(embed_gather_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                     DEFINES ${DEEP_CTRL_DEFINES} M=${MM} HIDDEN=5120 VOCAB=248320)
    add_ocloc_kernel(argmax_stage1_M${MM} SOURCE ${ARGMAX_CL} DEFINES ${DEEP_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=${MM})
    add_ocloc_kernel(argmax_stage2_W${MM} SOURCE ${ARGMAX_CL} DEFINES ${DEEP_CTRL_DEFINES} VOCAB=248320 VOCAB_USED=248077 M=${MM})
    add_ocloc_kernel(attn_verify_dpas_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_verify_dpas.cl
                     DEFINES ${CTRL_DEFINES} M=16 RCHUNK=${MM} TGT=${ATTN_V2_TGT} KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1
                             PSPLIT=1 PAIR=1 PVX=8 PVR=2 KV8=0
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1)
    if(MM EQUAL 32)
      add_gemv_bf16_variant(${MM} 5120 128 16 16)  # a||b (at 64 rows: two 32-row launches)
    endif()
    add_prep_res_fold(${MM} 5120 0 20)
    add_prep_res_fold(${MM} 5120 4 20)
    add_prep_norm_finish(${MM} 5120 20 20)
    add_ocloc_kernel(prep_gated_head_M${MM} SOURCE ${PREP_CL} DEFINES M=${MM})
    add_attn_prep(${MM})
    # the MTP head's KV fill of W rows (its fc and q||k||v: the 16-row builds, in 16-row launches)
    # the head's two pre-fc norms, one fold and one finish over both sources
    add_ocloc_kernel(prep_res_fold_M${MM}_K5120_SP0_G20_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=0 FOLD_G=20 PRE_FC_PAIR=1)
    add_ocloc_kernel(prep_norm_finish_M${MM}_K5120_G20_W20_X10240_P2 SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 NORM_G=20 NORM_WGS=20 X_STRIDE=10240 PRE_FC_PAIR=1)
    add_ocloc_kernel(prep_res_fold_M${MM}_K5120_SP1_G20_Z SOURCE ${PREP_CL}
                     DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
    add_ocloc_kernel(attn_prep_M${MM}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1)
  endforeach()
  # The delta-net step at W rows: W / 16 links of the 16-row deferred build (gdn_step.cl, ROW0), and the ring copy a
  # commit of rows 16.. runs (gdn_ring_commit.cl; CTRL_RC = Control::ring_commit).
  if(B70_DFLASH)
    foreach(R0 0 16 32 48)
      add_ocloc_kernel(gdn_step_defer_M16_R${R0} SOURCE ${GDN_CL}
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=51511296 M=16 ROW0=${R0})
    endforeach()
  endif()
  add_ocloc_kernel(gdn_ring_commit SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gdn_ring_commit.cl DEFINES CTRL_POS=0 CTRL_RC=31)
  # A draft tree's commit: the path's rows to the chain's places (tree_move.cl; CTRL_TREE = Control::tree).
  add_ocloc_kernel(tree_move SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tree_move.cl DEFINES CTRL_POS=0 CTRL_PEND=30 CTRL_TREE=64)
  # The 16-, 32- and 64-row lists' bf16 GEMVs (a||b, the MTP head's fc and q||k||v) in one launch each, rows
  # in groups of 8 on grid dimension 0 (ROWG), on the DPAS - every row bitwise the one-row builds'.
  add_ocloc_kernel(gemv_bf16_M8_K5120_N128_C16_S16_RG SOURCE ${GEMV_BF16_CL}
                   DEFINES M=8 K=5120 N=128 COLS_PER_WG=16 KSPLIT=16 ROWG=1 BF16_DPAS=1)
  add_ocloc_kernel(gemv_bf16_M8_K10240_N5120_RG SOURCE ${GEMV_BF16_CL} DEFINES M=8 K=10240 N=5120 ROWG=1 BF16_DPAS=1)
  add_ocloc_kernel(gemv_bf16_M8_K5120_N14336_RG SOURCE ${GEMV_BF16_CL} DEFINES M=8 K=5120 N=14336 ROWG=1 BF16_DPAS=1)
endif()
# ==== the one-card 32- and 64-row verify lists (deep prompt-lookup runs), bf16 KV ==== (end) ====

# ==== tensor parallel MTP verify (`--parallel tp --spec mtp|auto`, Qwen3.8) ======= (begin) ====
# What a card's verify list at M = 1..4 binds (runtime::build_tp_verify, capture.cc) at
# model::tp_card_desc's shapes beyond the tensor-parallel M = 1 list - the folded crossing only (runtime::kTpDefaultCrossing):
#   GDN      gdn_step_defer_M<M>_GK8V24 (the DFlash block below: the list keeps its rows pending, no state slot a
#            row), M = 1..4; prep_gated_head_M<M>_GK8V24, M = 2..4
#   FA       attn_prep / attn_v2 at M = 2..4, 12 q / 2 kv, and their _KV8 twins; attn_verify_dpas at 12 / 2 with the
#            one-card M = 2..4 lines' levers (the PAIR split, PVX by M)
#   MLP      prep_silu_mul_M<M>_I8704 (gate||up at S 8: the per-card gemm_sm row has no 2x8 work-group)
#   tp.cl    tp_cross at M = 2..4 (folded, S4) per rank, tp_argmax at M = 2..4 per vocabulary half
#   linears  the per-card gemm_sm rows (kernels::kSmallMTuning's rows, built in the small-M GEMM block below)
# The MTP head runs at one card's shapes on each card (replicated, its own KV layer at 24 / 4 heads): its draft list
# and its verify-tail KV fill bind binaries, and the draft's lm_head is the card's int8 vocabulary half
# (the tensor-parallel gemv_i8w_M1_K5120_N124160 and tp_argmax_M1).
if(B70_TP AND B70_MTP)
  foreach(MM 2 3 4)
    b70_variant(tp NAME prep_gated_head_M${MM}_GK8V24 SOURCE ${PREP_CL} DEFINES M=${MM} ${TP_GDN_HEADS})
    b70_variant(tp NAME prep_silu_mul_M${MM}_I8704 SOURCE ${PREP_CL} DEFINES M=${MM} INTERMEDIATE=8704)
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${TP_FA_HEADS})
    b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
    if(B70_KV8)
      b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS})
      b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS})
    endif()
    if(B70_VERIFY_DPAS)
      b70_variant(tp NAME attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${VDPAS_CL}
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}}
                          KV8=0 ${TP_FA_HEADS}
                  OPTIONS ${VDPAS_OPTIONS})
      if(B70_KV8)
        b70_variant(tp NAME attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_PAIR}
                            PVX=${_vdpas_pvx_${MM}} KV8=1 ${TP_FA_HEADS}
                    OPTIONS ${VDPAS_OPTIONS})
      endif()
    endif()
    foreach(R 0 1)
      b70_variant(tp NAME tp_cross_M${MM}_K5120_G20_S4_F_R${R} SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R})
    endforeach()
    set(_tp_am ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 M=${MM} VOCAB=124160)
    b70_variant(tp NAME tp_argmax_M${MM}_N124160_U124160_B0 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=124160 ID_BASE=0)
    b70_variant(tp NAME tp_argmax_M${MM}_N124160_U123917_B124160 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=123917 ID_BASE=124160)
  endforeach()
  # each card's draft probability over its vocabulary half (draft_prob.cl; the B70_MTP block has the
  # whole row's).
  b70_variant(tp NAME draft_prob_N124160_U124160 SOURCE ${DRAFT_PROB_CL} DEFINES CTRL_DSTAT=28 VOCAB=124160 VOCAB_USED=124160)
  b70_variant(tp NAME draft_prob_N124160_U123917 SOURCE ${DRAFT_PROB_CL} DEFINES CTRL_DSTAT=28 VOCAB=124160 VOCAB_USED=123917)
endif()
# ==== tensor parallel MTP verify (`--parallel tp --spec mtp|auto`, Qwen3.8) ==== (end) ====

# ==== DFlash under tensor parallel (`--parallel tp --spec dflash`, Qwen3.8) ===== (begin) ====
# No engine binds any of these without a drafter. What a card's tap verify list (runtime::build_tp_verify_taps) binds at
# M = 1..8 beyond
# M = 1..4 lists, at model::tp_card_desc's shapes (the folded crossing):
#   GDN      gdn_step_defer_M<M>_GK8V24, M = 1..8 (below: the list keeps its rows pending, no state slot a row);
#            prep_gated_head_M<M>_GK8V24, M = 5..8
#   FA       attn_prep / attn_v2 at M = 5..8, 12 q / 2 kv, and their _KV8 twins; attn_verify_dpas at 12 / 2 with the
#            one-card M = 5..8 lines' levers (SOLO: the PAIR split of 2..4 rows does not fit 6+ row blocks)
#   MLP      prep_silu_mul_M<M>_I8704, M = 5..8
#   tp.cl    tp_cross at M = 5..8 (folded, S4) per rank, tp_argmax at M = 5..8 per vocabulary half
#   linears  the per-card gemm_sm rows (kernels::kSmallMTuning's rows, now at M = 2..8: the small-M GEMM block below)
if(B70_TP AND B70_MTP AND B70_VERIFY_M8)
  # a sequence's own verify lists (the MTP head's at M = 1..4, the drafter's at 1..8) keep its committed delta-net rows
  # pending, as one card's do: gdn_step_defer_M<M> at the card's 8 / 24 heads (GDN_COLS 64, grid (24, 2), 256
  # registers; PEND_PAR one parity of the card's 48 layers' pending rows). M = 1 is the flush of those rows and of the
  # row lists' too (n_active 0)
  foreach(MM 1 2 3 4 5 6 7 8)
    b70_variant(tp NAME gdn_step_defer_M${MM}_GK8V24 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} DEFERRED=1 CTRL_PEND=30
                        PEND_PAR=25755648 M=${MM} GDN_COLS=64
                OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  foreach(MM 5 6 7 8)
    b70_variant(tp NAME prep_gated_head_M${MM}_GK8V24 SOURCE ${PREP_CL} DEFINES M=${MM} ${TP_GDN_HEADS})
    b70_variant(tp NAME prep_silu_mul_M${MM}_I8704 SOURCE ${PREP_CL} DEFINES M=${MM} INTERMEDIATE=8704)
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${TP_FA_HEADS})
    b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
    if(B70_KV8)
      b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS})
      b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS})
    endif()
    if(B70_VERIFY_DPAS)
      b70_variant(tp NAME attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${VDPAS_CL}
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}} KV8=0
                          ${TP_FA_HEADS}
                  OPTIONS ${VDPAS_OPTIONS})
      if(B70_KV8)
        b70_variant(tp NAME attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8 SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}} KV8=1
                            ${TP_FA_HEADS}
                    OPTIONS ${VDPAS_OPTIONS})
      endif()
      if(MM EQUAL 8)   # the one-card 8-row verify's 8 key blocks a row (runtime::verify_attn_blocks)
        b70_variant(tp NAME attn_v2_M8_T8_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                    DEFINES ${CTRL_DEFINES} M=8 TGT=8 EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
        # the lists bind the _SW2 twins (kernels::attn_verify_slice_wgs: a block's slices over two work-groups and
        # attn_verify_slice_merge, bitwise); these stay as attn_slice_wg_test's reference
        foreach(SW "" 2)
          set(_sw "")
          set(_swd "")
          if(SW)
            set(_sw _SW${SW})
            set(_swd SLICE_WG=${SW})
          endif()
          b70_variant(tp NAME attn_verify_dpas_M8_T8_Q12KV2${_sw} SOURCE ${VDPAS_CL}
                      DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=0 ${TP_FA_HEADS}
                              ${_swd}
                      OPTIONS ${VDPAS_OPTIONS})
          if(B70_KV8)
            b70_variant(tp NAME attn_verify_dpas_M8_T8_Q12KV2_KV8${_sw} SOURCE ${VDPAS_CL}
                        DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=1
                                ${TP_FA_HEADS} ${_swd}
                        OPTIONS ${VDPAS_OPTIONS})
          endif()
        endforeach()
        if(B70_KV8)
          b70_variant(tp NAME attn_v2_M8_T8_Q12KV2_KV8 SOURCE ${KV8_CL}
                      DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=8 TGT=8 ${TP_FA_HEADS})
        endif()
      endif()
    endif()
    foreach(R 0 1)
      b70_variant(tp NAME tp_cross_M${MM}_K5120_G20_S4_F_R${R} SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R})
    endforeach()
    set(_tp_am ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 M=${MM} VOCAB=124160)
    b70_variant(tp NAME tp_argmax_M${MM}_N124160_U124160_B0 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=124160 ID_BASE=0)
    b70_variant(tp NAME tp_argmax_M${MM}_N124160_U123917_B124160 SOURCE ${TP_CL}
                DEFINES ${_tp_am} VOCAB_USED=123917 ID_BASE=124160)
  endforeach()
  # A drafter's block of 16 (DSpine) on one sequence: the tap verify list at 16 rows on its pending delta-net rows, bf16
  # KV - the one-card 16-row tap list's binaries at the card's heads: the deferred step, the KV writer, and the
  # attention in the one form (the 8-row line at 8 key blocks in row chunks of 8, its reduce alone). The rest are the
  # 16-row row list's (prep_gated_head, prep_silu_mul, the crossing on the 32-row landing, tp_argmax_M16 into
  # wide_out), the linears gemm_sm's M 16 rows, a||b the ROWG build.
  b70_variant(tp NAME gdn_step_defer_M16_GK8V24 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} DEFERRED=1 CTRL_PEND=30
                      PEND_PAR=25755648 M=16 GDN_COLS=64
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME attn_prep_M16_Q12KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 ${TP_FA_HEADS})
  if(B70_VERIFY_DPAS)
    b70_variant(tp NAME attn_verify_dpas_M16_T${POOL_ATTN_TGT}_Q12KV2 SOURCE ${VDPAS_CL}
                DEFINES ${CTRL_DEFINES} M=8 RCHUNK=16 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8}
                        KV8=0 ${TP_FA_HEADS}
                OPTIONS ${VDPAS_OPTIONS})
    b70_variant(tp NAME attn_v2_M16_T${POOL_ATTN_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} M=16 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} REDUCE_ONLY=1 ${TP_FA_HEADS})
  endif()
  # the list's v2 binary at 16 rows, which its capture requires beside the one form (runtime::build's attn_bins)
  b70_variant(tp NAME attn_v2_M16_T${ATTN_V2_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
              DEFINES ${CTRL_DEFINES} M=16 TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
  # tp_kernels_test stress: the crossing with its trailers packed 16 to a line (TP_TRAILER_STRIDE 1), a layout that can
  # lose stamps, against the production binaries. Test-only names (_T1); nothing binds them.
  foreach(MM 1 2 3 4 5 6 7 8)
    foreach(R 0 1)
      b70_variant(tp NAME tp_cross_M${MM}_K5120_G20_S4_F_T1_R${R} SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_TRAILER_STRIDE=1)
    endforeach()
  endforeach()
endif()
# The drafter split over both cards (runtime::dflash::TpDFlashDrafter; kernels::dflash::kQwen38Tp): a card's draft and
# projection lists at its half shapes - 16 q / 4 kv heads, the MLP's 8704, its vocabulary half of the candidate head:
#   df_prep (plain and FOLD)   at I 8704, Q16KV4 (df_qkv_prep, df_silu_mul, df_ctx_store; the rest is the hidden's)
#   df_proj_wide              the prompt's tapped rows into the card's ring half at prefill width (KV4)
#   df_attn                   the DPAS part (KS 4) and its reduce (the H1 B4 binary) at 16 / 4 heads
#   df_candidate              a half's top C of its candidate rows (N 124160; card 1's real rows end at 123917)
#   df_rerank                 against the card's int8 head half, its ids offset by the half's first (ID_BASE)
#   tp.cl                     tp_send + tp_sum at M 8 per rank: the all-reduce after o and down, the sum in fp32 into
#                             the conv's finish side - S1 (gemm_sm_i8w's one slice) and S4 (the int4 grid split-K)
# The linears: kernels::kSmallMTuning's rows (the small-M GEMM block below).
set(DFLASH_TP_BUILT OFF)
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DFLASH_TP_BUILT ON)
endif()
set(DF_TP_SHAPE M=8 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048)
b70_variant(dflash ROLE prep 5120 16 8 0 NAME df_prep_M8_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${DF_TP_SHAPE})
b70_variant(dflash ROLE prep 5120 16 8 1 NAME df_prep_M8_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 ${DF_TP_SHAPE})
b70_variant(dflash ROLE proj_wide 5120 4 NAME df_proj_wide_H5120_KV4_D128_R2048 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_proj_wide.cl
                 DEFINES H=5120 WG=256 EPS=1e-06f NKV=4 HD=128 RING=2048)
b70_variant(dflash ROLE attn 8 16 1 4 NAME df_attn_M8_Q16KV4_D128_R2048_W2048_P64_H1_B4 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4)
# without SLMKV: staged K / V is slower at 4 q heads a KV head
b70_variant(dflash ROLE attn_dpas 16 4 NAME df_attn_M8_Q16KV4_D128_R2048_W2048_P64_dpas_k4 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=4)
i8_order_defs(124160 _rr_km)
foreach(CC 64 80)
  b70_variant(dflash ROLE candidate 124160 124160 ${CC} NAME df_candidate_R7_N124160_U124160_K${CC} BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_candidate.cl
                   DEFINES R=7 N=124160 USED=124160 C=${CC})
  b70_variant(dflash ROLE candidate 124160 123917 ${CC} NAME df_candidate_R7_N124160_U123917_K${CC} BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_candidate.cl
                   DEFINES R=7 N=124160 USED=123917 C=${CC})
  b70_variant(dflash ROLE rerank 5120 124160 ${CC} 0 NAME df_rerank_R7_K5120_U124160_C${CC}_Q4_B0 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                   DEFINES K=5120 USED=124160 C=${CC} ID_BASE=0u N=124160 ${_rr_km})
  b70_variant(dflash ROLE rerank 5120 123917 ${CC} 124160 NAME df_rerank_R7_K5120_U123917_C${CC}_Q4_B124160 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                   DEFINES K=5120 USED=123917 C=${CC} ID_BASE=124160u N=124160 ${_rr_km})
endforeach()
foreach(S 1 4)
  foreach(R 0 1)
    b70_variant(dflash ROLE tp_sum ${S} ${R} NAME tp_cross_M8_K5120_G20_S${S}_F_R${R}_sum BUILD_IF DFLASH_TP_BUILT SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=8 K=5120 FOLD_G=20 S_LOC=${S} FOLDED=1 RANK=${R} TP_SUM=${S})
  endforeach()
endforeach()
# the batched draft of several requests under tp - four blocks of up to 8 rows (M 32, kernels::dflash::kSeqsRows) for
# the int4 drafter with the 2-bit candidate head, each the one-card SEQS line at the half's 16 / 4 heads and 8704 MLP:
# df_prep, the DPAS part and its reduce; the crossing after o and down at 32 rows on the target's 32-row landing
# (TP_MROWS 32, `_MR32`, a flag a chunk: TP_CHUNK_FLAG). The selector walk is the whole drafter's
# (df_select_M32_..._SEQS above).
b70_variant(dflash ROLE prep_seqs 32 1 16 NAME df_prep_M32_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=32 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048 SEQS=4)
# past four requests the rows projection's context store over eight sessions' rings (the batched draft runs two
# groups of four blocks)
b70_variant(dflash ROLE prep_seqs8 32 1 16
                 NAME df_prep_M32_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS8
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=32 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048 SEQS=8)
b70_variant(dflash ROLE attn_seqs_part 32 16 NAME df_attn_M32_Q16KV4_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 32 16 NAME df_attn_M32_Q16KV4_D128_R2048_W2048_P64_H1_B4_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
foreach(R 0 1)
  b70_variant(dflash ROLE tp_sum 4 ${R} 32 NAME tp_cross_M32_K5120_G20_S4_F_R${R}_sum_MR32 BUILD_IF DFLASH_TP_BUILT
                   SOURCE ${TP_CL} DEFINES TP_CROSS=1 M=32 K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4
                                           TP_MROWS=32 TP_CHUNK_FLAG=1)
endforeach()
# and at 16 rows (kernels::dflash::kSeqsRowsHalf: up to four blocks in two 8-row DPAS row blocks); its crossing is
# DSpine's 16-row one below, the selector walk the whole drafter's df_select_M16_..._SEQS
b70_variant(dflash ROLE prep_seqs 16 1 16 NAME df_prep_M16_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320_F8Q4R4U8C16H16K8_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16
                         CTAPS=2 INTER=8704 NH=16 NKV=4 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 16 16 NAME df_attn_M16_Q16KV4_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=4
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 16 16 NAME df_attn_M16_Q16KV4_D128_R2048_W2048_P64_H1_B4_SEQS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=4)
# DSpine's halves under tp (kernels::dflash::tp_spine_draft_variants, kQwen38SpineTp): the one-card 16-row builds at
# the card's 16 q / 4 kv heads and 8704 MLP (df_prep FOLD, the causal DPAS part at PB 128 KS 1 and its reduce), the
# crossing after o and down at 16 rows on the 32-row landing (a flag a chunk, TP_CHUNK_FLAG: the target's 16-row lists'
# one-flag form on the drafter's fp32 sums; the 8-row drafter crossing keeps a flag a row), the base logits of a half's 16 picks (df_rerank at C 16, its global ids
# less the half's first: IN_BASE). The bridge and the serial walk are the one-card binaries.
b70_variant(dflash ROLE prep 5120 16 16 1 NAME df_prep_M16_H5120_I8704_Q16KV4_D128_R8192_V248320_F8Q4R4U8C16H16K8_DS
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} FOLD=1 M=16 H=5120 WG=256 EPS=1e-06f VOCAB=248320
                         INTER=8704 NH=16 NKV=4 HD=128 RING=8192)
b70_variant(dflash ROLE proj_wide 5120 4 8192 NAME df_proj_wide_H5120_KV4_D128_R8192 BUILD_IF DFLASH_TP_BUILT
                 SOURCE ${DF_DIR}/df_proj_wide.cl DEFINES H=5120 WG=256 EPS=1e-06f NKV=4 HD=128 RING=8192)
b70_variant(dflash ROLE attn_dpas 16 1 0 16 NAME df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# its RB2 twin (one card's binding, bitwise): bench only - at a tp card's 4 kv heads the grid-z part above is faster
# (dflash_head_kernels_test --bench-spine-rb2)
b70_variant(dflash NAME df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=8192 WIN=8192 PB=128 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_dpas_reduce 16 4 NAME df_attn_M16_Q16KV4_D128_R8192_W8192_P128_H1_B4_C
                 BUILD_IF DFLASH_TP_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=8192 WIN=8192 PB=128 WGA=128
                         CAUSAL=1 HPW=1 RPW=4)
foreach(R 0 1)
  b70_variant(dflash ROLE tp_sum 4 ${R} 16 NAME tp_cross_M16_K5120_G20_S4_F_R${R}_sum_MR32 BUILD_IF DFLASH_TP_BUILT
                   SOURCE ${TP_CL} DEFINES TP_CROSS=1 M=16 K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_SUM=4
                                           TP_MROWS=32 TP_CHUNK_FLAG=1)
endforeach()
i8_order_defs(124160 _rr_km)
b70_variant(dflash ROLE rerank 5120 124160 16 0 NAME df_rerank_R15_K5120_U124160_C16_Q4_B0 BUILD_IF DFLASH_TP_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=5120 USED=124160 C=16 IN_BASE=0u N=124160 ${_rr_km})
b70_variant(dflash ROLE rerank 5120 123917 16 124160 NAME df_rerank_R15_K5120_U123917_C16_Q4_B124160
                 BUILD_IF DFLASH_TP_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=5120 USED=123917 C=16 IN_BASE=124160u N=124160 ${_rr_km})
# ==== DFlash under tensor parallel (`--parallel tp --spec dflash`, Qwen3.8) ==== (end) ====

# ==== Kolibri-1 decode (model::kolibri1()) ======================= (begin) ====
# Kolibri-only kernels live in
# src/kernels/kolibri/ and are named `kol_*` with every shape define in the name
# (src/kernels/kolibri_kernels.h is the host half); the reused sources run at Kolibri's shapes:
#   gemv.cl         q||k||v 2560x7168 (S2 L0), o_proj 6144x2560 (S4 L0) - the int4 attention arm
#   gemv_bf16.cl    the bf16 attention arm's two rows, the router 2560 -> 512 rows (384 + 128 zero;
#                   fp32 logits), lm_head 2560 -> 128000 (fp32 accumulation and logits: head_dtype float32)
#   gemv_i8w.cl     the int8 lm_head
#   prep.cl         prep_res_fold at K 2560: SP0 (after embed_gather, over the MoE output) and with
#                   ZERO_RESID over o_proj's S slices (the sandwich: the sub-block's own row and Σ²)
#   embed_gather.cl / argmax.cl at Kolibri's vocabulary 128000 (fully used)
# What a Kolibri decode list binds (runtime/kolibri/kolibri_capture.cc): 15 launches per layer under
# flash, 17 under B70_KOLIBRI_ATTN=eager, + embed + fold + 4 at the head: 756 / 856 at 50 layers.
option(B70_KOLIBRI "build the Kolibri-1 decode variants" ON)
set(KOL_CL ${CMAKE_CURRENT_SOURCE_DIR}/kolibri)
if(B70_KOLIBRI)
  add_gemv_variant(1 2560 7168 2 0)            # q||k||v int4        S2 L0
  add_gemv_variant(1 6144 2560 4 0)            # o_proj int4         S4 L0
  add_prep_res_fold(1 2560 0 20)
  add_gemv_bf16_variant(1 2560 7168 64 1)      # q||k||v bf16 (bf16 arm)
  add_gemv_bf16_variant(1 6144 2560 64 1)      # o_proj bf16
  add_gemv_bf16_variant(1 2560 512 16 16)      # the router, rows 384..511 zero; fp32 logits
  add_gemv_bf16_variant(1 2560 128000 64 1)    # lm_head bf16 (fp32 accumulation and logits = head_dtype float32)
  add_gemv_i8w_variant(1 2560 128000)          # lm_head int8
endif()
b70_variant(kolibri NAME gemv_M1_K2560_N7168_S2_L0 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME gemv_M1_K6144_N2560_S4_L0 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME prep_res_fold_M1_K2560_SP0_G20 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME gemv_bf16_M1_K2560_N7168 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME gemv_bf16_M1_K6144_N2560 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME gemv_bf16_M1_K2560_N512_C16_S16 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME gemv_bf16_M1_K2560_N128000 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri NAME gemv_i8w_M1_K2560_N128000 BUILD_IF B70_KOLIBRI)
# prep_res_fold ..._Z: o_proj's S slices (S4 int4, S1 bf16) into its own row `a` and Σa²
foreach(SP 1 4)
  b70_variant(kolibri ROLE fold_zero 1 ${SP} NAME prep_res_fold_M1_K2560_SP${SP}_G20_Z BUILD_IF B70_KOLIBRI
              SOURCE ${PREP_CL}
              DEFINES M=1 K=2560 S_PREV=${SP} FOLD_G=20 ZERO_RESID=1)
endforeach()
b70_variant(kolibri ROLE embed 1 NAME kol_embed_gather_M1_D2560_V128000 BUILD_IF B70_KOLIBRI
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
            DEFINES ${CTRL_DEFINES} M=1 HIDDEN=2560 VOCAB=128000)
set(KOL_ARGMAX_DEFINES ${CTRL_DEFINES} VOCAB=128000 VOCAB_USED=128000)
b70_variant(kolibri ROLE argmax1 1 NAME kol_argmax_stage1_M1_N128000_V128000 BUILD_IF B70_KOLIBRI
            SOURCE ${ARGMAX_CL} DEFINES ${KOL_ARGMAX_DEFINES} M=1)
b70_variant(kolibri ROLE argmax2 NAME kol_argmax_stage2_N128000 BUILD_IF B70_KOLIBRI
            SOURCE ${ARGMAX_CL} DEFINES ${KOL_ARGMAX_DEFINES})
# A sampled row's candidates (runtime::TopLogits): df_candidate's top 128 a row (C at least generation_config.json's
# default top-k 128) over the head's 128000 rows, the ids the tokenizer defines (127998) only - the host's sampling mask.
b70_variant(kolibri ROLE candidate NAME df_candidate_R7_N128000_U127998_K128 BUILD_IF B70_KOLIBRI
            SOURCE ${DF_DIR}/df_candidate.cl DEFINES R=7 N=128000 USED=127998 C=128)
# kol_prep.cl: the norm's stage B (plain w, x̂ rounded first), the post norm + residual add, the
# attention prep (q/k head norm, RoPE in the sliding layers only, the ring or the growing cache).
b70_variant(kolibri ROLE norm 1 NAME kol_norm_M1_K2560_G20_W20 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=1 K=2560 NORM_G=20 NORM_WGS=20)
b70_variant(kolibri ROLE post_add 1 NAME kol_post_add_M1_K2560_G20 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=1 K=2560 POST_G=20)
set(KOL_HEADS Q_HEADS=48 KV_HEADS=4 HD=128)
foreach(S 1 2)          # S 2: the int4 arm's q||k||v split-K; S 1: the bf16 arm (gemv_bf16 writes [M][N])
  b70_variant(kolibri ROLE attn_prep 1 ${S} 1 NAME kol_attn_prep_M1_N7168_S${S}_Q48KV4_R4096 BUILD_IF B70_KOLIBRI
              SOURCE ${KOL_CL}/kol_prep.cl
              DEFINES ${CTRL_DEFINES} M=1 QKV_N=7168 QKV_S=${S} ${KOL_HEADS} SLIDING=1 RING=4096)
  b70_variant(kolibri ROLE attn_prep 1 ${S} 0 NAME kol_attn_prep_M1_N7168_S${S}_Q48KV4_F BUILD_IF B70_KOLIBRI
              SOURCE ${KOL_CL}/kol_prep.cl
              DEFINES ${CTRL_DEFINES} M=1 QKV_N=7168 QKV_S=${S} ${KOL_HEADS} SLIDING=0 RING=0)
endforeach()
# kol_moe.cl: the 384-expert router on 512 slots / 256 lanes, the MoE block with the bf16 shared slot.
set(KOL_ROUTE kol_route_M1_E384_T6_N512_L256)
b70_variant(kolibri ROLE route 1 NAME ${KOL_ROUTE} BUILD_IF B70_KOLIBRI SOURCE ${KOL_CL}/kol_moe.cl
            DEFINES M=1 ROUTE_E=384 ROUTE_K=6 ROUTE_WG=256 ROUTE_EPL=2 ROUTE_LN=512)
b70_variant(kolibri ROLE moe 1 NAME kol_moe_M1_E384_T6_D2560_I512_SH BUILD_IF B70_KOLIBRI SOURCE ${KOL_CL}/kol_moe.cl
            DEFINES M=1 MOE_E=384 MOE_K=6 HIDDEN=2560 INTER=512 UP_KS=4 DN_KS=2)
# kol_attn.cl (flash), sliding and full.
b70_variant(kolibri ROLE attn 1 1 ${ATTN_V2_TGT} NAME kol_attn_M1_T${ATTN_V2_TGT}_Q48KV4_W513_R4096 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_CL}/kol_attn.cl
            DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} Q_HEADS=48 KV_HEADS=4 WINDOW=513 RING=4096)
b70_variant(kolibri ROLE attn 1 0 ${ATTN_V2_TGT} NAME kol_attn_M1_T${ATTN_V2_TGT}_Q48KV4_F BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_CL}/kol_attn.cl
            DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} Q_HEADS=48 KV_HEADS=4 WINDOW=0 RING=0)
# Its rows are the kolibri kernel table (cmake/kernel_table.cmake): what a decode list binds
# (kernels::kolibri::decode_variants; kolibri_variant_names_test), and the sampled rows' candidates.
b70_write_variant_table(kolibri kernels::kolibri kDecodeVariants B70_KOLIBRI_DECODE_KERNELS)
# ==== Kolibri-1 decode ============================================ (end) ====
# Muse Glimmer 1.5's kernels between the GEMVs (muse/muse_prep.cl), a sliding layer's build (RoPE, the 8192-row ring)
# and a global one's (NoPE, the 4-bit K/V round trip, the cache by position); and its decode attention
# (muse/muse_attn.cl) at 32 / 2 heads - the 2048-key window including the query in 34 blocks of 64 over the 8192-row
# ring, the global layers over every key.
set(MUSE_PREP_DEFINES ${CTRL_DEFINES} M=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
    RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f)
add_ocloc_kernel(muse_prep_M1_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${MUSE_PREP_DEFINES} WINDOW=2048 RING=8192)
add_ocloc_kernel(muse_prep_M1_W0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${MUSE_PREP_DEFINES} WINDOW=0 RING=0)
add_ocloc_kernel(muse_attn_M1_T34_Q32KV2_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_attn.cl
                 DEFINES ${CTRL_DEFINES} M=1 TGT=34 Q_HEADS=32 KV_HEADS=2 WINDOW=2048 RING=8192
                 OPTIONS -cl-intel-256-GRF-per-thread)
# The prompt pass, a chunk of up to 4096 rows (PF_C): muse_prep.cl at M 4096 (each linear's output one fp32 slice, the
# pf_gemm_T0 GEMM's; muse_dequant makes its bf16 weights), and muse/muse_pf_attn.cl's flash attention at 32 / 2 heads -
# the 2048-key window over the 8192-row ring (a chunk's 4096 rows and the window before them fit it), the global
# layers over the cache.
add_ocloc_kernel(muse_prep_M4096_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192)
add_ocloc_kernel(muse_prep_M4096_W0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0)
add_ocloc_kernel(muse_prep_M4096_I8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 OUT_I8=1 HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2
                         VOCAB=202048 RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192)
add_ocloc_kernel(muse_pf_attn_Q32KV2_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_attn.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=32 KV_HEADS=2 PF_C=4096 WINDOW=2048 RING=8192 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_pf_attn_Q32KV2_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_attn.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=32 KV_HEADS=2 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_pf_attn_Q32KV2_F_SPLIT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_attn.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=32 KV_HEADS=2 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1 SPLIT=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_pf_gemm_fq4_A8_B1_S4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_gemm.cl
                 DEFINES NA=8 NB=1 SN=4 PFD=2 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_pf_gemm_w4a8_RG8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_gemm_w4a8.cl
                 DEFINES RASTER_G=8 OPTIONS -cl-intel-256-GRF-per-thread)
# argmax.cl over the 202,048 logits (every id a token)
add_ocloc_kernel(muse_argmax_stage1_M1 SOURCE ${ARGMAX_CL} DEFINES ${CTRL_DEFINES} VOCAB=202048 VOCAB_USED=202048 M=1)
add_ocloc_kernel(muse_argmax_stage2 SOURCE ${ARGMAX_CL} DEFINES ${CTRL_DEFINES} VOCAB=202048 VOCAB_USED=202048)
add_ocloc_kernel(muse_argmax_stage2_W16 SOURCE ${ARGMAX_CL}
                 DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 VOCAB=202048 VOCAB_USED=202048)
add_ocloc_kernel(muse_attn_M1_T128_Q32KV2_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_attn.cl
                 DEFINES ${CTRL_DEFINES} M=1 TGT=128 Q_HEADS=32 KV_HEADS=2 WINDOW=0 RING=0
                 OPTIONS -cl-intel-256-GRF-per-thread)
# Multi-row verify kernels for Muse Glimmer 1.5 (M = 2, 4, 8, 16): same split-K S and per-row arithmetic as M = 1, a
# global layer's keys in the one-row step's 128 blocks, so every verify row is bitwise the plain one-row step
# (verified by muse_verify_rows_bitwise_test).
set(B70_MUSE_VERIFY_SHAPES 6656:8704:2 4096:6656:4 6656:39936:1 19968:6656:4 6656:202048:4)
set(_muse_verify_kernels)
foreach(_m 2 4 8 16)
  set(_vopts)
  if(_m GREATER_EQUAL 8)
    set(_vopts OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  foreach(_spec IN LISTS B70_MUSE_VERIFY_SHAPES)
    string(REPLACE ":" ";" _kns ${_spec})
    list(GET _kns 0 _k)
    list(GET _kns 1 _n)
    list(GET _kns 2 _s)
    add_ocloc_kernel(gemv_fq4_M${_m}_K${_k}_N${_n}_S${_s} SOURCE ${GEMV_CL}
                     DEFINES M=${_m} K=${_k} N=${_n} S=${_s} LAYOUT=0 GEMV_FQ4=1 FQ4_SIGNED=1 GEMV_XBCAST=1
                             GEMV_BLOCK2D=8 GEMV_AHEAD=1 ${_vopts})
    list(APPEND _muse_verify_kernels kernel_gemv_fq4_M${_m}_K${_k}_N${_n}_S${_s})
  endforeach()
  add_ocloc_kernel(muse_prep_M${_m}_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192)
  add_ocloc_kernel(muse_prep_M${_m}_W0 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=19968 Q_HEADS=32 KV_HEADS=2 VOCAB=202048
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0)
  add_ocloc_kernel(muse_attn_M${_m}_T34_Q32KV2_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=34 Q_HEADS=32 KV_HEADS=2 WINDOW=2048 RING=8192
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(muse_attn_M${_m}_T128_Q32KV2_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=128 Q_HEADS=32 KV_HEADS=2 WINDOW=0 RING=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND _muse_verify_kernels kernel_muse_prep_M${_m}_W2048_R8192 kernel_muse_prep_M${_m}_W0
       kernel_muse_attn_M${_m}_T34_Q32KV2_W2048_R8192 kernel_muse_attn_M${_m}_T128_Q32KV2_F)
endforeach()
set(B70_MUSE_VERIFY_KERNELS ${_muse_verify_kernels} CACHE INTERNAL "Muse Glimmer 1.5 M=2/4/8/16 verify device binaries")
# Muse Glimmer 1.5 small-M XMX DPAS linear kernels and DFlash 2 drafter binaries (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant,
# block 16, 5 sliding layers, hidden 6656, 32 / 8 heads x 128, intermediate 19968, fractional_q4 g256 linears + bf16 conv/selector).
add_ocloc_kernel(muse_sm_fq4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_sm_fq4.cl
                 DEFINES FQ_KS=4 MAX_M=16 USE_16R=1 PACK_U16=1)
add_ocloc_kernel(muse_sm_fq4_M8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_sm_fq4.cl
                 DEFINES FQ_KS=4 MAX_M=8 USE_16R=0 PACK_U16=0 SKIP_BF16=1)
add_ocloc_kernel(muse_sm_fq4_KS3_M8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_sm_fq4.cl
                 DEFINES FQ_KS=3 MAX_M=8 USE_16R=0 PACK_U16=0 SKIP_BF16=1)
add_ocloc_kernel(muse_sm_fq4_KS3_M16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_sm_fq4.cl
                 DEFINES FQ_KS=3 MAX_M=16 USE_16R=1 PACK_U16=1 SKIP_BF16=1)
add_ocloc_kernel(muse_df_embed SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_df_embed.cl
                 DEFINES H=6656 CTRL_CUR=32)
add_ocloc_kernel(muse_df_prep_M16 SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 H=6656 WG=256 EPS=1e-05f VOCAB=202048 GROUP=16
                         CTAPS=2 INTER=19968 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1)
add_ocloc_kernel(muse_df_attn_part_M16 SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_df_attn_reduce_M16 SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4)
add_ocloc_kernel(muse_df_proj_wide SOURCE ${DF_DIR}/df_proj_wide.cl
                 DEFINES H=6656 WG=256 EPS=1e-05f NKV=8 HD=128 RING=2048 ROPE_INV=1)
add_ocloc_kernel(muse_df_topk SOURCE ${DF_DIR}/df_topk.cl
                 DEFINES N=202048 USED=202048 R=15 TOPK=16)
add_ocloc_kernel(muse_df_select_M16 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} CTRL_CUR8=2 MAXR=16 TOPK=16 QS=16 V2=1 RANK=256 VROWS=202048)
set(B70_MUSE_DFLASH_KERNELS kernel_muse_sm_fq4 kernel_muse_sm_fq4_M8 kernel_muse_sm_fq4_KS3_M8
    kernel_muse_sm_fq4_KS3_M16 kernel_muse_argmax_stage2_W16 kernel_muse_df_embed kernel_muse_df_prep_M16
    kernel_muse_df_attn_part_M16 kernel_muse_df_attn_reduce_M16 kernel_muse_df_proj_wide kernel_muse_df_topk
    kernel_muse_df_select_M16 CACHE INTERNAL "Muse Glimmer 1.5 DFlash 2 drafter device binaries")
# Muse Glimmer 1.5 two-card tensor parallel (`--parallel tp`): per-card widths Q=16, KV=1, INTER=9984, VOCAB=101024;
# DFlash 2 drafter splits to Q=16, KV=4, INTER=9984 with fused P2P mailbox conv-add and GPU top-16 merge -> df_select.
set(_muse_tp_kernels)
foreach(_m 1 2 4 8 16)
  add_ocloc_kernel(muse_prep_M${_m}_W2048_R8192_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192 TP_WORLD=2)
  add_ocloc_kernel(muse_prep_M${_m}_W0_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                           RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0 TP_WORLD=2)
  add_ocloc_kernel(muse_attn_M${_m}_T34_Q16KV1_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=34 Q_HEADS=16 KV_HEADS=1 WINDOW=2048 RING=8192
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # A global layer's keys in 128 blocks at every row count: a row's block cut is the one-row step's.
  add_ocloc_kernel(muse_attn_M${_m}_T128_Q16KV1_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${_m} TGT=128 Q_HEADS=16 KV_HEADS=1 WINDOW=0 RING=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND _muse_tp_kernels kernel_muse_prep_M${_m}_W2048_R8192_TP kernel_muse_prep_M${_m}_W0_TP
       kernel_muse_attn_M${_m}_T34_Q16KV1_W2048_R8192 kernel_muse_attn_M${_m}_T128_Q16KV1_F)
endforeach()
add_ocloc_kernel(muse_prep_M4096_W2048_R8192_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192 TP_WORLD=2)
add_ocloc_kernel(muse_prep_M4096_W0_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1 VOCAB=101024
                         RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=0 RING=0 TP_WORLD=2)
add_ocloc_kernel(muse_prep_M4096_I8_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_prep.cl
                 DEFINES ${CTRL_DEFINES} M=4096 PART_BF16=1 OUT_I8=1 HIDDEN=6656 INTER=9984 Q_HEADS=16 KV_HEADS=1
                         VOCAB=101024 RMS_EPS=1e-5f POST_EPS=1e-8f QK_SCALE=3.87f WINDOW=2048 RING=8192 TP_WORLD=2)
add_ocloc_kernel(muse_pf_attn_Q16KV1_W2048_R8192 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_attn.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=16 KV_HEADS=1 PF_C=4096 WINDOW=2048 RING=8192 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_pf_attn_Q16KV1_F SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_attn.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=16 KV_HEADS=1 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_pf_attn_Q16KV1_F_SPLIT SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_pf_attn.cl
                 DEFINES KT=64 RPW=2 Q_HEADS=16 KV_HEADS=1 PF_C=4096 WINDOW=0 RING=0 EXP2=1 Q_REG=1 PIPE_QK=1 SPLIT=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
foreach(_b 0 101024)
  add_ocloc_kernel(muse_tp_argmax_B${_b} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tp.cl
                   DEFINES ${CTRL_DEFINES} CTRL_OUTV=20 TP_ARGMAX=1 VOCAB=101024 VOCAB_USED=101024 ID_BASE=${_b})
  add_ocloc_kernel(muse_tp_argmax_W16_B${_b} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tp.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_OUTV=128 TP_ARGMAX=1 VOCAB=101024
                           VOCAB_USED=101024 ID_BASE=${_b})
  add_ocloc_kernel(muse_df_topk_B${_b} SOURCE ${DF_DIR}/df_topk.cl
                   DEFINES N=101024 USED=101024 R=15 TOPK=16 ID_BASE=${_b}u)
  list(APPEND _muse_tp_kernels kernel_muse_tp_argmax_B${_b} kernel_muse_tp_argmax_W16_B${_b}
       kernel_muse_df_topk_B${_b})
endforeach()
add_ocloc_kernel(muse_df_embed_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/muse/muse_df_embed.cl
                 DEFINES H=6656 CTRL_CUR=32 TP_WORLD=2)
add_ocloc_kernel(muse_df_prep_M16_TP SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 H=6656 WG=256 EPS=1e-05f VOCAB=202048 GROUP=16
                         CTAPS=2 INTER=9984 NH=16 NKV=4 HD=128 RING=2048 ROPE_INV=1)
add_ocloc_kernel(muse_df_attn_part_M16_TP SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 KS=1
                         BLK2D=1 RB2=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(muse_df_attn_reduce_M16_TP SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${DS_CTRL_DEFINES} ${DCTL_DEFINES} M=16 NH=16 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4)
add_ocloc_kernel(muse_df_proj_wide_TP SOURCE ${DF_DIR}/df_proj_wide.cl
                 DEFINES H=6656 WG=256 EPS=1e-05f NKV=4 HD=128 RING=2048 ROPE_INV=1)
list(APPEND _muse_tp_kernels kernel_muse_prep_M4096_W2048_R8192_TP kernel_muse_prep_M4096_W0_TP
     kernel_muse_prep_M4096_I8_TP kernel_muse_pf_attn_Q16KV1_W2048_R8192 kernel_muse_pf_attn_Q16KV1_F
     kernel_muse_pf_attn_Q16KV1_F_SPLIT kernel_muse_df_embed_TP kernel_muse_df_prep_M16_TP
     kernel_muse_df_attn_part_M16_TP kernel_muse_df_attn_reduce_M16_TP kernel_muse_df_proj_wide_TP)
set(B70_MUSE_TP_KERNELS ${_muse_tp_kernels} CACHE INTERNAL "Muse Glimmer 1.5 TP=2 device binaries")

# ==== Kolibri-1 prefill ==== (begin) ====
# Kolibri-only sources in src/kernels/kolibri/:
#   kol_pf_moe.cl     the 384-expert sort (ids as ushort, two experts a lane), gather, the dequant of a
#                     weight batch (block 384 = the bf16 shared expert, copied), the combine into `mo`
#   kol_pf_attn.cl    the windowed flash attention over the 4096-slot ring (sliding) and the growing
#                     cache (full), DPAS flash walk at head_dim 128 and GQA 12, no gate; and
#                     its eager twin
#   (prefill/slab_bf16.cl: the bf16 attention arm's slabs with a zero-padded tail, o_proj's 512 columns)
# Reused at Kolibri's shapes: kol_prep.cl at M = 2048 (kernels::kolibri::kPfC: the norm, the post-add,
# the attention prep at S 1), prefill/pf_embed.cl, prefill/pf_prep.cl's pf_res_fold (SP0, and _Z over
# o_proj's one slice), prefill/pf_gemv_bf16.cl (the router at decode's {16, 16} tiling),
# prefill/pf_moe_gemm.cl (gate||up 2560 x 1024 SiLU, down 512 x 2560), prefill/slab_dequant_int4.cl (the int4
# arm's layout-0 slabs) and the shape-free pf_gemm_T0. The route is Kolibri's decode binary on grid (1, C).
# What a Kolibri prefill chunk binds: runtime/kolibri/kolibri_prefill.cc (45 launches a layer + 2,
# 2252 at 50 layers; derived in runtime/kolibri/kolibri_sizes.cc).
set(KOL_PF_SRC ${CMAKE_CURRENT_SOURCE_DIR}/kolibri)
set(KOL_PF_REUSE ${CMAKE_CURRENT_SOURCE_DIR}/prefill)
b70_variant(kolibri_prefill ROLE embed NAME kol_pf_embed_gather_D2560_V128000 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_REUSE}/pf_embed.cl DEFINES HIDDEN=2560 VOCAB=128000)
b70_variant(kolibri_prefill NAME pf_res_fold_K2560_SP0_G20 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_REUSE}/pf_prep.cl DEFINES K=2560 S_PREV=0 FOLD_G=20)
b70_variant(kolibri_prefill ROLE int4_slab 6144 2560 NAME pf_int4_slab_K6144_N2560 BUILD_IF B70_KOLIBRI
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_dequant_int4.cl DEFINES K=6144 N=2560)
b70_variant(kolibri_prefill NAME pf_res_fold_K2560_SP1_G20_Z BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_REUSE}/pf_prep.cl DEFINES K=2560 S_PREV=1 FOLD_G=20 ZERO_RESID=1)
b70_variant(kolibri_prefill ROLE int4_slab 2560 7168 NAME pf_int4_slab_K2560_N7168 BUILD_IF B70_KOLIBRI
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_dequant_int4.cl DEFINES K=2560 N=7168)
foreach(row "2560 7168" "6144 2560")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  b70_variant(kolibri_prefill ROLE bf16_slab ${K} ${N} NAME kol_pf_bf16_slab_K${K}_N${N} BUILD_IF B70_KOLIBRI
              SOURCE ${KOL_PF_REUSE}/slab_bf16.cl DEFINES K=${K} N=${N})
endforeach()
b70_variant(kolibri_prefill ROLE norm 2048 NAME kol_norm_M2048_K2560_G20_W20 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_SRC}/kol_prep.cl DEFINES M=2048 K=2560 NORM_G=20 NORM_WGS=20)
b70_variant(kolibri_prefill ROLE post_add 2048 NAME kol_post_add_M2048_K2560_G20 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_SRC}/kol_prep.cl DEFINES M=2048 K=2560 POST_G=20)
set(KOL_PF_HEADS Q_HEADS=48 KV_HEADS=4 HD=128)
b70_variant(kolibri_prefill ROLE attn_prep 2048 1 1 NAME kol_attn_prep_M2048_N7168_S1_Q48KV4_R4096 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_SRC}/kol_prep.cl
                 DEFINES ${CTRL_DEFINES} M=2048 QKV_N=7168 QKV_S=1 ${KOL_PF_HEADS} SLIDING=1 RING=4096)
b70_variant(kolibri_prefill ROLE attn_prep 2048 1 0 NAME kol_attn_prep_M2048_N7168_S1_Q48KV4_F BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_SRC}/kol_prep.cl
                 DEFINES ${CTRL_DEFINES} M=2048 QKV_N=7168 QKV_S=1 ${KOL_PF_HEADS} SLIDING=0 RING=0)
# The flash attention: sliding (window 513 over the ring) and full, the default (fp32 scores and
# probabilities, natural exp). 256 GRF as pf_flash_attn.
foreach(SL 1 0)
  if(SL)
    set(_n kol_pf_flash_attn_Q48KV4_W513_R4096)
    set(_w WINDOW=513 RING=4096)
  else()
    set(_n kol_pf_flash_attn_Q48KV4_F)
    set(_w WINDOW=0 RING=0)
  endif()
  b70_variant(kolibri_prefill ROLE flash ${SL} 0 NAME ${_n} BUILD_IF B70_KOLIBRI SOURCE ${KOL_PF_SRC}/kol_pf_attn.cl
                   DEFINES KT=64 RPW=8 HPW=4 Q_HEADS=48 KV_HEADS=4 EXP2=0 EAGER=0 ${_w}
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(kolibri_prefill ROLE moe NAME kol_pf_moe_E384_T6_D2560_I512_L256 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_SRC}/kol_pf_moe.cl
                 DEFINES PF_E=384 PF_K=6 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=512 TM=32 KC=2048)
b70_variant(kolibri_prefill NAME pf_moe_router_K2560_N512 BUILD_IF B70_KOLIBRI
            SOURCE ${KOL_PF_REUSE}/pf_gemv_bf16.cl DEFINES K=2560 N=512 COLS_PER_WG=16 KSPLIT=16)
b70_variant(kolibri_prefill NAME pf_moe_gemm_K2560_N1024_SILU BUILD_IF B70_KOLIBRI SOURCE ${KOL_PF_REUSE}/pf_moe_gemm.cl
                 DEFINES K=2560 N=1024 TM=32 SILU_EPI=1 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(kolibri_prefill NAME pf_moe_gemm_K512_N2560 BUILD_IF B70_KOLIBRI SOURCE ${KOL_PF_REUSE}/pf_moe_gemm.cl
                 DEFINES K=512 N=2560 TM=32 OPTIONS -cl-intel-256-GRF-per-thread)
# ==== Kolibri-1 prefill ==== (end) ====

# ==== Qwen3.8-Flash-Next decode (model::qwen4exp()) ==== (begin) ====
# prep.cl takes -DGDN_GATE_SIGMOID (prep_gated_head's sigmoid gate, the `_SIG`
# binary). Family-only kernels live in src/kernels/qwen4exp/ and are named `q4_*` with
# every shape define in the name (src/kernels/qwen4exp_kernels.h is the host half); the reused sources run at this
# family's shapes:
#   gemv.cl         qkv||z 2560x16384 (S1 L0: gdn_step / prep_gated_head read S 1), q||gate||k||v 2560x13312 (S2 L0),
#                   out_proj / o_proj 6144x2560 (S8 L0) - int4 g64
#   gemv_bf16.cl    the MTP head's bf16 dense rows (13312, 6144x2560 at M = 1), the HC down||inject {10240, 336} and the
#                   final mixer's down {10240, 320} (the kernels test's bf16 comparison), the indexer 2560 -> 640, the router + shared gate 2560 -> 528, a||b
#                   2560 -> 128, the PLE key||value 2560 -> 12800, lm_head 2560 -> 248320
#   gemv_i8w.cl     the int8 lm_head
#   gdn_step.cl / argmax.cl   Qwen3.8's own binaries (gdn_step_M1: 16 / 48 heads, 10240 conv rows; argmax_stage1_M1:
#                   vocab 248320 / 248077 used) - bound by name, nothing built here
#   attn.cl         attn_prep at 24 q / 2 kv heads (q / k (1 + w) norms, partial RoPE 64, the KV write, the gate),
#                   QKV_S 2 (int4) and 1 (bf16: the MTP head)
#   attn_v2.cl      at 24 / 2 for bench only (qwen4exp_kernels_test --bench-attn); never bound
#   embed_gather.cl at hidden 2560, vocab 248320
# What a decode list binds (runtime/qwen4exp/qwen4exp_capture.cc): 15 launches a GDN layer, 19 a QSA layer (18
# under B70_Q4_ATTN=eager), + 4 on the PLE layer, + embed + 6 at the head: 779 at 48 layers (derived).
# One row count's decode set: at M = 1 and verify lists at M = 2..4, by the same names and defines.
# The MTP head's bf16 o_proj 6144 x 2560 (its draft step, M = 1) is Kolibri's o_proj binary: built here at M = 1 only without
# Kolibri (the int4 one is S8 here, Kolibri's S4).
# q4_hc_combine_norm's decode form with a barrier a tree step (q4_hc.cl HC_TREE 0; qwen4exp_kernels_test
# --bench-hc-norm-tree): the mixer's (_S8) and, WITH_Y, the MoE's (_Y) combine + norm at MM rows, named + _T0 before the
# shape tag H; ARGN: the Control and shape defines. B70_Q4_HC_T0_KERNELS lists them.
function(add_hc_norm_t0 MM WITH_Y H)
  set(_tags S8)
  if(WITH_Y)
    list(APPEND _tags Y)
  endif()
  foreach(_tag IN LISTS _tags)
    set(_src HC_SRC=1 SRC_S=8)
    if(_tag STREQUAL Y)
      set(_src HC_SRC=2)
    endif()
    set(_name q4_hc_combine_norm_M${MM}_${_tag}_T0${H})
    if(NOT TARGET kernel_${_name})
      add_ocloc_kernel(${_name} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${ARGN} M=${MM} ${_src} HC_NORM=1 HC_TREE=0)
    endif()
    set_property(GLOBAL APPEND PROPERTY B70_Q4_HC_T0_KERNELS kernel_${_name})
  endforeach()
endfunction()
function(add_q4_decode_rows MM)
  add_gemv_variant(${MM} 2560 16384 1 0)            # qkv||z int4                     S1 L0 (fixed)
  add_gemv_variant(${MM} 2560 13312 2 0)            # q||gate||k||v int4                          S2 L0
  add_gemv_variant(${MM} 6144 2560 8 0)             # out_proj / o_proj int4          S8 L0
  if(MM GREATER 1 OR NOT B70_KOLIBRI)   # Kolibri builds only the one row
    add_gemv_bf16_variant(${MM} 6144 2560 64 1)     # the MTP head's o_proj bf16 (at M rows: a draft step over several requests)
  endif()
  add_gemv_bf16_variant(${MM} 2560 128 16 16)       # a||b {16, 16}
  add_gemv_bf16_variant(${MM} 2560 13312 64 1)      # the MTP head's q||gate||k||v bf16
  # the HC down || block_inject (324 rows used) and the final mixer's down in bf16: the kernels test's comparison for
  # the int8 form the lists bind
  add_gemv_bf16_variant(${MM} 10240 336 16 16)
  add_gemv_bf16_variant(${MM} 10240 320 16 16)
  add_gemv_bf16_variant(${MM} 2560 640 16 16)       # the indexer's index_qk_proj
  add_gemv_bf16_variant(${MM} 2560 528 16 16)       # the router (512) + shared_expert_gate (row 512), zero to 528
  add_gemv_bf16_variant(${MM} 2560 12800 64 1)      # the PLE key || value projections
  add_gemv_bf16_variant(${MM} 2560 248320 64 1)     # lm_head bf16
  add_gemv_i8w_variant(${MM} 2560 248320)           # lm_head int8
  add_ocloc_kernel(embed_gather_M${MM}_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2560 VOCAB=248320)
  add_ocloc_kernel(prep_gated_head_M${MM}_SIG SOURCE ${PREP_CL} DEFINES M=${MM} GDN_GATE_SIGMOID=1)
  add_ocloc_kernel(attn_prep_M${MM}_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS})
  add_ocloc_kernel(attn_prep_M${MM}_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
  # the target's M-RoPE twin (MROPE_DECODE_DEFINES; the MTP head's _S1 keeps index positions)
  add_ocloc_kernel(attn_prep_M${MM}_Q24KV2_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
  # q4_hc.cl: the combine + grouped norm by what it folds (_E embedding, _S<S> the mixer's slices, _Y the MoE's y,
  # _X nothing; _NN without the norm) and the up-mix (_I with the 4 inject rows; the final mixer without).
  add_ocloc_kernel(q4_hc_combine_norm_M${MM}_E SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=0 HC_NORM=1)
  foreach(S 1 8)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_S${S} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=1 SRC_S=${S} HC_NORM=1)
  endforeach()
  add_ocloc_kernel(q4_hc_combine_norm_M${MM}_Y SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1)
  add_ocloc_kernel(q4_hc_combine_norm_M${MM}_Y_NN SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=0)
  add_ocloc_kernel(q4_hc_combine_norm_M${MM}_X SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=3 HC_NORM=1)
  # The up-mix on sub-group block reads (_B), a work-group a row - at one row its 10 k-groups over 5 sub-groups
  # (UP_KSL 5), at the verify rows three k-groups read ahead (UP_PF 3), both bitwise (q4_hc.cl); int8 form (the lists'
  # only one;
  # the bf16 _B builds are the kernels test's comparison) - the up-mix over int8 up tiles (_Q8) and the down||inject /
  # final mixer's down GEMV (q4_hc_down_i8, in gemv_bf16's place; KS32: 32 sub-groups split a tile's K,
  # kernels::qwen4exp::kHcDownI8Ks)
  add_ocloc_kernel(q4_hc_up_mix_M${MM}_I_B SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_BLK=1)
  add_ocloc_kernel(q4_hc_up_mix_M${MM}_B SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_BLK=1)
  if(MM EQUAL 1)
    set(_upf UP_KSL=5)
  else()
    set(_upf UP_PF=3)
  endif()
  add_ocloc_kernel(q4_hc_up_mix_M${MM}_I_Q8_B SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 ${_upf})
  add_ocloc_kernel(q4_hc_up_mix_M${MM}_Q8_B SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 ${_upf})
  foreach(N 336 320)
    add_ocloc_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32 SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32)
    if(MM EQUAL 4)   # the rows split over work-groups (DN_MR): the lists' R2 (hc_down_i8_mr), R1 --bench-hc-rows's
      foreach(MR 1 2)
        add_ocloc_kernel(q4_hc_down_i8_M4_N${N}_KS32_R${MR} SOURCE ${Q4_CL}/q4_hc.cl
                         DEFINES ${CTRL_DEFINES} M=4 HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
      endforeach()
    endif()
  endforeach()
  # the down writes the activations (_A), the up-mix reads them: at one row the gated residual's pair (UP_KSL 5);
  # at 2..4 rows bench only (qwen4exp_kernels_test --bench-hc8: in lead 2's _R<M>C16 form)
  if(MM EQUAL 1)
    add_ocloc_kernel(q4_hc_up_mix_M1_I_Q8_B_A SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=1 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_ACT=1 ${_upf})
  else()
    add_ocloc_kernel(q4_hc_up_mix_M${MM}_I_R${MM}C16_Q8_B_A SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_ACT=1
                             UP_ROWS=${MM} UP_COLS=16)
  endif()
  add_ocloc_kernel(q4_hc_down_i8_M${MM}_N336_KS32_A SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=336 DN_KS=32 DN_ACT=1)
  # q4_ple.cl: the gather from host USM by the table's scale dtype (+ q4_ple_check).
  add_ocloc_kernel(q4_ple_gather_M${MM}_BF16 SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1)
  # _ST: the q rows staged by the host (--n-gram-location ssd), the table form's arithmetic
  add_ocloc_kernel(q4_ple_gather_M${MM}_BF16_ST SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_STAGED=1)
  add_ocloc_kernel(q4_ple_gather_M${MM}_F32 SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0)
  # q4_qsa.cl (prep, score, select), q4_qsa_attn.cl (attn + reduce).
  # _I4H: the indexer scored in int4 x int4 on DPAS after the 128-point Hadamard - the engine's form
  add_ocloc_kernel(q4_qsa_M${MM}_T512_W1024_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1)
  add_ocloc_kernel(q4_qsa_M${MM}_T512_W1024_MR_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1
                   ${MROPE_DECODE_DEFINES})
  if(MM EQUAL 1)   # the bf16 form: the kernel test's and bench's reference
    add_ocloc_kernel(q4_qsa_M${MM}_T512_W1024 SOURCE ${Q4_CL}/q4_qsa.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES})
  endif()
  add_ocloc_kernel(q4_qsa_attn_M${MM}_T32 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES})
  # q4_moe.cl: the 512-expert softmax route (two experts a lane), the 11-slot block by the shared expert's form:
  # int4 (_SH4) for the model's layers, bf16 (_SHB) for the MTP head's layer (its draft step, M = 1, direct).
  # UP_KS / DN_KS: kernels::qwen4exp::kUpKs / kDnKs.
  add_ocloc_kernel(q4_route_M${MM}_E512_T10_N528_L256 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
  # the CPU route's layers: the hand-off's host copies of x and the route written by the route (q4_moe.cl ROUTE_HANDOFF)
  add_ocloc_kernel(q4_route_M${MM}_E512_T10_N528_L256_HO SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
  add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I640_SH4 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
  if(MM EQUAL 1)   # the kernels test's --bench-moe flash-next: the K splits that divide 40 / 10 k-groups
    foreach(_ks "2;2" "8;2" "4;1" "2;1" "8;1" "1;1")
      list(GET _ks 0 _uk)
      list(GET _ks 1 _dk)
      add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I640_SH4_UK${_uk}_DK${_dk} SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=${_uk} DN_KS=${_dk} SHARED_BF16=0)
      set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_q4_moe_M1_E512_T10_D2560_I640_SH4_UK${_uk}_DK${_dk})
    endforeach()
  endif()
  # the MTP head's bf16 shared expert: one row (a draft step), 2..4 rows (one draft step over several requests)
  add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I640_SHB SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=1)
  # the expert tier's form - a routed expert's blocks through the layer's u64 table row
  add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0
                           Q4_EXPERT_TABLE=1)
  if(MM EQUAL 1)   # the host-RAM experts the CPU computes (q4_moe.cl CPU_ROUTE; M >= 2: the union's)
    add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I640_SH4_TBL_CPU SOURCE ${Q4_CL}/q4_moe.cl
                     DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0
                             Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
  endif()
endfunction()
if(B70_Q4EXP)
  set(Q4_CL ${CMAKE_CURRENT_SOURCE_DIR}/qwen4exp)
  set(Q4_FA_HEADS FA_Q_HEADS=24 FA_KV_HEADS=2)
  # LIST_ROW / COUNT_W / LISTMAX: kernels::qwen4exp::kListRow / kCountWord / kListMax; TGT: kAttnTgt.
  set(Q4_LIST_DEFINES LIST_ROW=2064 COUNT_W=2052)
  add_q4_decode_rows(1)
  add_ocloc_kernel(attn_v2_M1_T${ATTN_V2_TGT}_Q24KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                   DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${Q4_FA_HEADS})
  add_ocloc_kernel(q4_ple_block_M1 SOURCE ${Q4_CL}/q4_ple.cl DEFINES ${CTRL_DEFINES} M=1 PLE_BLOCK=1)   # the PLE block
  # the expert tier's load check (sampled block words through the table, once at construction)
  add_ocloc_kernel(q4_expert_check SOURCE ${Q4_CL}/q4_expert_check.cl)
  # the int3 routed experts (_X3: EXP_BITS 3, their inputs rotated - q4_exp_rot.cl): the one-card row for the kernels
  # test's host twin and --bench-moe (an int3 export runs under tp only), and the rotations
  add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I640_SH4_X3 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(q4_rot_x_D2560 SOURCE ${Q4_CL}/q4_exp_rot.cl DEFINES ROT_X=1 HIDDEN=2560)
  # the rotation ending in the rotated rows' 64-k group quantiser, from the hyper-connection fin's fp32 x (ROT_Q64)
  add_ocloc_kernel(q4_rot_x_quant_D2560 SOURCE ${Q4_CL}/q4_exp_rot.cl DEFINES ROT_X=1 HIDDEN=2560 ROT_Q64=1)
  add_ocloc_kernel(q4_rot_h_M1_I640 SOURCE ${Q4_CL}/q4_exp_rot.cl DEFINES ROT_H=1 ROT_ROWS=0 M=1 MOE_K=10 INTER=640)
endif()
# ==== Qwen3.8-Flash-Next decode ==== (end) ====

# ==== Qwen3.8-Flash-Next tensor parallel decode (`--parallel tp`) ==== (begin) ====
# A card's M = 1 decode list at model::q4_tp_card's shapes (runtime/qwen4exp/qwen4exp_capture.cc, tp;
# q4_qsa_attn.cl's Q4_Q_HEADS / Q4_KV_HEADS, q4_moe.cl's MOE_TP_PART):
#   linears  qkv||z 2560 x 8192 S1, q||gate||k||v 2560 x 6656 S2, out_proj / o_proj 3072 x 2560 (the card's K rows),
#            all int4 L0; the int8 head's vocabulary half 2560 x 124160 - bound on gemm_sm (the gemm_sm block's
#            GEMM_SM_Q4EXP_TP16 and GEMM_SM_Q4_TP_HEAD rows), as at every row count of the card's lists, out_proj /
#            o_proj with the send and tp_sum over its one slice (_S1 _W32); a||b, the HCs, router, indexer, PLE one card's
#   GDN      gdn_step_M1_GK8V24 (Qwen3.8's card: the same 8 / 24 heads and conv 5120) and prep_gated_head _SIG at 8 / 24
#   QSA      attn_prep at 12 q / 1 kv heads (S2), q4_qsa_attn + _reduce at 12 / 1
#   MoE      q4_moe at the half width 320 (DN_KS 1: 5 groups), each slot's fp32 partial (MOE_TP_PART), direct and _TBL,
#            a card each (RANK): the down sends its slots to the peer, q4_moe_finish waits, sums and runs the epilogue
#   tp.cl    tp_send + tp_sum at hidden 2560 per rank, the slices form: out_proj / o_proj's 4 local slices summed in one
#            card's S8 order into one row (the combine's _S1). With these and the MoE's wired sums every value is one
#            card's, bit for bit. tp_argmax per vocabulary half is Qwen3.8's
#   folded   out_proj / o_proj's gemv with tp_send folded in (_TP, GEMV_TP_SEND: chunk = one work-group's 64 columns
#            of a slice) and tp_sum waiting on those chunks (_sum_W64, TP_WIRE_COLS 64), the plain gemv and _sum:
#            qwen4exp_tp_wire_test's (no list binds the gemv rows: their sum order is not gemm_sm's)
if(B70_Q4EXP AND B70_TP)
  add_gemv_variant(1 2560 8192 1 0)
  add_gemv_variant(1 2560 6656 2 0)
  add_gemv_variant(1 3072 2560 4 0)   # one card's S8 slices 4r .. 4r + 3: the slices crossing is one card's chain
  add_gemv_variant(1 3072 2560 4 0 TP)
  add_gemv_variant(1 3072 2560 2 0)   # controls (qwen4exp_tp_wire_test): the S2 split
  add_gemv_variant(1 3072 2560 2 0 TP)
  add_gemv_i8w_variant(1 2560 124160)
  add_ocloc_kernel(prep_gated_head_M1_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=1 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  add_ocloc_kernel(attn_prep_M1_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=1 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attn_prep_M1_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=1 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(q4_qsa_attn_M1_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${CTRL_DEFINES} M=1 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  foreach(R 0 1)
    if(R EQUAL 0)   # the card's slots (MOE_TP_PART, _TP_L) and q4_moe_finish_mail's crossing of its combine
      set(_tl M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1)
      add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I320_SH4_TP_L SOURCE ${Q4_CL}/q4_moe.cl DEFINES ${_tl})
      add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1)
      # under tp: the card's host-RAM half experts computed on the CPU (q4_moe.cl CPU_ROUTE; M >= 2: the union's)
      add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L_CPU SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
      # an int3 layer's (_X3; no CPU route): the card's half experts and the SwiGLU rows' rotation, its block across the
      # cut finished through the MoE crossing's box (q4_exp_rot.cl ROT_TP)
      add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I320_SH4_TP_L_X3 SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(q4_moe_M1_E512_T10_D2560_I320_SH4_TBL_TP_L_X3 SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(q4_rot_h_M1_I320_TP SOURCE ${Q4_CL}/q4_exp_rot.cl
                       DEFINES ROT_H=1 ROT_ROWS=0 M=1 MOE_K=10 INTER=320 ROT_TP=1)
    endif()
    foreach(S 4 2)   # the S2 pair: control
      add_ocloc_kernel(tp_cross_M1_K2560_G20_S${S}_X_R${R}_sum SOURCE ${TP_CL}
                       DEFINES TP_CROSS=1 M=1 K=2560 FOLD_G=20 S_LOC=${S} FOLDED=0 RANK=${R} TP_SUM=1)
      add_ocloc_kernel(tp_cross_M1_K2560_G20_S${S}_X_R${R}_sum_W64 SOURCE ${TP_CL}
                       DEFINES TP_CROSS=1 M=1 K=2560 FOLD_G=20 S_LOC=${S} FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=64)
    endforeach()
    # what the list binds: out_proj / o_proj's gemm_sm with the send (the 8- and 16-row lists' form, the gemm_sm block)
    # and tp_sum over its one slice, card 0's first, on the 16-row landing
    add_ocloc_kernel(tp_cross_M1_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=1 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=16)
  endforeach()
endif()
# ==== Qwen3.8-Flash-Next tensor parallel decode ==== (end) ====

# ==== Qwen3.8-Flash-Next MTP under tensor parallel ==== (begin) ====
# A card's verify list at M = 1..4 (runtime/qwen4exp/qwen4exp_capture.cc, tp + Verify) at
# model::q4_tp_card's shapes beyond the M = 1 decode list's: the GDN step's DEFERRED build at 8 / 24 heads (one
# layer's pending rows a parity, layer-major as gdn_step_defer_M<M>_G1), and at M = 2..4 (the card's linears: the gemm_sm
# block's rows, every row the M = 1 step's arithmetic; the gemv builds qwen4exp_tp_wire_test's) prep_gated_head _SIG, attn_prep and q4_qsa_attn at 12 / 1 heads, the MoE's halves
# and the slices crossing. tp_argmax at M = 2..4 is Qwen3.8's (the same vocabulary halves); the MTP head
# runs whole on card 1 with binaries.
if(B70_Q4EXP AND B70_TP AND B70_MTP)
  foreach(MM 1 2 3 4)
    # the verify lists' DEFERRED build at the card's 8 / 24 heads, layer-major as gdn_step_defer_M<M>_G1 (it
    # replaces gdn_step_slots_M<M>_GK8V24_G1): PEND_PAR = ONE layer's pending rows, 64 rows x (8 + 24) x 128 bf16 +
    # 64 x 24 x 2 fp32 (kernels::gdn_pend_layer_bytes)
    add_ocloc_kernel(gdn_step_defer_M${MM}_GK8V24_G1 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                             CTRL_PEND=30 PEND_PAR=536576 M=${MM} GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 4)   # the list over several requests' verifies: every request's step in one launch
      add_ocloc_kernel(gdn_step_defer_M4_GK8V24_G1_RUNS4 SOURCE ${GDN_CL}
                       DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                               CTRL_PEND=30 PEND_PAR=536576 M=4 RUNS=4 GDN_COLS=64
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    if(MM GREATER 1)
      add_gemv_variant(${MM} 2560 8192 1 0)
      add_gemv_variant(${MM} 2560 6656 2 0)
      add_gemv_variant(${MM} 3072 2560 4 0)
      add_gemv_variant(${MM} 3072 2560 4 0 TP)
      add_gemv_variant(${MM} 3072 2560 2 0)   # control: the S2 split
      add_gemv_i8w_variant(${MM} 2560 124160)
      add_ocloc_kernel(prep_gated_head_M${MM}_GK8V24_SIG SOURCE ${PREP_CL}
                       DEFINES M=${MM} GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
      add_ocloc_kernel(attn_prep_M${MM}_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1)
      add_ocloc_kernel(attn_prep_M${MM}_Q12KV1_MR SOURCE ${ATTN_CL}
                       DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
      add_ocloc_kernel(q4_qsa_attn_M${MM}_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
      foreach(R 0 1)
        add_ocloc_kernel(tp_cross_M${MM}_K2560_G20_S4_X_R${R}_sum SOURCE ${TP_CL}
                         DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=4 FOLDED=0 RANK=${R} TP_SUM=1)
        add_ocloc_kernel(tp_cross_M${MM}_K2560_G20_S4_X_R${R}_sum_W64 SOURCE ${TP_CL}
                         DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=4 FOLDED=0 RANK=${R} TP_SUM=1
                                 TP_WIRE_COLS=64)
        add_ocloc_kernel(tp_cross_M${MM}_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}   # the list's (as at M = 1)
                         DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                                 TP_WIRE_COLS=32 TP_MROWS=16)
      endforeach()
      # the card's slots (MOE_TP_PART, _TP_L; the union read _U, q4_moe_finish_mail the per-row binary's)
      set(_tl M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TP_L SOURCE ${Q4_CL}/q4_moe.cl DEFINES ${_tl})
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TP_L_U SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_tl})
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U SOURCE ${Q4_CL}/q4_moe_union.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
      # an int3 layer's verify rows: the per-row and union binaries (_X3) and the SwiGLU rows' rotation at M rows
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TP_L_X3 SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_X3 SOURCE ${Q4_CL}/q4_moe.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TP_L_U_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                       DEFINES ${_tl} EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_TP_L_U_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                       DEFINES ${_tl} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
      add_ocloc_kernel(q4_rot_h_M${MM}_I320_TP SOURCE ${Q4_CL}/q4_exp_rot.cl
                       DEFINES ROT_H=1 ROT_ROWS=0 M=${MM} MOE_K=10 INTER=320 ROT_TP=1)
    endif()
  endforeach()
  add_ocloc_kernel(q4_moe_M4_E512_T10_D2560_I320_SH4_TBL_TP_L_U_CNT SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES M=4 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1
                           Q4_EXPERT_TABLE=1 UNION_COUNT=1)
endif()
# ==== Qwen3.8-Flash-Next MTP under tensor parallel ==== (end) ====


# ==== Qwen3.8-Flash-Next prefill ==== (begin) ====
# Three sources shared with decode take one define each:
#   prefill/pf_gated_head.cl  GDN_GATE_SIGMOID (pf_gated_head_SIG: the sigmoid gate, prep.cl's _SIG twin)
#   qwen4exp/q4_qsa.cl        QSA_PF (the prep at M = 2048 without its in-launch ring write, + q4_qsa_ring; the indexer
#                             rows at the GEMM's pitch 768)
#   qwen4exp/q4_ple.cl        PLE_PF (the gather's tokens from the chunk's id buffer, no ring write)
# New family sources (src/kernels/qwen4exp/, kernels::qwen4exp's block is the host half):
#   q4_pf_moe.cl    the 512-expert ushort sort, gather, a weight batch's dequant (block 512 = the shared expert: int4
#                   dequantised, or a bf16-tiled one copied), the combine in decode's order
#   q4_pf_attn.cl   the sparse flash over each row's own list (rows past 2050; DPAS; flash and eager forms)
#   q4_pf_ple.cl    the PLE block over a chunk in three launches (gate, conv, the rings)
# Reused at this family's shapes: q4_hc.cl at M = 2048 (combine _E / _S1 / _Y / _X / _Y_NN, up-mix _I at the
# GEMM's pitch 512 in the _R4C64 form), prefill/pf_embed.cl and pf_gemv_bf16.cl (a||b, the router at decode's {16, 16} tiling) at hidden
# 2560, pf_dequant_slab.cl (qkv||z, q||gate||k||v int4 layout 0), prefill/slab_bf16.cl's bf16 slab (q4_ prefix),
# pf_attn_prep.cl (q16), pf_attn.cl (the gate) and pf_flash_attn.cl at 24 q / 2 kv heads (HPW 6 of GQA 12, KT 64, RPW
# 8, EXP2 as the existing binary, 256 GRF), pf_moe_gemm.cl (gate||up 2560 x 1280 SiLU, down 640 x 2560); bound by
# name, nothing built here: Qwen3.8's pf_gdn_conv / _intra / _scan_OB / _front_PL (the GDN shape is Qwen3.8's), pf_gemm_T0, the decode block's
# q4_route_M1 (grid (1, C)); Kolibri's pf_int4_slab_K6144_N2560 (out_proj / o_proj int4) is built here
# only when Kolibri's block is off. What a chunk binds: runtime/qwen4exp/qwen4exp_prefill.cc (launch counts in
# runtime/qwen4exp/qwen4exp_sizes.cc: they depend on the chunk's dense / sparse rows).
if(B70_Q4EXP)
  set(Q4_PF_REUSE ${CMAKE_CURRENT_SOURCE_DIR}/prefill)
  # the GDN walk on Qwen3.8's one-card bitwise forms (prefill/CMakeLists.txt: pf_gdn_front_PL, the
  # conv + l2norm with a lane's partials read first; pf_gdn_scan_OB, o written as bf16 words with q.S beside w.S and two
  # barriers a step) and the gated head one sub-group a (position, head) on that bf16 o (HEAD_SG HEAD_OBF16). The plain
  # pf_gated_head_SIG and pf_gdn_front stay, test-only: qwen4exp_pf_gdn_bundle_test's old walk.
  add_ocloc_kernel(pf_gated_head_SIG SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl DEFINES GDN_GATE_SIGMOID=1)
  add_ocloc_kernel(pf_gated_head_SIG_OB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1)
  # MoE-model prefill phase 2: the GDN front at Qwen3.8's GDN shape, which this family shares.
  add_ocloc_kernel(pf_gdn_front SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl)
  # The qkv||z partials as the bf16 words the front and the head round them to (a chunk past kPfSmallMaxRows rows:
  # pf_gemm_T0_B16, prefill/CMakeLists.txt): the front / head forms reading them (QKVZ_BF16, the _PB builds) - bitwise.
  add_ocloc_kernel(pf_gated_head_SIG_OB_PB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1)
  # pf_gated_head_had of the two heads rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h);
  # `_DUMP` test-only
  add_ocloc_kernel(pf_gated_head_SIG_OB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1)
  add_ocloc_kernel(pf_gated_head_SIG_OB_PB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 HAD_F32=1)
  add_ocloc_kernel(pf_gated_head_SIG_OB_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(pf_gdn_front_PL_PB SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl DEFINES FRONT_PRELOAD=1 QKVZ_BF16=1)
  # MoE-model prefill the router and a||b by pf_gemm_T0 (pf_route.cl's slabs, prefill/CMakeLists.txt) - the
  # weights re-laid as zero-padded [K][P] slabs each chunk, and the two consumers at the GEMM's row pitch P (decode's
  # q4_route keeps its).
  add_ocloc_kernel(pf_route_slab_K2560_N528_P768 SOURCE ${Q4_PF_REUSE}/pf_route.cl DEFINES K=2560 N=528 ROUTE_SLAB=768)
  add_ocloc_kernel(pf_route_slab_K2560_N128_P256 SOURCE ${Q4_PF_REUSE}/pf_route.cl DEFINES K=2560 N=128 ROUTE_SLAB=256)
  # one sub-group a token (ROUTE_SG; the name kept, the walk launches it by its reqd_work_group_size)
  add_ocloc_kernel(q4_route_M1_E512_T10_N528_L256_P768 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=1 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=768 ROUTE_SG=1)
  # pf_gdn_conv_AB256 (pf_gdn_gate at pitch 256) is Qwen3.8's binary: prefill/CMakeLists.txt builds it.
  add_ocloc_kernel(pf_embed_gather_D2560 SOURCE ${Q4_PF_REUSE}/pf_embed.cl DEFINES HIDDEN=2560 VOCAB=248320)
  add_ocloc_kernel(pf_ab_proj_D2560 SOURCE ${Q4_PF_REUSE}/pf_gemv_bf16.cl DEFINES K=2560 N=128 COLS_PER_WG=16 KSPLIT=16)
  add_ocloc_kernel(pf_moe_router_K2560_N528 SOURCE ${Q4_PF_REUSE}/pf_gemv_bf16.cl
                   DEFINES K=2560 N=528 COLS_PER_WG=16 KSPLIT=16)
  foreach(row "2560 16384" "2560 13312")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    add_ocloc_kernel(pf_dequant_slab_K${K}_N${N}_L0 SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl DEFINES K=${K} N=${N} LAYOUT=0)
  endforeach()
  if(NOT B70_KOLIBRI)
    add_ocloc_kernel(pf_int4_slab_K6144_N2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_dequant_int4.cl DEFINES K=6144 N=2560)
  endif()
  # the bf16 slabs: the MTP head's q||gate||k||v (its prefill pass), the indexer, the HC down||inject (336 rows,
  # a 512-column slab: the prefill kernels test's bf16 mixer form), the PLE key||value
  foreach(row "2560 13312" "2560 640" "10240 336" "2560 12800")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    add_ocloc_kernel(q4_pf_bf16_slab_K${K}_N${N} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_bf16.cl
                     DEFINES K=${K} N=${N})
  endforeach()
  foreach(MM 2048 4096 8192 16384)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_Y_MOE SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1 HC_MOE_K=10)
  endforeach()
  add_ocloc_kernel(q4_hc_combine_norm_M4096_Y_MOE_RS SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=4096 HC_SRC=2 HC_NORM=1 HC_MOE_K=10 HC_RSTD=1)
  add_ocloc_kernel(q4_hc_combine_norm_M4096_Y_RS SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=4096 HC_SRC=2 HC_NORM=1 HC_RSTD=1)
  # sources at M = 2048 (kernels::qwen4exp::kPfC)
  add_ocloc_kernel(q4_hc_combine_norm_M2048_E SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=0 HC_NORM=1)
  add_ocloc_kernel(q4_hc_combine_norm_M2048_S1 SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=1 SRC_S=1 HC_NORM=1)
  add_ocloc_kernel(q4_hc_combine_norm_M2048_Y SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=2 HC_NORM=1)
  add_ocloc_kernel(q4_hc_combine_norm_M2048_Y_NN SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=2 HC_NORM=0)
  add_ocloc_kernel(q4_hc_combine_norm_M2048_X SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=2048 HC_SRC=3 HC_NORM=1)
  add_ocloc_kernel(q4_hc_up_mix_M2048_I_D512_R4C64 SOURCE ${Q4_CL}/q4_hc.cl   # bf16: the prefill kernels test's
                   DEFINES ${CTRL_DEFINES} M=2048 UP_DOWN=512 UP_INJECT=1 UP_ROWS=4 UP_COLS=64)
  # the int8 form - the up-mix over int8 up tiles and the down||inject slab dequantised from int8
  add_ocloc_kernel(q4_hc_up_mix_M2048_I_D512_R4C64_Q8 SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=2048 UP_DOWN=512 UP_INJECT=1 UP_ROWS=4 UP_COLS=64 UP_I8=1)
  add_ocloc_kernel(q4_hc_slab_i8_N336 SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} HC_SLAB_I8=336)
  # the up-mix on the matrix engine: q4_hc_up_act / q4_hc_up_slab_i8 / q4_hc_up_fin around the walk's pf_gemm
  foreach(MM 2048 4096 8192 16384)
    add_ocloc_kernel(q4_hc_up_gemm_M${MM}_D512 SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} UP_GEMM=512 UP_ROW_I8=1)
    # q4_hc_up_fin also storing x's fp32 rows (FIN_F32), and each row's 64-column groups quantised from them (FIN_Q64)
    add_ocloc_kernel(q4_hc_up_gemm_M${MM}_D512_F32 SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_GEMM=512 UP_ROW_I8=1 FIN_F32=1)
    add_ocloc_kernel(q4_hc_up_gemm_M${MM}_D512_F32_Q64 SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_GEMM=512 UP_ROW_I8=1 FIN_F32=1 FIN_Q64=1)
  endforeach()
  # the prompt pass's select at 256 lanes a row (kernels::qwen4exp::kPfSelectWg; decode keeps 1024)
  add_ocloc_kernel(q4_qsa_M2048_T512_W256_PF SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4)
  add_ocloc_kernel(q4_qsa_M2048_T512_W256_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1)
  # the target's: the chunk's rotary positions in a last argument (the plain binary above is the MTP head's). The
  # indexer is the 4 x 128 one Qwen4-35B-A3B's shape set shares, so this name (and its _PG twin) is its binary too:
  # IDX_LD=768 spelled out, as its block does.
  add_ocloc_kernel(q4_qsa_M2048_T512_W256_MR_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                           IDX_LD=768 ${MROPE_ROWS_DEFINES})
  add_ocloc_kernel(q4_ple_gather_M2048_BF16_PF SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${CTRL_DEFINES} M=2048 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
  add_ocloc_kernel(q4_ple_gather_M2048_BF16_PF_ST SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${CTRL_DEFINES} M=2048 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
  add_ocloc_kernel(q4_ple_gather_M2048_F32_PF SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${CTRL_DEFINES} M=2048 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
  # the binaries above that bake M, again at M = 4096, 8192 and 16384 (up to kernels::qwen4exp::kPfCMax, the wide
  # chunks) - M only bounds a launch's rows, so a row's arithmetic is the M = 2048 build's - and the whole int4 slabs'
  # block-store form for the wide chunk's N-fastest walk (Qwen3.8's wide-chunk pair with pf_gemm_T0_R, bit-identical
  # to the plain one)
  foreach(MM 4096 8192 16384)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_E SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=0 HC_NORM=1)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_S1 SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=1 SRC_S=1 HC_NORM=1)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_Y SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_Y_NN SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=0)
    add_ocloc_kernel(q4_hc_combine_norm_M${MM}_X SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=3 HC_NORM=1)
    if(MM EQUAL 4096)   # the kernels test's --bench-hc-norm: the 256-lane twins (HC_SG 0)
      foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "X;HC_SRC=3;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1"
                "Y_NN;HC_SRC=2;HC_NORM=0")
        list(POP_FRONT f _tag)
        add_ocloc_kernel(q4_hc_combine_norm_M${MM}_${_tag}_W256 SOURCE ${Q4_CL}/q4_hc.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} ${f} HC_SG=0)
      endforeach()
    endif()
    add_ocloc_kernel(q4_hc_up_mix_M${MM}_I_D512_R4C64_Q8 SOURCE ${Q4_CL}/q4_hc.cl   # int8 form
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=512 UP_INJECT=1 UP_ROWS=4 UP_COLS=64 UP_I8=1)
    add_ocloc_kernel(q4_qsa_M${MM}_T512_W256_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1)
    add_ocloc_kernel(q4_qsa_M${MM}_T512_W256_MR_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                             IDX_LD=768 ${MROPE_ROWS_DEFINES})
    add_ocloc_kernel(q4_ple_gather_M${MM}_BF16_PF SOURCE ${Q4_CL}/q4_ple.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
    add_ocloc_kernel(q4_ple_gather_M${MM}_BF16_PF_ST SOURCE ${Q4_CL}/q4_ple.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
    add_ocloc_kernel(q4_ple_gather_M${MM}_F32_PF SOURCE ${Q4_CL}/q4_ple.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
    add_ocloc_kernel(q4_pf_ple_C${MM} SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${CTRL_DEFINES} PF_C=${MM})
  endforeach()
  foreach(N 16384 13312)
    add_ocloc_kernel(pf_dequant_slab_K2560_N${N}_L0_BS SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl
                     DEFINES K=2560 N=${N} LAYOUT=0 BLOCK_STORE=1)
  endforeach()
  # the attention: q16 prep, the gate, the dense flash (rows <= 2050) at 24 / 2 heads; the sparse flash and its eager
  # twin (B70_Q4_ATTN=eager: one switch for decode and prefill)
  set(Q4_PF_FA FA_Q_HEADS=24 FA_KV_HEADS=2)
  add_ocloc_kernel(pf_attn_prep_q16_Q24KV2 SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA})
  add_ocloc_kernel(pf_attn_prep_q16_Q24KV2_MR SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA} ${MROPE_ROWS_DEFINES})
  add_ocloc_kernel(pf_attn_Q24KV2 SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${Q4_PF_FA})
  # pf_attn_gate_had rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(pf_attn_Q24KV2_F32 SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${Q4_PF_FA} HAD_F32=1)
  add_ocloc_kernel(pf_attn_Q24KV2_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${Q4_PF_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(pf_flash_attn_Q24KV2 SOURCE ${Q4_PF_REUSE}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${Q4_PF_FA} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(q4_pf_sparse_attn_Q24KV2 SOURCE ${Q4_CL}/q4_pf_attn.cl DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the MoE: the sort / gather / dequant / combine (TM and KC: kernels::qwen4exp::kPfTm / kPfC), the grouped GEMMs
  add_ocloc_kernel(q4_pf_moe_E512_T10_D2560_I640_L256 SOURCE ${Q4_CL}/q4_pf_moe.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048)
  # test-only (tests/kernels/qwen4exp_pf_glue_test.cc): the combine one column a lane, the comparison's form
  add_ocloc_kernel(q4_pf_moe_E512_T10_D2560_I640_L256_C1 SOURCE ${Q4_CL}/q4_pf_moe.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048 PF_COMBINE_C1=1)
  add_ocloc_kernel(pf_moe_gemm_K2560_N1280_SILU SOURCE ${Q4_PF_REUSE}/pf_moe_gemm.cl
                   DEFINES K=2560 N=1280 TM=32 SILU_EPI=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_gemm_K640_N2560 SOURCE ${Q4_PF_REUSE}/pf_moe_gemm.cl
                   DEFINES K=640 N=2560 TM=32 OPTIONS -cl-intel-256-GRF-per-thread)
  # The multi-work-group sort at this family's 512 experts, top 10 (bound)
  add_ocloc_kernel(pf_moe_sort_mw_E512_T10 SOURCE ${Q4_PF_REUSE}/pf_moe_sort_mw.cl
                   DEFINES EXPERTS=512 TOP_K=10 TM=32 TB=64 MI=64)
  # the grouped GEMMs read straight from the int4 blocks, at this family's shapes
  add_ocloc_kernel(pf_moe_q4gemm_K2560_N1280_SILU SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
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
  add_ocloc_kernel(pf_moe_q4gemm_K640_N2560 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=640 N=2560 EXPERTS=512 ${Q4_PF_E1} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_q4gemm_K640_N2560_DB SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=640 N=2560 EXPERTS=512 OPTIONS -cl-intel-256-GRF-per-thread)
  # the same through the expert tier's table rows (Q4_EXPERT_TABLE, _TBL)
  add_ocloc_kernel(pf_moe_q4gemm_K2560_N1280_SILU_TBL SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 Q4_EXPERT_TABLE=1 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_q4gemm_K640_N2560_TBL SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=640 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=1 OPTIONS -cl-intel-256-GRF-per-thread)
  # l0-int8's experts on the int8 DPAS (pf_moe_i8.cl): gate||up + SiLU + int8 h (256 columns a work-group, two row
  # sub-groups of 32 rows: 128 GRF), the down; direct and _TBL (through the expert tier's table row). The down
  # as Qwen4-35B-A3B's (64 columns a work-group, NB 4, WGR 2)
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(pf_moe_i8gu_K2560_N1280${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=1280 EXPERTS=512 SILU_SIG=1 WGN=8 WGR=2 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-128-GRF-per-thread)
    # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
    # fp32_operands.h); `_DUMP` test-only
    add_ocloc_kernel(pf_moe_i8gu_K2560_N1280${_t}_F32 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=1280 EXPERTS=512 SILU_SIG=1 WGN=8 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(pf_moe_i8gu_K2560_N1280${_t}_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=1280 EXPERTS=512 SILU_SIG=1 WGN=8 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1 RQ_DUMP=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(pf_moe_i8dn_K640_N2560${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_DN=1 K=640 N=2560 EXPERTS=512 NB=4 WGN=1 WGR=2 WGM=2 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # the walk's gate||up - the shared expert's rows read from x itself (SH_X), q4_pf_gather_routed skipping
  # them, the SiLU from pf_gemm.cl's table (SILU_SIG); direct and _TBL. The two plain gate||up above (the inline SiLU)
  # stay for the kernel test's comparison.
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(pf_moe_q4gemm_K2560_N1280_SILU${_t}_SHX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=${TB} SH_X=1 ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the same gate||up with every row read from x through row_tok (A_IDX, WGN 8: 256 columns a work-group), no gather
    add_ocloc_kernel(pf_moe_q4gemm_K2560_N1280_SILU${_t}_AIX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=${TB} A_IDX=1 WGN=8 ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(NOT TB)
      add_ocloc_kernel(pf_moe_q4gemm_K2560_N1280_SILU_SHX_DB SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                       DEFINES K=2560 N=1280 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=0 SH_X=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  # the PLE block over a chunk
  add_ocloc_kernel(q4_pf_ple_C2048 SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${CTRL_DEFINES} PF_C=2048)
endif()
# ==== Qwen3.8-Flash-Next prefill ==== (end) ====

# ==== Qwen3.8-Flash-Next tensor parallel prefill ==== (begin) ====
# Three sources take a define here (q4_pf_attn.cl Q4_Q_HEADS /
# Q4_KV_HEADS, q4_pf_moe.cl PF_COMBINE_TP, q4_hc.cl HC_SRC 4). A card's prefill chunk at model::q4_tp_card's
# shapes (runtime/qwen4exp/qwen4exp_prefill.cc, tp):
#   linears  qkv||z 2560 x 8192 (whole slabs), q||gate||k||v 2560 x 6656 and out_proj / o_proj 3072 x 2560 (a tail):
#            int4 layout 0
#   GDN      pf_gdn_front _PL, the gate at the GEMM's pitch 256 (the card's small block: negA / dt_bias at 20480 / 20504,
#            as Qwen3.8's card), pf_gdn_scan _OB, pf_gated_head _SIG_OB and pf_gdn_intra at 8 / 24 heads;
#            pf_gdn_conv _GK8V24 is Qwen3.8's
#   QSA      pf_attn_prep_q16, pf_attn (the gate), pf_flash_attn and q4_pf_sparse_attn at 12 q / 1 kv heads
#   MoE      pf_moe_q4gemm gate||up 2560 x 640 (WGN 4: 128 columns a work-group; the walk's _SHX) and down 320 x 2560
#            (bf16 rows), direct and _TBL; q4_pf_moe_combine_tp: the card's bf16 partial of the block's output
#   the fold q4_hc_combine_norm _S2 (the mixers' fp32 partials) and _B2 (the MoE's bf16 partials) at M = 2048 (and
#            _NN) and M = 1 (the head's row, _B2: the last unit is a MoE block): the two cards' partials, card 0's
#            first, one rounding - both cards fold the same two rows, so both hold the same H
if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(pf_dequant_slab_K2560_N8192_L0 SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl DEFINES K=2560 N=8192 LAYOUT=0)
  foreach(row "2560 6656" "3072 2560")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 K)
    list(GET f 1 N)
    add_ocloc_kernel(pf_int4_slab_K${K}_N${N} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_dequant_int4.cl
                     DEFINES K=${K} N=${N})
  endforeach()
  set(Q4_TP_GDN GDN_K_HEADS=8 GDN_V_HEADS=24)
  # the card's walk on one card's bitwise forms at its heads (_PL / _OB / _SIG_OB). The plain front and head stay,
  # test-only (qwen4exp_pf_gdn_bundle_test). pf_gdn_front_GK8V24_PL / _PL_PB, pf_gdn_intra_GK8V24 and
  # pf_gdn_conv_GK8V24_AB256 are built with Qwen3.8's tp binaries (prefill/CMakeLists.txt), whose card walks them too.
  add_ocloc_kernel(pf_gdn_front_GK8V24 SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl DEFINES ${Q4_TP_GDN})
  # 256 GRF as prefill's pf_gdn_scan_OB (no spill, so no scratch on the prompt pass's list).
  add_ocloc_kernel(pf_gdn_scan_GK8V24_OB SOURCE ${Q4_PF_REUSE}/pf_gdn_scan.cl
                   DEFINES ${Q4_TP_GDN} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  # the card's walk: pf_gdn_scan_GK8V24_OB_V16, 16 state columns a work-group (SCAN_V16: 192 work-groups a chunk for
  # 96), bitwise _OB - built with Qwen3.8's tp binaries (prefill/CMakeLists.txt), whose card walks it too
  add_ocloc_kernel(pf_gated_head_GK8V24_SIG SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 ${Q4_TP_GDN})
  add_ocloc_kernel(pf_gated_head_GK8V24_SIG_OB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 ${Q4_TP_GDN})
  add_ocloc_kernel(pf_gated_head_GK8V24_SIG_OB_PB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${Q4_TP_GDN})
  # the card's heads rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  add_ocloc_kernel(pf_gated_head_GK8V24_SIG_OB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 ${Q4_TP_GDN} HAD_F32=1)
  add_ocloc_kernel(pf_gated_head_GK8V24_SIG_OB_PB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${Q4_TP_GDN} HAD_F32=1)
  add_ocloc_kernel(pf_gated_head_GK8V24_SIG_OB_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                   DEFINES GDN_GATE_SIGMOID=1 HEAD_SG=1 HEAD_OBF16=1 ${Q4_TP_GDN} HAD_F32=1 RQ_DUMP=1)
  set(Q4_TP_PF_FA FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(pf_attn_prep_q16_Q12KV1 SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_TP_PF_FA})
  add_ocloc_kernel(pf_attn_prep_q16_Q12KV1_MR SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_TP_PF_FA} ${MROPE_ROWS_DEFINES})
  add_ocloc_kernel(pf_attn_Q12KV1 SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${Q4_TP_PF_FA})
  add_ocloc_kernel(pf_attn_Q12KV1_F32 SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${Q4_TP_PF_FA} HAD_F32=1)
  add_ocloc_kernel(pf_attn_Q12KV1_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_attn.cl
                   DEFINES ${Q4_TP_PF_FA} HAD_F32=1 RQ_DUMP=1)
  add_ocloc_kernel(pf_flash_attn_Q12KV1 SOURCE ${Q4_PF_REUSE}/pf_flash_attn.cl
                   DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${Q4_TP_PF_FA} OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(q4_pf_sparse_attn_Q12KV1 SOURCE ${Q4_CL}/q4_pf_attn.cl
                   DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(pf_moe_q4gemm_K2560_N640_SILU${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 WGN=4 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the walk's (the shared expert's rows from x, SH_X); the one above stays for the kernel test
    # the two bound ones as one card's - direct and _TBL on Q4_PF_E1 (their _DB twins test-only)
    add_ocloc_kernel(pf_moe_q4gemm_K2560_N640_SILU${_t}_SHX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                             ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_moe_q4gemm_K320_N2560${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=${TB} ${Q4_PF_E1_${TB}}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # an int3 layer's (_X3, pf_moe_q4gemm.cl EXP_BITS 3): the routed items' int3 tiles over the rotated rows, the
    # shared expert's int4; the E1 plan without its tile-strided prefetch
    add_ocloc_kernel(pf_moe_q4gemm_K2560_N640_SILU${_t}_SHX_X3 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                             NODB=1 PF_A=1 AK16=1 EXP_BITS=3
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_moe_q4gemm_K320_N2560${_t}_X3 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=${TB} NODB=1 PF_A=1 AK16=1 EXP_BITS=3
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(NOT TB)
      add_ocloc_kernel(pf_moe_q4gemm_K2560_N640_SILU_SHX_DB SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                       DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=0 SH_X=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
      add_ocloc_kernel(pf_moe_q4gemm_K320_N2560_DB SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                       DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=0
                       OPTIONS -cl-intel-256-GRF-per-thread)
      # test-only (qwen4exp_pf_glue_test --tp-combine): the shared expert's down with the card's combine as its epilogue
      add_ocloc_kernel(pf_moe_q4gemm_K320_N2560_CMB SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                       DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=0 ${Q4_PF_E1} COMBINE_TP=1 COMBINE_K=10
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  # l0-int8's experts on the int8 DPAS (pf_moe_i8.cl): gate||up + SiLU + int8 h (128 columns a work-group, two row
  # sub-groups of 32 rows: 128 GRF; 256 does not divide 640), the down; direct and _TBL. The down as Qwen4-35B-A3B's tp
  # card's (NB 4, WGR 2, DN_A8)
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    add_ocloc_kernel(pf_moe_i8gu_K2560_N640${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-128-GRF-per-thread)
    # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
    # fp32_operands.h); `_DUMP` test-only
    add_ocloc_kernel(pf_moe_i8gu_K2560_N640${_t}_F32 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(pf_moe_i8gu_K2560_N640${_t}_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB}
                             QUANT_F32=1 H_F32=1 RQ_DUMP=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(pf_moe_i8dn_K320_N2560${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_DN=1 K=320 N=2560 EXPERTS=512 NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1 Q4_EXPERT_TABLE=${TB}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # an int3 layer's (_X3, EXP_BITS 3): the routed items' int3 tiles over the rotated rows' int8, h bf16 then
    # pf_moe_i8_hquant after the SwiGLU rotation
    add_ocloc_kernel(pf_moe_i8gu_K2560_N640${_t}_X3 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB} EXP_BITS=3
                     OPTIONS -cl-intel-128-GRF-per-thread)
    # the routed items' h as fp32 rows for q4_rot_h_quant (H_F32; the shared expert's as the int4 layers')
    add_ocloc_kernel(pf_moe_i8gu_K2560_N640${_t}_X3_F32 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB} EXP_BITS=3
                             QUANT_F32=1 H_F32=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(pf_moe_i8gu_K2560_N640${_t}_X3_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_GU=1 K=2560 N=640 EXPERTS=512 SILU_SIG=1 WGN=4 WGR=2 Q4_EXPERT_TABLE=${TB} EXP_BITS=3
                             QUANT_F32=1 H_F32=1 RQ_DUMP=1
                     OPTIONS -cl-intel-128-GRF-per-thread)
    add_ocloc_kernel(pf_moe_i8dn_K320_N2560${_t}_X3 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                     DEFINES PF_MOE_I8_DN=1 K=320 N=2560 EXPERTS=512 NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1 Q4_EXPERT_TABLE=${TB}
                             EXP_BITS=3
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  # an int3 layer's SwiGLU rows rotated in place before the down, the block across the cut through the prompt box
  add_ocloc_kernel(q4_rot_h_I320_TP_P SOURCE ${Q4_CL}/q4_exp_rot.cl DEFINES ROT_H=1 ROT_ROWS=1 INTER=320 ROT_TP=1)
  # the rotation of the SwiGLU rows' fp32 values ending in their 64-column group quantiser (ROT_Q64)
  add_ocloc_kernel(q4_rot_h_quant_I320_TP_P SOURCE ${Q4_CL}/q4_exp_rot.cl
                   DEFINES ROT_H=1 ROT_ROWS=1 INTER=320 ROT_TP=1 ROT_Q64=1)
  add_ocloc_kernel(q4_pf_moe_combine_tp_E512_T10_D2560 SOURCE ${Q4_CL}/q4_pf_moe.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048 PF_COMBINE_TP=1)
  # test-only (qwen4exp_pf_glue_test): the tp combine one column a lane
  add_ocloc_kernel(q4_pf_moe_combine_tp_E512_T10_D2560_C1 SOURCE ${Q4_CL}/q4_pf_moe.cl
                   DEFINES PF_E=512 PF_K=10 PF_WG=256 PF_EPL=2 PF_D=2560 PF_INTER=640 TM=32 KC=2048 PF_COMBINE_TP=1
                           PF_COMBINE_C1=1)
  add_ocloc_kernel(q4_hc_combine_norm_M1_B2 SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=1 HC_SRC=4 SRC_S=2 HC_NORM=1)
  # the partial sums crossing as int8 rows (runtime/prefill/tp_i8_sums.h): the two cards' halves added, folded by _Y
  add_ocloc_kernel(pf_tp_i8_K2560 SOURCE ${Q4_PF_REUSE}/pf_tp_i8.cl DEFINES K=2560)
  # the fold at M = 2048, 4096, 8192 and 16384 (its two slices sit M rows apart: the wide chunks' slots): _S2 the
  # mixers' fp32 partials, _B2 the MoE's bf16 ones
  foreach(MM 2048 4096 8192 16384)
    foreach(src "S2 1 1" "B2 4 0")
      separate_arguments(f UNIX_COMMAND "${src}")
      list(GET f 0 tag)
      list(GET f 1 hs)
      list(GET f 2 rne)   # _S2 rounds each card's fp32 partial first: _B2's fold (q4_hc.cl SRC_RNE)
      add_ocloc_kernel(q4_hc_combine_norm_M${MM}_${tag} SOURCE ${Q4_CL}/q4_hc.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1)
      add_ocloc_kernel(q4_hc_combine_norm_M${MM}_${tag}_NN SOURCE ${Q4_CL}/q4_hc.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=0)
      if(MM EQUAL 4096)   # the kernels test's --bench-hc-norm twin
        add_ocloc_kernel(q4_hc_combine_norm_M${MM}_${tag}_W256 SOURCE ${Q4_CL}/q4_hc.cl
                         DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1 HC_SG=0)
      endif()
    endforeach()
  endforeach()
  add_ocloc_kernel(pf_dequant_slab_K2560_N8192_L0_BS SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl
                   DEFINES K=2560 N=8192 LAYOUT=0 BLOCK_STORE=1)
endif()
# ==== Qwen3.8-Flash-Next tensor parallel prefill ==== (end) ====

# ==== Qwen3.8-Flash-Next MTP (B70_Q4EXP and B70_MTP) ==== (begin) ====
# Additions only; no existing source changes. kernels::qwen4exp's block is the host half
# (verify_variants / draft_variants / mtp_prefill_variants). What the lists bind (runtime/qwen4exp/qwen4exp_capture.cc):
#   verify at M = k + 1 (lists): every decode kernel at M = 2..4 - the q4_ sources (combine _E / _S1 /
#     _S4 / _Y / _Y_NN / _X, up-mix, the PLE gather, q4_qsa, the attention (flash, eager), the route and the 11-slot
#     MoE), attn_prep _Q24KV2 / _S1, prep_gated_head _SIG, embed_gather D2560, the GEMVs at this family's shapes (gemv
#     int4 S1 / S2 / S4 layout 0, gemv_bf16 for the MTP head's q||gate||k||v, the HC downs, the indexer, the router, a||b, the PLE
#     key||value, lm_head bf16 and int8); Qwen3.8's argmax_stage1_M<M> by name (vocab 248077 used);
#     gdn_step_defer_M<1..4>_G1 (gdn_step_slots_M<M>_G1 and its three state slots a layer before) -
#     gdn_step.cl's DEFERRED (verify-cost-m8's: no per-row state, the committed rows replayed by the next launch) with
#     PEND_PAR = ONE layer's pending rows, 64 rows x (16 + 48) x 128 bf16 + 64 x 48 x 2 fp32 (kernels::
#     gdn_pend_layer_bytes): the engine lays a layer's two parities side by side, layer-major, so no layer count is
#     baked (a device holds its part's GDN layers; Qwen3.8's gdn_step_defer_M<M> bakes 48 layers a parity);
#     q4_pf_ple_C4 - three-launch PLE block at C = 4 (q4_ple_block is M = 1 only);
#   the MTP head (draft at M = 1, its KV pass in every verify at M = 1..4, the prefill's pass at M = 2048):
#     q4_mtp.cl (q4_mtp_norm: the gather of t, gemma_rms of the embedding and the one RMS over the row
#     4-stream R; q4_mtp_fuse: + e on every stream) at M = 1..4 and _PF at 2048; fc_embedding / fc_hidden gemv_bf16
#     {2560, 2560} at M = 1..4 (fc_hidden at M = 4 a row: its 4 streams) and the bf16 slab {2560, 2560} for prefill.
#     The head's own layer is bf16 dense / bf16 shared (loader::q4_mtp_desc) with int4 experts: bf16 binaries
#     at M = 1 (q4_moe _SHB, gemv_bf16, attn_prep _S1, combine _S1) and bf16 slabs serve it.
if(B70_Q4EXP AND B70_MTP)
  foreach(MM 1 2 3 4)
    # the verify lists' DEFERRED build (header above)
    add_ocloc_kernel(gdn_step_defer_M${MM}_G1 SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=${MM} GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 4)   # the 4-row list's a||b as row groups of two (kernels::qwen4exp::ab_m_variant)
      add_gemv_bf16_rowg(2560 128 _rg)
    endif()
    if(MM EQUAL 4)   # the list over several requests' verifies: every request's step in one launch
      add_ocloc_kernel(gdn_step_defer_M4_G1_RUNS4 SOURCE ${GDN_CL}
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=4 RUNS=4 GDN_COLS=64
                       OPTIONS -cl-intel-256-GRF-per-thread)
      add_ocloc_kernel(gdn_step_defer_M4_G1_RUNS4_C128 SOURCE ${GDN_CL}   # --bench-gdn-runs' 128-column arm
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=4 RUNS=4 GDN_COLS=128
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    add_gemv_bf16_variant(${MM} 2560 2560 64 1)   # fc_embedding / fc_hidden
    add_ocloc_kernel(q4_mtp_M${MM}_SINGLE SOURCE ${Q4_CL}/q4_mtp.cl DEFINES ${CTRL_DEFINES} M=${MM} MTP_NORM_SINGLE=1)
    if(MM GREATER 1)
      add_q4_decode_rows(${MM})
      # The union-read MoE (q4_moe_union.cl) - each distinct expert read once a verify; the verify
      # lists bind it at M >= 2 (kernels::qwen4exp::moe_variant's _U), the per-row q4_moe_M<M> stays its reference.
      set(_ud M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_U SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud})
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL_U SOURCE ${Q4_CL}/q4_moe_union.cl
                       DEFINES ${_ud} Q4_EXPERT_TABLE=1)
      add_ocloc_kernel(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL_U_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                       DEFINES ${_ud} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
    endif()
  endforeach()
  # the union's counting build (test-only: tests/kernels/qwen4exp_moe_union_test.cc)
  add_ocloc_kernel(q4_moe_M4_E512_T10_D2560_I640_SH4_TBL_U_CNT SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES M=4 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0 Q4_EXPERT_TABLE=1
                           UNION_COUNT=1)
  add_ocloc_kernel(q4_pf_ple_C4 SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${CTRL_DEFINES} PF_C=4)
  # the prefill's head pass (kernels::qwen4exp::mtp_prefill_variants; binaries otherwise)
  # the head's attn_prep over the kv heads only (pf_attn_prep.cl KV_ONLY, as Qwen3.8's head)
  add_ocloc_kernel(pf_attn_prep_q16_Q24KV2_KVO SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA} KV_ONLY=1)
  add_ocloc_kernel(q4_mtp_M2048_SINGLE_PF SOURCE ${Q4_CL}/q4_mtp.cl
                   DEFINES ${CTRL_DEFINES} M=2048 MTP_NORM_SINGLE=1 MTP_PF=1)
  # the head pass at the wide chunks (M only bounds the rows)
  foreach(MM 4096 8192 16384)
    add_ocloc_kernel(q4_mtp_M${MM}_SINGLE_PF SOURCE ${Q4_CL}/q4_mtp.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} MTP_NORM_SINGLE=1 MTP_PF=1)
  endforeach()
  add_ocloc_kernel(q4_pf_bf16_slab_K2560_N2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_bf16.cl
                   DEFINES K=2560 N=2560)
endif()
# ==== Qwen3.8-Flash-Next MTP ==== (end) ====

# ==== Qwen3.8-Flash-Next: the 16-row verify list (long prompt-lookup runs) ==== (begin) ====
# One list at M = 16 (runtime::qwen4exp::kWideRows), its ids through Control::wide_cur /
# wide_out (CTRL_CUR 32 / CTRL_OUT 48: embed_gather, q4_mtp and argmax_stage2_W16 - the same binaries as Qwen3.8's
# 16-row list for the argmax, the vocabulary is one). The decode kernels at 16 rows, except where a row may be
# rejected after it wrote a ring slot the next step reads: the indexer prep is q4_qsa.cl's QSA_PF form at the GEMV's
# pitch (_LD640: no tail write; q4_qsa_ring writes the accepted rows' raw keys after the commit), the PLE gather its
# PLE_PF form (ids from wide_cur, no id-ring write) and the PLE block q4_pf_ple at C = 16 (gate, conv; its ring launch
# after the commit). The GDN step is the DEFERRED build at 16 rows (the conv ring is 32 deep: 16 + 3 fit), the MoE the
# union read at 16 rows with its schedule written once a layer (and the CPU route's build), the linears gemm_sm's 16-row rows (the gemm_sm block below).
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_ocloc_kernel(embed_gather_M16_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${_wc} M=16 HIDDEN=2560 VOCAB=248320)
  add_ocloc_kernel(q4_hc_combine_norm_M16_E SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_wc} M=16 HC_SRC=0 HC_NORM=1)
  foreach(S 1 8)
    add_ocloc_kernel(q4_hc_combine_norm_M16_S${S} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${_wc} M=16 HC_SRC=1 SRC_S=${S} HC_NORM=1)
  endforeach()
  add_ocloc_kernel(q4_hc_combine_norm_M16_Y SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_wc} M=16 HC_SRC=2 HC_NORM=1)
  add_ocloc_kernel(q4_hc_combine_norm_M16_Y_NN SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_wc} M=16 HC_SRC=2 HC_NORM=0)
  add_ocloc_kernel(q4_hc_combine_norm_M16_X SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_wc} M=16 HC_SRC=3 HC_NORM=1)
  add_ocloc_kernel(q4_hc_up_mix_M16_I_Q8_B SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${_wc} M=16 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_PF=3)
  add_ocloc_kernel(q4_hc_up_mix_M16_Q8_B SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${_wc} M=16 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_PF=3)
  # the up-mix's _KR16_A and the down's _A_R8 (kernels::qwen4exp::up_mix_kr, hc_down_i8_mr): the list's; the PF form
  # above, the raw down and the _KR8_A + _A_R2 pair they replaced --bench-hc-rows's references
  foreach(KR 8 16)
    add_ocloc_kernel(q4_hc_up_mix_M16_I_Q8_B_KR${KR}_A SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${_wc} M=16 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=${KR} UP_ACT=1)
    add_ocloc_kernel(q4_hc_up_mix_M16_Q8_B_KR${KR}_A SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${_wc} M=16 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=${KR} UP_ACT=1)
  endforeach()
  foreach(N 336 320)
    add_ocloc_kernel(q4_hc_down_i8_M16_N${N}_KS32 SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_wc} M=16 HC_DOWN_I8=${N} DN_KS=32)
    foreach(MR 1 2 4 8)   # the rows split over work-groups (DN_MR): the lists' R2 (hc_down_i8_mr), the rest the bench's
      add_ocloc_kernel(q4_hc_down_i8_M16_N${N}_KS32_R${MR} SOURCE ${Q4_CL}/q4_hc.cl
                       DEFINES ${_wc} M=16 HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
    endforeach()
    foreach(MR 2 8)
      add_ocloc_kernel(q4_hc_down_i8_M16_N${N}_KS32_A_R${MR} SOURCE ${Q4_CL}/q4_hc.cl
                       DEFINES ${_wc} M=16 HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR} DN_ACT=1
                       INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)   # bitwise, faster (add_q4_shape_set's note)
    endforeach()
  endforeach()
  add_gemv_bf16_variant(16 2560 128 16 16)        # a||b
  add_gemv_bf16_variant(16 2560 640 16 16)        # the indexer
  add_gemv_bf16_variant(16 2560 528 16 16)        # the router + shared expert gate
  add_gemv_bf16_variant(16 2560 12800 64 1)       # the PLE key || value
  add_gemv_bf16_variant(16 2560 2560 64 1)        # the head's fc_embedding
  add_gemv_bf16_variant(16 2560 13312 64 1)       # the head's q||gate||k||v
  add_gemv_bf16_variant(16 2560 248320 64 1)      # lm_head bf16 (the int8 one: gemm_sm_i8w)
  # the list binds each as row groups (ROWG); the 16-row builds above are gemv_bf16_test's reference
  foreach(_kn "2560 128" "2560 640" "2560 528" "2560 12800" "2560 2560" "2560 13312" "2560 248320")
    separate_arguments(_kn)
    list(GET _kn 0 _k)
    list(GET _kn 1 _n)
    add_gemv_bf16_rowg(${_k} ${_n} _rg)
  endforeach()
  add_ocloc_kernel(gdn_step_defer_M16_G1 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(prep_gated_head_M16_SIG SOURCE ${PREP_CL} DEFINES M=16 GDN_GATE_SIGMOID=1)
  add_ocloc_kernel(attn_prep_M16_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 ${Q4_FA_HEADS})
  add_ocloc_kernel(attn_prep_M16_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 QKV_S=1 ${Q4_FA_HEADS})
  add_ocloc_kernel(attn_prep_M16_Q24KV2_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=16 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(q4_qsa_M16_T512_W1024_PF_I4H_LD640 SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${_wc} M=16 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                           QSA_IDX_LD=640)
  add_ocloc_kernel(q4_qsa_M16_T512_W1024_MR_PF_I4H_LD640 SOURCE ${Q4_CL}/q4_qsa.cl
                   DEFINES ${_wc} M=16 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                           QSA_IDX_LD=640 ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(q4_qsa_attn_M16_T32 SOURCE ${Q4_CL}/q4_qsa_attn.cl DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES})
  add_ocloc_kernel(q4_route_M16_E512_T10_N528_L256 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=16 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
  add_ocloc_kernel(q4_route_M16_E512_T10_N528_L256_HO SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=16 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
  set(_ud M=16 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
  # the union read with its schedule written once a layer (UNION_PLAN: _PL), each pair's gate||up the scalar chain in
  # the rows form's chunks (PL_ROWS, kernels::qwen4exp::wide_moe_scalar): the plain step's and the CPU route's bits
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I640_SH4_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} UNION_PLAN=1 PL_ROWS=1)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I640_SH4_TBL_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I640_SH4_TBL_U_PL_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 CPU_ROUTE=1)   # the host-RAM experts the CPU computes
  # the finish with the next gated residual's combine and norm (HC_TAIL: q4_hc_tail.h)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I640_SH4_U_PL_HCT SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} ${CTRL_DEFINES} UNION_PLAN=1 HC_TAIL=1)
  # Qwen4ExpEngine::verify_rows (several requests' 4-row verifies in one list): the union read at 16 rows with its
  # schedule and each pair's scalar gate||up (PL_ROWS: _PLR), bitwise each request's own verify's (the 4-row _U); at 8
  # rows the list of two requests' 4-row verifies beside the drafter
  foreach(MR 16 8)
    set(_ud M=${MR} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
    add_ocloc_kernel(q4_moe_M${MR}_E512_T10_D2560_I640_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                     DEFINES ${_ud} UNION_PLAN=1 PL_ROWS=1)
    add_ocloc_kernel(q4_moe_M${MR}_E512_T10_D2560_I640_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                     DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1)
    add_ocloc_kernel(q4_moe_M${MR}_E512_T10_D2560_I640_SH4_TBL_U_PLR_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                     DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 CPU_ROUTE=1)
  endforeach()
  set(_ud M=16 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
  add_ocloc_kernel(q4_ple_gather_M16_BF16_PF SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${_wc} M=16 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
  add_ocloc_kernel(q4_ple_gather_M16_BF16_PF_ST SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${_wc} M=16 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
  add_ocloc_kernel(q4_ple_gather_M16_F32_PF SOURCE ${Q4_CL}/q4_ple.cl
                   DEFINES ${_wc} M=16 PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
  add_ocloc_kernel(q4_pf_ple_C16 SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${_wc} PF_C=16)
  add_ocloc_kernel(q4_mtp_M16_SINGLE SOURCE ${Q4_CL}/q4_mtp.cl DEFINES ${_wc} M=16 MTP_NORM_SINGLE=1)
  if(B70_KV8)
    set(_kv8w ${_wc} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
    add_ocloc_kernel(attn_prep_M16_Q24KV2_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${_kv8w} M=16 QKV_S=2 ${Q4_FA_HEADS})
    add_ocloc_kernel(attn_prep_M16_Q24KV2_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${_kv8w} M=16 QKV_S=1 ${Q4_FA_HEADS})
    add_ocloc_kernel(attn_prep_M16_Q24KV2_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${_kv8w} M=16 QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    add_ocloc_kernel(q4_qsa_attn_M16_T32_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES} KV8=1)
  endif()
endif()
# ==== Qwen3.8-Flash-Next: the 16-row verify list ==== (end) ====

# ==== Qwen3.8-Flash-Next: the 8-row verify lists (the DFlash drafter's up to 7 drafts) ==== (begin) ====
# The 16-row list's form (the block above) at M = 5..8 (runtime::qwen4exp::kDfRows): a
# launch of more than 4 rows would overwrite tail-ring slots of the open block, so the ring writes move to the commit
# list - the indexer prep is q4_qsa.cl's QSA_PF form at the GEMV's pitch (_LD640), the PLE gather its PLE_PF form (ids
# from wide_cur, which the engine fills), the PLE block q4_pf_ple at C = M; the GDN step is the DEFERRED build, the MoE
# the union read with its schedule written once a layer (UNION_PLAN; its gate||up the scalar chain, PL_ROWS),
# the linears gemm_sm's rows at 5..8 (the gemm_sm block below). The ids are Control::cur_token / out_token (8 slots:
# CTRL_DEFINES), so argmax is Qwen3.8's argmax_stage1_M<M> and argmax_stage2 by name. The MTP head's KV pass at M
# (q4_mtp, its fc and q||gate||k||v, attn_prep _S1) is built for the head engine's check of these lists
# (runtime::CaptureOptions::eight_rows); the drafter's lists have no head pass. B70_Q4EXP_EIGHT_KERNELS lists them.
# q4_hc_combine_norm's form before the two-barrier sum at Flash-Next's widths (add_hc_norm_t0), 1, 2, 4, 8, 16 rows
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 1 2 4 8)
    add_hc_norm_t0(${MM} ON "" ${CTRL_DEFINES})
  endforeach()
  add_hc_norm_t0(16 ON "" CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
endif()
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4e "")
  macro(_q4e_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4e kernel_${NAME})
  endmacro()
  macro(_q4e_bf16 M K N C S)   # gemv_bf16 reads no Control: a build another block made is shared
    set(_n gemv_bf16_M${M}_K${K}_N${N})
    if(NOT ${C} EQUAL 64)
      set(_n ${_n}_C${C})
    endif()
    if(NOT ${S} EQUAL 1)
      set(_n ${_n}_S${S})
    endif()
    if(NOT TARGET kernel_${_n})
      add_gemv_bf16_variant(${M} ${K} ${N} ${C} ${S})
    endif()
    list(APPEND _q4e kernel_${_n})
  endmacro()
  foreach(MM 5 6 7 8)
    _q4e_add(embed_gather_M${MM}_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
             DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2560 VOCAB=248320)
    _q4e_add(q4_hc_combine_norm_M${MM}_E SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=0 HC_NORM=1)
    foreach(S 1 8)
      _q4e_add(q4_hc_combine_norm_M${MM}_S${S} SOURCE ${Q4_CL}/q4_hc.cl
               DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=1 SRC_S=${S} HC_NORM=1)
    endforeach()
    _q4e_add(q4_hc_combine_norm_M${MM}_Y SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=1)
    _q4e_add(q4_hc_combine_norm_M${MM}_Y_NN SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=2 HC_NORM=0)
    _q4e_add(q4_hc_combine_norm_M${MM}_X SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=${MM} HC_SRC=3 HC_NORM=1)
    # the up-mix's _KR8_A and the down's _A (kernels::qwen4exp::up_mix_kr); the forms they replaced --bench-hc-rows's
    _q4e_add(q4_hc_up_mix_M${MM}_I_Q8_B_KR8_A SOURCE ${Q4_CL}/q4_hc.cl
             DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=8 UP_ACT=1)
    _q4e_add(q4_hc_up_mix_M${MM}_Q8_B_KR8_A SOURCE ${Q4_CL}/q4_hc.cl
             DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=8 UP_ACT=1)
    add_ocloc_kernel(q4_hc_up_mix_M${MM}_I_Q8_B SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_PF=3)
    add_ocloc_kernel(q4_hc_up_mix_M${MM}_Q8_B SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_PF=3)
    # the rows split over work-groups (DN_MR): the lists bind kernels::qwen4exp::hc_down_i8_mr's (two rows a
    # work-group at 6 rows, four at 8; the one-group build the reference), the others --bench-hc-rows's arms
    set(_hmr 0)
    if(MM EQUAL 6)
      set(_hmr 2)
    elseif(MM EQUAL 8)
      set(_hmr 4)
    endif()
    foreach(N 336 320)
      add_ocloc_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32 SOURCE ${Q4_CL}/q4_hc.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32)
      if(_hmr EQUAL 0)
        _q4e_add(q4_hc_down_i8_M${MM}_N${N}_KS32_A SOURCE ${Q4_CL}/q4_hc.cl
                 DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32 DN_ACT=1)
      endif()
      foreach(MR 1 2 4)
        math(EXPR _mrr "${MM} % ${MR}")
        if(MR EQUAL _hmr)
          _q4e_add(q4_hc_down_i8_M${MM}_N${N}_KS32_A_R${MR} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR} DN_ACT=1
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
        endif()
        if(MR LESS MM AND _mrr EQUAL 0)
          add_ocloc_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32_R${MR} SOURCE ${Q4_CL}/q4_hc.cl
                           DEFINES ${CTRL_DEFINES} M=${MM} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
        endif()
      endforeach()
      if(MM EQUAL 8)   # the scalar chain (DN_DPAS=0): qwen4exp_kernels_test --bench-hc-dpas flash-next's reference
        add_ocloc_kernel(q4_hc_down_i8_M8_N${N}_KS32_A_R4_SC SOURCE ${Q4_CL}/q4_hc.cl
                         DEFINES ${CTRL_DEFINES} M=8 HC_DOWN_I8=${N} DN_KS=32 DN_MR=4 DN_ACT=1 DN_DPAS=0
                         INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endif()
    endforeach()
    _q4e_bf16(${MM} 2560 128 16 16)       # a||b
    if(MM EQUAL 6 OR MM EQUAL 8)   # one card's 4..8-row lists run a||b as row groups of two (kernels::qwen4exp::ab_m_variant)
      add_gemv_bf16_rowg(2560 128 _rg)
      list(APPEND _q4e kernel_${_rg})
    endif()
    _q4e_bf16(${MM} 2560 640 16 16)       # the indexer
    _q4e_bf16(${MM} 2560 528 16 16)       # the router + shared expert gate
    _q4e_bf16(${MM} 2560 12800 64 1)      # the PLE key || value
    _q4e_bf16(${MM} 2560 248320 64 1)     # lm_head bf16 (the int8 one: gemm_sm_i8w)
    _q4e_bf16(${MM} 2560 2560 64 1)       # the head's fc_embedding (the head's pass)
    _q4e_bf16(${MM} 2560 13312 64 1)      # the head's q||gate||k||v (the head's pass)
    _q4e_add(gdn_step_defer_M${MM}_G1 SOURCE ${GDN_CL}
             DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=${MM} GDN_COLS=64
             OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 8)   # the band-tree build GDN_COLS replaced (qwen4exp_kernels_test --bench-gdn-cols flash-next)
      add_ocloc_kernel(gdn_step_defer_M8_G1_BAND SOURCE ${GDN_CL}
                       DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=8)
      # beside the drafter, the list over several requests' 8- and 4-row runs: every request's step in one launch
      _q4e_add(gdn_step_defer_M8_G1_RUNS4 SOURCE ${GDN_CL}
               DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=8 RUNS=4 GDN_COLS=64
               OPTIONS -cl-intel-256-GRF-per-thread)
      # two requests at 8 rows: 128 columns a work-group (kernels::qwen4exp::gdn_runs_cols)
      _q4e_add(gdn_step_defer_M8_G1_RUNS4_C128 SOURCE ${GDN_CL}
               DEFINES ${GDN_DEFINES} DEFERRED=1 CTRL_PEND=30 PEND_PAR=1073152 M=8 RUNS=4 GDN_COLS=128
               OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    _q4e_add(prep_gated_head_M${MM}_SIG SOURCE ${PREP_CL} DEFINES M=${MM} GDN_GATE_SIGMOID=1)
    _q4e_add(attn_prep_M${MM}_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS})
    _q4e_add(attn_prep_M${MM}_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    _q4e_add(attn_prep_M${MM}_Q24KV2_MR SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    _q4e_add(q4_qsa_M${MM}_T512_W1024_PF_I4H_LD640 SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                     QSA_IDX_LD=640)
    _q4e_add(q4_qsa_M${MM}_T512_W1024_MR_PF_I4H_LD640 SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                     QSA_IDX_LD=640 ${MROPE_DECODE_DEFINES})
    _q4e_add(q4_qsa_attn_M${MM}_T32 SOURCE ${Q4_CL}/q4_qsa_attn.cl DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES})
    _q4e_add(q4_route_M${MM}_E512_T10_N528_L256 SOURCE ${Q4_CL}/q4_moe.cl
             DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
    _q4e_add(q4_route_M${MM}_E512_T10_N528_L256_HO SOURCE ${Q4_CL}/q4_moe.cl
             DEFINES M=${MM} ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
    set(_ud M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
    # the 16-row list's scalar gate||up in the rows form's chunks (PL_ROWS), as there
    _q4e_add(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
             DEFINES ${_ud} UNION_PLAN=1 PL_ROWS=1)
    _q4e_add(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
             DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1)
    _q4e_add(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_TBL_U_PL_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
             DEFINES ${_ud} Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 CPU_ROUTE=1)   # the host-RAM experts the CPU computes
    _q4e_add(q4_moe_M${MM}_E512_T10_D2560_I640_SH4_U_PL_HCT SOURCE ${Q4_CL}/q4_moe_union.cl
             DEFINES ${_ud} ${CTRL_DEFINES} UNION_PLAN=1 HC_TAIL=1)   # the finish with the next combine and norm
    _q4e_add(q4_ple_gather_M${MM}_BF16_PF SOURCE ${Q4_CL}/q4_ple.cl
             DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1)
    _q4e_add(q4_ple_gather_M${MM}_BF16_PF_ST SOURCE ${Q4_CL}/q4_ple.cl
             DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1)
    _q4e_add(q4_ple_gather_M${MM}_F32_PF SOURCE ${Q4_CL}/q4_ple.cl
             DEFINES ${CTRL_DEFINES} M=${MM} PLE_GATHER=1 PLE_EOS=248044 PLE_SCALE_BF16=0 PLE_PF=1)
    _q4e_add(q4_pf_ple_C${MM} SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${CTRL_DEFINES} PF_C=${MM})
    _q4e_add(q4_mtp_M${MM}_SINGLE SOURCE ${Q4_CL}/q4_mtp.cl DEFINES ${CTRL_DEFINES} M=${MM} MTP_NORM_SINGLE=1)
    list(APPEND _q4e kernel_argmax_stage1_M${MM})
    if(B70_KV8)
      set(_kv8e ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
      _q4e_add(attn_prep_M${MM}_Q24KV2_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8e} M=${MM} QKV_S=2 ${Q4_FA_HEADS})
      _q4e_add(attn_prep_M${MM}_Q24KV2_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8e} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
      _q4e_add(attn_prep_M${MM}_Q24KV2_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8e} M=${MM} QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
      _q4e_add(q4_qsa_attn_M${MM}_T32_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1)
    endif()
  endforeach()
  set_property(GLOBAL PROPERTY B70_Q4EXP_EIGHT_KERNELS ${_q4e})
endif()
# ==== Qwen3.8-Flash-Next: the 8-row verify lists ==== (end) ====
# The sparse attention's dots on the bf16 DPAS (q4_qsa_attn.cl QSA_DPAS, lossy, opt-in: the _DP builds, no list binds
# them) at Flash-Next's heads, 1, 2, 4, 8 rows, both KV forms (qwen4exp_kernels_test --bench-qsa-dpas flash-next);
# B70_QSA_DP_KERNELS lists them and the shape sets' twins.
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8)
  foreach(MM 1 2 4 8)
    add_ocloc_kernel(q4_qsa_attn_M${MM}_T32_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_q4_qsa_attn_M${MM}_T32_DP)
    if(B70_KV8)
      add_ocloc_kernel(q4_qsa_attn_M${MM}_T32_KV8_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1 QSA_DPAS=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
      set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_q4_qsa_attn_M${MM}_T32_KV8_DP)
    endif()
  endforeach()
endif()
# The int8 cache's per-wave attention (q4_qsa_attn.cl QSA_SYNC) at Flash-Next's 2-, 4- and 8-row lists, a tp card's
# heads: the lists' build with QSA_SYNC=1 and nothing else changed, the reference qwen4exp_kernels_test
# --bench-qsa-sync flash-next holds the lists' form bitwise against and times it with (one card's lists bind it).
if(B70_Q4EXP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8 AND B70_TP)
  foreach(MM 2 4 8)
    add_ocloc_kernel(q4_qsa_attn_M${MM}_T32_Q12KV1_KV8_SYNC SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1
                             QSA_SYNC=1)
    set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_q4_qsa_attn_M${MM}_T32_Q12KV1_KV8_SYNC)
  endforeach()
endif()

# ==== Qwen3.8-Flash-Next: the 16-row verify list under tensor parallel ==== (begin) ====
# A card's 16-row list (runtime/qwen4exp/qwen4exp_capture.cc, tp + Wide) at model::q4_tp_card's
# shapes, beside the one-card 16-row binaries it shares (the replicated rows: embedding, HCs, a||b, router, indexer, PLE,
# the QSA prep / score / select, the head's pass) and the tp verify lists' at M <= 4:
#   linears  gemm_sm at 16 rows for qkv||z 2560 x 8192 S1, q||gate||k||v 2560 x 6656 S2 and out_proj / o_proj
#            3072 x 2560 (kSmallMTuning's kSmWide16 rows, built beside the one-card rows below), out_proj / o_proj's on
#            the in-work-group split-K (one slice) with tp_send folded in (_tp, TP_MROWS 16: the list's own 16-row
#            landing, a chunk a work-group's 32 columns); gemv_i8w at 16 rows for the int8 head's vocabulary half
#            2560 x 124160
#   GDN      gdn_step_defer_M16_GK8V24_G1, prep_gated_head _SIG at 8 / 24 heads
#   QSA      attn_prep and q4_qsa_attn + _reduce at 12 q / 1 kv heads (and their int8 KV builds)
#   MoE      the union read with its schedule written once a layer (UNION_PLAN, the scalar gate||up: PL_ROWS) at the
#            half width 320 (DN_KS 1): each card's fp32 partials [16][11][2560], each card's combine of its own
#            (MOE_TP_FIN: q4_moe_finish_part, the routed sum and the shared partial [16][2][2560]), then tp_send +
#            tp_sum over them as one [16][5120] row block (S 1, fold groups 40, TP_MROWS 16; card 0's first) and
#            q4_moe_finish_sum the epilogue's roundings
#   tp.cl    tp_sum at 16 rows over the send-folded gemm_sm's one slice (S1 _W32, TP_MROWS 16); tp_argmax at 16 rows per
#            vocabulary half, ids into Control::wide_out (CTRL_OUT 48), the winners' values into deep_out (CTRL_OUTV 128)
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  add_gemv_i8w_variant(16 2560 124160)
  add_ocloc_kernel(gdn_step_defer_M16_GK8V24_G1 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                           CTRL_PEND=30 PEND_PAR=536576 M=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(prep_gated_head_M16_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=16 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  add_ocloc_kernel(attn_prep_M16_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attn_prep_M16_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=16 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(q4_qsa_attn_M16_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  if(B70_KV8)
    add_ocloc_kernel(attn_prep_M16_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=16 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1)
    add_ocloc_kernel(attn_prep_M16_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=16 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    add_ocloc_kernel(q4_qsa_attn_M16_T32_Q12KV1_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_wc} M=16 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
  endif()
  set(_ud M=16 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1)
  # gate||up the scalar chain in the rows form's chunks (PL_ROWS), as one card's 16-row list
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I320_SH4_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud} PL_ROWS=1)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I320_SH4_TBL_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I320_SH4_TBL_U_PL_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 CPU_ROUTE=1)   # the card's host-RAM half experts on the CPU
  # an int3 layer's (_X3: the routed experts' int3 tiles over the rotated rows) and its SwiGLU rows' rotation
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I320_SH4_U_PL_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I320_SH4_TBL_U_PL_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(q4_rot_h_M16_I320_TP SOURCE ${Q4_CL}/q4_exp_rot.cl
                   DEFINES ROT_H=1 ROT_ROWS=0 M=16 MOE_K=10 INTER=320 ROT_TP=1)
  # the 32-row list's (two groups of requests in one list): the same chunks of 4 pairs, the rows past 16 a second pass
  set(_ud32 M=32 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1
            PL_ROWS=1)
  add_ocloc_kernel(q4_moe_M32_E512_T10_D2560_I320_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud32})
  add_ocloc_kernel(q4_moe_M32_E512_T10_D2560_I320_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud32} Q4_EXPERT_TABLE=1)
  add_ocloc_kernel(q4_moe_M32_E512_T10_D2560_I320_SH4_TBL_U_PLR_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud32} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
  add_ocloc_kernel(q4_moe_M32_E512_T10_D2560_I320_SH4_U_PLR_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud32} EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(q4_moe_M32_E512_T10_D2560_I320_SH4_TBL_U_PLR_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud32} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
  # the 64-row list's (nine to sixteen requests in one list): the same chunks, the rows past 16 three more passes; its
  # plan a work-group of 1024 (640 routed pairs) and the cut rows two Control words
  set(_ud64 M=64 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1
            PL_ROWS=1)
  add_ocloc_kernel(q4_moe_M64_E512_T10_D2560_I320_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud64})
  add_ocloc_kernel(q4_moe_M64_E512_T10_D2560_I320_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud64} Q4_EXPERT_TABLE=1)
  add_ocloc_kernel(q4_moe_M64_E512_T10_D2560_I320_SH4_TBL_U_PLR_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud64} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
  add_ocloc_kernel(q4_moe_M64_E512_T10_D2560_I320_SH4_U_PLR_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud64} EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(q4_moe_M64_E512_T10_D2560_I320_SH4_TBL_U_PLR_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud64} Q4_EXPERT_TABLE=1 EXP_BITS=3 EXP_ROT=1)
  add_ocloc_kernel(q4_rot_h_M64_I320_TP SOURCE ${Q4_CL}/q4_exp_rot.cl
                   DEFINES ROT_H=1 ROT_ROWS=0 M=64 MOE_K=10 INTER=320 ROT_TP=1)
  # the finish's crossing and tp_sum, each with the next gated residual's combine and norm (HC_TAIL: q4_hc_tail.h)
  add_ocloc_kernel(q4_moe_M16_E512_T10_D2560_I320_SH4_U_PL_HCT SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)
  foreach(R 0 1)
    add_ocloc_kernel(tp_cross_M16_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=16 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=16)
    add_ocloc_kernel(tp_cross_M16_K2560_G20_S1_X_R${R}_sum_W32_HCT SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=16 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=16 ${CTRL_DEFINES} HC_TAIL=1)
    add_ocloc_kernel(tp_cross_M16_K5120_G40_S1_X_R${R}_sum SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=16 K=5120 FOLD_G=40 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MROWS=16)
  endforeach()
  set(_tp_am CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18 CTRL_OUTV=128 TP_ARGMAX=1 M=16 VOCAB=124160)
  add_ocloc_kernel(tp_argmax_M16_N124160_U124160_B0 SOURCE ${TP_CL} DEFINES ${_tp_am} VOCAB_USED=124160 ID_BASE=0)
  add_ocloc_kernel(tp_argmax_M16_N124160_U123917_B124160 SOURCE ${TP_CL}
                   DEFINES ${_tp_am} VOCAB_USED=123917 ID_BASE=124160)
endif()
# ==== Qwen3.8-Flash-Next: the 16-row verify list under tensor parallel ==== (end) ====

# ==== Qwen3.8-Flash-Next: the 32-row verify list under tensor parallel (five to eight requests) ==== (begin) ====
# A card's list over both groups of requests (kernels::qwen4exp::tp_wide_variants /
# tp_rows_variants at kTpRows), every request's 4 rows at slot x 4, its ids through Control::deep_cur / deep_out (CTRL_CUR
# 64 / CTRL_OUT 128), as q4m's 32-row list:
#   linears  gemm_sm_wide's row chunk for qkv||z, q||gate||k||v and out_proj / o_proj with the send (kSmWide16W64,
#            the gemm_sm block below), gemm_sm_i8w for the head's vocabulary half at 256 GRF (its g256_from 32)
#   GDN      the DEFERRED step over up to 8 runs of 4 rows (RUNS 8, src/kernels/runs_table.h), prep_gated_head _SIG
#   QSA      attn_prep and q4_qsa_attn at 12 q / 1 kv heads (and their int8 KV builds); the pool block's RUNS 8 twins
#   MoE      the union read's rows form at 32 rows (the block above), the int3 SwiGLU rows' rotation
#   tp.cl    tp_sum over the send-folded one slice at 32 rows (S1 _W32, TP_MROWS 32); tp_argmax at 32 is q4m's (the
#            same vocabulary halves)
#   the replicated rows' one-card forms at 32 rows: the embedding, the combines and norms, the HC up-mix / down pairs,
#   the route
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  add_ocloc_kernel(gdn_step_defer_M4_GK8V24_G1_RUNS8 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                           CTRL_PEND=30 PEND_PAR=536576 M=4 RUNS=8 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # the 64-row list's (nine to sixteen requests): up to 16 runs of 4 rows
  add_ocloc_kernel(gdn_step_defer_M4_GK8V24_G1_RUNS16 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                           CTRL_PEND=30 PEND_PAR=536576 M=4 RUNS=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(prep_gated_head_M32_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=32 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  add_ocloc_kernel(attn_prep_M32_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attn_prep_M32_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(q4_qsa_attn_M32_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  if(B70_KV8)
    add_ocloc_kernel(attn_prep_M32_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1)
    add_ocloc_kernel(attn_prep_M32_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    add_ocloc_kernel(q4_qsa_attn_M32_T32_Q12KV1_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
  endif()
  add_ocloc_kernel(q4_rot_h_M32_I320_TP SOURCE ${Q4_CL}/q4_exp_rot.cl
                   DEFINES ROT_H=1 ROT_ROWS=0 M=32 MOE_K=10 INTER=320 ROT_TP=1)
  foreach(R 0 1)
    add_ocloc_kernel(tp_cross_M32_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=32 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=32)
  endforeach()
  # the replicated rows
  add_ocloc_kernel(embed_gather_M32_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${_dc} M=32 HIDDEN=2560 VOCAB=248320)
  foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1" "Y_NN;HC_SRC=2;HC_NORM=0"
            "X;HC_SRC=3;HC_NORM=1")
    list(POP_FRONT f _tag)
    add_ocloc_kernel(q4_hc_combine_norm_M32_${_tag} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=32 ${f})
  endforeach()
  add_ocloc_kernel(q4_hc_up_mix_M32_I_Q8_B_KR16_A SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=32 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  add_ocloc_kernel(q4_hc_up_mix_M32_Q8_B_KR16_A SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=32 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  foreach(N 336 320)
    add_ocloc_kernel(q4_hc_down_i8_M32_N${N}_KS32_A_R8 SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=32 HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
  endforeach()
  add_ocloc_kernel(q4_route_M32_E512_T10_N528_L256 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=32 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
  add_ocloc_kernel(q4_route_M32_E512_T10_N528_L256_HO SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=32 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528 ROUTE_HANDOFF=1 ROUTE_HID=2560)
endif()
# ==== Qwen3.8-Flash-Next: the 32-row verify list under tensor parallel (five to eight requests) ==== (end) ====

# ==== Qwen3.8-Flash-Next: the 64-row verify list under tensor parallel (nine to sixteen requests) ==== (begin) ====
# The 32-row list's form (the block above) at 64 rows (kernels::qwen4exp::tp_wide_variants /
# tp_rows_variants at kTpRows64): every request's 4 rows at slot x 4, its ids through Control::deep_cur / deep_out. The
# linears and the head's half are the gemm_sm block's 64-row builds; the per-request launches over up to 16 runs (RUNS
# 16) and the rows form's MoE at 64 rows are the pool and q4_moe_union blocks'. tp_argmax at 64 is q4m's: only its stage
# 1 is bound (each run's stage 2 is the 8-row build's, into its own Control).
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
  add_ocloc_kernel(prep_gated_head_M64_GK8V24_SIG SOURCE ${PREP_CL}
                   DEFINES M=64 GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  add_ocloc_kernel(attn_prep_M64_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1)
  add_ocloc_kernel(attn_prep_M64_Q12KV1_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
  add_ocloc_kernel(q4_qsa_attn_M64_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
  if(B70_KV8)
    add_ocloc_kernel(attn_prep_M64_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1)
    add_ocloc_kernel(attn_prep_M64_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 FA_Q_HEADS=12
                             FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    add_ocloc_kernel(q4_qsa_attn_M64_T32_Q12KV1_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
  endif()
  foreach(R 0 1)
    add_ocloc_kernel(tp_cross_M64_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=64 K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                             TP_MROWS=64)
  endforeach()
  # the replicated rows
  add_ocloc_kernel(embed_gather_M64_D2560 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${_dc} M=64 HIDDEN=2560 VOCAB=248320)
  foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1" "Y_NN;HC_SRC=2;HC_NORM=0"
            "X;HC_SRC=3;HC_NORM=1")
    list(POP_FRONT f _tag)
    add_ocloc_kernel(q4_hc_combine_norm_M64_${_tag} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=64 ${f})
  endforeach()
  add_ocloc_kernel(q4_hc_up_mix_M64_I_Q8_B_KR16_A SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=64 UP_DOWN=336 UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  add_ocloc_kernel(q4_hc_up_mix_M64_Q8_B_KR16_A SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=64 UP_DOWN=320 UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=10 UP_KR=16 UP_ACT=1)
  foreach(N 336 320)
    add_ocloc_kernel(q4_hc_down_i8_M64_N${N}_KS32_A_R8 SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=64 HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
  endforeach()
  add_ocloc_kernel(q4_route_M64_E512_T10_N528_L256 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=64 ROUTE_E=512 ROUTE_K=10 ROUTE_WG=256 ROUTE_LN=528)
endif()
# ==== Qwen3.8-Flash-Next: the 64-row verify list under tensor parallel (nine to sixteen requests) ==== (end) ====

# ==== Qwen3.8-Flash-Next: the 8-row verify lists under tensor parallel (the DFlash drafter's up to 7 drafts) ==== (begin) ====
# The tp 16-row list's form (the block above) at M = 5..8 rows (runtime::qwen4exp::kDfRows), at
# model::q4_tp_card's shapes, beside the one-card 8-row binaries of the replicated rows (the one-card 8-row block):
#   linears  gemm_sm at 5..8 rows for qkv||z, q||gate||k||v and out_proj / o_proj's _tp send (kSmallMTuning's kSmWide16
#            rows, the gemm_sm block below); gemv_i8w at 5..8 rows for the int8 head's vocabulary half
#   GDN      gdn_step_defer_M<M>_GK8V24_G1, prep_gated_head _SIG at 8 / 24 heads
#   QSA      attn_prep and q4_qsa_attn at 12 q / 1 kv heads (and their int8 KV builds)
#   MoE      the union read with its schedule once a layer at the half width (UNION_PLAN, MOE_TP_FIN), the card's
#            combine, tp_send + tp_sum over [M][5120] and q4_moe_finish_sum, as at 16 rows; _CPU with the CPU route
#   tp.cl    tp_sum over the send-folded one slice (S1 _W32) and the MoE's crossing (K5120 G40) - both over the 16-row
#            lists' landings (TP_MROWS 16: a list of fewer rows advances the counters of the rows it skips); tp_argmax
#            at 5..8 is Qwen3.8's (the same vocabulary halves, ids into out_token, values into out_value)
# B70_Q4EXP_TP_EIGHT_KERNELS lists them.
if(B70_Q4EXP AND B70_TP AND B70_MTP AND B70_VERIFY_M8)
  set(_q4te "")
  macro(_q4te_add NAME)
    add_ocloc_kernel(${NAME} ${ARGN})
    list(APPEND _q4te kernel_${NAME})
  endmacro()
  foreach(MM 5 6 7 8)
    add_gemv_i8w_variant(${MM} 2560 124160)
    list(APPEND _q4te kernel_gemv_i8w_M${MM}_K2560_N124160)
    _q4te_add(gdn_step_defer_M${MM}_GK8V24_G1 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                      CTRL_PEND=30 PEND_PAR=536576 M=${MM} GDN_COLS=64
              OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 8)   # the band-tree build GDN_COLS replaced (qwen4exp_kernels_test --bench-gdn-cols flash-next)
      add_ocloc_kernel(gdn_step_defer_M8_GK8V24_G1_BAND SOURCE ${GDN_CL}
                       DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                               CTRL_PEND=30 PEND_PAR=536576 M=8)
      # beside the drafter, the list over several requests' 8- and 4-row runs: every request's step in one launch;
      # two requests at 8 rows: 128 columns a work-group (kernels::qwen4exp::gdn_runs_cols)
      _q4te_add(gdn_step_defer_M8_GK8V24_G1_RUNS4 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                        CTRL_PEND=30 PEND_PAR=536576 M=8 RUNS=4 GDN_COLS=64
                OPTIONS -cl-intel-256-GRF-per-thread)
      _q4te_add(gdn_step_defer_M8_GK8V24_G1_RUNS4_C128 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 GDN_K_HEADS=8 GDN_V_HEADS=24 DEFERRED=1
                        CTRL_PEND=30 PEND_PAR=536576 M=8 RUNS=4 GDN_COLS=128
                OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    _q4te_add(prep_gated_head_M${MM}_GK8V24_SIG SOURCE ${PREP_CL}
              DEFINES M=${MM} GDN_GATE_SIGMOID=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
    _q4te_add(attn_prep_M${MM}_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1)
    _q4te_add(attn_prep_M${MM}_Q12KV1_MR SOURCE ${ATTN_CL}
              DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
    _q4te_add(q4_qsa_attn_M${MM}_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
              DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    if(B70_KV8)
      _q4te_add(attn_prep_M${MM}_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 FA_Q_HEADS=12
                        FA_KV_HEADS=1)
      _q4te_add(attn_prep_M${MM}_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 FA_Q_HEADS=12
                        FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
      _q4te_add(q4_qsa_attn_M${MM}_T32_Q12KV1_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
    endif()
    set(_ud M=${MM} MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=320 UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1 MOE_TP_FIN=1)
    _q4te_add(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud} PL_ROWS=1)
    _q4te_add(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
              DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1)
    _q4te_add(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_U_PL_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
              DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 CPU_ROUTE=1)   # the card's host-RAM half experts on the CPU
    _q4te_add(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_U_PL_X3 SOURCE ${Q4_CL}/q4_moe_union.cl   # an int3 layer's
              DEFINES ${_ud} PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
    _q4te_add(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_TBL_U_PL_X3 SOURCE ${Q4_CL}/q4_moe_union.cl
              DEFINES ${_ud} Q4_EXPERT_TABLE=1 PL_ROWS=1 EXP_BITS=3 EXP_ROT=1)
    _q4te_add(q4_rot_h_M${MM}_I320_TP SOURCE ${Q4_CL}/q4_exp_rot.cl
              DEFINES ROT_H=1 ROT_ROWS=0 M=${MM} MOE_K=10 INTER=320 ROT_TP=1)
    _q4te_add(q4_moe_M${MM}_E512_T10_D2560_I320_SH4_U_PL_HCT SOURCE ${Q4_CL}/q4_moe_union.cl
              DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)   # the finish with the next combine and norm
    foreach(R 0 1)
      _q4te_add(tp_cross_M${MM}_K2560_G20_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                        TP_MROWS=16)
      _q4te_add(tp_cross_M${MM}_K2560_G20_S1_X_R${R}_sum_W32_HCT SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=${MM} K=2560 FOLD_G=20 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_COLS=32
                        TP_MROWS=16 ${CTRL_DEFINES} HC_TAIL=1)
      _q4te_add(tp_cross_M${MM}_K5120_G40_S1_X_R${R}_sum SOURCE ${TP_CL}
                DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=40 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MROWS=16)
      list(APPEND _q4te kernel_tp_argmax_M${MM}_N124160_U124160_B0 kernel_tp_argmax_M${MM}_N124160_U123917_B124160)
    endforeach()
    list(APPEND _q4te kernel_gemm_sm_M${MM}_K2560_N8192_S1_L0_ko_mg_b2d kernel_gemm_sm_M${MM}_K2560_N6656_S2_L0_mg_g256
         kernel_gemm_sm_M${MM}_K3072_N2560_S1_L0_wg_mg_tp)   # the gemm_sm block below builds them
  endforeach()
  set_property(GLOBAL PROPERTY B70_Q4EXP_TP_EIGHT_KERNELS ${_q4te})
endif()
# ==== Qwen3.8-Flash-Next: the 8-row verify lists under tensor parallel ==== (end) ====

# ==== Qwen3.8-Flash-Next's DFlash 2 drafter ==== (begin) ====
# incoai/Qwen3.8-Flash-Next-DFlash2 (kernels::dflash::kFlashNext): hidden 2560, 32 / 8 heads x
# 128, FF 7680, block 8, the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256, the target's
# 248320-row head. Built here: df_prep and df_proj_wide at its hidden and MLP, the drafter's bf16 linears at M 8 and
# the target's head at the 7 draft rows; bound by name from block: df_attn (Qwen3.8's drafter has the same
# 32 / 8 x 128 attention), df_topk over the 248077 tokens, df_select's V2 walk at rank 256.
set(DFLASH_Q4_BUILT OFF)
if(B70_Q4EXP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(DFLASH_Q4_BUILT ON)
endif()
b70_variant(dflash ROLE prep 2560 32 8 0 NAME df_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2560 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=7680 NH=32 NKV=8 HD=128 RING=2048)
b70_variant(dflash ROLE proj_wide 2560 8 NAME df_proj_wide_H2560_KV8_D128_R2048 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_proj_wide.cl
                 DEFINES H=2560 WG=256 EPS=1e-06f NKV=8 HD=128 RING=2048)
if(DFLASH_Q4_BUILT)
  # q||k||v, o, gate||up, down, fc (5 taps of 2560), the context's k||v; then the conv kernel projections and the
  # selector's at the tiny tiling (kernels::gemv_bf16_tiling below N 2048)
  foreach(KN "2560 6144" "4096 2560" "2560 15360" "7680 2560" "12800 2560" "2560 2048")
    separate_arguments(KN)
    list(GET KN 0 _k)
    list(GET KN 1 _n)
    if(NOT TARGET kernel_gemv_bf16_M8_K${_k}_N${_n})
      add_gemv_bf16_variant(8 ${_k} ${_n} 64 1)
    endif()
  endforeach()
  foreach(_n 640 256)
    if(NOT TARGET kernel_gemv_bf16_M8_K2560_N${_n}_C16_S16)
      add_gemv_bf16_variant(8 2560 ${_n} 16 16)
    endif()
  endforeach()
  # the target's head at the 7 draft rows: int8 (ours, quantised at load) and bf16
  if(NOT TARGET kernel_gemv_i8w_M7_K2560_N248320)
    add_gemv_i8w_variant(7 2560 248320)
  endif()
  if(NOT TARGET kernel_gemv_bf16_M7_K2560_N248320)
    add_gemv_bf16_variant(7 2560 248320 64 1)
  endif()
  # the taps kernel (tap_mean.cl) - the mean of H's four hyper-connection streams into tap
  # row l after the combine that materialises layer l's output; the grid carries the row count and the out stride a
  # launch argument, so one binary serves the verify lists and the prompt chunks.
  add_ocloc_kernel(tap_mean_H2560_HC4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tap_mean.cl DEFINES H=2560 HC=4)
endif()
# the exact int8 rescore of the 2-bit pass's 64 candidates a row at hidden 2560 (Qwen3.8's df_rerank at K 2560)
i8_order_defs(248320 _fn_rr_km)
b70_variant(dflash ROLE rerank 2560 248077 64 0 NAME df_rerank_R7_K2560_U248077_C64_Q4 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                 DEFINES K=2560 USED=248077 C=64 N=248320 ${_fn_rr_km})
# `--parallel tp`: the rescore of a card's 64 candidates a row on its int8 head half (rows [124160 r, + 124160), ids
# offset by the half's first), and the merge of the two cards' top 16 a row on card 1 (DFlashDrafter's split head)
i8_order_defs(124160 _tp_rr_km)
b70_variant(dflash ROLE rerank 2560 124160 64 0 NAME df_rerank_R7_K2560_U124160_C64_Q4_B0 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=2560 USED=124160 C=64 ID_BASE=0u N=124160 ${_tp_rr_km})
b70_variant(dflash ROLE rerank 2560 123917 64 124160 NAME df_rerank_R7_K2560_U123917_C64_Q4_B124160 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=2560 USED=123917 C=64 ID_BASE=124160u N=124160 ${_tp_rr_km})
b70_variant(dflash ROLE rerank_merge 7 NAME df_rerank_merge_R7 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                 DEFINES DF_MERGE=1 R=7)
# the batched draft of several requests under tp (kernels::dflash::seqs_variants at kFlashNext; the drafter's layers on
# card 0): df_prep's SEQS form at its hidden and MLP at the passes' 8, 16, 32 and 64 rows, its eight-ring store (SEQS 8) for
# the rows projection at 8 and 32; the DPAS part and its reduce at 64 rows over eight rings (the 16- and 32-row forms,
# four rings and eight, are Qwen3.8's drafter's, the same 32 / 8 x 128 attention); the selector walk is Qwen4-35B-A3B's
# drafter block's (df_select reads no hidden: built there with DFLASH_Q4_BUILT)
foreach(_m 8 16 32 64)
  b70_variant(dflash ROLE prep_seqs ${_m} 0 32 2560 NAME df_prep_M${_m}_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320_SEQS
                   BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=${_m} H=2560 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                           INTER=7680 NH=32 NKV=8 HD=128 RING=2048 SEQS=4)
endforeach()
foreach(_m 8 32)
  b70_variant(dflash ROLE prep_seqs8 ${_m} 0 32 2560 NAME df_prep_M${_m}_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320_SEQS8
                   BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=${_m} H=2560 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                           INTER=7680 NH=32 NKV=8 HD=128 RING=2048 SEQS=8)
endforeach()
b70_variant(dflash ROLE attn_seqs_part 64 NAME df_attn_M64_Q32KV8_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=8
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 64 NAME df_attn_M64_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS
                 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 WGA=128
                         CAUSAL=0 HPW=1 RPW=4 SEQS=8)
# the DPAS part of those 64 rows over sixteen rings (more than eight requests in one pass, kernels::dflash::kSeqsMost):
# 128 registers, K and V by 2D block reads (BLK2D's default)
b70_variant(dflash ROLE attn_seqs_part 64 0 0 16 NAME df_attn_M64_Q32KV8_D128_R2048_W2048_P64_dpas_SEQS16
                 BUILD_IF DFLASH_Q4_BUILT SOURCE ${DF_DIR}/df_attn_seqs16.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=1 SEQS=16)
# ==== Qwen3.8-Flash-Next's DFlash 2 drafter ==== (end) ====

# ==== Qwen3.8-Flash-Next's int8 KV cache (`--kv-cache int8`) ==== (begin) ====
# The writer and the dense prefill flash and gate are kv8.cl's (rotkv, Qwen3.8's
# text) at this family's heads; the QSA readers are q4_qsa_attn.cl / q4_pf_attn.cl with KV8=1 (unset in every other
# binary). One card / pp at 24 q / 2 kv heads, tensor parallel's card at 12 / 1:
#   attn_prep_M<M>_Q24KV2[_S1]_KV8, attn_prep_M<M>_Q12KV1_KV8   the decode / verify writers (_S1: the MTP head's)
#   q4_qsa_attn_M<M>_T32[_Q12KV1]_KV8                           the decode / verify attention and its un-rotating reduce
#   pf_attn_prep_kv8_Q24KV2[_KVO] / _Q12KV1, pf_flash_attn_kv8_*, pf_attn_gate_kv8_*   the prompt pass's writer (_KVO:
#                                                               the MTP head's, kv heads only), dense rows' flash
#                                                               (pf_flash_attn's tiling) and gate
#   q4_pf_sparse_attn_Q24KV2_KV8 / _Q12KV1_KV8                  the sparse rows' flash over the int8 rows
if(B70_Q4EXP AND B70_KV8)
  set(_kv8 ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl)
  set(_kv8_prep ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attn_prep_M${MM}_Q24KV2_KV8 SOURCE ${_kv8} DEFINES ${_kv8_prep} M=${MM} QKV_S=2 ${Q4_FA_HEADS})
    add_ocloc_kernel(attn_prep_M${MM}_Q24KV2_S1_KV8 SOURCE ${_kv8} DEFINES ${_kv8_prep} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    add_ocloc_kernel(attn_prep_M${MM}_Q24KV2_MR_KV8 SOURCE ${_kv8}
                     DEFINES ${_kv8_prep} M=${MM} QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    add_ocloc_kernel(q4_qsa_attn_M${MM}_T32_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1)
    if(B70_TP)
      add_ocloc_kernel(attn_prep_M${MM}_Q12KV1_KV8 SOURCE ${_kv8}
                       DEFINES ${_kv8_prep} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1)
      add_ocloc_kernel(attn_prep_M${MM}_Q12KV1_MR_KV8 SOURCE ${_kv8}
                       DEFINES ${_kv8_prep} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
      add_ocloc_kernel(q4_qsa_attn_M${MM}_T32_Q12KV1_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
    endif()
  endforeach()
  set(_tags Q24KV2)
  if(B70_TP)
    list(APPEND _tags Q12KV1)
  endif()
  foreach(TAG ${_tags})
    if(TAG STREQUAL "Q24KV2")
      set(_fa FA_Q_HEADS=24 FA_KV_HEADS=2)
      set(_q4 "")
    else()
      set(_fa FA_Q_HEADS=12 FA_KV_HEADS=1)
      set(_q4 Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    endif()
    add_ocloc_kernel(pf_attn_prep_kv8_${TAG} SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 ${_fa})
    add_ocloc_kernel(pf_attn_prep_kv8_${TAG}_MR SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 ${_fa} ${MROPE_ROWS_DEFINES})
    if(TAG STREQUAL "Q24KV2")   # the MTP head's prompt pass: the kv heads only (KV_ONLY)
      add_ocloc_kernel(pf_attn_prep_kv8_${TAG}_KVO SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 ${_fa} KV_ONLY=1)
    endif()
    add_ocloc_kernel(pf_flash_attn_kv8_${TAG} SOURCE ${_kv8}
                     DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pf_attn_gate_kv8_${TAG} SOURCE ${_kv8} DEFINES KV8_GATE=1 ${_fa})
    # pf_attn_gate_kv8_had rotating and quantising the gate's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
    add_ocloc_kernel(pf_attn_gate_kv8_${TAG}_F32 SOURCE ${_kv8} DEFINES KV8_GATE=1 ${_fa} HAD_F32=1)
    add_ocloc_kernel(pf_attn_gate_kv8_${TAG}_F32_DUMP SOURCE ${_kv8} DEFINES KV8_GATE=1 ${_fa} HAD_F32=1 RQ_DUMP=1)
    add_ocloc_kernel(q4_pf_sparse_attn_${TAG}_KV8 SOURCE ${Q4_CL}/q4_pf_attn.cl
                     DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 QSA_IDX4=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # the int8 prompt pass (`--prefill-backend l0-int8`) on a chunk without dense rows: the writer's int8 q and the
    # sparse rows' int8 scores (kv8.cl KV8_I8S, q4_pf_attn.cl KV8_I8S)
    add_ocloc_kernel(pf_attn_prep_kv8_${TAG}_I8S SOURCE ${_kv8} DEFINES ${_kv8_prep} PF=1 KV8_I8S=1 ${_fa})
    add_ocloc_kernel(pf_attn_prep_kv8_${TAG}_MR_I8S SOURCE ${_kv8}
                     DEFINES ${_kv8_prep} PF=1 KV8_I8S=1 ${_fa} ${MROPE_ROWS_DEFINES})
    add_ocloc_kernel(q4_pf_sparse_attn_${TAG}_KV8_I8S SOURCE ${Q4_CL}/q4_pf_attn.cl
                     DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    # a chunk with dense rows (the bf16 q): the sparse rows' int8 scores on q quantised in the kernel (KV8_I8S_QIN)
    add_ocloc_kernel(q4_pf_sparse_attn_${TAG}_KV8_I8SQ SOURCE ${Q4_CL}/q4_pf_attn.cl
                     DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1 KV8_I8S_QIN=1 QSA_IDX4=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
endif()
# ==== Qwen3.8-Flash-Next's int8 KV cache (`--kv-cache int8`) ==== (end) ====

# ==== Qwen3.8-Flash-Next on the KV page pool (`--max-num-seqs`) ==== (begin) ====
# Several requests share one KV page pool a device (runtime/kv_pool.h; the QSA layers' K / V,
# their int8 scales and the indexer's compressed keys, the MTP head's too, in pages of KV_PAGE positions), so every list
# of a request in the pool form binds the paged twin of each binary that reads or writes them: the name `_PG<page>`
# after the contiguous one's (kernels::kv_paged), the same command line plus -DKV_PAGED=<page>, and the request's page
# table as a last argument. The sources' KV_PAGED blocks are undefined on every other command line:
#   attn.cl / kv8.cl      attn_prep / attn_prep_kv8 at 24 / 2 heads (_S1: the MTP head's) and a tp card's 12 / 1
#   q4_qsa.cl             q4_qsa_prep (a completing block's key into its page's slot) and q4_qsa_score (every complete
#                         block's key through the table; the scores stay by block)
#   q4_qsa_attn.cl        q4_qsa_attn (each list entry's K / V row through the table)
#   pf_attn_prep.cl / kv8.cl   the prompt pass's writers (_KVO: the head's kv heads), pf_flash_attn (the dense rows,
#                         its non-split r8 form), pf_flash_attn_kv8, q4_pf_sparse_attn (the sparse rows' gathered keys)
# at every row count a list of the pool form binds: decode and verify M = 1..4, the 8-row lists 5..8 and the 16-row list
# (B70_VERIFY_M8), the prompt pass at 2048..16384 rows. The target's attention and indexer preps also as their _MR
# twins' paged forms (a start with a vision tower binds those; the MTP head's _S1, _KVO and indexer prompt pass have
# none). B70_Q4EXP_POOL_KERNELS lists them.
if(B70_Q4EXP)
  set(_q4p "")
  function(_q4p_add NAME)   # NAME's command line (SOURCE, DEFINES, OPTIONS) + KV_PAGED, as NAME_PG<page>
    cmake_parse_arguments(P "" "SOURCE" "DEFINES;OPTIONS" ${ARGN})
    add_ocloc_kernel(${NAME}_PG${KV_PAGE} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} KV_PAGED=${KV_PAGE} OPTIONS ${P_OPTIONS})
    set(_q4p ${_q4p} kernel_${NAME}_PG${KV_PAGE} PARENT_SCOPE)
  endfunction()
  # the rows of a decode / verify list: 1 always, 2..4 with the MTP head, 5..8 and 16 with the wide lists
  set(_rows 1)
  if(B70_MTP)
    list(APPEND _rows 2 3 4)
  endif()
  if(B70_MTP AND B70_VERIFY_M8)
    list(APPEND _rows 5 6 7 8 16)
  endif()
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
  set(_kv8d ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
  foreach(MM ${_rows})
    # the 16-row list reads its ids from wide_cur (CTRL_CUR 32): its QSA binaries' Control words
    # (and the one-card int8 writers at 16 rows were built on those words too)
    if(MM EQUAL 16)
      set(_ac ${_wc})
      set(_kv8a ${_wc} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1)
    else()
      set(_ac ${CTRL_DEFINES})
      set(_kv8a ${_kv8d})
    endif()
    _q4p_add(attn_prep_M${MM}_Q24KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS})
    _q4p_add(attn_prep_M${MM}_Q24KV2_MR SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
    _q4p_add(attn_prep_M${MM}_Q24KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
    if(MM LESS 5)
      _q4p_add(q4_qsa_M${MM}_T512_W1024_I4H SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1)
      _q4p_add(q4_qsa_M${MM}_T512_W1024_MR_I4H SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1
               ${MROPE_DECODE_DEFINES})
    else()
      _q4p_add(q4_qsa_M${MM}_T512_W1024_PF_I4H_LD640 SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${_ac} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                       QSA_IDX_LD=640)
      _q4p_add(q4_qsa_M${MM}_T512_W1024_MR_PF_I4H_LD640 SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${_ac} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                       QSA_IDX_LD=640 ${MROPE_DECODE_DEFINES})
    endif()
    _q4p_add(q4_qsa_attn_M${MM}_T32 SOURCE ${Q4_CL}/q4_qsa_attn.cl DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES})
    if(B70_KV8)
      _q4p_add(attn_prep_M${MM}_Q24KV2_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS})
      _q4p_add(attn_prep_M${MM}_Q24KV2_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS} ${MROPE_DECODE_DEFINES})
      _q4p_add(attn_prep_M${MM}_Q24KV2_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8a} M=${MM} QKV_S=1 ${Q4_FA_HEADS})
      _q4p_add(q4_qsa_attn_M${MM}_T32_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1)
    endif()
    if(MM EQUAL 16 OR MM EQUAL 8)   # the list over several requests' verifies (16 rows, and 8 for two at 4 rows
                      # beside the drafter): the K / V write, the indexer and selection of runs of at most 4 rows (each
                      # run's Control words) and the attention one launch (RUNS), the target's preps also as _MR twins
                      # (each run roped at its own request's shift); at 16 the MTP head's K / V write too (_S1, index
                      # positions)
      _q4p_add(attn_prep_M${MM}_Q24KV2_RUNS4 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} RUNS=4)
      _q4p_add(attn_prep_M${MM}_Q24KV2_MR_RUNS4 SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} ${Q4_FA_HEADS} RUNS=4 ${MROPE_DECODE_DEFINES})
      if(MM EQUAL 16)
        _q4p_add(attn_prep_M16_Q24KV2_S1_RUNS4 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 QKV_S=1 ${Q4_FA_HEADS} RUNS=4)
      endif()
      _q4p_add(q4_qsa_M${MM}_T512_W1024_I4H_RUNS4 SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=4)
      _q4p_add(q4_qsa_M${MM}_T512_W1024_MR_I4H_RUNS4 SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=4
                       ${MROPE_DECODE_DEFINES})
      _q4p_add(q4_qsa_attn_M${MM}_T32_RUNS4 SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} RUNS=4)
      if(B70_KV8)
        _q4p_add(attn_prep_M${MM}_Q24KV2_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS} RUNS=4)
        _q4p_add(attn_prep_M${MM}_Q24KV2_MR_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES ${_kv8a} M=${MM} QKV_S=2 ${Q4_FA_HEADS} RUNS=4 ${MROPE_DECODE_DEFINES})
        if(MM EQUAL 16)
          _q4p_add(attn_prep_M16_Q24KV2_S1_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                   DEFINES ${_kv8a} M=16 QKV_S=1 ${Q4_FA_HEADS} RUNS=4)
        endif()
        _q4p_add(q4_qsa_attn_M${MM}_T32_KV8_RUNS4 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} KV8=1 RUNS=4)
      endif()
    endif()
    if(B70_TP)   # a tp card's 12 q / 1 kv heads
      _q4p_add(attn_prep_M${MM}_Q12KV1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1)
      _q4p_add(attn_prep_M${MM}_Q12KV1_MR SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
      _q4p_add(q4_qsa_attn_M${MM}_T32_Q12KV1 SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1)
      if(B70_KV8)
        _q4p_add(attn_prep_M${MM}_Q12KV1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1)
        _q4p_add(attn_prep_M${MM}_Q12KV1_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 ${MROPE_DECODE_DEFINES})
        _q4p_add(q4_qsa_attn_M${MM}_T32_Q12KV1_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1)
      endif()
      if(MM EQUAL 16 OR MM EQUAL 8)   # the card's lists over several requests' verifies (the indexer's: the one above)
        _q4p_add(attn_prep_M${MM}_Q12KV1_RUNS4 SOURCE ${ATTN_CL}
                 DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4)
        _q4p_add(attn_prep_M${MM}_Q12KV1_MR_RUNS4 SOURCE ${ATTN_CL}
                 DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4 ${MROPE_DECODE_DEFINES})
        _q4p_add(q4_qsa_attn_M${MM}_T32_Q12KV1_RUNS4 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=4)
        if(B70_KV8)
          _q4p_add(attn_prep_M${MM}_Q12KV1_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                   DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4)
          _q4p_add(attn_prep_M${MM}_Q12KV1_MR_KV8_RUNS4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                   DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=4 ${MROPE_DECODE_DEFINES})
          _q4p_add(q4_qsa_attn_M${MM}_T32_Q12KV1_KV8_RUNS4 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=4)
        endif()
      endif()
    endif()
  endforeach()
  if(B70_TP AND B70_MTP AND B70_VERIFY_M8)   # the tp card's 32-row list over five to eight requests: up to 8 runs
    set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
    _q4p_add(attn_prep_M32_Q12KV1_RUNS8 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8)
    _q4p_add(attn_prep_M32_Q12KV1_MR_RUNS8 SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=32 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8 ${MROPE_DECODE_DEFINES})
    _q4p_add(q4_qsa_attn_M32_T32_Q12KV1_RUNS8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
             DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=8)
    # the indexer's: q4m's block builds the same name (its indexer is this one)
    _q4p_add(q4_qsa_M32_T512_W1024_I4H_RUNS8 SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=32 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=8)
    _q4p_add(q4_qsa_M32_T512_W1024_MR_I4H_RUNS8 SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=32 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=8 ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4p_add(attn_prep_M32_Q12KV1_KV8_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} M=32 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8)
      _q4p_add(attn_prep_M32_Q12KV1_MR_KV8_RUNS8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} M=32 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=8 ${MROPE_DECODE_DEFINES})
      _q4p_add(q4_qsa_attn_M32_T32_Q12KV1_KV8_RUNS8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=8)
    endif()
    # the tp card's 64-row list over nine to sixteen requests: the same binaries at 64 rows over up to 16 runs
    _q4p_add(attn_prep_M64_Q12KV1_RUNS16 SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16)
    _q4p_add(attn_prep_M64_Q12KV1_MR_RUNS16 SOURCE ${ATTN_CL}
             DEFINES ${ATTN_DEFINES} M=64 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16 ${MROPE_DECODE_DEFINES})
    _q4p_add(q4_qsa_attn_M64_T32_Q12KV1_RUNS16 SOURCE ${Q4_CL}/q4_qsa_attn.cl
             DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=16)
    _q4p_add(q4_qsa_M64_T512_W1024_I4H_RUNS16 SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=64 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=16)
    _q4p_add(q4_qsa_M64_T512_W1024_MR_I4H_RUNS16 SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=64 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=16
                     ${MROPE_DECODE_DEFINES})
    if(B70_KV8)
      _q4p_add(attn_prep_M64_Q12KV1_KV8_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} M=64 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16)
      _q4p_add(attn_prep_M64_Q12KV1_MR_KV8_RUNS16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} M=64 QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=16 ${MROPE_DECODE_DEFINES})
      _q4p_add(q4_qsa_attn_M64_T32_Q12KV1_KV8_RUNS16 SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=16)
    endif()
    # the narrow lists beside the 32- and 64-row ones (every request at 1 or 2 rows): the same binaries at 8 rows over
    # up to 8 runs, 16 over up to 8 and 16, 32 over up to 16 (the 16-row ones read wide_cur, the 32-row one deep_cur)
    foreach(_nr 8:8 16:8 16:16 32:16)
      string(REPLACE ":" ";" _nr ${_nr})
      list(GET _nr 0 MM)
      list(GET _nr 1 R)
      if(MM EQUAL 32)
        set(_ac ${_dc})
      elseif(MM EQUAL 16)
        set(_ac ${_wc})
      else()
        set(_ac ${CTRL_DEFINES})
      endif()
      _q4p_add(attn_prep_M${MM}_Q12KV1_RUNS${R} SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R})
      _q4p_add(attn_prep_M${MM}_Q12KV1_MR_RUNS${R} SOURCE ${ATTN_CL}
               DEFINES ${ATTN_DEFINES} M=${MM} FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R} ${MROPE_DECODE_DEFINES})
      _q4p_add(q4_qsa_attn_M${MM}_T32_Q12KV1_RUNS${R} SOURCE ${Q4_CL}/q4_qsa_attn.cl
               DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 RUNS=${R})
      _q4p_add(q4_qsa_M${MM}_T512_W1024_I4H_RUNS${R} SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=${R})
      _q4p_add(q4_qsa_M${MM}_T512_W1024_MR_I4H_RUNS${R} SOURCE ${Q4_CL}/q4_qsa.cl
               DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 RUNS=${R}
                       ${MROPE_DECODE_DEFINES})
      if(B70_KV8)
        _q4p_add(attn_prep_M${MM}_Q12KV1_KV8_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R})
        _q4p_add(attn_prep_M${MM}_Q12KV1_MR_KV8_RUNS${R} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES ${_kv8d} M=${MM} QKV_S=2 FA_Q_HEADS=12 FA_KV_HEADS=1 RUNS=${R} ${MROPE_DECODE_DEFINES})
        _q4p_add(q4_qsa_attn_M${MM}_T32_Q12KV1_KV8_RUNS${R} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                 DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=12 Q4_KV_HEADS=1 KV8=1 RUNS=${R})
      endif()
    endforeach()
  endif()
  # the prompt pass: the indexer at every chunk width, the writers, the dense flash and the sparse rows' flash
  foreach(MM 2048 4096 8192 16384)
    _q4p_add(q4_qsa_M${MM}_T512_W256_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1)
    _q4p_add(q4_qsa_M${MM}_T512_W256_MR_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
             DEFINES ${CTRL_DEFINES} M=${MM} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                     IDX_LD=768 ${MROPE_ROWS_DEFINES})
  endforeach()
  set(_tags Q24KV2)
  if(B70_TP)
    list(APPEND _tags Q12KV1)
  endif()
  foreach(TAG ${_tags})
    if(TAG STREQUAL "Q24KV2")
      set(_fa FA_Q_HEADS=24 FA_KV_HEADS=2)
      set(_q4 "")
    else()
      set(_fa FA_Q_HEADS=12 FA_KV_HEADS=1)
      set(_q4 Q4_Q_HEADS=12 Q4_KV_HEADS=1)
    endif()
    _q4p_add(pf_attn_prep_q16_${TAG} SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
             DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa})
    _q4p_add(pf_attn_prep_q16_${TAG}_MR SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
             DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa} ${MROPE_ROWS_DEFINES})
    _q4p_add(pf_flash_attn_${TAG} SOURCE ${Q4_PF_REUSE}/pf_flash_attn.cl
             DEFINES KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    _q4p_add(q4_pf_sparse_attn_${TAG} SOURCE ${Q4_CL}/q4_pf_attn.cl DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4}
             OPTIONS -cl-intel-256-GRF-per-thread)
    if(B70_KV8)
      _q4p_add(pf_attn_prep_kv8_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES ${_kv8d} PF=1 ${_fa})
      _q4p_add(pf_attn_prep_kv8_${TAG}_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} PF=1 KV8_I8S=1 ${_fa})
      _q4p_add(pf_attn_prep_kv8_${TAG}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} PF=1 ${_fa} ${MROPE_ROWS_DEFINES})
      _q4p_add(pf_attn_prep_kv8_${TAG}_MR_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} PF=1 KV8_I8S=1 ${_fa} ${MROPE_ROWS_DEFINES})
      _q4p_add(pf_flash_attn_kv8_${TAG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=6 QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
      _q4p_add(q4_pf_sparse_attn_${TAG}_KV8 SOURCE ${Q4_CL}/q4_pf_attn.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 QSA_IDX4=1 OPTIONS -cl-intel-256-GRF-per-thread)
      _q4p_add(q4_pf_sparse_attn_${TAG}_KV8_I8S SOURCE ${Q4_CL}/q4_pf_attn.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1
               OPTIONS -cl-intel-256-GRF-per-thread)
      _q4p_add(q4_pf_sparse_attn_${TAG}_KV8_I8SQ SOURCE ${Q4_CL}/q4_pf_attn.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_q4} KV8=1 KV8_I8S=1 KV8_I8S_QIN=1 QSA_IDX4=1
               OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
  endforeach()
  if(B70_MTP)   # the MTP head's prompt pass: its kv heads only (KV_ONLY)
    _q4p_add(pf_attn_prep_q16_Q24KV2_KVO SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
             DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${Q4_PF_FA} KV_ONLY=1)
    if(B70_KV8)
      _q4p_add(pf_attn_prep_kv8_Q24KV2_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
               DEFINES ${_kv8d} PF=1 ${Q4_PF_FA} KV_ONLY=1)
    endif()
  endif()
  set_property(GLOBAL PROPERTY B70_Q4EXP_POOL_KERNELS ${_q4p})
endif()
# ==== Qwen3.8-Flash-Next on the KV page pool ==== (end) ====


# ==== hidden 2048: the q4m shape set's verify rows (B70_Q4M and B70_MTP) ==== (begin) ====
# The generic kernels Qwen4-35B-A3B's verify lists bind at M = 2..4 (B70_Q4_SET_q4m, B70_Q4_SET_GEMV_q4m): q||k||v int4,
# the bf16 GEMVs (a||b, the router || shared gate, the head), the int8 head, embed_gather and attn_prep at 16 q / 2 kv;
# and at M = 1..4 the MTP head's bf16 q||k||v and attn_prep over an S = 1 qkv (QKV_S = 1); at M = 1 the head's bf16
# fc 4096 -> 2048. With B70_VERIFY_M8, the 16-row list's embed_gather and attn_prep (and its S1).
if(B70_Q4M AND B70_MTP)
  foreach(MM 2 3 4)
    add_gemv_variant(${MM} 2048 9216 2 0)           # q||k||v int4  S2 L0
    add_gemv_bf16_variant(${MM} 2048 128 16 16)     # a||b
    add_gemv_bf16_variant(${MM} 2048 272 16 16)     # the router || shared gate
    add_gemv_bf16_variant(${MM} 2048 248320 64 1)   # lm_head (bf16)
    add_gemv_i8w_variant(${MM} 2048 248320)         # lm_head (int8)
    add_ocloc_kernel(embed_gather_M${MM}_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2048 VOCAB=248320)
    add_ocloc_kernel(attn_prep_M${MM}_Q16KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${Q4M_FA_HEADS})
  endforeach()
  foreach(MM 1 2 3 4)
    add_gemv_bf16_variant(${MM} 2048 9216 64 1)     # q||k||v
    add_ocloc_kernel(attn_prep_M${MM}_Q16KV2_S1 SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS})
  endforeach()
  add_gemv_bf16_variant(1 4096 2048 64 1)           # fc
  if(B70_VERIFY_M8)
    add_ocloc_kernel(embed_gather_M16_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                     DEFINES ${WIDE_CTRL_DEFINES} M=16 HIDDEN=2048 VOCAB=248320)
    add_ocloc_kernel(attn_prep_M16_Q16KV2 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 ${Q4M_FA_HEADS})
    add_ocloc_kernel(attn_prep_M16_Q16KV2_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=16 QKV_S=1 ${Q4M_FA_HEADS})
  endif()
endif()
# ==== hidden 2048: the q4m shape set's verify rows ==== (end) ====

# ==== rows of different sequences (the batched engine) ==== (begin) ====
# runtime::build_rows (capture.cc) binds them for runtime::Engine's sequence slots; tools/probe/probe_batch_step too.
#   gdn_step_rows_M<M>                  gdn_step.cl BATCH_ROWS: per row its position, slot (conv ring) and GDN state
#                                       indices (src at a slot's first row, dst after every row); the strides of one
#                                       whole-model state and one whole-model ring baked (48 GDN layers)
#   attn_prep_M<M>[_S1][_KV8]_ROWS      attn.cl / kv8.cl's writer: RoPE at the row's position, K / V at its slot's
#                                       KV base + position (_S1: the MTP head's bf16 q||k||v, QKV_S 1)
#   attn_v2_M<M>_T32[_KV8]_ROWS         attention v2 / its kv8 twin: groups = a slot's rows at one stride, each over
#                                       its own slot's keys
# at M = 1..8 (the 8-row budget). Every other
# binary a row list binds is B70_MTP's (M = 1..4) or B70_VERIFY_M8's (M = 5..8).
# BROW_DEFINES is the row table's word layout (runtime::BatchRow, kernels::batch_row - the host mirror).
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(BROW_DEFINES BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SRC=2 BROW_DST=3 BROW_SLOT=4)
  # One whole-model GDN state (gdn_layers x 48 x 128 x 128 floats) and conv ring (gdn_layers x 32 x 10240 ushorts).
  set(BR_GDN_QWEN SPEC_SLOT_STRIDE=37748736 RING_SLOT_STRIDE=15728640)
  foreach(MM 1 2 3 4 5 6 7 8)
    add_ocloc_kernel(gdn_step_rows_M${MM} SOURCE ${GDN_CL} DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} M=${MM})
    add_ocloc_kernel(attn_prep_M${MM}_ROWS SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM})
    add_ocloc_kernel(attn_prep_M${MM}_S1_ROWS SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1)
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2})
    add_ocloc_kernel(attn_prep_M${MM}_KV8_ROWS SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2)
    add_ocloc_kernel(attn_prep_M${MM}_S1_KV8_ROWS SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1)
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8_ROWS SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT})
  endforeach()
  # the row lists' delta-net step in the DEFERRED form (gdn_step.cl, BATCH_ROWS with DEFERRED) - each
  # run replays its sequence's committed rows and writes no per-row state. BROW_PEND: the row word with the sequence's
  # pending count and parity; PEND_SEQ: one sequence's pending rows, two parities (EngineSizes::gdn_pend / sequences).
  # GDN_COLS 128: a work-item a state column, grid (48, 1), the 256-register file its 128 k-rows need (the one-sequence
  # verify lists' build, kernels::gdn_defer_cols); _C64 the 64-column build (grid (48, 2)) and _BAND the band-tree
  # build, bitwise the same (gdn_step_slots_test rows)
  foreach(MM 2 3 4 5 6 7 8)
    add_ocloc_kernel(gdn_step_rows_defer_M${MM} SOURCE ${GDN_CL}
                     DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=51511296 PEND_SEQ=103022592 M=${MM} GDN_COLS=128
                     OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  add_ocloc_kernel(gdn_step_rows_defer_M8_C64 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(gdn_step_rows_defer_M8_BAND SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8)
  # the 16- and 32-row lists' delta-net step - the M 8 build over chunks of whole runs (WIDE_ROWS:
  # the list's rows at most; grid dimension 2 the chunk, a run a work-group).
  add_ocloc_kernel(gdn_step_rows_defer_M8_W32 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1 GDN_COLS=128
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(gdn_step_rows_defer_M8_W32_C64 SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # its gdn_rows_prep launch's binary (kernels::gdn_rows_prep_variant: the 256 registers slowed it) and the band twin
  add_ocloc_kernel(gdn_step_rows_defer_M8_W32_PREP SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1)
  add_ocloc_kernel(gdn_step_rows_defer_M8_W32_BAND SOURCE ${GDN_CL}
                   DEFINES ${GDN_DEFINES} ${BROW_DEFINES} ${BR_GDN_QWEN} BROW_PEND=5 DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=51511296 PEND_SEQ=103022592 M=8 WIDE_ROWS=32 GDN_PREP=1)
  # the MTP head's draft at M = 2..4 rows of different slots (runtime::build_draft_rows - every other binary
  # it binds is the verify lists' or the rows' above): the head's o, gate||up and down at M rows (bf16, the {64, 1}
  # tiling of their M = 1 twins) and the post-attention fold over o's S = 1 output.
  foreach(MM 2 3 4)
    add_gemv_bf16_variant(${MM} 6144 5120 64 1)
    add_gemv_bf16_variant(${MM} 5120 34816 64 1)
    add_gemv_bf16_variant(${MM} 17408 5120 64 1)
    add_prep_res_fold(${MM} 5120 1 20)
  endforeach()
endif()
# ==== rows of different sequences (the batched engine) ==== (end) ====

# ==== the slots' KV in pages ==== (begin) ====
# An engine with sequence slots holds every
# slot's full-attention KV in pages of KV_PAGE positions behind a page table (runtime/buffer_sizes.h, SlotDims), and its
# lists - every slot's, slot 0's too, and the row lists - bind these paged twins of the binaries that read or write the
# KV: the name `_PG<page>` after the unpaged one's (kernels::kv_paged), -DKV_PAGED=<page>, and the table as a last
# argument; a one-slot engine binds none of these. The prefill twins are in
# prefill/CMakeLists.txt.
#   attn_prep_M<M>[_S1][_KV8]_PG<page>          the per-slot lists' writers (M = 1..4: plain, verify, the head's)
#   attn_v2_M<M>_T32[_KV8]_PG<page>             their decode attention (and the head's draft attention)
#   attn_prep_M<M>[_S1][_KV8]_ROWS_PG<page>     the row lists' (M = 2..8)
#   attn_v2_M<M>_T32[_KV8]_ROWS_PG<page>
#   attn_verify_dpas_M<M>_T32[_KV8]_PG<page>    the verify lists' DPAS attention (M = 2..4, VDPAS_LEVERS_PAIR)
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(PG _PG${KV_PAGE})
  # M = 1..4; slot 0 beside the DFlash drafter verifies at M = 5..8 too (its tap verify lists).
  foreach(MM 1 2 3 4 5 6 7 8)
    add_ocloc_kernel(attn_prep_M${MM}${PG} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_S1${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_KV8${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_S1_KV8${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8${PG} SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} KV_PAGED=${KV_PAGE})
  endforeach()
  foreach(MM 2 3 4 5 6 7 8)
    add_ocloc_kernel(attn_prep_M${MM}_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_S1_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2}
                             KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_S1_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_v2_M${MM}_T${ATTN_V2_TGT}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} KV_PAGED=${KV_PAGE})
  endforeach()
  # the 16- and 32-row lists' KV writers, main and head (their attention runs the 8-row builds above
  # on groups of 8 rows; every other per-row build is the one-sequence 16- / 32-row lists')
  foreach(MM 16 32)
    add_ocloc_kernel(attn_prep_M${MM}_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_S1_ROWS${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_S1_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=1 KV_PAGED=${KV_PAGE})
  endforeach()
  # their attention - attn_verify_dpas at the one-sequence M 8 lines' levers (SOLO), a run of up to 8 rows a work-group (BATCH_ROWS, grid dimension 2), the partials of attn_v2's 8-row groups
  # (ROWS_W: the widest list) for their reduce (attn_v2_M8_T32[_KV8]_ROWS_PG<page> above)
  if(B70_VERIFY_DPAS)
    foreach(KV8 0 1)
      set(_kv "")
      if(KV8)
        set(_kv _KV8)
      endif()
      # at the pool's key blocks a run (runtime::Engine::kRowsAttnBlocks = kPoolAttnBlocks, 8: every list of the
      # pool at one count, so a row's bits do not depend on its list), their reduce the v2 row build at the same
      # blocks below
      add_ocloc_kernel(attn_verify_dpas_M8_T${POOL_ATTN_TGT}${_kv}_ROWS${PG} SOURCE ${VDPAS_CL}
                       DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO}
                               PVX=${_vdpas_pvx_8} KV8=${KV8}
                               KV_PAGED=${KV_PAGE} ROWS_W=32
                       OPTIONS ${VDPAS_OPTIONS})
    endforeach()
    add_ocloc_kernel(attn_v2_M8_T${POOL_ATTN_TGT}_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2}
                             KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_v2_M8_T${POOL_ATTN_TGT}_KV8_ROWS${PG} SOURCE ${KV8_CL}
                     DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=8 TGT=${POOL_ATTN_TGT} KV_PAGED=${KV_PAGE})
  endif()
  # a slot's own lists in the pool (runtime/verify_attn.h, pool_attn): attn_verify_dpas at the pool's key blocks at
  # M = 1..7 and its reduce, both KV forms, paged (M = 8: the one-sequence 8-row lines'
  # attn_verify_dpas_M8_T8[_KV8]_PG<page>). The levers move who computes a value, not the value: M = 1 the plain split
  # (no row-block pair at one row), 2..4 PAIR, 5..7 SOLO, as the one-sequence lines.
  if(B70_VERIFY_DPAS)
    foreach(MM 1 2 3 4 5 6 7)
      if(MM EQUAL 1)
        set(_pl_lv KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
      elseif(MM LESS_EQUAL 4)
        set(_pl_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_pl_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        add_ocloc_kernel(attn_verify_dpas_M${MM}_T${POOL_ATTN_TGT}${_kv}${PG} SOURCE ${VDPAS_CL}
                         DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} ${_pl_lv} KV8=${KV8} KV_PAGED=${KV_PAGE}
                         OPTIONS ${VDPAS_OPTIONS})
      endforeach()
      add_ocloc_kernel(attn_v2_M${MM}_T${POOL_ATTN_TGT}${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                       DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} KV_PAGED=${KV_PAGE})
      add_ocloc_kernel(attn_v2_M${MM}_T${POOL_ATTN_TGT}_KV8${PG} SOURCE ${KV8_CL}
                       DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${POOL_ATTN_TGT} KV_PAGED=${KV_PAGE})
    endforeach()
  endif()
endif()
# ==== the slots' KV in pages ==== (end; the DPAS twins follow block) ====

# ==== tensor parallel sequence slots (`--parallel tp --max-num-seqs`, Qwen3.8) ==== (begin) ====
# At a tp card's shapes (model::tp_card_desc: FA 12 q / 2 kv heads, GDN 8 k / 24 v heads over
# conv 5120), each the command line of its unpaged tp twin (the tp blocks above) or of its one-card row twin (the row
# block) plus KV_PAGED and the card's shape defines; no source is copied, and a one-sequence tp engine binds none of
# these. What a slot's lists and the row lists bind on a card (runtime::tp_decode_names):
#   attn_prep_M<M>_Q12KV2[_KV8]_PG2048          a slot's plain, MTP verify and tap verify lists' KV writers (M = 1..8)
#   attn_v2_M<M>_T32_Q12KV2[_KV8]_PG2048        their decode attention, and attn_verify_dpas at the tp lines' levers
#   attn_verify_dpas_M<M>_T<T>_Q12KV2[_KV8]_PG2048 (with the 8-row lists' reduce attn_v2_M8_T8 at 8 key blocks)
#   gdn_step_rows_M<M>_GK8V24                   the row lists' delta-net step (M = 2..8): BR_GDN_TP's strides are one
#                                               whole-model state of the card (48 x 24 x 128 x 128 floats) and ring
#                                               (48 x 32 x 5120 ushorts)
#   attn_prep_M<M>_Q12KV2[_KV8]_ROWS_PG2048     the row lists' KV writers and attention (M = 2..8)
#   attn_v2_M<M>_T32_Q12KV2[_KV8]_ROWS_PG2048
# The MTP head is whole on each card at one card's shapes: its paged and row binaries are the one-card blocks above.
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(BR_GDN_TP SPEC_SLOT_STRIDE=18874368 RING_SLOT_STRIDE=7864320)
  foreach(MM 1 2 3 4 5 6 7 8)
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2${PG} SOURCE ${ATTN_CL}
                DEFINES ${ATTN_DEFINES} M=${MM} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
  endforeach()
  if(B70_VERIFY_DPAS)
    foreach(MM 2 3 4 5 6 7)   # 8 rows bind 8 key blocks (below)
      if(MM LESS_EQUAL 4)
        set(_tpg_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_tpg_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        b70_variant(tp NAME attn_verify_dpas_M${MM}_T${ATTN_V2_TGT}_Q12KV2${_kv}${PG} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} ${_tpg_lv} KV8=${KV8} ${TP_FA_HEADS}
                            KV_PAGED=${KV_PAGE}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endforeach()
    b70_variant(tp NAME attn_v2_M8_T8_Q12KV2${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} M=8 TGT=8 EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_v2_M8_T8_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=8 TGT=8 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    foreach(KV8 0 1)
      set(_kv "")
      if(KV8)
        set(_kv _KV8)
      endif()
      # the _SW2 twin is what the lists bind (the unpaged block's note); the plain one attn_slice_wg_test's reference
      foreach(SW "" 2)
        set(_sw "")
        set(_swd "")
        if(SW)
          set(_sw _SW${SW})
          set(_swd SLICE_WG=${SW})
        endif()
        b70_variant(tp NAME attn_verify_dpas_M8_T8_Q12KV2${_kv}${_sw}${PG} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=8 TGT=8 ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_8} KV8=${KV8} ${TP_FA_HEADS}
                            KV_PAGED=${KV_PAGE} ${_swd}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
    endforeach()
    # a slot's own lists in the pool at the card's heads (the one-card block's pool lines): M = 1..7 at the pool's key
    # blocks and their reduce, both KV forms (M = 8: the lines above)
    foreach(MM 1 2 3 4 5 6 7)
      if(MM EQUAL 1)
        set(_tpl_lv KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
      elseif(MM LESS_EQUAL 4)
        set(_tpl_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_tpl_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        b70_variant(tp NAME attn_verify_dpas_M${MM}_T${POOL_ATTN_TGT}_Q12KV2${_kv}${PG} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} ${_tpl_lv} KV8=${KV8} ${TP_FA_HEADS}
                            KV_PAGED=${KV_PAGE}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
      b70_variant(tp NAME attn_v2_M${MM}_T${POOL_ATTN_TGT}_Q12KV2${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS}
                          KV_PAGED=${KV_PAGE})
      b70_variant(tp NAME attn_v2_M${MM}_T${POOL_ATTN_TGT}_Q12KV2_KV8${PG} SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${POOL_ATTN_TGT} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    endforeach()
  endif()
  foreach(MM 2 3 4 5 6 7 8)
    b70_variant(tp NAME gdn_step_rows_M${MM}_GK8V24 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                        M=${MM})
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_ROWS${PG} SOURCE ${ATTN_CL}
                DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=${MM} TGT=${ATTN_V2_TGT} EXP2=${ATTN_V2_EXP2}
                        ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_v2_M${MM}_T${ATTN_V2_TGT}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=${MM} TGT=${ATTN_V2_TGT} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
  endforeach()
  # The 16- and 32-row lists across requests (with the MTP head), each the one-card row block's line at the card's
  # shapes:
  #   gdn_step_rows_defer_M8_W32_GK8V24   their delta-net step, deferred over chunks of whole runs (WIDE_ROWS):
  #                                       PEND_PAR one parity of the card's 48 layers' pending rows at 8 / 24 heads,
  #                                       PEND_SEQ a sequence's two parities; the 2..8-row lists' deferred builds
  #                                       beside them (gdn_step_rows_defer_M<M>_GK8V24)
  #   gdn_step_defer_M1_GK8V24            the flush of a sequence's pending rows into its state (n_active 0; built
  #                                       in the DFlash under tensor parallel block)
  #   prep_gated_head / prep_silu_mul     at 16 / 32 rows, the card's heads and MLP half (gate||up at S 8)
  #   attn_prep_M16|32_Q12KV2[_KV8]_ROWS_PG2048, and the attention on DPAS: attn_verify_dpas' row build at 8 key
  #                                       blocks a run writing the partials of 8-row groups, attn_v2's 8-row reduce
  #   tp_cross_M16|32_..._MR32_BF16       the crossings on their own landing laid out for 32 rows (TP_MROWS 32: a
  #                                       16-row list advances the counters of the rows it skips), the wire bf16
  #   tp_argmax_M16 / _M32                ids into wide_out / deep_out[0..31], values into deep_out[0..15] /
  #                                       deep_out[32..63] (the 16-row build is Flash-Next's tp line, the same command)
  # and the row draft lists at 5..8 requests: the MTP head's o, gate||up and down at 5..8 rows (bf16) and its
  # post-attention fold.
  set(_tp_pend DEFERRED=1 CTRL_PEND=30 PEND_PAR=25755648)
  foreach(MM 2 3 4 5 6 7 8)   # the 2..8-row lists beside them keep the runs' rows pending too (GDN_COLS, as one card's)
    b70_variant(tp NAME gdn_step_rows_defer_M${MM}_GK8V24 SOURCE ${GDN_CL}
                DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                        BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=${MM} GDN_COLS=64
                OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  add_ocloc_kernel(gdn_step_rows_defer_M8_GK8V24_BAND SOURCE ${GDN_CL}   # the band-tree twin (gdn_step_slots_test rows)
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                           BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8)
  b70_variant(tp NAME gdn_step_rows_defer_M8_W32_GK8V24 SOURCE ${GDN_CL}
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                      BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8 WIDE_ROWS=32 GDN_PREP=1 GDN_COLS=64
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(tp NAME gdn_step_rows_defer_M8_W32_GK8V24_PREP SOURCE ${GDN_CL}   # its gdn_rows_prep launch's
              DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                      BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8 WIDE_ROWS=32 GDN_PREP=1)
  add_ocloc_kernel(gdn_step_rows_defer_M8_W32_GK8V24_BAND SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=20480 DTBIAS_OFF=20504 ${TP_GDN_HEADS} ${BROW_DEFINES} ${BR_GDN_TP}
                           BROW_PEND=5 ${_tp_pend} PEND_SEQ=51511296 M=8 WIDE_ROWS=32 GDN_PREP=1)
  foreach(MM 16 32)
    b70_variant(tp NAME prep_gated_head_M${MM}_GK8V24 SOURCE ${PREP_CL} DEFINES M=${MM} ${TP_GDN_HEADS})
    if(MM EQUAL 32)   # the 32-row step's gate||up in the 2x8 work-group: one slice
      b70_variant(tp NAME prep_silu_mul_M32_I8704_S1 SOURCE ${PREP_CL} DEFINES M=32 INTERMEDIATE=8704 SILU_S=1)
    else()
      b70_variant(tp NAME prep_silu_mul_M${MM}_I8704 SOURCE ${PREP_CL} DEFINES M=${MM} INTERMEDIATE=8704)
    endif()
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_ROWS${PG} SOURCE ${ATTN_CL}
                DEFINES ${ATTN_DEFINES} ${BROW_DEFINES} M=${MM} ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_prep_M${MM}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${KV8_PREP_DEFINES} ${BROW_DEFINES} M=${MM} QKV_S=2 ${TP_FA_HEADS} KV_PAGED=${KV_PAGE})
    foreach(R 0 1)
      # their folded rows in bf16 on the wire (tp.cl TP_WIRE_BF16, half the bytes), a flag a chunk (TP_CHUNK_FLAG)
      b70_variant(tp NAME tp_cross_M${MM}_K5120_G20_S4_F_R${R}_MR32_BF16 SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_MROWS=32 TP_WIRE_BF16=1
                          TP_CHUNK_FLAG=1)
    endforeach()
  endforeach()
  set(_tp_am16 CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18 CTRL_OUTV=128 TP_ARGMAX=1 M=16
               VOCAB=124160)
  set(_tp_am32 CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18 CTRL_OUTV=160 TP_ARGMAX=1 M=32
               VOCAB=124160)
  foreach(MM 16 32)
    foreach(half "124160 0" "123917 124160")
      separate_arguments(half)
      list(GET half 0 _u)
      list(GET half 1 _b)
      set(_am tp_argmax_M${MM}_N124160_U${_u}_B${_b})
      if(TARGET kernel_${_am})
        b70_variant(tp NAME ${_am})
      else()
        b70_variant(tp NAME ${_am} SOURCE ${TP_CL} DEFINES ${_tp_am${MM}} VOCAB_USED=${_u} ID_BASE=${_b})
      endif()
    endforeach()
  endforeach()
  if(B70_VERIFY_DPAS)
    foreach(KV8 0 1)
      set(_kv "")
      if(KV8)
        set(_kv _KV8)
      endif()
      b70_variant(tp NAME attn_verify_dpas_M8_T${POOL_ATTN_TGT}_Q12KV2${_kv}_ROWS${PG} SOURCE ${VDPAS_CL}
                  DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} ${VDPAS_LEVERS_SOLO}
                          PVX=${_vdpas_pvx_8} KV8=${KV8}
                          ${TP_FA_HEADS}
                          KV_PAGED=${KV_PAGE} ROWS_W=32
                  OPTIONS ${VDPAS_OPTIONS})
    endforeach()
    b70_variant(tp NAME attn_v2_M8_T${POOL_ATTN_TGT}_Q12KV2_ROWS${PG} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} M=8 TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
    b70_variant(tp NAME attn_v2_M8_T${POOL_ATTN_TGT}_Q12KV2_KV8_ROWS${PG} SOURCE ${KV8_CL}
                DEFINES ${CTRL_DEFINES} ${BROW_DEFINES} KV8_DEC=1 M=8 TGT=${POOL_ATTN_TGT} ${TP_FA_HEADS}
                        KV_PAGED=${KV_PAGE})
  endif()
  foreach(MM 5 6 7 8)
    foreach(kn "6144 5120" "5120 34816" "17408 5120")
      separate_arguments(kn)
      list(GET kn 0 _k)
      list(GET kn 1 _n)
      if(NOT TARGET kernel_gemv_bf16_M${MM}_K${_k}_N${_n})
        add_gemv_bf16_variant(${MM} ${_k} ${_n} 64 1)
      endif()
      b70_variant(tp NAME gemv_bf16_M${MM}_K${_k}_N${_n})
    endforeach()
    b70_variant(tp NAME prep_res_fold_M${MM}_K5120_SP1_G20 SOURCE ${PREP_CL}
                DEFINES M=${MM} K=5120 S_PREV=1 FOLD_G=20)
  endforeach()
endif()
# ==== tensor parallel sequence slots ==== (end) ====

# ==== tensor parallel `--deterministic` (Qwen3.8) ==== (begin) ====
# What a card's lists bind under TpLink::deterministic beyond the blocks above (runtime::tp_decode_names'
# det walks), so a row's bits do not depend on the list that computes it:
#   tp_cross_M<M>_K5120_G20_S4_F_R<R>_BF16   the 1..8-row lists' crossing with the 16- and 32-row lists' wire: the folded
#                                            row rounded to bf16 on the wire and in the fold (TP_WIRE_BF16), sent by
#                                            tp_send after the plain linear (no fold-send tail)
#   prep_silu_mul_M32_I8704                  the 32-row step's SiLU after gate||up at its S 8, as every other list's
#   attn_verify_dpas_M<M>_T8_Q12KV2[_KV8]    one sequence's lists in the pool's attention form, unpaged (M = 1..7; the
#   attn_v2_M<M>_T8_Q12KV2[_KV8]             8-row line and its reduce are the 8-row verify's), each the command line of
#                                            its _PG2048 twin above without KV_PAGED
if(B70_TP AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 1 2 3 4 5 6 7 8)
    foreach(R 0 1)
      b70_variant(tp NAME tp_cross_M${MM}_K5120_G20_S4_F_R${R}_BF16 SOURCE ${TP_CL}
                  DEFINES TP_CROSS=1 M=${MM} K=5120 FOLD_G=20 S_LOC=4 FOLDED=1 RANK=${R} TP_WIRE_BF16=1)
    endforeach()
  endforeach()
  b70_variant(tp NAME prep_silu_mul_M32_I8704 SOURCE ${PREP_CL} DEFINES M=32 INTERMEDIATE=8704)
  if(B70_VERIFY_DPAS)
    foreach(MM 1 2 3 4 5 6 7)
      if(MM EQUAL 1)
        set(_tpl_lv KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
      elseif(MM LESS_EQUAL 4)
        set(_tpl_lv ${VDPAS_LEVERS_PAIR} PVX=${_vdpas_pvx_${MM}})
      else()
        set(_tpl_lv ${VDPAS_LEVERS_SOLO} PVX=${_vdpas_pvx_${MM}})
      endif()
      foreach(KV8 0 1)
        set(_kv "")
        if(KV8)
          set(_kv _KV8)
        endif()
        b70_variant(tp NAME attn_verify_dpas_M${MM}_T${POOL_ATTN_TGT}_Q12KV2${_kv} SOURCE ${VDPAS_CL}
                    DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} ${_tpl_lv} KV8=${KV8} ${TP_FA_HEADS}
                    OPTIONS ${VDPAS_OPTIONS})
      endforeach()
      b70_variant(tp NAME attn_v2_M${MM}_T${POOL_ATTN_TGT}_Q12KV2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/attn_v2.cl
                  DEFINES ${CTRL_DEFINES} M=${MM} TGT=${POOL_ATTN_TGT} EXP2=${ATTN_V2_EXP2} ${TP_FA_HEADS})
      b70_variant(tp NAME attn_v2_M${MM}_T${POOL_ATTN_TGT}_Q12KV2_KV8 SOURCE ${KV8_CL}
                  DEFINES ${CTRL_DEFINES} KV8_DEC=1 M=${MM} TGT=${POOL_ATTN_TGT} ${TP_FA_HEADS})
    endforeach()
  endif()
endif()
# ==== tensor parallel `--deterministic` ==== (end) ====

# ==== hidden 2048: the q4m shape set's 5..8-row, paged and int8 KV rows ==== (begin) ====
# The generic kernels Qwen4-35B-A3B's lists bind beyond the verify rows above: the bf16 GEMVs (a||b, the router ||
# shared gate, the head, the MTP head's q||k||v) and embed_gather at M = 5..8; the KV writers attn_prep at 16 q / 2 kv
# heads on the KV page pool (M = 1..4, plain and the head's S1: its pool names test) and over the int8 cache (kv8.cl's
# writer: one sequence's and the pool's).
if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attn_prep_M${MM}_Q16KV2${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
    add_ocloc_kernel(attn_prep_M${MM}_Q16KV2_S1${PG} SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
  endforeach()
  foreach(MM 5 6 7 8)
    add_gemv_bf16_variant(${MM} 2048 128 16 16)     # a||b
    add_gemv_bf16_variant(${MM} 2048 272 16 16)     # the router || shared gate
    add_gemv_bf16_variant(${MM} 2048 248320 64 1)   # lm_head (bf16)
    add_gemv_bf16_variant(${MM} 2048 9216 64 1)     # the MTP head's q||k||v
    add_ocloc_kernel(embed_gather_M${MM}_D2048 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                     DEFINES ${CTRL_DEFINES} M=${MM} HIDDEN=2048 VOCAB=248320)
  endforeach()
endif()
if(B70_Q4M AND B70_KV8)
  foreach(MM 1 2 3 4)
    add_ocloc_kernel(attn_prep_M${MM}_Q16KV2_KV8 SOURCE ${KV8_CL}
                     DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${Q4M_FA_HEADS})
    if(B70_MTP)
      add_ocloc_kernel(attn_prep_M${MM}_Q16KV2_S1_KV8 SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS})
    endif()
  endforeach()
  if(B70_MTP AND B70_VERIFY_M8)
    foreach(MM 1 2 3 4)
      add_ocloc_kernel(attn_prep_M${MM}_Q16KV2_KV8_PG${KV_PAGE} SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=2 ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
      add_ocloc_kernel(attn_prep_M${MM}_Q16KV2_S1_KV8_PG${KV_PAGE} SOURCE ${KV8_CL}
                       DEFINES ${KV8_PREP_DEFINES} M=${MM} QKV_S=1 ${Q4M_FA_HEADS} KV_PAGED=${KV_PAGE})
    endforeach()
  endif()
endif()
# ==== hidden 2048: the q4m shape set's 5..8-row, paged and int8 KV rows ==== (end) ====


# ==== the small-M GEMM (gemm_sm.cl) ==== (begin) ====
# Every list
# a capture builds at M >= 2 binds these in place of gemv / gemv_i8w (runtime::gemv_kind, runtime/gemv_kind.h) for
# the shapes of kernels::kSmallMTuning (src/kernels/kernels.h) - ONE row per shape, whose knobs are spelled into the
# name, so a row and a line here that disagree are a missing file at capture (gemm_sm_names_test holds the two
# together on any host). Rows: M = 2..8 (the MTP / lookup verify lists 2..4, DFlash's tap verify 2..8, rows)
# and 16 (gemm_sm_test, the probe); the q4m shape set's hidden-2048 rows at 2..8, 16, 32 and 64 and Flash-Next's
# at 2..4 and 16; the DFlash drafter's at
# its block's 8 / draft rows' 7.
set(GEMM_SM_TARGETS "")
set(GEMM_SM_NX_TARGETS "")
# add_gemm_sm_variant(M K N S L [WG] [KO] [KO_TO m] [MG] [G256] [G256_FROM m] [B2D] [CSG n] [NT n] [PF] [XA] [NX g] [XO] [SILU]
#                     [GATE 1|2]) -
# L 2 is the int8 form (gemm_sm_i8w_*), S 1 there; G256_FROM m: 256 GRF from M = m on (kSmallMTuning's g256_from); CSG,
# NT, PF, XA: kSmallMTuning's cols_sg, nt, wpf, xa2d (gemm_sm.cl COLS_SG, NT, WPF, XA2D; bitwise, in the name as
# _c<n>, _t<n>, _pf, _xa); L 3 MG past 8 rows ROWSUM (_rs); GATE (head_gate.h) the build with the head choice's extra argument. GEMM_SM_NAME: the
# build's name, set in the caller's scope. The
# source by its full path: tools/probe calls these helpers from its own directory scope.
function(add_gemm_sm_variant M K N S L)
  cmake_parse_arguments(G "WG;KO;MG;G256;B2D;TF;TP;AHEAD;PF;XA;XO;SILU" "GATE;KSL;G256_FROM;KO_TO;CSG;NT;NX" "" ${ARGN})
  if(G_G256_FROM AND M GREATER_EQUAL G_G256_FROM)
    set(G_G256 TRUE)
  endif()
  # KO_TO m: KO and B2D up to M = m alone (kSmallMTuning's ordered_to)
  if(G_KO_TO AND M GREATER G_KO_TO)
    set(G_KO FALSE)
    set(G_B2D FALSE)
  endif()
  set(defs M=${M} K=${K} N=${N} S=${S} LAYOUT=${L})
  set(tag "")
  set(opts "")
  # AHEAD (int8): I8_AHEAD 1, the next k-group's tiles read one iteration ahead - bitwise, so not in the name
  if(G_AHEAD)
    list(APPEND defs I8_AHEAD=1)
  endif()
  if(G_WG)
    list(APPEND defs SPLITK=1)
    string(APPEND tag _wg)
    # KSL n: the in-work-group split's K-slice sub-groups when not 8 (kSmallMTuning's wg_ksl), _wg<n>
    if(G_KSL AND NOT G_KSL EQUAL 8)
      list(APPEND defs WG_KSL=${G_KSL})
      string(APPEND tag ${G_KSL})
    endif()
  endif()
  # KO: the in-work-group split in the grid split's order (SPLITK 2, kSmallMTuning's ordered), _ko[<n>]
  if(G_KO)
    list(APPEND defs SPLITK=2)
    string(APPEND tag _ko)
    if(G_KSL AND NOT G_KSL EQUAL 8)
      list(APPEND defs WG_KSL=${G_KSL})
      string(APPEND tag ${G_KSL})
    endif()
  endif()
  if(G_MG)
    list(APPEND defs DEQ=1)
    string(APPEND tag _mg)
  endif()
  if(G_G256)
    set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    string(APPEND tag _g256)
  endif()
  if(G_B2D)
    list(APPEND defs BLK2D=1)
    string(APPEND tag _b2d)
  endif()
  if(G_CSG)
    list(APPEND defs COLS_SG=${G_CSG})
    string(APPEND tag _c${G_CSG})
  endif()
  if(G_NT AND NOT G_NT EQUAL 1)
    list(APPEND defs NT=${G_NT})
    string(APPEND tag _t${G_NT})
  endif()
  if(G_PF)
    list(APPEND defs WPF=1)
    string(APPEND tag _pf)
  endif()
  if(G_XA)
    list(APPEND defs XA2D=1)
    string(APPEND tag _xa)
  endif()
  # the 2-bit form past 8 rows (magic dequant): the rows' DPAS(a, ones) sums by the binary's gemm_sm_rowsum entry, read
  # by every column tile (ROWSUM, _rs; kernels::gemm_sm_rowsum)
  if(L EQUAL 3 AND G_MG AND M GREATER 8)
    list(APPEND defs ROWSUM=1)
    string(APPEND tag _rs)
  endif()
  # NX g: the residual norm's finish in the activation load over the fold's g sums of squares a row (NORM_X, _nx<g>);
  # XO: the normed x written too (NORM_X_OUT, _xo); SILU: gate||up's SiLU as the epilogue (SILU_OUT, _silu) -
  # kernels::gemm_sm_norm_x_variant, kept out of GEMM_SM_TARGETS in GEMM_SM_NX_TARGETS
  if(G_NX)
    list(APPEND defs NORM_X=1 NORM_G=${G_NX})
    string(APPEND tag _nx${G_NX})
  endif()
  if(G_XO)
    list(APPEND defs NORM_X_OUT=1)
    string(APPEND tag _xo)
  endif()
  if(G_SILU)
    list(APPEND defs SILU_OUT=1)
    string(APPEND tag _silu)
  endif()
  if(G_GATE)
    list(APPEND defs GATE=${G_GATE})
    string(APPEND tag _gate${G_GATE})
  endif()
  # on Qwen3.8 tp: the folded crossing's tp_send as the tail (TP_FOLD_SEND); not a kSmallMTuning row, so kept
  # out of GEMM_SM_TARGETS (gemm_sm_names_test) in GEMM_SM_TF_TARGETS
  if(G_TF)
    list(APPEND defs TP_FOLD_SEND=1 TP_FOLD_G=20)
    string(APPEND tag _tf)
  endif()
  # on Qwen3.8-Flash-Next tp's 16-row list: each work-group's chunk sent to the peer's 16-row landing as gemv's _TP
  # (GEMV_TP_SEND, TP_MROWS 16), _tp - a kSmallMTuning row's second build, kept out of GEMM_SM_TARGETS (the names test
  # pairs each row with its plain build)
  if(G_TP)
    list(APPEND defs GEMV_TP_SEND=1 TP_MROWS=16)
    string(APPEND tag _tp)
  endif()
  if(L EQUAL 2)
    set(name gemm_sm_i8w_M${M}_K${K}_N${N}${tag})
    i8_order_defs(${N} km)
    list(APPEND defs ${km})
    # a k-major head's 32 / 64-row builds (256 GRF) read the next k-group's tiles one iteration ahead
    if(km AND G_G256)
      list(APPEND defs I8_AHEAD=1)
    endif()
  else()
    set(name gemm_sm_M${M}_K${K}_N${N}_S${S}_L${L}${tag})
  endif()
  set(GEMM_SM_NAME ${name} PARENT_SCOPE)
  if(NOT TARGET kernel_${name})
    add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl DEFINES ${defs} ${opts})
    if(G_TF)
      set(GEMM_SM_TF_TARGETS ${GEMM_SM_TF_TARGETS} kernel_${name} PARENT_SCOPE)
    elseif(G_NX)
      set(GEMM_SM_NX_TARGETS ${GEMM_SM_NX_TARGETS} kernel_${name} PARENT_SCOPE)
    elseif(NOT G_TP)
      set(GEMM_SM_TARGETS ${GEMM_SM_TARGETS} kernel_${name} PARENT_SCOPE)
    endif()
  endif()
endfunction()
# add_gemm_sm_wide_variant(M K N S L ARM [WG] [MG] [B2D]) - gemm_sm_wide.cl past 16 rows; ARM rc32 (row chunks
# of 32, prefetch 1, 256 GRF), sw (one sub-group for every row, prefetch 2, 128 GRF), rc32u (rc32, the K walk unrolled by
# 2, the scale row by a block read) or rc32h (rc32u at 128 GRF, half the A operands at a time):
# kernels::gemm_sm_variant's name.
function(add_gemm_sm_wide_variant M K N S L ARM)
  cmake_parse_arguments(G "WG;MG;B2D;TP" "" "" ${ARGN})
  set(defs M=${M} K=${K} N=${N} S=${S} LAYOUT=${L})
  set(tag "")
  if(G_WG)
    list(APPEND defs SPLITK=1)
    string(APPEND tag _wg)
  endif()
  if(G_MG)
    list(APPEND defs DEQ=1)
    string(APPEND tag _mg)
  endif()
  if(G_B2D)
    list(APPEND defs BLK2D=1)
    string(APPEND tag _b2d)
  endif()
  set(opts "")
  if(ARM STREQUAL "rc32")
    list(APPEND defs RC=32 PF_G=1)
    set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    string(APPEND tag _rc32_pf1_g256)
  elseif(ARM STREQUAL "rc32u")
    list(APPEND defs RC=32 PF_G=1 UNR=2 SCB=1)
    set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    string(APPEND tag _rc32_u2_sb_pf1_g256)
  elseif(ARM STREQUAL "rc32h")
    list(APPEND defs RC=32 PF_G=1 UNR=2 SCB=1 AHALF=1)
    string(APPEND tag _rc32_ah_u2_sb_pf1)
  else()
    list(APPEND defs SWAP=1 PF_G=2)
    string(APPEND tag _sw_pf2)
  endif()
  # TP: the tp card's 32- or 64-row list's out_proj / o_proj with the send to the peer's landing of as many rows
  # (GEMV_TP_SEND, TP_MROWS M), _tp - kept out of GEMM_SM_TARGETS as gemm_sm's _tp builds
  if(G_TP)
    list(APPEND defs GEMV_TP_SEND=1 TP_MROWS=${M})
    string(APPEND tag _tp)
  endif()
  set(name gemm_sm_wide_M${M}_K${K}_N${N}_S${S}_L${L}${tag})
  if(NOT TARGET kernel_${name})
    add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm_wide.cl DEFINES ${defs} ${opts})
    if(NOT G_TP)
      set(GEMM_SM_TARGETS ${GEMM_SM_TARGETS} kernel_${name} PARENT_SCOPE)
    endif()
  endif()
endfunction()
# The production rows, kernels::kSmallMTuning's order: "K N S L flags...".
# (S is the OUTPUT's slices: gate||up's 2x8 work-group row compiles at S 1 - kernels::gemm_sm_out_s.)
set(GEMM_SM_QWEN38 "5120 16384 1 1 MG" "6144 5120 4 0 MG B2D" "5120 14336 2 0 MG B2D" "5120 34816 1 0 WG MG B2D"
                   "17408 5120 4 0 MG B2D" "5120 248320 1 2 WG")
macro(gemm_sm_rows ROWS MLIST)
  foreach(row IN LISTS ${ROWS})
    separate_arguments(f UNIX_COMMAND "${row}")
    foreach(MM IN LISTS ${MLIST})
      add_gemm_sm_variant(${MM} ${f})
    endforeach()
  endforeach()
endmacro()
set(GEMM_SM_M 2 3 4 5 6 7 8 16)
# Qwen3.8's rows also at M = 1: a several-request server's plain step (kernels::kSmPool)
set(GEMM_SM_M_POOL 1 ${GEMM_SM_M})
set(GEMM_SM_CONSUMERS "")
# the row of the linear after a residual norm with its finish in the activation load (kernels::gemm_sm_norm_x):
# q||k||v at one row
set(GEMM_SM_QWEN38_NX "5120 14336 2 0 MG B2D NX 20")
set(_m1 1)
if(B70_MTP)
  gemm_sm_rows(GEMM_SM_QWEN38 GEMM_SM_M_POOL)
  gemm_sm_rows(GEMM_SM_QWEN38_NX _m1)
  # gate||up's SiLU after the one-slice 2x8 work-group (kernels::gemm_sm_silu_variant): SILU_S 1 at the lists' M
  foreach(MM 2 3 4 5 6 7 8 16)
    add_ocloc_kernel(prep_silu_mul_M${MM}_S1 SOURCE ${PREP_CL} DEFINES M=${MM} SILU_S=1)
    list(APPEND GEMM_SM_CONSUMERS kernel_prep_silu_mul_M${MM}_S1)
  endforeach()
  list(APPEND GEMM_SM_CONSUMERS kernel_prep_silu_mul_M1_S1)   # built with the MTP kernels: a pool plain step after gate||up at M 1
  # The deep lists' 32 and 64 rows. The int4 rows by gemm_sm_wide (gemm_sm spills there), the shape
  # kernels::SmallMTuning's wide_32 / wide_64 names (GEMM_SM_WIDE_32 / _64: "K N S L arm flags..."); the int8 head by
  # gemm_sm_i8w at 256 GRF (its g256_from 32); gate||up's SiLU at S 1.
  if(B70_VERIFY_M8)
    set(GEMM_SM_WIDE_32 "5120 16384 1 1 rc32 MG" "6144 5120 4 0 sw MG B2D" "5120 14336 2 0 rc32 MG B2D"
                      "5120 34816 1 0 rc32 WG MG B2D" "17408 5120 4 0 rc32 MG B2D")
    set(GEMM_SM_WIDE_64 "5120 16384 1 1 rc32h MG" "6144 5120 4 0 rc32u MG B2D" "5120 14336 2 0 rc32h MG B2D"
                      "5120 34816 1 0 rc32h WG MG B2D" "17408 5120 4 0 rc32u MG B2D")
    foreach(MM 32 64)
      foreach(row IN LISTS GEMM_SM_WIDE_${MM})
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(${MM} ${f})
      endforeach()
      add_gemm_sm_variant(${MM} 5120 248320 1 2 WG G256)
      add_ocloc_kernel(prep_silu_mul_M${MM}_S1 SOURCE ${PREP_CL} DEFINES M=${MM} SILU_S=1)
      list(APPEND GEMM_SM_CONSUMERS kernel_prep_silu_mul_M${MM}_S1)
    endforeach()
  endif()
endif()
# Qwen3.8's one-card verify lists at M = 2..8 choose their head a step (head_gate.h): the full int8 head
# (GATE 1) or the 2-bit candidate pass (gemm_sm LAYOUT 3), df_candidate's top 64 a row, head_cand.cl's gather of those
# columns, the exact rescore (gemm_sm_i8w at N 512 with the full head's knobs) and its argmax (GATE 2).
if(B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  foreach(MM 2 3 4 5 6 7 8)
    add_gemm_sm_variant(${MM} 5120 248320 1 2 WG GATE 1)
    add_gemm_sm_variant(${MM} 5120 248320 1 3 MG XA GATE 2)
    add_gemm_sm_variant(${MM} 5120 512 1 2 WG GATE 2)
    add_gemm_sm_variant(${MM} 5120 512 1 2 WG)   # the table row's own build, which gemm_sm_test runs (no gate argument)
  endforeach()
  add_ocloc_kernel(df_candidate_R7_N248320_U248077_K64_gate2 SOURCE ${DF_DIR}/df_candidate.cl
                   DEFINES R=7 N=248320 USED=248077 GATE=2)
  i8_order_defs(248320 _hc_km)
  add_ocloc_kernel(head_cand_K5120_C64_NC512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head_cand.cl
                   DEFINES K=5120 C=64 NC=512 GATE=2 N=248320 ${_hc_km})
endif()
# at hidden 2048 (Qwen4-35B-A3B, the q4m shape set): the same head choice - its int8 head's own knobs (no wg), the 2-bit
# pass, the rescore at N 512 with the full head's knobs (its drafter's 8-row int8 row too); df_candidate's gate-2 build
# above is shared (the same vocabulary).
if(B70_Q4M AND B70_MTP AND B70_VERIFY_M8 AND B70_DFLASH)
  foreach(MM 2 3 4 5 6 7 8)
    add_gemm_sm_variant(${MM} 2048 248320 1 2 GATE 1)
    add_gemm_sm_variant(${MM} 2048 248320 1 3 MG XA GATE 2)
    add_gemm_sm_variant(${MM} 2048 512 1 2 GATE 2)
    add_gemm_sm_variant(${MM} 2048 248320 1 3 MG XA)   # the table rows' own builds, which gemm_sm_test runs
    add_gemm_sm_variant(${MM} 2048 512 1 2)
  endforeach()
  i8_order_defs(248320 _hc_km)
  add_ocloc_kernel(head_cand_K2048_C64_NC512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head_cand.cl
                   DEFINES K=2048 C=64 NC=512 GATE=2 N=248320 ${_hc_km})
endif()
# q4m's q||gate||k||v and int8 head at hidden 2048 (kernels::kSmallMTuning's kSmPool rows): 1..4 (1: the one-card
# plain step), with B70_VERIFY_M8 5..8 and 16; and at 32 / 64 rows q||gate||k||v by gemm_sm_wide (the arms of
# Qwen3.8's row of the same form), the head by gemm_sm_i8w at 256 GRF (g256_from 32)
set(GEMM_SM_Q4M "2048 9216 2 0 MG" "2048 248320 1 2")
if(B70_Q4M AND B70_MTP)
  set(_m_q4m 1 2 3 4)
  if(B70_VERIFY_M8)
    list(APPEND _m_q4m 5 6 7 8 16)
  endif()
  gemm_sm_rows(GEMM_SM_Q4M _m_q4m)
  if(B70_VERIFY_M8)
    set(GEMM_SM_Q4M_WIDE_32 "2048 9216 2 0 rc32 MG")
    set(GEMM_SM_Q4M_WIDE_64 "2048 9216 2 0 rc32h MG")
    foreach(MM 32 64)
      foreach(row IN LISTS GEMM_SM_Q4M_WIDE_${MM})
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(${MM} ${f})
      endforeach()
      add_gemm_sm_variant(${MM} 2048 248320 1 2 G256)
    endforeach()
  endif()
endif()
# the DFlash drafter's int8 linears at its block's M = 8 (kSmDraft8; the full int8 head is Qwen3.8's
# row, built at 7 above) - lists bind them.
set(GEMM_SM_DFLASH "5120 6144 1 2 WG" "4096 5120 1 2 WG" "5120 34816 1 2 WG" "17408 5120 1 2 WG" "25600 5120 1 2 WG"
                   "5120 2048 1 2 WG" "5120 1280 1 2 WG" "5120 256 1 2 WG")
set(GEMM_SM_DFLASH_INT4 "5120 6144 1 1 MG" "4096 5120 1 1 MG" "5120 34816 1 1 MG" "17408 5120 1 1 MG"
                      "25600 5120 1 1 MG" "5120 2048 1 1 MG" "5120 1280 1 1 MG" "5120 256 1 1 MG"
                      "5120 6144 4 1 MG CSG 2 NT 2 PF XA" "4096 5120 4 1 MG CSG 2 PF XA" "5120 34816 8 1 MG CSG 2 PF XA"
                      "17408 5120 4 1 MG CSG 2 NT 2 PF XA" "25600 5120 8 1 MG CSG 2 NT 2 PF XA" "5120 2048 8 1 MG XA"
                      "5120 1280 16 1 MG XA" "5120 256 16 1 MG XA")
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(_m8 8)
  set(_m7 7)
  gemm_sm_rows(GEMM_SM_DFLASH _m8)
  gemm_sm_rows(GEMM_SM_DFLASH_INT4 _m8)
  set(GEMM_SM_DFLASH_CANDIDATE "5120 248320 1 1 MG" "5120 248320 1 3 MG XA")   # 3: 2-bit candidates (magic)
  gemm_sm_rows(GEMM_SM_DFLASH_CANDIDATE _m7)
  # the batched pass at four blocks - the grid split-K int4 rows at 32 by gemm_sm_wide's row chunk
  # (kSmDraft8W), the 2-bit candidate head at its 31 rows at 256 GRF (kSmDraft7W, g256_from 31).
  foreach(row "5120 6144 4" "4096 5120 4" "5120 34816 8" "17408 5120 4" "25600 5120 8" "5120 2048 8" "5120 1280 16"
              "5120 256 16")
    separate_arguments(f UNIX_COMMAND "${row}")
    add_gemm_sm_wide_variant(32 ${f} 1 rc32 MG)
  endforeach()
  add_gemm_sm_variant(31 5120 248320 1 3 MG XA G256)
  # DSpine's 16-row block (kQwen38Spine): the grid split-K int4 rows at 16, the 2-bit candidate head at its 15 rows,
  # the code bridge's bf16 linears (read 5120 -> 1024, gate || predecessor_gate || prev 1024 -> 1536, write 512 -> 5120)
  set(_m16 16)
  set(_m15 15)
  set(GEMM_SM_DSPINE_INT4 "5120 6144 4 1 MG CSG 2 NT 2 PF XA" "4096 5120 4 1 MG CSG 2 PF XA"
                          "5120 34816 8 1 MG CSG 2 PF XA" "17408 5120 4 1 MG CSG 2 NT 2 PF XA"
                          "25600 5120 8 1 MG CSG 2 NT 2 PF XA" "5120 2048 8 1 MG XA")
  gemm_sm_rows(GEMM_SM_DSPINE_INT4 _m16)
  # the batched pass's 16 rows (kernels::dflash::kSeqsRowsHalf) also bind the conv and selector projections
  set(GEMM_SM_DFLASH_INT4_16 "5120 1280 16 1 MG XA" "5120 256 16 1 MG XA")
  gemm_sm_rows(GEMM_SM_DFLASH_INT4_16 _m16)
  set(GEMM_SM_DSPINE_CANDIDATE "5120 248320 1 3 MG XA")
  gemm_sm_rows(GEMM_SM_DSPINE_CANDIDATE _m15)
  add_gemv_bf16_variant(16 5120 1024 16 16)
  add_gemv_bf16_variant(16 1024 1536 16 16)
  add_gemv_bf16_variant(16 512 5120 64 1)
  # the lists bind 512 -> 5120 and 5120 -> 1024 as row groups (kernels::dflash::spine_bridge_rows: ROWG, 4 and 8 rows)
  add_ocloc_kernel(gemv_bf16_M4_K512_N5120_RGS SOURCE ${GEMV_BF16_CL} DEFINES M=4 K=512 N=5120 ROWG=1)
  add_ocloc_kernel(gemv_bf16_M8_K5120_N1024_C16_S16_RGS SOURCE ${GEMV_BF16_CL}
                   DEFINES M=8 K=5120 N=1024 COLS_PER_WG=16 KSPLIT=16 ROWG=1)
  add_gemv_variant(7 5120 248320 1 1)
  foreach(row "5120 6144 4" "4096 5120 4" "5120 34816 8" "17408 5120 4" "25600 5120 8"
              "5120 2048 8" "5120 1280 16" "5120 256 16")
    separate_arguments(parts UNIX_COMMAND "${row}")
    list(GET parts 0 K)
    list(GET parts 1 N)
    list(GET parts 2 S)
    add_gemv_variant(8 ${K} ${N} ${S} 1)
  endforeach()
  foreach(KN "5120 6144" "4096 5120" "5120 34816" "17408 5120" "25600 5120" "5120 2048" "5120 1280" "5120 256")
    separate_arguments(KN)
    add_gemv_variant(8 ${KN} 1 1)   # int4 g64 drafter, the forced-GEMV reference
  endforeach()
endif()
# Qwen3.8-Flash-Next's dense int4 projections and int8 head at its verify lists' M = 2..4, 5..8 and 16 (block
# builds the lists' gemv; its own capture binds these at M >= 2).
set(GEMM_SM_Q4EXP "2560 16384 1 0 MG G256" "2560 13312 2 0 MG" "6144 2560 8 0 MG" "2560 248320 1 2 WG")
# the qwen4_exp shape sets' rows no other model's covers (q4d's and q4m's qkv||z and out_proj / o_proj, layout 0)
set(GEMM_SM_Q4SETS "5120 16384 1 0 MG" "6144 5120 8 0 MG" "2048 12288 1 0 MG B2D G256_FROM 16" "4096 2048 8 0 MG G256")
# a tp card's rows (kernels::kSmWide16 / kSmWide16W64): Flash-Next's and q4m's, at every row count of the card's lists -
# the plain step and the verify lists at 1..4 rows, the drafter's 8-row lists, the 16-row list (and q4m's 32 below) -
# and out_proj / o_proj's build with the send (tp_wide_out_variant), so a row's bits do not depend on the list
set(GEMM_SM_Q4EXP_TP16 "2560 8192 1 0 KO KO_TO 8 MG G256_FROM 16 B2D" "2560 6656 2 0 MG G256" "3072 2560 1 0 WG MG")
set(GEMM_SM_Q4SETS_TP16 "2048 6144 1 0 KO MG G256 B2D" "2048 4608 2 0 KO MG B2D G256_FROM 16" "2048 2048 1 0 WG MG B2D")
macro(gemm_sm_tp16_rows MLIST)
  gemm_sm_rows(GEMM_SM_Q4EXP_TP16 ${MLIST})
  gemm_sm_rows(GEMM_SM_Q4SETS_TP16 ${MLIST})
  foreach(MM IN LISTS ${MLIST})   # out_proj / o_proj with the send
    add_gemm_sm_variant(${MM} 3072 2560 1 0 WG MG TP)
    add_gemm_sm_variant(${MM} 2048 2048 1 0 WG MG B2D TP)
  endforeach()
endmacro()
if(B70_Q4EXP AND B70_TP)
  set(_m1 1)   # the plain step
  gemm_sm_tp16_rows(_m1)
endif()
if(B70_Q4EXP AND B70_MTP)
  set(_m234 2 3 4)
  gemm_sm_rows(GEMM_SM_Q4EXP _m234)
  gemm_sm_rows(GEMM_SM_Q4SETS _m234)
  set(_m1 1)   # and at M = 1: the one-card plain step (kernels::kSmVerify16Pool)
  gemm_sm_rows(GEMM_SM_Q4SETS _m1)
  if(B70_TP)   # a tp card's verify lists
    gemm_sm_tp16_rows(_m234)
  endif()
  if(B70_VERIFY_M8)   # the 8-row verify lists and the 16-row one (kernels::kSmVerify16)
    set(_m5to16 5 6 7 8 16)
    gemm_sm_rows(GEMM_SM_Q4EXP _m5to16)
    gemm_sm_rows(GEMM_SM_Q4SETS _m5to16)
    if(B70_Q4M)   # q4m's one-card 32-row list: qkv||z and out_proj / o_proj by gemm_sm_wide's row chunk, as its
      # q||gate||k||v (GEMM_SM_Q4M_WIDE_32)
      foreach(row "2048 12288 1 0 rc32 MG B2D" "4096 2048 8 0 rc32 MG")
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(32 ${f})
      endforeach()
    endif()
    if(B70_TP)   # a tp card's 8-row lists and its 16-row list
      gemm_sm_tp16_rows(_m5to16)
      # and Flash-Next's and q4m's 32- and 64-row lists (kernels::kSmWide16W64): gemm_sm_wide's row chunk, o_proj /
      # out_proj with the send
      foreach(row "2048 6144 1 0 rc32 MG B2D" "2048 4608 2 0 rc32 MG B2D" "2048 2048 1 0 rc32 WG MG B2D"
                  "2048 2048 1 0 rc32 WG MG B2D TP" "2560 8192 1 0 rc32 MG B2D" "2560 6656 2 0 rc32 MG"
                  "3072 2560 1 0 rc32 WG MG" "3072 2560 1 0 rc32 WG MG TP")
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(32 ${f})
        add_gemm_sm_wide_variant(64 ${f})
      endforeach()
    endif()
  endif()
endif()
# the int8 head's vocabulary half on a qwen4_exp tp card (Flash-Next's, q4m's) at the verify lists' 2..8 and 16 rows
# (kernels::kSmallMTuning's kSmVerify16 rows)
set(GEMM_SM_Q4_TP_HEAD "2560 124160 1 2 WG" "2048 124160 1 2")
if(B70_TP)   # and at one row: the plain step (kernels::kSmVerify16Pool / kSmTpPool)
  set(_m1 1)
  gemm_sm_rows(GEMM_SM_Q4_TP_HEAD _m1)
endif()
if(B70_TP AND B70_MTP)
  gemm_sm_rows(GEMM_SM_Q4_TP_HEAD GEMM_SM_M)
  if(B70_VERIFY_M8)   # q4m's and Flash-Next's at their 32- and 64-row lists (kSmTpPoolW64 / kSmVerify16PoolW64, 256
    foreach(_m 32 64)  # GRF from 32)
      add_gemm_sm_variant(${_m} 2048 124160 1 2 G256)
      add_gemm_sm_variant(${_m} 2560 124160 1 2 WG G256)
    endforeach()
  endif()
endif()
# a tensor-parallel card's shapes (model::tp_card_desc, the folded crossing) at its verify lists' M = 2..4 -
# the one-card rows' knobs for the per-card cell of each shape (gemv's S / layout, magic dequant, the 2D read where
# the one-card cell has it); gate||up keeps gemv's grid split-K (no 2x8 work-group: its SiLU is the S 8 build).
set(GEMM_SM_TP17D "5120 8192 1 1 WG MG" "5120 7168 2 0 MG B2D" "5120 17408 8 0 MG" "3072 5120 4 0 MG B2D"
                  "8704 5120 4 0 MG B2D" "5120 124160 1 2 WG")
if(B70_TP AND B70_MTP)
  set(_m2to8 2 3 4 5 6 7 8)   # M = 5..8 for a DFlash drafter's verify rows (kSmVerify8)
  set(_m1to8 1 ${_m2to8})     # M = 1: a several-request server's plain step (kernels::kSmTpPool)
  gemm_sm_rows(GEMM_SM_TP17D _m1to8)
  # the row steps of 16 and 32 rows across requests (kernels::kSmTpRows): gemm_sm at 16, the int4 rows by gemm_sm_wide
  # at 32 (the arm of the one-card row of the same form), the head's half at 32 at 256 GRF (its g256_from 32)
  if(B70_VERIFY_M8)
    set(_m16 16)
    gemm_sm_rows(GEMM_SM_TP17D _m16)
    foreach(row "5120 8192 1 1 rc32 WG MG" "5120 7168 2 0 rc32 MG B2D" "5120 17408 8 0 rc32 MG"
                "3072 5120 4 0 sw MG B2D" "8704 5120 4 0 rc32 MG B2D" "5120 17408 1 0 rc32 WG MG")
      separate_arguments(f UNIX_COMMAND "${row}")
      add_gemm_sm_wide_variant(32 ${f})
    endforeach()
    add_gemm_sm_variant(32 5120 124160 1 2 WG G256)
  endif()
  # out_proj / o_proj and down with the folded tp_send as their tail (capture binds these on a TP card)
  set(GEMM_SM_TP17D_TF "3072 5120 4 0 MG B2D TF" "8704 5120 4 0 MG B2D TF")
  gemm_sm_rows(GEMM_SM_TP17D_TF _m1to8)
  foreach(t ${GEMM_SM_TF_TARGETS})
    string(REGEX REPLACE "^kernel_" "" n "${t}")
    b70_variant(tp NAME ${n})
  endforeach()
endif()
# the DFlash drafter's half on a TP card at its block's 8 rows, the candidate heads' half at its 7.
set(GEMM_SM_DFLASH_TP "5120 3072 1 2 WG" "2048 5120 1 2 WG" "5120 17408 1 2 WG" "8704 5120 1 2 WG" "5120 1024 1 2 WG"
                      "5120 3072 4 1 MG PF XA" "2048 5120 4 1 MG CSG 2 PF XA" "5120 17408 8 1 MG XA" "8704 5120 4 1 MG PF XA"
                      "5120 1024 8 1 MG CSG 2 PF XA")
set(GEMM_SM_DFLASH_TP_HEAD "5120 124160 1 1 MG" "5120 124160 1 3 MG XA")
if(B70_TP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(_m8 8)
  set(_m7 7)
  gemm_sm_rows(GEMM_SM_DFLASH_TP _m8)
  gemm_sm_rows(GEMM_SM_DFLASH_TP_HEAD _m7)
  # the batched pass at four blocks under tp: the int4 half rows at 32 by gemm_sm_wide's row chunk (kSmDraft8W), the
  # 2-bit candidate head's half at its 31 rows at 256 GRF (kSmDraft7W, g256_from 31)
  foreach(row "5120 3072 4" "2048 5120 4" "5120 17408 8" "8704 5120 4" "5120 1024 8")
    separate_arguments(f UNIX_COMMAND "${row}")
    add_gemm_sm_wide_variant(32 ${f} 1 rc32 MG)
  endforeach()
  add_gemm_sm_variant(31 5120 124160 1 3 MG XA G256)
  # DSpine's halves (kSmDraft8W16 / kSmDraft7W15): the int4 half rows at its block's 16, the 2-bit candidate head's
  # half at its 15 rows
  set(GEMM_SM_DSPINE_TP_INT4 "5120 3072 4 1 MG PF XA" "2048 5120 4 1 MG CSG 2 PF XA" "5120 17408 8 1 MG XA"
                             "8704 5120 4 1 MG PF XA" "5120 1024 8 1 MG CSG 2 PF XA")
  set(_m16 16)
  set(_m15 15)
  gemm_sm_rows(GEMM_SM_DSPINE_TP_INT4 _m16)
  add_gemm_sm_variant(15 5120 124160 1 3 MG XA)
endif()
# Qwen3.8-Flash-Next's and Qwen4-35B-A3B's drafter under `--parallel tp`: the 2-bit candidate pass over a card's
# vocabulary half at the 7 draft rows (hidden 2560 / 2048; the whole head's knobs)
if(B70_TP AND B70_Q4EXP AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_gemm_sm_variant(7 2560 124160 1 3 MG XA)
  if(B70_Q4M)
    add_gemm_sm_variant(7 2048 124160 1 3 MG XA)
  endif()
endif()
# tests/CMakeLists.txt reads the list (gemm_sm_names_test, gemm_sm_test).
set_property(GLOBAL PROPERTY B70_GEMM_SM_KERNELS ${GEMM_SM_TARGETS})
set_property(GLOBAL PROPERTY B70_GEMM_SM_CONSUMERS ${GEMM_SM_CONSUMERS})
set_property(GLOBAL PROPERTY B70_GEMM_SM_NX_KERNELS ${GEMM_SM_NX_TARGETS})
# ==== the small-M GEMM (gemm_sm.cl) ==== (end) ====

# ==== Kolibri DSpark: speculative decoding for Kolibri-1 ==== (begin) ====
# A name some other block already builds is skipped. Nothing is bound without
# `--spec dflash` on Kolibri-1 (runtime::kolibri::KolibriEngine::enable_spec, runtime::dflash::DSparkDrafter).
#   The verify lists (src/kernels/kolibri_kernels.h verify_variants): Kolibri's decode kernels at M = 2..8 - kol_prep.cl,
#   kol_moe.cl, embed_gather.cl, argmax.cl stage 1, prep.cl's folds, gemv.cl (int4 S2 / S4), gemv_bf16.cl (the bf16 arm,
#   the router, the bf16 head), gemv_i8w.cl (the int8 head); kol_attn.cl at M 2..4 (a verify of more rows runs it twice).
#   The drafter (src/kernels/dflash_kernels.h kDSpark, dspark_draft_variants): df_prep.cl at H 2560, Q20 / KV4, FF 6144,
#   RING 2048, VOCAB 128000; df_attn.cl CAUSAL=1 (`_C`); df_topk.cl over 128000 rows of which 127998 are tokens;
#   df_select.cl's V2 walk at RANK 256 over 128000 codebook rows (the Markov head); gemv_bf16 at M 8 for its linears and
#   the head at the 7 draft rows (gemv_i8w / gemv_bf16).
set(KOLIBRI_VERIFY OFF)
if(B70_KOLIBRI AND B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  set(KOLIBRI_VERIFY ON)
endif()
set(KDS_KOL ${CMAKE_CURRENT_SOURCE_DIR}/kolibri)
# --- the verify lists, M = 2..8 ---
foreach(M 2 3 4 5 6 7 8)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_M${M}_K2560_N7168_S2_L0)
    add_gemv_variant(${M} 2560 7168 2 0)                 # q||k||v int4
  endif()
  b70_variant(kolibri_verify NAME gemv_M${M}_K2560_N7168_S2_L0 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_M${M}_K6144_N2560_S4_L0)
    add_gemv_variant(${M} 6144 2560 4 0)                 # o_proj int4
  endif()
  b70_variant(kolibri_verify NAME gemv_M${M}_K6144_N2560_S4_L0 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_bf16_M${M}_K2560_N7168)
    add_gemv_bf16_variant(${M} 2560 7168 64 1)           # q||k||v bf16
  endif()
  b70_variant(kolibri_verify NAME gemv_bf16_M${M}_K2560_N7168 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_bf16_M${M}_K6144_N2560)
    add_gemv_bf16_variant(${M} 6144 2560 64 1)           # o_proj bf16
  endif()
  b70_variant(kolibri_verify NAME gemv_bf16_M${M}_K6144_N2560 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_bf16_M${M}_K2560_N512_C16_S16)
    add_gemv_bf16_variant(${M} 2560 512 16 16)           # the router
  endif()
  b70_variant(kolibri_verify NAME gemv_bf16_M${M}_K2560_N512_C16_S16 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_bf16_M${M}_K2560_N128000)
    add_gemv_bf16_variant(${M} 2560 128000 64 1)         # lm_head bf16
  endif()
  b70_variant(kolibri_verify NAME gemv_bf16_M${M}_K2560_N128000 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_gemv_i8w_M${M}_K2560_N128000)
    add_gemv_i8w_variant(${M} 2560 128000)               # lm_head int8
  endif()
  b70_variant(kolibri_verify NAME gemv_i8w_M${M}_K2560_N128000 BUILD_IF KOLIBRI_VERIFY)
  if(KOLIBRI_VERIFY AND NOT TARGET kernel_prep_res_fold_M${M}_K2560_SP0_G20)
    add_prep_res_fold(${M} 2560 0 20)
  endif()
  b70_variant(kolibri_verify NAME prep_res_fold_M${M}_K2560_SP0_G20 BUILD_IF KOLIBRI_VERIFY)
  foreach(SP 1 4)
    set(name prep_res_fold_M${M}_K2560_SP${SP}_G20_Z)
    set(fold_source)
    if(NOT TARGET kernel_${name})
      set(fold_source SOURCE ${PREP_CL} DEFINES M=${M} K=2560 S_PREV=${SP} FOLD_G=20 ZERO_RESID=1)
    endif()
    b70_variant(kolibri_verify ROLE fold_zero ${M} ${SP} NAME ${name} BUILD_IF KOLIBRI_VERIFY ${fold_source})
  endforeach()
  b70_variant(kolibri_verify ROLE embed ${M} NAME kol_embed_gather_M${M}_D2560_V128000 BUILD_IF KOLIBRI_VERIFY
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${CTRL_DEFINES} M=${M} HIDDEN=2560 VOCAB=128000)
  b70_variant(kolibri_verify ROLE argmax1 ${M} NAME kol_argmax_stage1_M${M}_N128000_V128000 BUILD_IF KOLIBRI_VERIFY
              SOURCE ${ARGMAX_CL}
                   DEFINES ${CTRL_DEFINES} VOCAB=128000 VOCAB_USED=128000 M=${M})
  b70_variant(kolibri_verify ROLE norm ${M} NAME kol_norm_M${M}_K2560_G20_W20 BUILD_IF KOLIBRI_VERIFY
              SOURCE ${KDS_KOL}/kol_prep.cl DEFINES M=${M} K=2560 NORM_G=20 NORM_WGS=20)
  b70_variant(kolibri_verify ROLE post_add ${M} NAME kol_post_add_M${M}_K2560_G20 BUILD_IF KOLIBRI_VERIFY
              SOURCE ${KDS_KOL}/kol_prep.cl DEFINES M=${M} K=2560 POST_G=20)
  foreach(S 1 2)
    b70_variant(kolibri_verify ROLE attn_prep ${M} ${S} 1 NAME kol_attn_prep_M${M}_N7168_S${S}_Q48KV4_R4096 BUILD_IF KOLIBRI_VERIFY
                SOURCE ${KDS_KOL}/kol_prep.cl
                     DEFINES ${CTRL_DEFINES} M=${M} QKV_N=7168 QKV_S=${S} Q_HEADS=48 KV_HEADS=4 HD=128 SLIDING=1 RING=4096)
    b70_variant(kolibri_verify ROLE attn_prep ${M} ${S} 0 NAME kol_attn_prep_M${M}_N7168_S${S}_Q48KV4_F BUILD_IF KOLIBRI_VERIFY
                SOURCE ${KDS_KOL}/kol_prep.cl
                     DEFINES ${CTRL_DEFINES} M=${M} QKV_N=7168 QKV_S=${S} Q_HEADS=48 KV_HEADS=4 HD=128 SLIDING=0 RING=0)
  endforeach()
  b70_variant(kolibri_verify ROLE moe ${M} NAME kol_moe_M${M}_E384_T6_D2560_I512_SH BUILD_IF KOLIBRI_VERIFY
              SOURCE ${KDS_KOL}/kol_moe.cl
                   DEFINES M=${M} MOE_E=384 MOE_K=6 HIDDEN=2560 INTER=512 UP_KS=4 DN_KS=2)
endforeach()
foreach(M 2 3 4)   # kol_attn.cl's own bound (M <= 4): rows 4..7 of a deeper verify are a second launch
  b70_variant(kolibri_verify ROLE attn ${M} 1 ${ATTN_V2_TGT} NAME kol_attn_M${M}_T${ATTN_V2_TGT}_Q48KV4_W513_R4096 BUILD_IF KOLIBRI_VERIFY
              SOURCE ${KDS_KOL}/kol_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${M} TGT=${ATTN_V2_TGT} Q_HEADS=48 KV_HEADS=4 WINDOW=513 RING=4096)
  b70_variant(kolibri_verify ROLE attn ${M} 0 ${ATTN_V2_TGT} NAME kol_attn_M${M}_T${ATTN_V2_TGT}_Q48KV4_F BUILD_IF KOLIBRI_VERIFY
              SOURCE ${KDS_KOL}/kol_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${M} TGT=${ATTN_V2_TGT} Q_HEADS=48 KV_HEADS=4 WINDOW=0 RING=0)
endforeach()
b70_write_variant_table(kolibri_verify kernels::kolibri kVerifyVariants B70_KOLIBRI_VERIFY_KERNELS)
set(KDS_DF ${CMAKE_CURRENT_SOURCE_DIR}/dflash)
set(KDS_DCTL DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5)
# --- the drafter ---
b70_variant(dflash ROLE prep 2560 20 8 0 NAME df_prep_M8_H2560_I6144_Q20KV4_D128_G16T2_R2048_V128000 BUILD_IF KOLIBRI_VERIFY SOURCE ${KDS_DF}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${KDS_DCTL} M=8 H=2560 WG=256 EPS=1e-06f VOCAB=128000 GROUP=16 CTAPS=2
                         INTER=6144 NH=20 NKV=4 HD=128 RING=2048)
b70_variant(dflash ROLE dspark_attn NAME df_attn_M8_Q20KV4_D128_R2048_W2048_P64_C BUILD_IF KOLIBRI_VERIFY SOURCE ${KDS_DF}/df_attn.cl
                 DEFINES ${CTRL_DEFINES} ${KDS_DCTL} M=8 NH=20 NKV=4 HD=128 RING=2048 WIN=2048 PB=64 WGA=128 CAUSAL=1)
b70_variant(dflash ROLE topk 128000 127998 NAME df_topk_R7_N128000_U127998 BUILD_IF KOLIBRI_VERIFY SOURCE ${KDS_DF}/df_topk.cl
                 DEFINES R=7 N=128000 USED=127998 TOPK=16 CH=4096 COMPACT=0)
b70_variant(dflash ROLE select 128000 0 0 8 NAME df_select_M8_K16_Q16_RK256_V128000 BUILD_IF KOLIBRI_VERIFY SOURCE ${KDS_DF}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${KDS_DCTL} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=128000)
if(KOLIBRI_VERIFY)
  foreach(KN "2560 3584" "2560 2560" "2560 12288" "6144 2560" "12800 2560")   # q||k||v, o, gate||up, down, fc
    separate_arguments(KN)
    list(GET KN 0 _k)
    list(GET KN 1 _n)
    if(NOT TARGET kernel_gemv_bf16_M8_K${_k}_N${_n})
      add_gemv_bf16_variant(8 ${_k} ${_n} 64 1)
    endif()
  endforeach()
  if(NOT TARGET kernel_gemv_bf16_M8_K2560_N1024_C16_S16)
    add_gemv_bf16_variant(8 2560 1024 16 16)               # the context's k||v rows of q||k||v
  endif()
  # The head at the 7 draft rows: M 7 is also a verify M above (built there).
endif()
# ==== Kolibri DSpark ==== (end) ====

# prep_test's two-stage norm at the MoE hiddens (test-only where no model builds them): K 2048, whose
# 20 fold work-groups run a chunk of 103 (not a multiple of the 256-lane tree), K 2560 a chunk of 128.
foreach(SP 0 4)
  if(NOT TARGET kernel_prep_res_fold_M1_K2048_SP${SP}_G20)
    add_prep_res_fold(1 2048 ${SP} 20)
  endif()
endforeach()
if(NOT TARGET kernel_prep_norm_finish_M1_K2048_G20_W20)
  add_prep_norm_finish(1 2048 20 20)
endif()
if(NOT TARGET kernel_prep_res_fold_M1_K2560_SP0_G20)
  add_prep_res_fold(1 2560 0 20)
endif()
add_prep_norm_finish(1 2560 20 20)

# ==== the M-RoPE builds of the Qwen3.8 attention writers ==== (begin) ====
# Each is the command line of its plain binary (add_mr_twin) plus -DMROPE (kernels/mrope.h) - the
# images of runtime::Engine's models (Qwen3.8-27B 24 / 4 heads, a tensor-parallel Qwen3.8 card 12 / 2).
# The name is the plain one with `_MR` after its shape suffix (kernels::attn_prep_variant's `mr`): attn_prep_M<M>[_Q<q>KV<kv>]
# _MR[_KV8][_ROWS][_PG<page>][_TREE] at every M, KV form, row build, page and draft tree those shapes have, the MTP
# head's `_S1` writers aside (the head keeps index positions). Every list the engine captures binds these in place of
# the plain ones; the 16 / 2 ones at M 1..8 and 16 are the Qwen4-35B-A3B set's too (the same command line, built here
# first).
get_property(_mr_decode DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER _mr_decode INCLUDE REGEX "^kernel_attn_prep_M[0-9]+(_Q16KV2|_Q12KV2)?(_KV8)?(_ROWS)?(_PG[0-9]+)?(_TREE)?$")
foreach(_t IN LISTS _mr_decode)
  string(REGEX REPLACE "^kernel_" "" _n "${_t}")
  string(REGEX REPLACE "^(attn_prep_M[0-9]+(_Q16KV2|_Q12KV2)?)(.*)$" "\\1_MR\\3" _mr "${_n}")
  add_mr_twin(${_n} ${_mr} 0)
endforeach()
# ==== the M-RoPE builds of the Qwen3.8 attention writers ==== (end) ====

# ==== The qwen4_exp shape sets ==== (begin) ====
# The q4_ sources' shapes are #ifndef defines whose defaults are Flash-Next's. A shape set (kernels::qwen4exp::Q4Shapes, the host half)
# builds the q4_ family binaries whose shapes differ from Flash-Next's, each name carrying the shapes it differs by
# (q4_qsa _H<idx heads>[D<dim>]; q4_hc / q4_mtp / the HC fin _D<hidden>[L<low rank>]; q4_ple / q4_pf_ple
# _D<hidden>P<heads>x<dim>; the attention _Q<q>KV<kv>; the MoE and the route are already named by their shapes); a
# binary whose shapes are Flash-Next's is the blocks' above and is not built again, and one two sets share is built
# once (q4_set_kernel). The reused binaries (gemv, gemv_bf16, the GDN chain, the attention prep, the prompt pass's
# slabs) take Qwen3.8-27B's builds at hidden 5120 and the hidden-2048 blocks' (B70_Q4M) at 2048.
# B70_Q4_SHAPES lists the sets built (kernels::qwen4exp::kShapeSets):
#   q4d   the dense Qwen4: hidden 5120, 24 / 4 heads, GDN 16 / 48, the 16 x 256 indexer, the dense MLP
#         at 17408 (Qwen3.8-27B's cells), no PLE, silu
#   q4m   Qwen4-MoE at Qwen4-35B-A3B's widths: hidden 2048, 16 / 2 heads, GDN 16 / 32, 256 experts top 8 x 512,
#         HC low rank 256, PLE 16 x 128, the 4 x 128 indexer
# Each set's GLOBAL PROPERTY B70_Q4_SET_<set> names every binary its one-card lists bind (kernels::qwen4exp
# decode / verify at M 1..4 / the 16-row list / draft / the prompt pass and its head pass at 2048, 4096 and 8192 rows / the
# int8 walk; the gemm_sm rows are the small-M block's) - tests/kernels/qwen4exp_variant_names_test.cc holds the two
# together.
# (B70_Q4_SHAPES is declared above, with the hidden-2048 blocks that build what q4m reuses.)
# Q4_SET (the caller's): the set whose list a name joins.
function(q4_set_bind NAME)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_${Q4_SET} ${NAME})
endfunction()
# a set's own binary: declared once (two sets may share it), and bound by the set
function(q4_set_kernel NAME)
  q4_set_bind(${NAME})
  get_property(_done GLOBAL PROPERTY B70_Q4_SET_KERNELS)
  if(NAME IN_LIST _done OR TARGET kernel_${NAME})
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_KERNELS ${NAME})
  add_ocloc_kernel(${NAME} ${ARGN})
endfunction()
# a MoE set's form making an operand from fp32 (runtime/prefill/fp32_operands.h; a dense set's walk makes none): bound
# by a MoE set, test-only in a dense one
function(q4_set_moe_kernel NAME)
  if(E GREATER 0)
    q4_set_kernel(${NAME} ${ARGN})
  else()
    q4_set_test_kernel(${NAME} ${ARGN})
  endif()
endfunction()
# a binary only the kernels test runs (the bf16 comparison forms): declared once, bound by no list
function(q4_set_test_kernel NAME)
  get_property(_done GLOBAL PROPERTY B70_Q4_SET_KERNELS)
  if(NAME IN_LIST _done OR TARGET kernel_${NAME})
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_KERNELS ${NAME})
  add_ocloc_kernel(${NAME} ${ARGN})
endfunction()
# The reused decode GEMVs, each once: a name some block already builds is that block's. kernels::gemv_bf16_tiling's
# rule: {64, 1} at N / 64 >= 32 columns of work-groups, else {16, 16}.
function(q4_set_bf16 MM K N)
  if(MM EQUAL 16)   # the 16-row lists bind the row groups (add_gemv_bf16_rowg); the 16-row build is the test's reference
    add_gemv_bf16_rowg(${K} ${N} _rg)
    q4_set_bind(${_rg})
    set(_bind OFF)
  else()
    set(_bind ON)
  endif()
  math(EXPR _wgs "${N} / 64")
  if(_wgs GREATER_EQUAL 32)
    if(_bind)
      q4_set_bind(gemv_bf16_M${MM}_K${K}_N${N})
    endif()
    if(NOT TARGET kernel_gemv_bf16_M${MM}_K${K}_N${N})
      set(_opt)
      if(MM EQUAL 1 AND K EQUAL 2048 AND N EQUAL 10240)   # Qwen4-35B-A3B's: the pre-RA scheduler off, bitwise
        set(_opt INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endif()
      add_gemv_bf16_variant(${MM} ${K} ${N} 64 1 ${_opt})
    endif()
  else()
    if(_bind)
      q4_set_bind(gemv_bf16_M${MM}_K${K}_N${N}_C16_S16)
    endif()
    if(NOT TARGET kernel_gemv_bf16_M${MM}_K${K}_N${N}_C16_S16)
      add_gemv_bf16_variant(${MM} ${K} ${N} 16 16)
    endif()
  endif()
endfunction()
function(q4_set_gemv MM K N S)
  gemv_ko_suffix(${MM} ${K} ${N} ${S} 0 _ko)
  q4_set_bind(gemv_M${MM}_K${K}_N${N}_S${S}_L0${_ko})
  if(NOT TARGET kernel_gemv_M${MM}_K${K}_N${N}_S${S}_L0${_ko})
    add_gemv_variant(${MM} ${K} ${N} ${S} 0)
  endif()
endfunction()
# the verify rows' gemv forms (M >= 2), bound by no production list: qwen4exp_mtp_test's gemv arm (the lists forced onto
# gemv / gemv_i8w, CaptureOptions::force_linear) compares them bitwise with the M = 1 steps - B70_Q4_SET_GEMV_<set>
function(q4_set_gemv_arm MM K N S)
  gemv_ko_suffix(${MM} ${K} ${N} ${S} 0 _ko)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_GEMV_${Q4_SET} gemv_M${MM}_K${K}_N${N}_S${S}_L0${_ko})
  if(NOT TARGET kernel_gemv_M${MM}_K${K}_N${N}_S${S}_L0${_ko})
    add_gemv_variant(${MM} ${K} ${N} ${S} 0)
  endif()
endfunction()
function(q4_set_i8w MM K)
  q4_set_bind(gemv_i8w_M${MM}_K${K}_N248320)
  if(NOT TARGET kernel_gemv_i8w_M${MM}_K${K}_N248320)
    add_gemv_i8w_variant(${MM} ${K} 248320)
  endif()
endfunction()
# kernels/shape_suffix.h: the reused sources' names are Qwen3.8-27B's at its shapes, a suffix off them
function(q4_reused_suffixes HIDDEN QH KVH GK GV)
  set(_hs "")
  if(NOT HIDDEN EQUAL 5120)
    set(_hs _D${HIDDEN})
  endif()
  set(_gs "")
  if(NOT (GK EQUAL 16 AND GV EQUAL 48))
    set(_gs _GK${GK}V${GV})
  endif()
  set(_fs "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 4))
    set(_fs _Q${QH}KV${KVH})
  endif()
  set(_hs "${_hs}" PARENT_SCOPE)
  set(_gs "${_gs}" PARENT_SCOPE)
  set(_fs "${_fs}" PARENT_SCOPE)
endfunction()

# The 16-row list's planned MoE (q4_moe_union.cl UNION_PLAN, _U_PL) at a shape set's widths: its DPAS gate||up holds
# both 8-row halves' four k16 steps and spills at 128 GRF a thread, at 256 not. Flash-Next's own blocks stay at 128:
# eight threads a vector engine matter more there than the spill.
set(Q4_PL_GRF OPTIONS -cl-intel-256-GRF-per-thread)

# The up-mix _KR forms' sub-groups over the low rank's 32-k groups (kernels::qwen4exp::up_mix_kr_ksl): one a group up
# to 16 groups, else one every two (a work-group of at most 1024: q4d's 640 has 20 groups, 10 sub-groups). Past 16
# groups each sub-group holds two groups' weights and activations (UP_NG 2): at the 16-row list 64 activation floats a
# lane where Flash-Next's build holds 32, and 89 KB of SLM against its 47 - unmeasured (spills at 128 GRF possible);
# qwen4exp_kernels_test --shapes q4d --bench-hc-rows checks it bitwise and times it.
function(q4_up_mix_kr_ksl LOW OUT)
  math(EXPR _g "${LOW} / 32")
  if(_g GREATER 16)
    math(EXPR _r "${LOW} % 64")
    if(NOT _r EQUAL 0)
      message(FATAL_ERROR "q4_up_mix_kr_ksl: a low rank past 512 is built in whole 64-k pairs of groups (LOW ${LOW})")
    endif()
    math(EXPR _g "${LOW} / 64")
  endif()
  set(${OUT} ${_g} PARENT_SCOPE)
endfunction()

# add_q4_shape_set(HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR) under Q4_SET: E 0 a dense set
# (DENSE its MLP width, DN_S down's split-K: the combine folding it), PLEH 0 no PLE layer, SILU 1 the silu output gate,
# MR 1 the target's attention and indexer preps also as M-RoPE twins (names tagged _MR, kernels::qwen4exp::mr_tag: what
# a start with a vision tower binds; the MTP head's _S1 attention prep, kv-only writer and prompt-pass indexer have
# none).
function(add_q4_shape_set HIDDEN LOW QH KVH GK GV IDXH IDXD E K INTER PLEH PLED DENSE DN_S SILU MR)
  set(ROWS 1)
  set(WIDE "")
  if(B70_MTP)
    set(ROWS 1 2 3 4)
    if(B70_VERIFY_M8)
      set(WIDE 16)
      if(E GREATER 0)   # a MoE set's 8-row lists (M 5..8: a DFlash drafter's up to 7 drafts; q4d has no drafter)
        set(WIDE 5 6 7 8 16)
      endif()
    endif()
  endif()
  set(CHUNKS 2048 4096 8192 16384)   # kernels::qwen4exp::kPfC, kPfCWide, runtime::qwen4exp::kPfCLong, kPfCMax
  set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)   # the 16-row list's Control slots
  math(EXPR _hcn "4 * ${HIDDEN}")
  math(EXPR _dr "(${LOW} + 4 + 15) / 16 * 16")   # kernels::qwen4exp::hc_down_rows
  math(EXPR _qkvz "(2 * ${GK} + ${GV}) * 128 + ${GV} * 128")
  math(EXPR _qkvg "2 * ${QH} * 256 + 2 * ${KVH} * 256")
  math(EXPR _zn "${GV} * 128")
  math(EXPR _gqa "${QH} / ${KVH}")
  math(EXPR _idx_n "(${IDXH} + 1) * ${IDXD}")
  math(EXPR _idx_ld "(${_idx_n} + 255) / 256 * 256")   # runtime::qwen4exp::pf_ld
  math(EXPR _pend "64 * (${GK} + ${GV}) * 128 * 2 + 64 * ${GV} * 2 * 4")   # kernels::gdn_pend_layer_bytes
  # the GDN small block's offsets in floats (small_layout.h): NegA after the conv rows' 4 taps
  math(EXPR _conv "(2 * ${GK} + ${GV}) * 128 * 4")
  math(EXPR _dtb "${_conv} + ${GV}")
  set(_gdn ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb})
  if(NOT (GK EQUAL 16 AND GV EQUAL 48))
    list(APPEND _gdn GDN_K_HEADS=${GK} GDN_V_HEADS=${GV})
  endif()
  q4_reused_suffixes(${HIDDEN} ${QH} ${KVH} ${GK} ${GV})
  set(_gh "")
  if(NOT (GK EQUAL 16 AND GV EQUAL 48))
    set(_gh GDN_K_HEADS=${GK} GDN_V_HEADS=${GV})
  endif()
  set(_fh "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 4))
    set(_fh FA_Q_HEADS=${QH} FA_KV_HEADS=${KVH})
  endif()
  set(_sig "")
  set(_sigd "")
  if(NOT SILU)
    set(_sig _SIG)
    set(_sigd GDN_GATE_SIGMOID=1)
  endif()
  # the family tags (kernels::qwen4exp::hc_tag / attn_tag / ple_tag / qsa_tag)
  set(_h "")
  set(_hd HIDDEN=${HIDDEN})
  if(NOT (HIDDEN EQUAL 2560 AND LOW EQUAL 320))
    set(_h _D${HIDDEN})
    if(NOT LOW EQUAL 320)
      set(_h _D${HIDDEN}L${LOW})
      list(APPEND _hd LOW=${LOW})
    endif()
  endif()
  set(_a "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 2))
    set(_a _Q${QH}KV${KVH})
  endif()
  set(_aq Q4_Q_HEADS=${QH} Q4_KV_HEADS=${KVH} GQA=${_gqa})
  set(_qt "")
  set(_qsa_defs "")
  if(NOT (IDXH EQUAL 4 AND IDXD EQUAL 128))
    set(_qt _H${IDXH})
    set(_qsa_defs IDX_HEADS=${IDXH} IDX_N=${_idx_n})
    if(NOT IDXD EQUAL 128)   # the head width, its norm offset (the QSA small block, loader::q4_qsa_small) and sqrt
      math(EXPR _kno "512 + ${IDXD}")
      if(NOT IDXD EQUAL 256)
        message(FATAL_ERROR "add_q4_shape_set: the indexer is built at 128 or 256 dims (IDX_DIM ${IDXD})")
      endif()
      list(APPEND _qsa_defs IDX_DIM=${IDXD} IDX_KNORM_OFF=${_kno} SQRT_IDX=16.0f)
      set(_qt _H${IDXH}D${IDXD})
    endif()
  endif()
  math(EXPR _ksl "${LOW} / 32 % 5")   # kernels::qwen4exp::up_mix_ksl: 5 sub-groups where they divide the k-groups, else 4
  if(_ksl EQUAL 0)
    set(_ksl 5)
  else()
    set(_ksl 4)
  endif()
  q4_up_mix_kr_ksl(${LOW} _kgs)
  math(EXPR _pld "(${_dr} + 255) / 256 * 256")   # kernels::qwen4exp::pf_hc_down_ld: the prompt pass's down pitch
  math(EXPR _rn "(${E} + 1 + 15) / 16 * 16")
  # q4_route: two experts a lane while that leaves TOP_K + 1 sub-groups for the threshold, else one (ROUTE_EPL 1: 256
  # experts top 8 - 256 lanes); the name's _L is the lanes
  if(E GREATER 0)
    math(EXPR _lanes "${E} / 2")
    math(EXPR _route_ng "${_lanes} / 16")
    set(_epl "")
    if(NOT _route_ng GREATER K)
      set(_lanes ${E})
      set(_epl ROUTE_EPL=1)
    endif()
    set(_moe E${E}_T${K}_D${HIDDEN}_I${INTER})
    # the in-work-group K splits (kernels::qwen4exp::Q4Shapes::moe_up_ks / moe_dn_ks): q4m's 2 / 1, else 4 / 2
    if(E EQUAL 256 AND HIDDEN EQUAL 2048)
      set(_md MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=2 DN_KS=1)
    else()
      set(_md MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=4 DN_KS=2)
    endif()
  endif()
  set(_p "")
  if(PLEH GREATER 0)
    set(_p _D${HIDDEN}P${PLEH}x${PLED})
    math(EXPR _hpn "${PLEH} / 2")
    math(EXPR _plee "${PLEH} * ${PLED}")
    math(EXPR _plekv "${_hcn} + ${HIDDEN}")
    set(_ple_defs HIDDEN=${HIDDEN} HEADS=${PLEH} DIM=${PLED} HEADS_PER_NGRAM=${_hpn})
  endif()

  # --- the decode rows (M 1..4: decode and the verify lists), the 8-row lists (5..8, their ids in the 8 slots of
  # CTRL_DEFINES) and the 16-row list; the 8-row lists are the 16-row list's form (the ring writes at the commit) --------
  foreach(MM IN LISTS ROWS WIDE)
    if(MM EQUAL 16)
      set(_c ${_wc})
    else()
      set(_c ${CTRL_DEFINES})
    endif()
    q4_set_bind(embed_gather_M${MM}${_hs})
    if(NOT TARGET kernel_embed_gather_M${MM}${_hs})
      add_ocloc_kernel(embed_gather_M${MM}${_hs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                       DEFINES ${_c} M=${MM} HIDDEN=${HIDDEN} VOCAB=248320)
    endif()
    # q4_hc: the combine + norm by what it folds, the int8 up-mix (one row: UP_KSL sub-groups; more: three k-groups
    # read ahead) and the down||inject / final mixer's down
    if(NOT _h STREQUAL "")
      q4_set_kernel(q4_hc_combine_norm_M${MM}_E${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_c} M=${MM} ${_hd} HC_SRC=0 HC_NORM=1)
      q4_set_kernel(q4_hc_combine_norm_M${MM}_S8${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=8 HC_NORM=1)
      q4_set_kernel(q4_hc_combine_norm_M${MM}_X${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_c} M=${MM} ${_hd} HC_SRC=3 HC_NORM=1)
      if(MM EQUAL 1 OR (E GREATER 0 AND MM LESS_EQUAL 4))   # the draft's: the head's bf16 o_proj (one slice), at M rows over several requests
        q4_set_kernel(q4_hc_combine_norm_M${MM}_S1${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      endif()
      if(E GREATER 0)
        q4_set_kernel(q4_hc_combine_norm_M${MM}_Y${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${_c} M=${MM} ${_hd} HC_SRC=2 HC_NORM=1)
        q4_set_kernel(q4_hc_combine_norm_M${MM}_Y_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=2 HC_NORM=0)
      else()   # the dense MLP's down slices, with the norm and without (the two-card hand-off)
        q4_set_kernel(q4_hc_combine_norm_M${MM}_S${DN_S}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=${DN_S} HC_NORM=1)
        q4_set_kernel(q4_hc_combine_norm_M${MM}_S${DN_S}_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} HC_SRC=1 SRC_S=${DN_S} HC_NORM=0)
        if(MM EQUAL 1)   # the draft's: the head's bf16 MLP (one slice) before the final mixer
          q4_set_bind(q4_hc_combine_norm_M1_S1${_h})
        endif()
      endif()
      if(MM EQUAL 1 OR MM EQUAL 2 OR MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)   # the sum's form before (add_hc_norm_t0)
        set(_ty OFF)
        if(E GREATER 0)
          set(_ty ON)
        endif()
        add_hc_norm_t0(${MM} ${_ty} "${_h}" ${_c} ${_hd})
      endif()
      if(MM EQUAL 1)
        set(_upf UP_KSL=${_ksl})
      else()
        set(_upf UP_PF=3)
      endif()
      # at 5..8 and 16 rows (kernels::qwen4exp::up_mix_kr) the lists bind the up-mix's _KR8_A (eight rows a work-group,
      # every k-group its own sub-groups, the down's activations) and the down's _A; the forms they replaced are
      # qwen4exp_kernels_test --bench-hc-rows's reference
      set(_ukr 0)
      if(MM GREATER_EQUAL 5 AND MM LESS_EQUAL 8)
        set(_ukr 8)
      elseif(MM EQUAL 16)   # sixteen rows a work-group; the eight-row form it replaced --bench-hc-rows's reference
        set(_ukr 16)
      endif()
      if(_ukr GREATER 0)
        q4_set_kernel(q4_hc_up_mix_M${MM}_I_Q8_B_KR${_ukr}_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=${_ukr} UP_ACT=1)
        q4_set_kernel(q4_hc_up_mix_M${MM}_Q8_B_KR${_ukr}_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=${_ukr} UP_ACT=1)
        if(MM EQUAL 16)
          q4_set_test_kernel(q4_hc_up_mix_M16_I_Q8_B_KR8_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${_c} M=16 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=8 UP_ACT=1)
          q4_set_test_kernel(q4_hc_up_mix_M16_Q8_B_KR8_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${_c} M=16 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=8 UP_ACT=1)
        endif()
        q4_set_test_kernel(q4_hc_up_mix_M${MM}_I_Q8_B${_h} SOURCE ${Q4_CL}/q4_hc.cl
                           DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 ${_upf})
        q4_set_test_kernel(q4_hc_up_mix_M${MM}_Q8_B${_h} SOURCE ${Q4_CL}/q4_hc.cl
                           DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 ${_upf})
      else()
        q4_set_kernel(q4_hc_up_mix_M${MM}_I_Q8_B${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 ${_upf})
        q4_set_kernel(q4_hc_up_mix_M${MM}_Q8_B${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${_c} M=${MM} ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 ${_upf})
      endif()
      # the rows split over work-groups (DN_MR): the lists bind kernels::qwen4exp::hc_down_i8_mr's split (_hmr: two
      # rows a work-group at 4 and 6 rows, four at 8, eight at 16; the one-group build is its reference), the other splits at
      # 4..16 rows are qwen4exp_kernels_test --bench-hc-rows's arms. The split _A builds compile with IGC's
      # pre-RA scheduler off (bitwise, faster); the unsplit _A builds at 5 and 7 rows are faster with it on.
      set(_hmr 0)
      if(MM EQUAL 4 OR MM EQUAL 6)
        set(_hmr 2)
      elseif(MM EQUAL 8)
        set(_hmr 4)
      elseif(MM EQUAL 16)
        set(_hmr 8)
      endif()
      foreach(N ${_dr} ${LOW})
        if(_hmr GREATER 0)
          q4_set_test_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32${_h} SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32)
        elseif(_ukr GREATER 0)
          q4_set_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                        DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_ACT=1)
          q4_set_test_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32${_h} SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32)
        else()
          q4_set_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32${_h} SOURCE ${Q4_CL}/q4_hc.cl
                        DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32)
        endif()
        foreach(MR 1 2 4 8)
          math(EXPR _mrr "${MM} % ${MR}")
          if(MR EQUAL _hmr AND _ukr GREATER 0)
            q4_set_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32_A_R${MR}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                          DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR} DN_ACT=1
                          INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
            q4_set_test_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32_R${MR}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                               DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
          elseif(MR EQUAL 2 AND MM EQUAL 16)   # the 16-row lists' previous split: --bench-hc-rows's reference
            q4_set_test_kernel(q4_hc_down_i8_M16_N${N}_KS32_A_R2${_h} SOURCE ${Q4_CL}/q4_hc.cl
                               DEFINES ${_c} M=16 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=2 DN_ACT=1
                               INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
            q4_set_test_kernel(q4_hc_down_i8_M16_N${N}_KS32_R2${_h} SOURCE ${Q4_CL}/q4_hc.cl
                               DEFINES ${_c} M=16 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=2)
          elseif(MR EQUAL _hmr)
            q4_set_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32_R${MR}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                          DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
          elseif(MR LESS MM AND _mrr EQUAL 0 AND MM GREATER_EQUAL 4)
            q4_set_test_kernel(q4_hc_down_i8_M${MM}_N${N}_KS32_R${MR}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                               DEFINES ${_c} M=${MM} ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=${MR})
          endif()
        endforeach()
        if(Q4_SET STREQUAL "q4m" AND MM EQUAL 8)   # the scalar chain (DN_DPAS=0): --bench-hc-dpas's reference
          q4_set_test_kernel(q4_hc_down_i8_M8_N${N}_KS32_A_R4_SC${_h} SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${_c} M=8 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=4 DN_ACT=1 DN_DPAS=0
                             INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
        elseif(Q4_SET STREQUAL "q4m" AND MM EQUAL 1)
          q4_set_test_kernel(q4_hc_down_i8_M1_N${N}_KS32_SC${_h} SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${_c} M=1 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_DPAS=0)
        endif()
      endforeach()
      q4_set_kernel(q4_mtp_M${MM}_SINGLE${_h} SOURCE ${Q4_CL}/q4_mtp.cl DEFINES ${_c} M=${MM} ${_hd} MTP_NORM_SINGLE=1)
      if(MM EQUAL 1)   # the bf16 up tiles: the kernels test's comparison form
        q4_set_test_kernel(q4_hc_up_mix_M1_I_B${_h} SOURCE ${Q4_CL}/q4_hc.cl
                           DEFINES ${_c} M=1 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_BLK=1)
        q4_set_test_kernel(q4_hc_up_mix_M1_B${_h} SOURCE ${Q4_CL}/q4_hc.cl
                           DEFINES ${_c} M=1 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_BLK=1)
      endif()
    endif()
    # the int4 dense rows at one row - gemm_sm, the small-M block's rows built at M = 1 (the plain step binds the row
    # lists' form), their gemv the gemv arm's - and the bf16 GEMVs
    if(MM EQUAL 1)
      q4_set_gemv_arm(1 ${HIDDEN} ${_qkvz} 1)   # qkv||z int4 S1 L0
      q4_set_gemv_arm(1 ${_zn} ${HIDDEN} 8)     # out_proj / o_proj int4 S8 L0
      q4_set_gemv_arm(1 ${HIDDEN} ${_qkvg} 2)   # q||gate||k||v int4 S2 L0
      q4_set_i8w(1 ${HIDDEN})               # lm_head int8 (the draft step's)
      q4_set_bf16(1 ${_zn} ${HIDDEN})       # the MTP head's o_proj
      if(DENSE GREATER 0)   # the dense MLP (Qwen3.8-27B's cells at 5120 x 17408) and the MTP head's bf16 one
        math(EXPR _gu "2 * ${DENSE}")
        set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_GEMV_${Q4_SET} gemv_M1_K${HIDDEN}_N${_gu}_S8_L0
                     gemv_M1_K${DENSE}_N${HIDDEN}_S${DN_S}_L0 prep_silu_mul_M1)
        q4_set_bf16(1 ${HIDDEN} ${_gu})
        q4_set_bf16(1 ${DENSE} ${HIDDEN})
        q4_set_bind(prep_silu_mul_M1_S1)
      endif()
    else()
      q4_set_bind(argmax_stage1_M${MM})
      if(DENSE GREATER 0)
        q4_set_bind(prep_silu_mul_M${MM}_S1)   # gate||up's one-slice gemm_sm row
      endif()
      q4_set_gemv_arm(${MM} ${HIDDEN} ${_qkvz} 1)
      q4_set_gemv_arm(${MM} ${_zn} ${HIDDEN} 8)
      if(E GREATER 0 AND MM LESS_EQUAL 4)   # a draft step over several requests runs the head's o_proj at M rows
        q4_set_bf16(${MM} ${_zn} ${HIDDEN})
      endif()
      q4_set_gemv_arm(${MM} ${HIDDEN} ${_qkvg} 2)
      set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_GEMV_${Q4_SET} gemv_i8w_M${MM}_K${HIDDEN}_N248320)
      if(NOT TARGET kernel_gemv_i8w_M${MM}_K${HIDDEN}_N248320)
        add_gemv_i8w_variant(${MM} ${HIDDEN} 248320)
      endif()
      if(DENSE GREATER 0)
        q4_set_gemv_arm(${MM} ${HIDDEN} ${_gu} 8)
        q4_set_gemv_arm(${MM} ${DENSE} ${HIDDEN} ${DN_S})
        set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_GEMV_${Q4_SET} prep_silu_mul_M${MM})
      endif()
    endif()
    if(MM EQUAL 4 OR MM EQUAL 6 OR MM EQUAL 8)   # one card's even 4..8-row lists: as row groups of two (ab_m_variant)
      add_gemv_bf16_rowg(${HIDDEN} 128 _rg)
      q4_set_bind(${_rg})
      if(NOT TARGET kernel_gemv_bf16_M${MM}_K${HIDDEN}_N128_C16_S16)   # --bench-ab-rows's form before
        add_gemv_bf16_variant(${MM} ${HIDDEN} 128 16 16)
      endif()
    else()
      q4_set_bf16(${MM} ${HIDDEN} 128)        # a||b
    endif()
    if((MM EQUAL 1 OR MM EQUAL 8) AND E GREATER 0)   # the scalar step loop BF16_XREG replaced (--bench-bf16-xreg)
      foreach(_n 128 ${_rn})
        q4_set_test_kernel(gemv_bf16_M${MM}_K${HIDDEN}_N${_n}_C16_S16_X0 SOURCE ${GEMV_BF16_CL}
                           DEFINES M=${MM} K=${HIDDEN} N=${_n} COLS_PER_WG=16 KSPLIT=16 BF16_XREG=0)
      endforeach()
    endif()
    q4_set_bf16(${MM} ${HIDDEN} ${_idx_n})    # the indexer's index_qk_proj
    q4_set_bf16(${MM} ${HIDDEN} ${_qkvg})     # the MTP head's q||gate||k||v
    q4_set_bf16(${MM} ${HIDDEN} ${HIDDEN})    # the MTP head's fc_embedding
    q4_set_bf16(${MM} ${HIDDEN} 248320)       # lm_head bf16
    if(E GREATER 0)
      q4_set_bf16(${MM} ${HIDDEN} ${_rn})     # the router + shared gate
    endif()
    if(PLEH GREATER 0)
      q4_set_bf16(${MM} ${_plee} ${_plekv})   # the PLE key || value
    endif()
    # the GDN step (Qwen3.8's / the hidden-2048 block's at M 1) and the verify lists' DEFERRED build at one layer's pending rows
    if(MM EQUAL 1)
      q4_set_bind(gdn_step_M1${_gs})
      q4_set_test_kernel(gdn_step_M1${_gs}_T0 SOURCE ${GDN_CL} DEFINES ${_gdn} M=1 GDN_ROW1=0)   # --bench-gdn-row1
      set_property(GLOBAL APPEND PROPERTY B70_GDN_ROW1_T0_KERNELS kernel_gdn_step_M1${_gs}_T0)
    endif()
    # (GDN_COLS 64: a work-item a state column, grid (heads, 2), the 256-register file its 128 k-rows need; _BAND the
    # band-tree build it replaced, for qwen4exp_kernels_test --bench-gdn-cols)
    q4_set_kernel(gdn_step_defer_M${MM}${_gs}_G1 SOURCE ${GDN_CL}
                  DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=${MM} GDN_COLS=64
                  OPTIONS -cl-intel-256-GRF-per-thread)
    if(MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)
      q4_set_test_kernel(gdn_step_defer_M${MM}${_gs}_G1_BAND SOURCE ${GDN_CL}
                         DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=${MM})
    endif()
    if((MM EQUAL 4 OR MM EQUAL 8) AND E GREATER 0)   # the list over several requests' verifies: every request's step
      # in one launch, its runs at 4 rows (M 4), or beside the drafter one or two at 8 (M 8)
      q4_set_kernel(gdn_step_defer_M${MM}${_gs}_G1_RUNS4 SOURCE ${GDN_CL}
                    DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=${MM} RUNS=4 GDN_COLS=64
                    OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 8)   # two requests at 8 rows: 128 columns a work-group (kernels::qwen4exp::gdn_runs_cols)
        q4_set_kernel(gdn_step_defer_M8${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}
                      DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=8 RUNS=4 GDN_COLS=128
                      OPTIONS -cl-intel-256-GRF-per-thread)
      else()   # --bench-gdn-runs' 128-column arm
        q4_set_test_kernel(gdn_step_defer_M4${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}
                           DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=4 RUNS=4 GDN_COLS=128
                           OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
    endif()
    q4_set_kernel(prep_gated_head_M${MM}${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=${MM} ${_sigd} ${_gh})
    # the attention prep (int4 S2 and the head's bf16 S1) and the sparse decode attention at the set's heads
    q4_set_kernel(attn_prep_M${MM}${_fs} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${_fh})
    if(MR)
      q4_set_kernel(attn_prep_M${MM}${_fs}_MR SOURCE ${ATTN_CL}
                    DEFINES ${ATTN_DEFINES} M=${MM} ${_fh} ${MROPE_DECODE_DEFINES})
    endif()
    q4_set_kernel(attn_prep_M${MM}${_fs}_S1 SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} QKV_S=1 ${_fh})
    if(_a STREQUAL "")
      q4_set_bind(q4_qsa_attn_M${MM}_T32)
    else()
      q4_set_kernel(q4_qsa_attn_M${MM}_T32${_a} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                    DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq}
                    OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 1)   # the kernels test's --bench-qsa-tgt: the one-row attention over more slices
        foreach(_t 64 128)
          q4_set_test_kernel(q4_qsa_attn_M1_T${_t}${_a} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                             DEFINES ${_c} M=1 TGT=${_t} ${Q4_LIST_DEFINES} ${_aq})
          set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_q4_qsa_attn_M1_T${_t}${_a})
        endforeach()
      endif()
      if(MM EQUAL 1 OR MM EQUAL 2 OR MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)   # the dots on the DPAS over bf16 KV
        # (QSA_DPAS, lossy, bound by no list: --bench-qsa-dpas); the int8 KV form is the lists' (below)
        q4_set_test_kernel(q4_qsa_attn_M${MM}_T32${_a}_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} QSA_DPAS=1
                           OPTIONS -cl-intel-256-GRF-per-thread)
        set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_q4_qsa_attn_M${MM}_T32${_a}_DP)
      endif()
      if(MM LESS 5 OR MM EQUAL 8 OR MM EQUAL 16)   # the per-wave form (QSA_SYNC): the kernels test's --bench-qsa-sync reference
        q4_set_test_kernel(q4_qsa_attn_M${MM}_T32${_a}_SYNC SOURCE ${Q4_CL}/q4_qsa_attn.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} QSA_SYNC=1)
        set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_q4_qsa_attn_M${MM}_T32${_a}_SYNC)
      endif()
    endif()
    # --kv-cache int8 (a MoE set): the writers (kv8.cl, the int4 S2 and the head's S1) and the attention over the int8
    # rows (KV8=1) - Flash-Next's int8 KV block at the set's heads
    if(B70_KV8 AND E GREATER 0)
      q4_set_kernel(attn_prep_M${MM}${_fs}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                    DEFINES ${_c} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fh})
      if(MR)
        q4_set_kernel(attn_prep_M${MM}${_fs}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                      DEFINES ${_c} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fh} ${MROPE_DECODE_DEFINES})
      endif()
      q4_set_kernel(attn_prep_M${MM}${_fs}_S1_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                    DEFINES ${_c} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=1 ${_fh})
      if(_a STREQUAL "")
        q4_set_kernel(q4_qsa_attn_M${MM}_T32${_a}_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                      DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1
                      OPTIONS -cl-intel-256-GRF-per-thread)
      else()   # the lists' form over int8 KV: the dots on the bf16 DPAS (kernels::qwen4exp::qsa_kv8_dpas); the fp32
        # form the kernels test's --bench-qsa-dpas arm
        q4_set_test_kernel(q4_qsa_attn_M${MM}_T32${_a}_KV8 SOURCE ${Q4_CL}/q4_qsa_attn.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1
                           OPTIONS -cl-intel-256-GRF-per-thread)
        set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_q4_qsa_attn_M${MM}_T32${_a}_KV8)
        q4_set_kernel(q4_qsa_attn_M${MM}_T32${_a}_KV8_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                      DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1 QSA_DPAS=1
                      OPTIONS -cl-intel-256-GRF-per-thread)
        set_property(GLOBAL APPEND PROPERTY B70_QSA_DP_KERNELS kernel_q4_qsa_attn_M${MM}_T32${_a}_KV8_DP)
      endif()
      if(NOT _a STREQUAL "" AND MM EQUAL 1)   # the per-wave form, as above (several rows bind it)
        q4_set_test_kernel(q4_qsa_attn_M${MM}_T32${_a}_KV8_SYNC SOURCE ${Q4_CL}/q4_qsa_attn.cl
                           DEFINES ${_c} M=${MM} TGT=32 ${Q4_LIST_DEFINES} ${_aq} KV8=1 QSA_SYNC=1)
        set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_q4_qsa_attn_M${MM}_T32${_a}_KV8_SYNC)
      endif()
    endif()
    # the indexer: the int4 form; the 8- and 16-row lists' prefill form at the GEMV's pitch (its ring write at the commit)
    if(MM GREATER 4)
      q4_set_kernel(q4_qsa_M${MM}_T512_W1024${_qt}_PF_I4H_LD${_idx_n} SOURCE ${Q4_CL}/q4_qsa.cl
                    DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                            QSA_IDX_LD=${_idx_n} ${_qsa_defs})
      if(MR)
        q4_set_kernel(q4_qsa_M${MM}_T512_W1024${_qt}_MR_PF_I4H_LD${_idx_n} SOURCE ${Q4_CL}/q4_qsa.cl
                      DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                              QSA_IDX_LD=${_idx_n} ${_qsa_defs} ${MROPE_DECODE_DEFINES})
      endif()
      if(MM EQUAL 16)
        q4_set_bind(argmax_stage2_W16)
      endif()
    else()
      q4_set_kernel(q4_qsa_M${MM}_T512_W1024${_qt}_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                    DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 ${_qsa_defs})
      if(MR)
        q4_set_kernel(q4_qsa_M${MM}_T512_W1024${_qt}_MR_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                      DEFINES ${_c} M=${MM} TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} QSA_I4H=1 ${_qsa_defs}
                              ${MROPE_DECODE_DEFINES})
      endif()
    endif()
    # the route and the MoE block: one row q4_moe.cl (the MTP head's bf16 shared expert _SHB), more the union read
    # (q4_moe_union.cl _U), the 16-row list's with its schedule (_U_PL)
    if(E GREATER 0)
      set(_sched)
      if(E EQUAL 256)   # Qwen4-35B-A3B's route: the pre-RA scheduler off, bitwise
        set(_sched INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endif()
      q4_set_kernel(q4_route_M${MM}_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${Q4_CL}/q4_moe.cl
                    DEFINES M=${MM} ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl} ${_sched})
      q4_set_kernel(q4_route_M${MM}_E${E}_T${K}_N${_rn}_L${_lanes}_HO SOURCE ${Q4_CL}/q4_moe.cl
                    DEFINES M=${MM} ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                            ROUTE_HANDOFF=1 ROUTE_HID=${HIDDEN} ${_sched})
      if(MM LESS_EQUAL 4)   # the MTP head's bf16 shared expert: a draft step, or one over 2..4 requests (one row each)
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SHB SOURCE ${Q4_CL}/q4_moe.cl DEFINES M=${MM} ${_md} SHARED_BF16=1)
      endif()
      if(MM EQUAL 1)
        # one row: the union read with the 2..4-row lists' DPAS gate||up (kernels::qwen4exp::moe_union_one_row), so a
        # row's bits do not depend on the list; the per-row q4_moe.cl the kernels test's reference
        q4_set_kernel(q4_moe_M1_${_moe}_SH4_U SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES M=1 ${_md} SHARED_BF16=0 U_DPAS=1)
        q4_set_kernel(q4_moe_M1_${_moe}_SH4_TBL_U SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=1 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 U_DPAS=1)
        q4_set_kernel(q4_moe_M1_${_moe}_SH4_TBL_U_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=1 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 CPU_ROUTE=1 U_DPAS=1)
        q4_set_test_kernel(q4_moe_M1_${_moe}_SH4 SOURCE ${Q4_CL}/q4_moe.cl DEFINES M=1 ${_md} SHARED_BF16=0)
        q4_set_test_kernel(q4_moe_M1_${_moe}_SH4_TBL SOURCE ${Q4_CL}/q4_moe.cl
                           DEFINES M=1 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1)
        q4_set_bind(q4_expert_check)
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
            q4_set_test_kernel(q4_moe_M1_${_moe}_SH4_UK${_uk}_DK${_dk} SOURCE ${Q4_CL}/q4_moe.cl
                               DEFINES M=1 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=${_uk}
                                       DN_KS=${_dk} SHARED_BF16=0)
            set_property(GLOBAL APPEND PROPERTY B70_Q4_MOE_KS_KERNELS kernel_q4_moe_M1_${_moe}_SH4_UK${_uk}_DK${_dk})
          endforeach()
        endif()
      elseif(MM GREATER 4)
        set(_ug "")
        if(MM EQUAL 16)
          set(_ug ${Q4_PL_GRF})
        endif()
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 UNION_PLAN=1 ${_ug})
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 ${_ug})
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PL_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 CPU_ROUTE=1 ${_ug})
        # the finish with the next gated residual's combine and norm (HC_TAIL: q4_hc_tail.h)
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PL_HCT SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} ${CTRL_DEFINES} SHARED_BF16=0 UNION_PLAN=1 HC_TAIL=1)
        if(MM EQUAL 16 OR MM EQUAL 8)
          # verify_rows' (several requests' 4-row verifies in one list; at 8 rows two requests beside the drafter):
          # the schedule with each pair's gate||up the 4-row _U's DPAS (U_DPAS below)
          q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                        DEFINES M=${MM} ${_md} SHARED_BF16=0 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
          q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                        DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
          q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PLR_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                        DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1
                                CPU_ROUTE=1)
        endif()
      else()
        # the verify's 2..4 rows with the gate||up on the DPAS (U_DPAS: each row's sums whatever rows share the
        # launch, so the rows list's PL_DPAS form is each request's own verify bitwise); 5..8 rows the scalar chain
        set(_ud4 "")
        if(MM LESS_EQUAL 4)
          set(_ud4 U_DPAS=1)
        endif()
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_U SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 ${_ud4})
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 ${_ud4})
        q4_set_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                      DEFINES M=${MM} ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 CPU_ROUTE=1 ${_ud4})
      endif()
    endif()
    # the PLE gather by the table's scale dtype (+ the host-staged rows, --n-gram-location ssd); the block at one row,
    # its three-launch cut at more (q4_pf_ple at C = 4 or 16); the 16-row list's gather is the prefill form
    if(PLEH GREATER 0)
      set(_pg PLE_GATHER=1 PLE_EOS=248044 ${_ple_defs})
      if(MM GREATER 4)
        foreach(f "BF16_PF;PLE_SCALE_BF16=1 PLE_PF=1" "F32_PF;PLE_SCALE_BF16=0 PLE_PF=1"
                  "BF16_PF_ST;PLE_SCALE_BF16=1 PLE_PF=1 PLE_STAGED=1")
          list(GET f 0 _t)
          list(GET f 1 _fd)
          separate_arguments(_fd UNIX_COMMAND "${_fd}")
          q4_set_kernel(q4_ple_gather_M${MM}_${_t}${_p} SOURCE ${Q4_CL}/q4_ple.cl DEFINES ${_c} M=${MM} ${_pg} ${_fd})
        endforeach()
        q4_set_kernel(q4_pf_ple_C${MM}${_p} SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${_c} PF_C=${MM} HIDDEN=${HIDDEN})
      else()
        foreach(f "BF16;PLE_SCALE_BF16=1" "F32;PLE_SCALE_BF16=0" "BF16_ST;PLE_SCALE_BF16=1 PLE_STAGED=1")
          list(GET f 0 _t)
          list(GET f 1 _fd)
          separate_arguments(_fd UNIX_COMMAND "${_fd}")
          q4_set_kernel(q4_ple_gather_M${MM}_${_t}${_p} SOURCE ${Q4_CL}/q4_ple.cl DEFINES ${_c} M=${MM} ${_pg} ${_fd})
        endforeach()
        if(MM EQUAL 1)
          q4_set_kernel(q4_ple_block_M1${_p} SOURCE ${Q4_CL}/q4_ple.cl DEFINES ${_c} M=1 PLE_BLOCK=1 ${_ple_defs})
        else()
          q4_set_kernel(q4_pf_ple_C4${_p} SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${_c} PF_C=4 HIDDEN=${HIDDEN})
        endif()
      endif()
    endif()
  endforeach()
  # --- q4m's one-card 32-row list over five to eight requests beside the drafter (the tp card's 32-row list at one
  # card's shapes): every request's 4 rows at slot x 4, the embedding from Control::deep_cur, the per-request launches
  # over up to 8 runs (RUNS 8, src/kernels/runs_table.h; the attention's and the indexer's are the pool block's twins),
  # the MoE the rows form on the 16-row list's 8-row DPAS chunks (PL_ROWS PL_DPAS; its plan's work-group 512 past 255
  # routed pairs). Each is its 16-row list's form at 32 rows, so a row's bits do not depend on the list. The linears
  # are the small-M block's (gemm_sm_wide's row chunk, the int8 head's gemm_sm_i8w at 256 GRF), the bf16 GEMVs the
  # 16-row list's row groups, the PLE gather and block each request's own 4 rows' ------------------------------------
  if(Q4_SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
    q4_set_kernel(embed_gather_M32${_hs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                  DEFINES ${_dc} M=32 HIDDEN=${HIDDEN} VOCAB=248320)
    # the combines: the embedding, out_proj / o_proj's 8 slices, the MoE's y with the norm and (the PLE prologue)
    # without, the one over H after the PLE block
    foreach(f "E;HC_SRC=0 HC_NORM=1" "S8;HC_SRC=1 SRC_S=8 HC_NORM=1" "Y;HC_SRC=2 HC_NORM=1" "Y_NN;HC_SRC=2 HC_NORM=0"
              "X;HC_SRC=3 HC_NORM=1")
      list(GET f 0 _t)
      list(GET f 1 _fd)
      separate_arguments(_fd UNIX_COMMAND "${_fd}")
      q4_set_kernel(q4_hc_combine_norm_M32_${_t}${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=32 ${_hd} ${_fd})
    endforeach()
    # the up-mix sixteen rows a work-group and the down eight (kernels::qwen4exp::up_mix_kr, hc_down_i8_mr): the 16-row
    # forms twice and four times
    q4_set_kernel(q4_hc_up_mix_M32_I_Q8_B_KR16_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                  DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                          UP_ACT=1)
    q4_set_kernel(q4_hc_up_mix_M32_Q8_B_KR16_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                  DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                          UP_ACT=1)
    foreach(N ${_dr} ${LOW})
      q4_set_kernel(q4_hc_down_i8_M32_N${N}_KS32_A_R8${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                    INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    endforeach()
    # every request's DEFERRED GDN step in one launch, up to 8 runs of 4 rows (64 columns a work-group:
    # kernels::qwen4exp::gdn_runs_cols), and the gated head at the list's rows
    q4_set_kernel(gdn_step_defer_M4${_gs}_G1_RUNS8 SOURCE ${GDN_CL}
                  DEFINES ${_gdn} DEFERRED=1 CTRL_PEND=30 PEND_PAR=${_pend} M=4 RUNS=8 GDN_COLS=64
                  OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(prep_gated_head_M32${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=32 ${_sigd} ${_gh})
    q4_set_kernel(q4_route_M32_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${Q4_CL}/q4_moe.cl
                  DEFINES M=32 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                  INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    q4_set_kernel(q4_route_M32_E${E}_T${K}_N${_rn}_L${_lanes}_HO SOURCE ${Q4_CL}/q4_moe.cl
                  DEFINES M=32 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                          ROUTE_HANDOFF=1 ROUTE_HID=${HIDDEN}
                  INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    q4_set_kernel(q4_moe_M32_${_moe}_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                  DEFINES M=32 ${_md} SHARED_BF16=0 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
    q4_set_kernel(q4_moe_M32_${_moe}_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl
                  DEFINES M=32 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1)
    q4_set_kernel(q4_moe_M32_${_moe}_SH4_TBL_U_PLR_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                  DEFINES M=32 ${_md} SHARED_BF16=0 Q4_EXPERT_TABLE=1 UNION_PLAN=1 PL_ROWS=1 PL_DPAS=1 CPU_ROUTE=1)
    q4_set_bind(argmax_stage1_M32)
  endif()
  q4_set_bind(argmax_stage1_M1)
  q4_set_bind(argmax_stage2)
  q4_set_bind(draft_prob_N248320_U248077)
  q4_set_bf16(4 ${HIDDEN} ${HIDDEN})   # fc_hidden: a row's 4 streams at M = 4
  # the bf16 form of the indexer at one row: the kernels test's reference
  if(NOT _qt STREQUAL "")
    q4_set_test_kernel(q4_qsa_M1_T512_W1024${_qt} SOURCE ${Q4_CL}/q4_qsa.cl
                       DEFINES ${CTRL_DEFINES} M=1 TOPB=512 SEL_WG=1024 ${Q4_LIST_DEFINES} ${_qsa_defs})
    q4_set_test_kernel(q4_qsa_M2048_T512_W256${_qt}_PF SOURCE ${Q4_CL}/q4_qsa.cl
                       DEFINES ${CTRL_DEFINES} M=2048 TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4
                               ${_qsa_defs} IDX_LD=${_idx_ld})
  endif()

  # --- the prompt pass (one card, `l0` and `l0-int8`) and its head pass at the chunk widths ---------------------------
  foreach(C IN LISTS CHUNKS)
    set(_wide "")
    if(C GREATER 2048)
      set(_wide _R)
    endif()
    if(E GREATER 0)
      q4_set_kernel(q4_hc_combine_norm_M${C}_Y${_h}_MOE SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=1 HC_MOE_K=${K})
    endif()
    # the combines writing the rows' rstd for the norm folded into the GEMMs' loads (_RS; where the down takes the
    # tail form, kernels::qwen4exp::pf_hc_norm_load: a low rank of whole 256-column tiles)
    math(EXPR _lt "${LOW} % 256")
    if(NOT _lt EQUAL 0)   # the down's whole slab at 64 rows a work-group (kernels::pf_gemm_m64_variant)
      q4_set_bind(pf_gemm_T0_R_M64)
    endif()
    if(_lt EQUAL 0 AND NOT _h STREQUAL "")
      # the tail-form down and the two GEMMs over H (prefill/CMakeLists.txt)
      foreach(n pf_gemm_T0_R_M128_T2 pf_gemm_T0_R_M64_T2 pf_gemm_T0_R_M128_T2_NA${HIDDEN} pf_gemm_T0_HCFIN_R_NA${HIDDEN})
        q4_set_bind(${n})
      endforeach()
      if(E GREATER 0)
        # the fin over H also storing x's fp32 rows and their 64-column groups (fp32_operands.h)
        q4_set_bind(pf_gemm_T0_HCFIN_R_NA${HIDDEN}_F32)
        q4_set_bind(pf_gemm_T0_HCFIN_R_NA${HIDDEN}_F32_Q64)
        q4_set_kernel(q4_hc_combine_norm_M${C}_Y${_h}_MOE_RS SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=1 HC_MOE_K=${K} HC_RSTD=1)
      endif()
      foreach(f "E;HC_SRC=0" "S1;HC_SRC=1;SRC_S=1" "X;HC_SRC=3" "Y;HC_SRC=2")
        list(POP_FRONT f _tag)
        if(_tag STREQUAL "Y" AND NOT E GREATER 0)
          continue()
        endif()
        q4_set_kernel(q4_hc_combine_norm_M${C}_${_tag}${_h}_RS SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} ${f} HC_NORM=1 HC_RSTD=1)
      endforeach()
    endif()
    if(NOT _h STREQUAL "")
      q4_set_kernel(q4_hc_combine_norm_M${C}_E${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=0 HC_NORM=1)
      q4_set_kernel(q4_hc_combine_norm_M${C}_S1${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      q4_set_kernel(q4_hc_combine_norm_M${C}_X${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=3 HC_NORM=1)
      if(E GREATER 0)
        q4_set_kernel(q4_hc_combine_norm_M${C}_Y${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=1)
        q4_set_kernel(q4_hc_combine_norm_M${C}_Y_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=2 HC_NORM=0)
      else()   # the dense MLP's down slab (one slice), without the norm: the head pass's R
        q4_set_kernel(q4_hc_combine_norm_M${C}_S1_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                      DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=0)
      endif()
      if(C EQUAL 4096)   # the kernels test's --bench-hc-norm: the 256-lane twins (HC_SG 0)
        foreach(f "E;HC_SRC=0;HC_NORM=1" "S1;HC_SRC=1;SRC_S=1;HC_NORM=1" "X;HC_SRC=3;HC_NORM=1" "Y;HC_SRC=2;HC_NORM=1"
                  "Y_NN;HC_SRC=2;HC_NORM=0")
          list(POP_FRONT f _tag)
          q4_set_test_kernel(q4_hc_combine_norm_M${C}_${_tag}${_h}_W256 SOURCE ${Q4_CL}/q4_hc.cl
                             DEFINES ${CTRL_DEFINES} M=${C} ${_hd} ${f} HC_SG=0)
        endforeach()
      endif()
      # the head pass's up-mix (the _R form) and the chunk walk's on the matrix engine
      q4_set_kernel(q4_hc_up_mix_M${C}_I_D${_pld}_R4C64_Q8${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_DOWN=${_pld} UP_INJECT=1 UP_ROWS=4 UP_COLS=64 UP_I8=1)
      q4_set_kernel(q4_hc_up_gemm_M${C}_D${_pld}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_GEMM=${_pld} UP_ROW_I8=1)
      # q4_hc_up_fin also storing x's fp32 rows (FIN_F32), and each row's 64-column groups quantised from them
      # (FIN_Q64) - fp32_operands.h
      q4_set_moe_kernel(q4_hc_up_gemm_M${C}_D${_pld}${_h}_F32 SOURCE ${Q4_CL}/q4_hc.cl
                        DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_GEMM=${_pld} UP_ROW_I8=1 FIN_F32=1)
      q4_set_moe_kernel(q4_hc_up_gemm_M${C}_D${_pld}${_h}_F32_Q64 SOURCE ${Q4_CL}/q4_hc.cl
                        DEFINES ${CTRL_DEFINES} M=${C} ${_hd} UP_GEMM=${_pld} UP_ROW_I8=1 FIN_F32=1 FIN_Q64=1)
      q4_set_kernel(q4_mtp_M${C}_SINGLE_PF${_h} SOURCE ${Q4_CL}/q4_mtp.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_hd} MTP_NORM_SINGLE=1 MTP_PF=1)
    endif()
    q4_set_kernel(q4_qsa_M${C}_T512_W256${_qt}_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                  DEFINES ${CTRL_DEFINES} M=${C} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                          ${_qsa_defs} IDX_LD=${_idx_ld})
    if(MR)   # with a tower: the chunk's rotary positions in a last argument (the MTP head binds the plain one)
      q4_set_kernel(q4_qsa_M${C}_T512_W256${_qt}_MR_PF_I4H SOURCE ${Q4_CL}/q4_qsa.cl
                    DEFINES ${CTRL_DEFINES} M=${C} TOPB=512 SEL_WG=256 ${Q4_LIST_DEFINES} QSA_PF=1 SCORE_R=4 QSA_I4H=1
                            ${_qsa_defs} IDX_LD=${_idx_ld} ${MROPE_ROWS_DEFINES})
    endif()
    if(PLEH GREATER 0)
      set(_pg PLE_GATHER=1 PLE_EOS=248044 PLE_PF=1 ${_ple_defs})
      q4_set_kernel(q4_ple_gather_M${C}_BF16_PF${_p} SOURCE ${Q4_CL}/q4_ple.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_pg} PLE_SCALE_BF16=1)
      q4_set_kernel(q4_ple_gather_M${C}_F32_PF${_p} SOURCE ${Q4_CL}/q4_ple.cl
                    DEFINES ${CTRL_DEFINES} M=${C} ${_pg} PLE_SCALE_BF16=0)
      q4_set_kernel(q4_ple_gather_M${C}_BF16_PF_ST${_p} SOURCE ${Q4_CL}/q4_ple.cl   # --n-gram-location ssd
                    DEFINES ${CTRL_DEFINES} M=${C} ${_pg} PLE_SCALE_BF16=1 PLE_STAGED=1)
      q4_set_kernel(q4_pf_ple_C${C}${_p} SOURCE ${Q4_CL}/q4_pf_ple.cl DEFINES ${CTRL_DEFINES} PF_C=${C} HIDDEN=${HIDDEN})
    endif()
    # the int4 slabs of the three mixers' linears (whole 1024-column slabs; the wide chunk's block-store form) and the
    # generic chain (bound by name: prefill/CMakeLists.txt and the Flash-Next block)
    foreach(n pf_gemm_T0${_wide} pf_gemm_T0_B16${_wide} pf_gemm_T0 pf_gemm_T0_B16 pf_gemm_small_A2_B2_S4
              pf_gemm_small_A4_B2_S4 pf_gemm_q4_A4_B1_S1_L0 pf_gemm_q4_A8_B1_S2_L0)   # q4: chunks of at most 192 rows
      q4_set_bind(${n})
    endforeach()
  endforeach()
  if(NOT _h STREQUAL "")
    q4_set_kernel(q4_hc_slab_i8_N${_dr}${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} ${_hd} HC_SLAB_I8=${_dr})
    # pf_gemm with the up-mix fin in its epilogue at the set's hidden (prefill/CMakeLists.txt's pf_gemm_T0_HCFIN[_R])
    q4_set_kernel(pf_gemm_T0_HCFIN${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm.cl
                  DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 WG_M=128 OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(pf_gemm_T0_HCFIN_R${_h} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm.cl
                  DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 RASTER=1 WG_M=128 OPTIONS -cl-intel-256-GRF-per-thread)
    # the fin also storing x's fp32 rows (`_F32`), and each row's 64-column groups quantised from them (`_F32_Q64`)
    foreach(_q "_F32;FIN_F32=1" "_F32_Q64;FIN_F32=1;FIN_Q64=1")
      list(GET _q 0 _qt)
      list(REMOVE_AT _q 0)
      q4_set_moe_kernel(pf_gemm_T0_HCFIN${_h}${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm.cl
                        DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 WG_M=128 ${_q} OPTIONS -cl-intel-256-GRF-per-thread)
      q4_set_moe_kernel(pf_gemm_T0_HCFIN_R${_h}${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm.cl
                        DEFINES TRANSB=0 HC_FIN=${HIDDEN} HC_SIG=1 RASTER=1 WG_M=128 ${_q}
                        OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
  q4_set_bind(pf_embed_gather${_hs})
  q4_set_bind(pf_ab_proj${_hs})
  q4_set_bind(pf_route_slab_K${HIDDEN}_N128_P256)
  q4_set_bind(pf_gdn_conv${_gs})
  q4_set_bind(pf_gdn_intra${_gs})
  q4_set_bind(pf_gdn_conv${_gs}_AB256)
  q4_set_bind(pf_attn_prep_q16${_fs})
  if(MR)
    q4_set_kernel(pf_attn_prep_q16${_fs}_MR SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                  DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fh} ${MROPE_ROWS_DEFINES})
  endif()
  q4_set_bind(pf_attn_prep_q16${_fs}_KVO)   # the head pass: the kv heads only
  q4_set_bind(pf_flash_attn${_fs})
  q4_set_bind(pf_attn${_fs})
  q4_set_bind(pf_dequant_slab_K${HIDDEN}_N${_qkvg}_L0)
  q4_set_bind(pf_dequant_slab_K${HIDDEN}_N${_qkvg}_L0_BS)
  q4_set_bind(pf_dequant_slab_K${_zn}_N${HIDDEN}_L0)
  math(EXPR _ztail "${HIDDEN} % 1024")
  if(_ztail EQUAL 0)   # out_proj in whole slabs (Qwen4-35B-A3B's 2048): a chunk past kPfC takes the block-store form
    q4_set_bind(pf_dequant_slab_K${_zn}_N${HIDDEN}_L0_BS)
  endif()
  # the l0-int8 walk (runtime::qwen4exp::pf_int8_variants): the rotating quantiser at each K, the requant, pf_gemm_i8
  foreach(n pf_quant_had_K${HIDDEN} pf_quant_had_K${_zn} pf_requant_rot_L0 pf_gemm_i8 pf_gemm_i8_B16 pf_gemm_i8_M128
            pf_gemm_i8_M128_B16)
    q4_set_bind(${n})
  endforeach()
  # a MoE set's mixer operand from the fin's fp32 rows and gate operand from its fp32 product (fp32_operands.h)
  if(E GREATER 0)
    q4_set_bind(pf_quant_had_K${HIDDEN}_F32)
    q4_set_bind(pf_attn${_fs}_F32)
  endif()
  # and the hyper-connection up's pf_gemm_i8 with the up-mix fin in its store (HC8_FIN) at the set's hidden
  q4_set_kernel(pf_gemm_i8_HCFIN_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_int8.cl
                DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HIDDEN} OPTIONS -cl-intel-256-GRF-per-thread)
  q4_set_moe_kernel(pf_gemm_i8_HCFIN_D${HIDDEN}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_int8.cl
                    DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HIDDEN} FIN_F32=1
                    OPTIONS -cl-intel-256-GRF-per-thread)
  q4_set_moe_kernel(pf_gemm_i8_HCFIN_D${HIDDEN}_F32_Q64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_int8.cl
                    DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${HIDDEN} FIN_F32=1 FIN_Q64=1
                    OPTIONS -cl-intel-256-GRF-per-thread)
  q4_set_kernel(q4_pf_sparse_attn_Q${QH}KV${KVH} SOURCE ${Q4_CL}/q4_pf_attn.cl
                DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} OPTIONS -cl-intel-256-GRF-per-thread)
  # --kv-cache int8 (a MoE set): the prompt pass's writer (_KVO the head's kv heads, _I8S the int8 walk's int8 q), the
  # dense rows' flash and gate over the int8 rows, the sparse rows' flash (_I8S: int8 scores) - Flash-Next's int8 KV
  # block at the set's heads (the flash's HPW: kernels::qwen4exp::pf_flash_hpw)
  if(B70_KV8 AND E GREATER 0)
    math(EXPR _hpw1 "${_gqa} % 6")
    if(_hpw1 EQUAL 0)
      set(_hpw1 6)
    else()
      set(_hpw1 ${_gqa})
    endif()
    set(_kp ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 PF=1 ${_fh})
    q4_set_kernel(pf_attn_prep_kv8${_fs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES ${_kp})
    q4_set_kernel(pf_attn_prep_kv8${_fs}_KVO SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES ${_kp} KV_ONLY=1)
    q4_set_kernel(pf_attn_prep_kv8${_fs}_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES ${_kp} KV8_I8S=1)
    if(MR)
      q4_set_kernel(pf_attn_prep_kv8${_fs}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                    DEFINES ${_kp} ${MROPE_ROWS_DEFINES})
      q4_set_kernel(pf_attn_prep_kv8${_fs}_MR_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                    DEFINES ${_kp} KV8_I8S=1 ${MROPE_ROWS_DEFINES})
    endif()
    q4_set_kernel(pf_flash_attn_kv8${_fs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                  DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=${_hpw1} QREG=0 EXP2=1 ${_fh} OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(pf_attn_gate_kv8${_fs} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES KV8_GATE=1 ${_fh})
    # the gate rotating and quantising its fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
    q4_set_moe_kernel(pf_attn_gate_kv8${_fs}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                      DEFINES KV8_GATE=1 ${_fh} HAD_F32=1)
    q4_set_test_kernel(pf_attn_gate_kv8${_fs}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                       DEFINES KV8_GATE=1 ${_fh} HAD_F32=1 RQ_DUMP=1)
    q4_set_kernel(q4_pf_sparse_attn_Q${QH}KV${KVH}_KV8 SOURCE ${Q4_CL}/q4_pf_attn.cl
                  DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} KV8=1 QSA_IDX4=1 OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(q4_pf_sparse_attn_Q${QH}KV${KVH}_KV8_I8S SOURCE ${Q4_CL}/q4_pf_attn.cl
                  DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} KV8=1 KV8_I8S=1
                  OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(q4_pf_sparse_attn_Q${QH}KV${KVH}_KV8_I8SQ SOURCE ${Q4_CL}/q4_pf_attn.cl
                  DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} ${_aq} KV8=1 KV8_I8S=1 KV8_I8S_QIN=1
                  OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  # the GDN chain's one-card forms (Flash-Next's at 16 / 48: the GDN block's; another set's built here)
  if(GK EQUAL 16 AND GV EQUAL 48)
    foreach(n pf_gdn_front_PL pf_gdn_front_PL_PB pf_gdn_scan_OB)
      q4_set_bind(${n})
    endforeach()
  else()
    set(_g GDN_K_HEADS=${GK} GDN_V_HEADS=${GV})
    q4_set_kernel(pf_gdn_front${_gs}_PL SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl DEFINES ${_g} FRONT_PRELOAD=1)
    q4_set_kernel(pf_gdn_front${_gs}_PL_PB SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl DEFINES ${_g} FRONT_PRELOAD=1 QKVZ_BF16=1)
    q4_set_kernel(pf_gdn_scan${_gs}_OB SOURCE ${Q4_PF_REUSE}/pf_gdn_scan.cl
                  DEFINES ${_g} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  # the gated head one sub-group a (position, head) on the scan's bf16 o, by the set's output gate (_PB: the qkv||z
  # partials as bf16 words)
  if(SILU AND _gs STREQUAL "")   # Qwen3.8-27B's (prefill/CMakeLists.txt)
    q4_set_bind(pf_gated_head_OB)
  else()
    q4_set_kernel(pf_gated_head${_gs}${_sig}_OB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                  DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh})
    # rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
    q4_set_moe_kernel(pf_gated_head${_gs}${_sig}_OB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                      DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1)
    q4_set_test_kernel(pf_gated_head${_gs}${_sig}_OB_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                       DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1 RQ_DUMP=1)
  endif()
  q4_set_kernel(pf_gated_head${_gs}${_sig}_OB_PB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh})
  q4_set_moe_kernel(pf_gated_head${_gs}${_sig}_OB_PB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                    DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh} HAD_F32=1)
  # qkv||z's int4 layout-0 slab (Qwen3.8's is layout 1) and its block-store form
  q4_set_kernel(pf_dequant_slab_K${HIDDEN}_N${_qkvz}_L0 SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl
                DEFINES K=${HIDDEN} N=${_qkvz} LAYOUT=0)
  q4_set_kernel(pf_dequant_slab_K${HIDDEN}_N${_qkvz}_L0_BS SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl
                DEFINES K=${HIDDEN} N=${_qkvz} LAYOUT=0 BLOCK_STORE=1)
  # the bf16 slabs: the indexer, the head pass's fc and q||gate||k||v (and the PLE key||value below)
  set(_slabs "${HIDDEN} ${_idx_n}" "${HIDDEN} ${HIDDEN}" "${HIDDEN} ${_qkvg}")
  if(PLEH GREATER 0)
    list(APPEND _slabs "${_plee} ${_plekv}")
  endif()
  foreach(row IN LISTS _slabs)
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 _k)
    list(GET f 1 _n)
    q4_set_kernel(q4_pf_bf16_slab_K${_k}_N${_n} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_bf16.cl DEFINES K=${_k} N=${_n})
  endforeach()
  if(DENSE GREATER 0)   # the dense MLP: Qwen3.8-27B's slabs under pf_gemm_T0's SiLU epilogue
    math(EXPR _gu "2 * ${DENSE}")
    foreach(n pf_dequant_slab_K${HIDDEN}_N${_gu}_L0 pf_dequant_slab_K${HIDDEN}_N${_gu}_L0_BS
              pf_dequant_slab_K${DENSE}_N${HIDDEN}_L0 pf_dequant_slab_K${DENSE}_N${HIDDEN}_L0_BS pf_gemm_T0_SILU
              pf_gemm_T0_SILU_R)
      q4_set_bind(${n})
    endforeach()
  endif()
  if(E GREATER 0)   # the router and the route at the GEMM's pitch, the sort, the grouped GEMMs (direct: prefill/CMakeLists.txt's)
    math(EXPR _rp "(${_rn} + 255) / 256 * 256")   # kernels::pf_route_slab_pitch
    math(EXPR _gu "2 * ${INTER}")
    math(EXPR _pf_lanes "${E} / 2")   # the prefill sort: two experts a lane
    q4_set_bind(pf_route_slab_K${HIDDEN}_N${_rn}_P${_rp})
    q4_set_bind(pf_moe_router_K${HIDDEN}_N${_rn})
    q4_set_bind(pf_moe_sort_mw_E${E}_T${K})
    q4_set_bind(pf_moe_q4gemm_K${HIDDEN}_N${_gu}_SILU_SHX)
    if(HIDDEN EQUAL 2048 AND E EQUAL 256 AND INTER EQUAL 512)   # the gate||up reading x through row_tok (q4m's widths)
      q4_set_bind(pf_moe_q4gemm_K2048_N1024_SILU_AIX)
      q4_set_kernel(pf_moe_q4gemm_K2048_N1024_SILU_TBL_AIX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                    DEFINES K=2048 N=1024 EXPERTS=256 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=1 A_IDX=1 WGN=32 ${Q4_PF_E1}
                    OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    q4_set_bind(pf_moe_q4gemm_K${INTER}_N${HIDDEN})
    q4_set_bind(pf_gemm_T0_SILU)
    # the _P route one sub-group a token (ROUTE_SG, as the Q4EXP family's _P768: no SLM, no barrier; bitwise the
    # decode form below, which qwen4exp_pf_glue_test's --glue-against checks at every row count)
    q4_set_kernel(q4_route_M1_E${E}_T${K}_N${_rn}_L${_lanes}_P${_rp} SOURCE ${Q4_CL}/q4_moe.cl
                  DEFINES M=1 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rp} ${_epl} ROUTE_SG=1)
    q4_set_kernel(q4_pf_moe_${_moe}_L${_pf_lanes} SOURCE ${Q4_CL}/q4_pf_moe.cl
                  DEFINES PF_E=${E} PF_K=${K} PF_WG=${_pf_lanes} PF_EPL=2 PF_D=${HIDDEN} PF_INTER=${INTER} TM=32 KC=2048)
    # the expert tier's table forms of the walk's two grouped GEMMs (the spill-free plan, as Flash-Next's)
    q4_set_kernel(pf_moe_q4gemm_K${HIDDEN}_N${_gu}_SILU_TBL_SHX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                  DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=1 SH_X=1 ${Q4_PF_E1}
                  OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_kernel(pf_moe_q4gemm_K${INTER}_N${HIDDEN}_TBL SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                  DEFINES K=${INTER} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=1 ${Q4_PF_E1}
                  OPTIONS -cl-intel-256-GRF-per-thread)
    # l0-int8's experts on the int8 DPAS (pf_moe_i8.cl): gate||up + SiLU + int8 h (up to 1024 columns a work-group),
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
      q4_set_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                    DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                            Q4_EXPERT_TABLE=${TB} OPTIONS -cl-intel-256-GRF-per-thread)
      # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
      # fp32_operands.h); `_DUMP` test-only
      q4_set_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t}_F32 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                    DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                            Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 OPTIONS -cl-intel-256-GRF-per-thread)
      q4_set_test_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t}_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                         DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                                 Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 RQ_DUMP=1
                         OPTIONS -cl-intel-256-GRF-per-thread)
      q4_set_kernel(pf_moe_i8dn_K${INTER}_N${HIDDEN}${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                    DEFINES PF_MOE_I8_DN=1 K=${INTER} N=${HIDDEN} EXPERTS=${E} NB=4 WGN=1 WGR=2 WGM=2 Q4_EXPERT_TABLE=${TB}
                    OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
endfunction()
# A MoE set's tensor-parallel card (`--parallel tp`; model::q4_tp_card's halves, Flash-Next's tensor-parallel blocks at
# the set's widths): the decode and verify lists (M 1..4, each rank) and the prompt pass's card walk at 2048 / 4096 rows.
# GLOBAL PROPERTY B70_Q4_SET_TP_<set> names every binary kernels::qwen4exp::tp_decode_variants / tp_prefill_variants /
# pf_int8_variants (the card) bind beyond the set's one-card ones - tests/kernels/qwen4exp_variant_names_test.cc holds
# them together, the 16- and 8-row lists' too (the engine's marker for each is a set name).
function(q4_tp_kernel NAME)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_TP_${Q4_SET} ${NAME})
  get_property(_done GLOBAL PROPERTY B70_Q4_SET_KERNELS)
  if(NAME IN_LIST _done OR TARGET kernel_${NAME})
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_KERNELS ${NAME})
  add_ocloc_kernel(${NAME} ${ARGN})
endfunction()
function(q4_tp_bind NAME)
  set_property(GLOBAL APPEND PROPERTY B70_Q4_SET_TP_${Q4_SET} ${NAME})
endfunction()
function(add_q4_shape_set_tp HIDDEN LOW QH KVH GK GV E K INTER PLEH SILU MR)
  set(ROWS 1)
  if(B70_MTP)
    set(ROWS 1 2 3 4)
  endif()
  math(EXPR _gk "${GK} / 2")
  math(EXPR _gv "${GV} / 2")
  math(EXPR _qh "${QH} / 2")
  math(EXPR _kvh "${KVH} / 2")
  math(EXPR _i "${INTER} / 2")
  math(EXPR _gu "2 * ${_i}")
  math(EXPR _qkvz "(2 * ${_gk} + ${_gv}) * 128 + ${_gv} * 128")
  math(EXPR _qkvg "2 * ${_qh} * 256 + 2 * ${_kvh} * 256")
  math(EXPR _q "${_qh} * 256")
  math(EXPR _z "${_gv} * 128")
  math(EXPR _gqa "${_qh} / ${_kvh}")
  math(EXPR _fold "${HIDDEN} / 128")   # kernels::qwen4exp::tp_fold_g
  # the card's GDN small block (its heads' conv rows, then NegA and dt_bias) and one layer's pending rows
  math(EXPR _conv "(2 * ${_gk} + ${_gv}) * 128 * 4")
  math(EXPR _dtb "${_conv} + ${_gv}")
  math(EXPR _pend "64 * (${_gk} + ${_gv}) * 128 * 2 + 64 * ${_gv} * 2 * 4")
  set(_gh GDN_K_HEADS=${_gk} GDN_V_HEADS=${_gv})
  set(_gs _GK${_gk}V${_gv})
  set(_fa FA_Q_HEADS=${_qh} FA_KV_HEADS=${_kvh})
  set(_ft _Q${_qh}KV${_kvh})
  set(_sig "")
  set(_sigd "")
  if(NOT SILU)
    set(_sig _SIG)
    set(_sigd GDN_GATE_SIGMOID=1)
  endif()
  set(_h _D${HIDDEN})   # kernels::qwen4exp::hc_tag
  set(_hd HIDDEN=${HIDDEN})
  if(NOT LOW EQUAL 320)
    set(_h _D${HIDDEN}L${LOW})
    list(APPEND _hd LOW=${LOW})
  endif()
  set(_moe E${E}_T${K}_D${HIDDEN}_I${_i})
  set(_md MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 MOE_TP_PART=1)
  set(_tph "")   # the head half's gemm_sm_i8w knobs (kernels::kSmallMTuning): the in-work-group split past hidden 2048
  if(NOT HIDDEN EQUAL 2048)
    set(_tph _wg)
  endif()

  # --- the decode (M 1) and verify (M 1..4) lists ---------------------------------------------------------------------
  # the linears and the head's half on gemm_sm at every M, as the 8- and 16-row lists (GEMM_SM_Q4SETS_TP16's rows and
  # GEMM_SM_Q4_TP_HEAD's: the gemm_sm block builds them), o_proj / out_proj with the send into the one-slice landing
  foreach(MM IN LISTS ROWS)
    q4_tp_bind(gemm_sm_M${MM}_K${HIDDEN}_N${_qkvz}_S1_L0_ko_mg_g256_b2d)   # qkv||z: the card's heads
    q4_tp_bind(gemm_sm_M${MM}_K${HIDDEN}_N${_qkvg}_S2_L0_ko_mg_b2d)        # q||gate||k||v
    q4_tp_bind(gemm_sm_M${MM}_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_tp)        # o_proj / out_proj (the card's K rows)
    q4_tp_bind(gemm_sm_i8w_M${MM}_K${HIDDEN}_N124160${_tph})
    if(MM EQUAL 1 AND NOT TARGET kernel_gemv_i8w_M1_K${HIDDEN}_N124160)   # the prompt pass's head half (prefill_head)
      add_gemv_i8w_variant(1 ${HIDDEN} 124160)
    endif()
    q4_tp_bind(tp_argmax_M${MM}_N124160_U124160_B0)   # Qwen3.8's vocabulary halves
    q4_tp_bind(tp_argmax_M${MM}_N124160_U123917_B124160)
    q4_tp_kernel(prep_gated_head_M${MM}${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=${MM} ${_sigd} ${_gh})
    if(MM EQUAL 1)
      q4_tp_kernel(gdn_step_M1${_gs} SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} M=1)
      q4_set_test_kernel(gdn_step_M1${_gs}_T0 SOURCE ${GDN_CL}   # --bench-gdn-row1's tp card arm
                         DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} M=1 GDN_ROW1=0)
      set_property(GLOBAL APPEND PROPERTY B70_GDN_ROW1_T0_KERNELS kernel_gdn_step_M1${_gs}_T0)
    endif()
    if(B70_MTP)
      q4_tp_kernel(gdn_step_defer_M${MM}${_gs}_G1 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=${MM} GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)
        q4_set_test_kernel(gdn_step_defer_M${MM}${_gs}_G1_BAND SOURCE ${GDN_CL}
                           DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                                   PEND_PAR=${_pend} M=${MM})
      endif()
      if(MM EQUAL 4 AND E GREATER 0)   # the drafter's list over several requests: every request's step in one launch
        q4_tp_kernel(gdn_step_defer_M4${_gs}_G1_RUNS4 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=${_pend} M=4 RUNS=4 GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
        q4_set_test_kernel(gdn_step_defer_M4${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}   # --bench-gdn-runs' 128 columns
                           DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                                   PEND_PAR=${_pend} M=4 RUNS=4 GDN_COLS=128
                           OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
    endif()
    q4_tp_kernel(attn_prep_M${MM}${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${_fa})
    if(MR)   # add_q4_shape_set's MR: the card's attention preps' M-RoPE twins
      q4_tp_kernel(attn_prep_M${MM}${_ft}_MR SOURCE ${ATTN_CL}
                   DEFINES ${ATTN_DEFINES} M=${MM} ${_fa} ${MROPE_DECODE_DEFINES})
    endif()
    q4_tp_kernel(q4_qsa_attn_M${MM}_T32${_ft} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                 DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
    if(B70_KV8)   # --kv-cache int8: the card's writer and attention over the int8 rows
      q4_tp_kernel(attn_prep_M${MM}${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                   DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa})
      if(MR)
        q4_tp_kernel(attn_prep_M${MM}${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa}
                             ${MROPE_DECODE_DEFINES})
      endif()
      # the attention over the int8 rows with its dots on the bf16 DPAS (kernels::qwen4exp::qsa_kv8_dpas)
      q4_tp_kernel(q4_qsa_attn_M${MM}_T32${_ft}_KV8_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh}
                           GQA=${_gqa} KV8=1 QSA_DPAS=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    # tp_sum after the send-folded gemm_sm (each card's one slice, card 0's first, over the 16-row landing as the
    # wide lists') and the combine of that one slice
    q4_tp_kernel(q4_hc_combine_norm_M${MM}_S1${_h} SOURCE ${Q4_CL}/q4_hc.cl
                 DEFINES ${CTRL_DEFINES} M=${MM} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
    foreach(R 0 1)
      q4_tp_kernel(tp_cross_M${MM}_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                   DEFINES TP_CROSS=1 M=${MM} K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                           TP_WIRE_COLS=32 TP_MROWS=16)
    endforeach()
    # the MoE's halves: each slot's fp32 partial kept on the card (MOE_TP_PART, _TP_L), q4_moe_finish_mail's crossing
    # of each card's combine (the per-row binary at every M), the union read at every M with the gate||up on the DPAS
    # (U_DPAS, as one card's: each row's sums those of the 8- and 16-row lists' plan form, so a verified row is the
    # plain step's bits; with the scalar chain the 8-row lists' rows parted from the plain steps' up to 0.09 cosine
    # distance); _TBL through the expert tier's table, _CPU its host-RAM half experts on the CPU
    q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TP_L SOURCE ${Q4_CL}/q4_moe.cl DEFINES M=${MM} ${_md})
    q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_TP_L SOURCE ${Q4_CL}/q4_moe.cl DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1)
    q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TP_L_U SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES M=${MM} ${_md} U_DPAS=1)
    q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_TP_L_U SOURCE ${Q4_CL}/q4_moe_union.cl
                 DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 U_DPAS=1)
    q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_TP_L_U_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                 DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 CPU_ROUTE=1 U_DPAS=1)
  endforeach()

  # --- the 16-row list a card (Flash-Next's tp 16-row block at the set's card) and the drafter's 8-row lists (M 5..8,
  # Flash-Next's tp 8-row block at the set's card): GDN, attention, the MoE's union read with its schedule at the half
  # width and the card's own combine, the [M][2 x hidden] crossing (fold groups 2 hidden / 128), tp_sum over the
  # send-folded gemm_sm's one slice, the head's half - the crossings over the 16-row list's landings (TP_MROWS 16: a
  # list of fewer rows advances the counters of the rows it skips); the gemm_sm rows are GEMM_SM_Q4SETS_TP16's
  # (kernels::kSmallMTuning's kSmWide16 rows). The 16-row list's QSA attention reads its ids from wide_cur (CTRL_CUR 32).
  if(B70_MTP AND B70_VERIFY_M8)
    set(_wc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
    math(EXPR _fold2 "2 * ${HIDDEN} / 128")   # kernels::qwen4exp::tp_wide_moe_fold_g
    math(EXPR _h2 "2 * ${HIDDEN}")
    foreach(MM 5 6 7 8 16)
      set(_ac ${CTRL_DEFINES})
      if(MM EQUAL 16)
        set(_ac ${_wc})
      endif()
      q4_tp_bind(gemm_sm_i8w_M${MM}_K${HIDDEN}_N124160${_tph})
      q4_tp_bind(tp_argmax_M${MM}_N124160_U124160_B0)
      q4_tp_bind(tp_argmax_M${MM}_N124160_U123917_B124160)
      q4_tp_kernel(gdn_step_defer_M${MM}${_gs}_G1 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=${MM} GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      if(MM EQUAL 4 OR MM EQUAL 8 OR MM EQUAL 16)
        q4_set_test_kernel(gdn_step_defer_M${MM}${_gs}_G1_BAND SOURCE ${GDN_CL}
                           DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                                   PEND_PAR=${_pend} M=${MM})
      endif()
      if(MM EQUAL 8 AND E GREATER 0)   # the drafter's list over several requests' 8- and 4-row runs: one launch
        q4_tp_kernel(gdn_step_defer_M8${_gs}_G1_RUNS4 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=${_pend} M=8 RUNS=4 GDN_COLS=64
                     OPTIONS -cl-intel-256-GRF-per-thread)
        # two requests at 8 rows: 128 columns a work-group (kernels::qwen4exp::gdn_runs_cols)
        q4_tp_kernel(gdn_step_defer_M8${_gs}_G1_RUNS4_C128 SOURCE ${GDN_CL}
                     DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                             PEND_PAR=${_pend} M=8 RUNS=4 GDN_COLS=128
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      q4_tp_kernel(prep_gated_head_M${MM}${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=${MM} ${_sigd} ${_gh})
      q4_tp_kernel(attn_prep_M${MM}${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=${MM} ${_fa})
      if(MR)
        q4_tp_kernel(attn_prep_M${MM}${_ft}_MR SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=${MM} ${_fa} ${MROPE_DECODE_DEFINES})
      endif()
      q4_tp_kernel(q4_qsa_attn_M${MM}_T32${_ft} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
      if(B70_KV8)
        q4_tp_kernel(attn_prep_M${MM}${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa})
        if(MR)
          q4_tp_kernel(attn_prep_M${MM}${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                       DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=${MM} QKV_S=2 ${_fa}
                               ${MROPE_DECODE_DEFINES})
        endif()
        q4_tp_kernel(q4_qsa_attn_M${MM}_T32${_ft}_KV8_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_ac} M=${MM} TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                             KV8=1 QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      set(_ud M=${MM} MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
              MOE_TP_FIN=1)
      set(_ug "")
      if(MM EQUAL 16)
        set(_ug ${Q4_PL_GRF})
      endif()
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud} ${_ug})
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PL SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud} Q4_EXPERT_TABLE=1
                   ${_ug})
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PL_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} Q4_EXPERT_TABLE=1 CPU_ROUTE=1 ${_ug})
      if(MM EQUAL 16)   # the 32-row list: the rows form's 8-row DPAS chunks (PL_ROWS PL_DPAS), each row the 16's bitwise
        set(_ud32 M=32 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                  MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1)
        q4_tp_kernel(q4_moe_M32_${_moe}_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud32})
        q4_tp_kernel(q4_moe_M32_${_moe}_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud32} Q4_EXPERT_TABLE=1)
        q4_tp_kernel(q4_moe_M32_${_moe}_SH4_TBL_U_PLR_CPU SOURCE ${Q4_CL}/q4_moe_union.cl
                     DEFINES ${_ud32} Q4_EXPERT_TABLE=1 CPU_ROUTE=1)
        # the 64-row list: the same 8-row DPAS chunks, the rows past 32 a second pass; the plan a work-group of 1024
        set(_ud64 M=64 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                  MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1)
        q4_tp_kernel(q4_moe_M64_${_moe}_SH4_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud64})
        q4_tp_kernel(q4_moe_M64_${_moe}_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud64} Q4_EXPERT_TABLE=1)
        q4_set_test_kernel(q4_moe_M16_${_moe}_SH4_TBL_U_PLR SOURCE ${Q4_CL}/q4_moe_union.cl   # the test's 16-row arm
                           DEFINES ${_ud} PL_ROWS=1 PL_DPAS=1 Q4_EXPERT_TABLE=1)
      endif()
      # the finish's crossing and tp_sum, each with the next gated residual's combine and norm (HC_TAIL)
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PL_HCT SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)
      foreach(R 0 1)
        q4_tp_kernel(tp_cross_M${MM}_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=${MM} K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=16)
        q4_tp_kernel(tp_cross_M${MM}_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32_HCT SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=${MM} K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=16 ${CTRL_DEFINES} HC_TAIL=1)
        q4_tp_kernel(tp_cross_M${MM}_K${_h2}_G${_fold2}_S1_X_R${R}_sum SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=${MM} K=${_h2} FOLD_G=${_fold2} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MROWS=16)
      endforeach()
      # the combine of tp_sum's one slice at M rows (one card's 16-row list folds 8 slices: _S8)
      q4_tp_kernel(q4_hc_combine_norm_M${MM}_S1${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${MM} ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      # 256 GRF as GEMM_SM_Q4SETS_TP16's rows: qkv||z at every M, q||gate||k||v from 16 rows
      set(_g16 "")
      if(MM EQUAL 16)
        set(_g16 _g256)
      endif()
      q4_tp_bind(gemm_sm_M${MM}_K${HIDDEN}_N${_qkvz}_S1_L0_ko_mg_g256_b2d)
      q4_tp_bind(gemm_sm_M${MM}_K${HIDDEN}_N${_qkvg}_S2_L0_ko_mg${_g16}_b2d)
      q4_tp_bind(gemm_sm_M${MM}_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_tp)   # o_proj / out_proj with the send
    endforeach()
    # q4m's 32-row list over five to eight requests (kernels::qwen4exp::tp_wide_variants / tp_rows_variants at kTpRows):
    # every request's 4 rows at slot x 4, the per-request launches over up to 8 runs (RUNS 8, src/kernels/runs_table.h),
    # the linears gemm_sm_wide's row chunk (kSmWide16W64; its send on the 32-row landing, TP_MROWS 32), the rows form's
    # MoE above, no HC tails; the replicated rows' one-card forms at 32 rows (the embedding from Control::deep_cur)
    if(Q4_SET STREQUAL "q4m")
      set(_dc CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=64 CTRL_OUT=128 CTRL_DEBUG=18)
      q4_tp_bind(gemm_sm_wide_M32_K${HIDDEN}_N${_qkvz}_S1_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(gemm_sm_wide_M32_K${HIDDEN}_N${_qkvg}_S2_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(gemm_sm_wide_M32_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_rc32_pf1_g256_tp)
      q4_tp_bind(gemm_sm_i8w_M32_K${HIDDEN}_N124160${_tph}_g256)
      foreach(half "124160 0" "123917 124160")
        separate_arguments(half)
        list(GET half 0 _u)
        list(GET half 1 _b)
        q4_tp_kernel(tp_argmax_M32_N124160_U${_u}_B${_b} SOURCE ${TP_CL}
                     DEFINES ${_dc} CTRL_OUTV=160 TP_ARGMAX=1 M=32 VOCAB=124160 VOCAB_USED=${_u} ID_BASE=${_b})
      endforeach()
      q4_tp_kernel(gdn_step_defer_M4${_gs}_G1_RUNS8 SOURCE ${GDN_CL}
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=4 RUNS=8 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(gdn_step_defer_M4${_gs}_G1_RUNS16 SOURCE ${GDN_CL}   # the 64-row list: up to 16 runs of 4 rows
                   DEFINES ${CTRL_DEFINES} NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh} DEFERRED=1 CTRL_PEND=30
                           PEND_PAR=${_pend} M=4 RUNS=16 GDN_COLS=64
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(prep_gated_head_M32${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=32 ${_sigd} ${_gh})
      q4_tp_kernel(attn_prep_M32${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=32 ${_fa})
      if(MR)
        q4_tp_kernel(attn_prep_M32${_ft}_MR SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=32 ${_fa} ${MROPE_DECODE_DEFINES})
      endif()
      q4_tp_kernel(q4_qsa_attn_M32_T32${_ft} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
      if(B70_KV8)
        q4_tp_kernel(attn_prep_M32${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 ${_fa})
        if(MR)
          q4_tp_kernel(attn_prep_M32${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                       DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=32 QKV_S=2 ${_fa}
                               ${MROPE_DECODE_DEFINES})
        endif()
        q4_tp_kernel(q4_qsa_attn_M32_T32${_ft}_KV8_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_dc} M=32 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                             KV8=1 QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      foreach(R 0 1)
        q4_tp_kernel(tp_cross_M32_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=32 K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=32)
      endforeach()
      q4_tp_kernel(q4_hc_combine_norm_M32_S1${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      # the replicated rows
      q4_tp_kernel(embed_gather_M32_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${_dc} M=32 HIDDEN=${HIDDEN} VOCAB=248320)
      foreach(f "E;HC_SRC=0 HC_NORM=1" "Y;HC_SRC=2 HC_NORM=1")
        list(GET f 0 _t)
        list(GET f 1 _fd)
        separate_arguments(_fd UNIX_COMMAND "${_fd}")
        q4_tp_kernel(q4_hc_combine_norm_M32_${_t}${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=32 ${_hd} ${_fd})
      endforeach()
      if(PLEH GREATER 0)   # the PLE prologue's combine without the norm, the next one's over H
        q4_tp_kernel(q4_hc_combine_norm_M32_Y_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_SRC=2 HC_NORM=0)
        q4_tp_kernel(q4_hc_combine_norm_M32_X${_h} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_SRC=3 HC_NORM=1)
      endif()
      math(EXPR _dr "(${LOW} + 4 + 15) / 16 * 16")   # kernels::qwen4exp::hc_down_rows
      q4_up_mix_kr_ksl(${LOW} _kgs)
      q4_tp_kernel(q4_hc_up_mix_M32_I_Q8_B_KR16_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      q4_tp_kernel(q4_hc_up_mix_M32_Q8_B_KR16_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=32 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      foreach(N ${_dr} ${LOW})
        q4_tp_kernel(q4_hc_down_i8_M32_N${N}_KS32_A_R8${_h} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=32 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endforeach()
      math(EXPR _rn "(${E} + 1 + 15) / 16 * 16")   # q4_route's lanes as add_q4_shape_set's
      math(EXPR _lanes "${E} / 2")
      math(EXPR _route_ng "${_lanes} / 16")
      set(_epl "")
      if(NOT _route_ng GREATER K)
        set(_lanes ${E})
        set(_epl ROUTE_EPL=1)
      endif()
      q4_tp_kernel(q4_route_M32_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=32 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      q4_tp_kernel(q4_route_M32_E${E}_T${K}_N${_rn}_L${_lanes}_HO SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=32 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                           ROUTE_HANDOFF=1 ROUTE_HID=${HIDDEN}
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      # its 64-row list over nine to sixteen requests (kTpRows64): the same at 64 rows; the per-request launches over
      # up to 16 runs (RUNS 16) are the pool block's
      q4_tp_bind(gemm_sm_wide_M64_K${HIDDEN}_N${_qkvz}_S1_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(gemm_sm_wide_M64_K${HIDDEN}_N${_qkvg}_S2_L0_mg_b2d_rc32_pf1_g256)
      q4_tp_bind(gemm_sm_wide_M64_K${_q}_N${HIDDEN}_S1_L0_wg_mg_b2d_rc32_pf1_g256_tp)
      q4_tp_bind(gemm_sm_i8w_M64_K${HIDDEN}_N124160${_tph}_g256)
      # only stage 1 is bound at 64 rows (each run's stage 2 is the 8-row build's, into its own Control), so
      # CTRL_OUTV past deep_out is never written
      foreach(half "124160 0" "123917 124160")
        separate_arguments(half)
        list(GET half 0 _u)
        list(GET half 1 _b)
        q4_tp_kernel(tp_argmax_M64_N124160_U${_u}_B${_b} SOURCE ${TP_CL}
                     DEFINES ${_dc} CTRL_OUTV=192 TP_ARGMAX=1 M=64 VOCAB=124160 VOCAB_USED=${_u} ID_BASE=${_b})
      endforeach()
      q4_tp_kernel(prep_gated_head_M64${_gs}${_sig} SOURCE ${PREP_CL} DEFINES M=64 ${_sigd} ${_gh})
      q4_tp_kernel(attn_prep_M64${_ft} SOURCE ${ATTN_CL} DEFINES ${ATTN_DEFINES} M=64 ${_fa})
      if(MR)
        q4_tp_kernel(attn_prep_M64${_ft}_MR SOURCE ${ATTN_CL}
                     DEFINES ${ATTN_DEFINES} M=64 ${_fa} ${MROPE_DECODE_DEFINES})
      endif()
      q4_tp_kernel(q4_qsa_attn_M64_T32${_ft} SOURCE ${Q4_CL}/q4_qsa_attn.cl
                   DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa})
      if(B70_KV8)
        q4_tp_kernel(attn_prep_M64${_ft}_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                     DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 ${_fa})
        if(MR)
          q4_tp_kernel(attn_prep_M64${_ft}_MR_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                       DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 M=64 QKV_S=2 ${_fa}
                               ${MROPE_DECODE_DEFINES})
        endif()
        q4_tp_kernel(q4_qsa_attn_M64_T32${_ft}_KV8_DP SOURCE ${Q4_CL}/q4_qsa_attn.cl
                     DEFINES ${_dc} M=64 TGT=32 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                             KV8=1 QSA_DPAS=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      foreach(R 0 1)
        q4_tp_kernel(tp_cross_M64_K${HIDDEN}_G${_fold}_S1_X_R${R}_sum_W32 SOURCE ${TP_CL}
                     DEFINES TP_CROSS=1 M=64 K=${HIDDEN} FOLD_G=${_fold} S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1
                             TP_WIRE_COLS=32 TP_MROWS=64)
      endforeach()
      q4_tp_kernel(q4_hc_combine_norm_M64_S1${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_SRC=1 SRC_S=1 HC_NORM=1)
      # the replicated rows
      q4_tp_kernel(embed_gather_M64_D${HIDDEN} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
                   DEFINES ${_dc} M=64 HIDDEN=${HIDDEN} VOCAB=248320)
      foreach(f "E;HC_SRC=0 HC_NORM=1" "Y;HC_SRC=2 HC_NORM=1")
        list(GET f 0 _t)
        list(GET f 1 _fd)
        separate_arguments(_fd UNIX_COMMAND "${_fd}")
        q4_tp_kernel(q4_hc_combine_norm_M64_${_t}${_h} SOURCE ${Q4_CL}/q4_hc.cl DEFINES ${CTRL_DEFINES} M=64 ${_hd} ${_fd})
      endforeach()
      if(PLEH GREATER 0)   # the PLE prologue's combine without the norm, the next one's over H
        q4_tp_kernel(q4_hc_combine_norm_M64_Y_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_SRC=2 HC_NORM=0)
        q4_tp_kernel(q4_hc_combine_norm_M64_X${_h} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_SRC=3 HC_NORM=1)
      endif()
      q4_tp_kernel(q4_hc_up_mix_M64_I_Q8_B_KR16_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=64 ${_hd} UP_DOWN=${_dr} UP_INJECT=1 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      q4_tp_kernel(q4_hc_up_mix_M64_Q8_B_KR16_A${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=64 ${_hd} UP_DOWN=${LOW} UP_INJECT=0 UP_I8=1 UP_BLK=1 UP_KSL=${_kgs} UP_KR=16
                           UP_ACT=1)
      foreach(N ${_dr} ${LOW})
        q4_tp_kernel(q4_hc_down_i8_M64_N${N}_KS32_A_R8${_h} SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=64 ${_hd} HC_DOWN_I8=${N} DN_KS=32 DN_MR=8 DN_ACT=1
                     INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
      endforeach()
      q4_tp_kernel(q4_route_M64_E${E}_T${K}_N${_rn}_L${_lanes} SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=64 ROUTE_E=${E} ROUTE_K=${K} ROUTE_WG=${_lanes} ROUTE_LN=${_rn} ${_epl}
                   INTERNAL_OPTIONS -cl-intel-no-prera-scheduling)
    endif()
  endif()

  # --- the prompt pass's card walk (runtime/qwen4exp/qwen4exp_prefill.cc, tp) ------------------------------------------
  # the card's int4 linears: whole 1024-column slabs (and the wide chunk's block-store form) or the tail form
  foreach(row "${HIDDEN} ${_qkvz}" "${HIDDEN} ${_qkvg}" "${_z} ${HIDDEN}" "${_q} ${HIDDEN}")
    separate_arguments(f UNIX_COMMAND "${row}")
    list(GET f 0 _k)
    list(GET f 1 _n)
    math(EXPR _tail "${_n} % 1024")
    if(_tail EQUAL 0)
      q4_tp_kernel(pf_dequant_slab_K${_k}_N${_n}_L0 SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl DEFINES K=${_k} N=${_n} LAYOUT=0)
      q4_tp_kernel(pf_dequant_slab_K${_k}_N${_n}_L0_BS SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl
                   DEFINES K=${_k} N=${_n} LAYOUT=0 BLOCK_STORE=1)
    else()
      q4_tp_kernel(pf_int4_slab_K${_k}_N${_n} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_dequant_int4.cl
                   DEFINES K=${_k} N=${_n})
    endif()
  endforeach()
  # the GDN chain at the card's heads (one card's bitwise forms: _PL / _OB / _SIG_OB, the gate at the GEMM's pitch 256)
  q4_tp_kernel(pf_gdn_conv${_gs} SOURCE ${Q4_PF_REUSE}/pf_gdn_conv.cl DEFINES NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} ${_gh})
  q4_tp_kernel(pf_gdn_conv${_gs}_AB256 SOURCE ${Q4_PF_REUSE}/pf_gdn_conv.cl
               DEFINES NEGA_OFF=${_conv} DTBIAS_OFF=${_dtb} AB_STRIDE=256 ${_gh})
  q4_tp_kernel(pf_gdn_front${_gs}_PL SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl DEFINES ${_gh} FRONT_PRELOAD=1)
  q4_tp_kernel(pf_gdn_front${_gs}_PL_PB SOURCE ${Q4_PF_REUSE}/pf_gdn_front.cl DEFINES ${_gh} FRONT_PRELOAD=1 QKVZ_BF16=1)
  q4_tp_kernel(pf_gdn_intra${_gs} SOURCE ${Q4_PF_REUSE}/pf_gdn_intra.cl DEFINES ${_gh} INTRA_WU2=1)
  q4_tp_kernel(pf_gdn_scan${_gs}_OB SOURCE ${Q4_PF_REUSE}/pf_gdn_scan.cl
               DEFINES ${_gh} SCAN_OBF16=1 SCAN_QS1=2 SCAN_FOLD=1 OPTIONS -cl-intel-256-GRF-per-thread)
  q4_tp_kernel(pf_gated_head${_gs}${_sig}_OB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh})
  q4_tp_kernel(pf_gated_head${_gs}${_sig}_OB_PB SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh})
  # the card's heads rotating and quantising the head's fp32 product (HAD_F32, fp32_operands.h); `_DUMP` test-only
  q4_tp_kernel(pf_gated_head${_gs}${_sig}_OB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1)
  q4_tp_kernel(pf_gated_head${_gs}${_sig}_OB_PB_F32 SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
               DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 QKVZ_BF16=1 ${_gh} HAD_F32=1)
  q4_set_test_kernel(pf_gated_head${_gs}${_sig}_OB_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_gated_head.cl
                     DEFINES ${_sigd} HEAD_SG=1 HEAD_OBF16=1 ${_gh} HAD_F32=1 RQ_DUMP=1)
  # the attention at the card's heads: the writer, the dense rows' flash (HPW the GQA group), the gate, the sparse rows
  math(EXPR _hpw "${_gqa} % 6")   # kernels::qwen4exp::pf_flash_hpw
  if(_hpw EQUAL 0)
    set(_hpw 6)
  else()
    set(_hpw ${_gqa})
  endif()
  q4_tp_kernel(pf_attn_prep_q16${_ft} SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
               DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa})
  if(MR)
    q4_tp_kernel(pf_attn_prep_q16${_ft}_MR SOURCE ${Q4_PF_REUSE}/pf_attn_prep.cl
                 DEFINES ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 Q_BF16=1 ${_fa} ${MROPE_ROWS_DEFINES})
  endif()
  q4_tp_kernel(pf_attn${_ft} SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${_fa})
  q4_tp_kernel(pf_attn${_ft}_F32 SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${_fa} HAD_F32=1)
  q4_set_test_kernel(pf_attn${_ft}_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_attn.cl DEFINES ${_fa} HAD_F32=1 RQ_DUMP=1)
  q4_tp_kernel(pf_flash_attn${_ft} SOURCE ${Q4_PF_REUSE}/pf_flash_attn.cl
               DEFINES KT=64 RPW=8 HPW=${_hpw} QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
  q4_tp_kernel(q4_pf_sparse_attn${_ft} SOURCE ${Q4_CL}/q4_pf_attn.cl
               DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
               OPTIONS -cl-intel-256-GRF-per-thread)
  if(B70_KV8)   # --kv-cache int8 at the card's heads, as one card's
    set(_kp ${CTRL_DEFINES} QNORM_OFF=0 KNORM_OFF=256 KV8_PREP=1 PF=1 ${_fa})
    q4_tp_kernel(pf_attn_prep_kv8${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES ${_kp})
    q4_tp_kernel(pf_attn_prep_kv8${_ft}_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES ${_kp} KV8_I8S=1)
    if(MR)
      q4_tp_kernel(pf_attn_prep_kv8${_ft}_MR SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                   DEFINES ${_kp} ${MROPE_ROWS_DEFINES})
      q4_tp_kernel(pf_attn_prep_kv8${_ft}_MR_I8S SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                   DEFINES ${_kp} KV8_I8S=1 ${MROPE_ROWS_DEFINES})
    endif()
    q4_tp_kernel(pf_flash_attn_kv8${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES KV8_FLASH=1 KT=64 RPW=8 HPW=${_hpw} QREG=0 EXP2=1 ${_fa} OPTIONS -cl-intel-256-GRF-per-thread)
    q4_tp_kernel(pf_attn_gate_kv8${_ft} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl DEFINES KV8_GATE=1 ${_fa})
    q4_tp_kernel(pf_attn_gate_kv8${_ft}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                 DEFINES KV8_GATE=1 ${_fa} HAD_F32=1)
    q4_set_test_kernel(pf_attn_gate_kv8${_ft}_F32_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8.cl
                       DEFINES KV8_GATE=1 ${_fa} HAD_F32=1 RQ_DUMP=1)
    foreach(_i8 "" _I8S _I8SQ)
      set(_i8d QSA_IDX4=1)
      if(_i8 STREQUAL "_I8S")
        set(_i8d KV8_I8S=1)
      elseif(_i8 STREQUAL "_I8SQ")
        set(_i8d KV8_I8S=1 KV8_I8S_QIN=1)
      endif()
      q4_tp_kernel(q4_pf_sparse_attn${_ft}_KV8${_i8} SOURCE ${Q4_CL}/q4_pf_attn.cl
                   DEFINES KT=32 EAGER=0 ${Q4_LIST_DEFINES} Q4_Q_HEADS=${_qh} Q4_KV_HEADS=${_kvh} GQA=${_gqa}
                           KV8=1 ${_i8d} OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
  endif()
  # the MoE at the half width: gate||up (128 columns a work-group: kTpPfGuWgN; the shared expert's rows from x, the
  # SiLU from the table as one card's), down into bf16 rows, direct and _TBL; l0-int8's W4A8 gate||up as one card's;
  # the card's combine
  foreach(TB 0 1)
    set(_t "")
    if(TB)
      set(_t _TBL)
    endif()
    q4_tp_kernel(pf_moe_q4gemm_K${HIDDEN}_N${_gu}_SILU${_t}_SHX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                 DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                         ${Q4_PF_E1}
                 OPTIONS -cl-intel-256-GRF-per-thread)
    # the gate||up with every row read from x through row_tok (A_IDX, no gather; WGN 16: all of the card's 512 columns
    # a work-group), from kQ4AixMinRows rows at q4m's widths: runtime/qwen4exp/qwen4exp_sizes.h pf_moe_aix
    if(HIDDEN EQUAL 2048 AND E EQUAL 256 AND INTER EQUAL 512)
      q4_tp_kernel(pf_moe_q4gemm_K${HIDDEN}_N${_gu}_SILU${_t}_AIX SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=16 Q4_EXPERT_TABLE=${TB} A_IDX=1
                           ${Q4_PF_E1}
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    q4_tp_kernel(pf_moe_q4gemm_K${_i}_N${HIDDEN}${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                 DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=${TB} ${Q4_PF_E1}
                 OPTIONS -cl-intel-256-GRF-per-thread)
    # the shared expert's down with the card's combine as its epilogue (q4m's widths: kernels::qwen4exp::tp_pf_moe_cmb;
    # the shared block is read directly in both expert tiers)
    if(NOT TB AND HIDDEN EQUAL 2048 AND E EQUAL 256 AND INTER EQUAL 512)
      q4_tp_kernel(pf_moe_q4gemm_K${_i}_N${HIDDEN}_CMB SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=0 ${Q4_PF_E1} COMBINE_TP=1 COMBINE_K=${K}
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    # l0-int8's experts on the int8 DPAS (pf_moe_i8.cl): gate||up + SiLU + int8 h (all the card's columns a
    # work-group), the down. The down as
    # one card's with each 8-row block's A a message straight into the DPAS operands (DN_A8, no fragment copies)
    math(EXPR _i8wgn "${_gu} / 32")
    q4_tp_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                 DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn} Q4_EXPERT_TABLE=${TB}
                 OPTIONS -cl-intel-256-GRF-per-thread)
    # the quantiser reading x's fp32 rows and the epilogue quantising h's fp32 value (QUANT_F32 H_F32,
    # fp32_operands.h); `_DUMP` test-only
    q4_tp_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t}_F32 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                 DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                         Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 OPTIONS -cl-intel-256-GRF-per-thread)
    q4_set_test_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t}_F32_DUMP SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                       DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn}
                               Q4_EXPERT_TABLE=${TB} QUANT_F32=1 H_F32=1 RQ_DUMP=1
                       OPTIONS -cl-intel-256-GRF-per-thread)
    q4_tp_kernel(pf_moe_i8dn_K${_i}_N${HIDDEN}${_t} SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                 DEFINES PF_MOE_I8_DN=1 K=${_i} N=${HIDDEN} EXPERTS=${E} NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1 Q4_EXPERT_TABLE=${TB}
                 OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
  math(EXPR _pf_lanes "${E} / 2")
  q4_tp_kernel(q4_pf_moe_combine_tp_E${E}_T${K}_D${HIDDEN} SOURCE ${Q4_CL}/q4_pf_moe.cl
               DEFINES PF_E=${E} PF_K=${K} PF_WG=${_pf_lanes} PF_EPL=2 PF_D=${HIDDEN} PF_INTER=${INTER} TM=32 KC=2048
                       PF_COMBINE_TP=1)
  # the fold of the two cards' partials (_S2 the mixers' fp32, _B2 the MoE's bf16; _NN without the norm) at each chunk
  # width, and the head's row (_B2 at M 1)
  q4_tp_kernel(q4_hc_combine_norm_M1_B2${_h} SOURCE ${Q4_CL}/q4_hc.cl
               DEFINES ${CTRL_DEFINES} M=1 ${_hd} HC_SRC=4 SRC_S=2 HC_NORM=1)
  # the partial sums crossing as int8 rows (runtime/prefill/tp_i8_sums.h): the two cards' halves added, folded by _Y
  if(E GREATER 0)
    q4_tp_kernel(pf_tp_i8_K${HIDDEN} SOURCE ${Q4_PF_REUSE}/pf_tp_i8.cl DEFINES K=${HIDDEN})
    q4_tp_bind(q4_hc_combine_norm_M1_Y${_h})
    math(EXPR _lt "${LOW} % 256")
    foreach(C 2048 4096 8192 16384)
      q4_tp_bind(q4_hc_combine_norm_M${C}_Y${_h})
      q4_tp_bind(q4_hc_combine_norm_M${C}_Y_NN${_h})
      if(_lt EQUAL 0)
        q4_tp_bind(q4_hc_combine_norm_M${C}_Y${_h}_RS)
      endif()
    endforeach()
  endif()
  foreach(C 2048 4096 8192 16384)
    foreach(src "S2 1 1" "B2 4 0")
      separate_arguments(f UNIX_COMMAND "${src}")
      list(GET f 0 tag)
      list(GET f 1 hs)
      list(GET f 2 rne)   # _S2 rounds each card's fp32 partial first: _B2's fold (q4_hc.cl SRC_RNE)
      q4_tp_kernel(q4_hc_combine_norm_M${C}_${tag}${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1)
      q4_tp_kernel(q4_hc_combine_norm_M${C}_${tag}_NN${_h} SOURCE ${Q4_CL}/q4_hc.cl
                   DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=0)
      math(EXPR _lt "${LOW} % 256")
      if(_lt EQUAL 0)   # the rows' rstd for the norm folded into the GEMMs' loads (kernels::qwen4exp::pf_hc_norm_load)
        q4_tp_kernel(q4_hc_combine_norm_M${C}_${tag}${_h}_RS SOURCE ${Q4_CL}/q4_hc.cl
                     DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1 HC_RSTD=1)
        foreach(n pf_gemm_T0_R_M128_T2 pf_gemm_T0_R_M64_T2 pf_gemm_T0_R_M128_T2_NA${HIDDEN} pf_gemm_T0_HCFIN_R_NA${HIDDEN})
          q4_tp_bind(${n})
        endforeach()
      else()   # the down's whole slab at 64 rows a work-group (kernels::pf_gemm_m64_variant)
        q4_tp_bind(pf_gemm_T0_R_M64)
      endif()
      if(C EQUAL 4096)   # the kernels test's --bench-hc-norm twin
        q4_set_test_kernel(q4_hc_combine_norm_M${C}_${tag}${_h}_W256 SOURCE ${Q4_CL}/q4_hc.cl
                           DEFINES ${CTRL_DEFINES} M=${C} ${_hd} HC_SRC=${hs} SRC_RNE=${rne} SRC_S=2 HC_NORM=1 HC_SG=0)
      endif()
    endforeach()
  endforeach()
  # the l0-int8 walk's quantisers at the card's K (pf_requant_rot / pf_gemm_i8 are shape-free)
  foreach(_k ${HIDDEN} ${_z} ${_q})
    q4_tp_bind(pf_quant_had_K${_k})
  endforeach()

  # --- the W8A16 export (int8 g64 GPTQ everywhere the int4 export is int4; two or four cards only) --------------------
  # kernels::qwen4exp::x8_variant's names: the expert binaries of every list and pass above + _X8 (EXP_BITS 8), the
  # dense linears at layout 4 (gemv / gemm_sm / gemm_sm_wide / the slabs _L4, the 16-, 32- and 64-row lists' gemm_sm rows
  # kSmallMTuning's layout-4 copies of the card's), the MTP head's experts (one card's width, its bf16 shared expert)
  if(Q4_SET STREQUAL "q4m")
    set(_x8 EXP_BITS=8)
    set(_x8_sm "")   # the card's layout-4 kSmallMTuning builds: gemm_sm_names_test's list
    if(E EQUAL 256 AND HIDDEN EQUAL 2048)   # the head's one-card MoE: add_q4_shape_set's K splits
      set(_hmd MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=2 DN_KS=1)
    else()
      set(_hmd MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${INTER} UP_KS=4 DN_KS=2)
    endif()
    foreach(MM IN LISTS ROWS)
      # the card's linears at every row count on their gemm_sm rows (kSmallMTuning's layout-4 copies, kSmWide16W64), as
      # the int4 card's, so a row's bits do not depend on the list
      add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvz} 1 4 G256)
      q4_tp_bind(${GEMM_SM_NAME})
      list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
      add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvg} 2 4 G256)
      q4_tp_bind(${GEMM_SM_NAME})
      list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
      add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG)      # the row's plain build (gemm_sm_names_test)
      list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
      add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG TP)   # o_proj / out_proj with the send
      q4_tp_bind(${GEMM_SM_NAME})
      if(MM EQUAL 1 OR MM EQUAL 4)   # qwen4exp_kernels_test's layout-4 gemv against the fp64 dequant (no list binds it)
        add_gemv_variant(${MM} ${HIDDEN} ${_qkvz} 1 4)
      endif()
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TP_L_X8 SOURCE ${Q4_CL}/q4_moe.cl DEFINES M=${MM} ${_md} ${_x8})
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_TP_L_X8 SOURCE ${Q4_CL}/q4_moe.cl
                   DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 ${_x8})
      # the union read at every M with the gate||up on the DPAS (U_DPAS), as the int4 card's
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TP_L_U_X8 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES M=${MM} ${_md} U_DPAS=1 ${_x8})
      q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_TP_L_U_X8 SOURCE ${Q4_CL}/q4_moe_union.cl
                   DEFINES M=${MM} ${_md} Q4_EXPERT_TABLE=1 U_DPAS=1 ${_x8})
      if(B70_MTP)   # the MTP head on its card: a draft step, or one over 2..4 requests
        q4_tp_kernel(q4_moe_M${MM}_E${E}_T${K}_D${HIDDEN}_I${INTER}_SHB_X8 SOURCE ${Q4_CL}/q4_moe.cl
                     DEFINES M=${MM} ${_hmd} SHARED_BF16=1 ${_x8})
      endif()
    endforeach()
    if(B70_MTP AND B70_VERIFY_M8)
      foreach(MM 5 6 7 8 16)
        add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvz} 1 4 G256)
        q4_tp_bind(${GEMM_SM_NAME})
        list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
        add_gemm_sm_variant(${MM} ${HIDDEN} ${_qkvg} 2 4 G256)
        q4_tp_bind(${GEMM_SM_NAME})
        list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
        add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG)      # the row's plain build (gemm_sm_names_test)
        list(APPEND _x8_sm kernel_${GEMM_SM_NAME})
        add_gemm_sm_variant(${MM} ${_q} ${HIDDEN} 1 4 WG TP)   # o_proj / out_proj with the send
        q4_tp_bind(${GEMM_SM_NAME})
        set(_ud M=${MM} MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                MOE_TP_FIN=1 ${_x8})
        set(_ug "")
        if(MM EQUAL 16)
          set(_ug ${Q4_PL_GRF})
        endif()
        q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PL_X8 SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud} ${_ug})
        q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_TBL_U_PL_X8 SOURCE ${Q4_CL}/q4_moe_union.cl
                     DEFINES ${_ud} Q4_EXPERT_TABLE=1 ${_ug})
        q4_tp_kernel(q4_moe_M${MM}_${_moe}_SH4_U_PL_HCT_X8 SOURCE ${Q4_CL}/q4_moe_union.cl
                     DEFINES ${_ud} ${CTRL_DEFINES} HC_TAIL=1)
      endforeach()
      set(_ud32 M=32 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1 ${_x8})
      q4_tp_kernel(q4_moe_M32_${_moe}_SH4_U_PLR_X8 SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud32})
      q4_tp_kernel(q4_moe_M32_${_moe}_SH4_TBL_U_PLR_X8 SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud32} Q4_EXPERT_TABLE=1)
      # the 64-row list over nine to sixteen requests: the int4 card's 64-row builds _X8 / at layout 4
      set(_ud64 M=64 MOE_E=${E} MOE_K=${K} HIDDEN=${HIDDEN} INTER=${_i} UP_KS=4 DN_KS=1 SHARED_BF16=0 UNION_PLAN=1
                MOE_TP_FIN=1 PL_ROWS=1 PL_DPAS=1 ${_x8})
      q4_tp_kernel(q4_moe_M64_${_moe}_SH4_U_PLR_X8 SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud64})
      q4_tp_kernel(q4_moe_M64_${_moe}_SH4_TBL_U_PLR_X8 SOURCE ${Q4_CL}/q4_moe_union.cl DEFINES ${_ud64} Q4_EXPERT_TABLE=1)
      foreach(row "${HIDDEN} ${_qkvz} 1 4 rc32" "${HIDDEN} ${_qkvg} 2 4 rc32" "${_q} ${HIDDEN} 1 4 rc32 WG"
                  "${_q} ${HIDDEN} 1 4 rc32 WG TP")
        separate_arguments(f UNIX_COMMAND "${row}")
        add_gemm_sm_wide_variant(32 ${f})
        add_gemm_sm_wide_variant(64 ${f})
      endforeach()
      foreach(MW 32 64)
        foreach(n gemm_sm_wide_M${MW}_K${HIDDEN}_N${_qkvz}_S1_L4_rc32_pf1_g256
                  gemm_sm_wide_M${MW}_K${HIDDEN}_N${_qkvg}_S2_L4_rc32_pf1_g256
                  gemm_sm_wide_M${MW}_K${_q}_N${HIDDEN}_S1_L4_wg_rc32_pf1_g256_tp)
          q4_tp_bind(${n})
        endforeach()
        list(APPEND _x8_sm kernel_gemm_sm_wide_M${MW}_K${HIDDEN}_N${_qkvz}_S1_L4_rc32_pf1_g256
                           kernel_gemm_sm_wide_M${MW}_K${HIDDEN}_N${_qkvg}_S2_L4_rc32_pf1_g256
                           kernel_gemm_sm_wide_M${MW}_K${_q}_N${HIDDEN}_S1_L4_wg_rc32_pf1_g256)
      endforeach()
    endif()
    set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${_x8_sm})
    # the prompt pass: the card's slabs at layout 4, the experts' GEMMs (bf16 pass and l0-int8) _X8
    foreach(row "${HIDDEN} ${_qkvz}" "${HIDDEN} ${_qkvg}" "${_z} ${HIDDEN}" "${_q} ${HIDDEN}")
      separate_arguments(f UNIX_COMMAND "${row}")
      list(GET f 0 _k)
      list(GET f 1 _n)
      math(EXPR _tail "${_n} % 1024")
      if(_tail EQUAL 0)
        q4_tp_kernel(pf_dequant_slab_K${_k}_N${_n}_L4 SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl DEFINES K=${_k} N=${_n} LAYOUT=4)
        q4_tp_kernel(pf_dequant_slab_K${_k}_N${_n}_L4_BS SOURCE ${Q4_PF_REUSE}/pf_dequant_slab.cl
                     DEFINES K=${_k} N=${_n} LAYOUT=4 BLOCK_STORE=1)
      else()
        q4_tp_kernel(pf_int4_slab_K${_k}_N${_n}_L4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/slab_dequant_int4.cl
                     DEFINES K=${_k} N=${_n} LAYOUT=4)
      endif()
    endforeach()
    foreach(TB 0 1)
      set(_t "")
      if(TB)
        set(_t _TBL)
      endif()
      q4_tp_kernel(pf_moe_q4gemm_K${HIDDEN}_N${_gu}_SILU${_t}_SHX_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=4 Q4_EXPERT_TABLE=${TB} SH_X=1
                           ${Q4_PF_E1} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(pf_moe_q4gemm_K${HIDDEN}_N${_gu}_SILU${_t}_AIX_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_EPI=1 SILU_SIG=1 WGN=16 Q4_EXPERT_TABLE=${TB} A_IDX=1
                           ${Q4_PF_E1} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(pf_moe_q4gemm_K${_i}_N${HIDDEN}${_t}_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                   DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=${TB} ${Q4_PF_E1} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      if(NOT TB)
        q4_tp_kernel(pf_moe_q4gemm_K${_i}_N${HIDDEN}_CMB_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_q4gemm.cl
                     DEFINES K=${_i} N=${HIDDEN} EXPERTS=${E} Q4_EXPERT_TABLE=0 ${Q4_PF_E1} COMBINE_TP=1 COMBINE_K=${K}
                             ${_x8}
                     OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      math(EXPR _i8wgn "${_gu} / 32")
      q4_tp_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t}_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                   DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn} Q4_EXPERT_TABLE=${TB}
                           ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(pf_moe_i8gu_K${HIDDEN}_N${_gu}${_t}_F32_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                   DEFINES PF_MOE_I8_GU=1 K=${HIDDEN} N=${_gu} EXPERTS=${E} SILU_SIG=1 WGN=${_i8wgn} Q4_EXPERT_TABLE=${TB}
                           QUANT_F32=1 H_F32=1 ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
      q4_tp_kernel(pf_moe_i8dn_K${_i}_N${HIDDEN}${_t}_X8 SOURCE ${Q4_PF_REUSE}/pf_moe_i8.cl
                   DEFINES PF_MOE_I8_DN=1 K=${_i} N=${HIDDEN} EXPERTS=${E} NB=4 WGN=1 WGR=2 WGM=2 DN_A8=1
                           Q4_EXPERT_TABLE=${TB} ${_x8}
                   OPTIONS -cl-intel-256-GRF-per-thread)
    endforeach()
    q4_tp_kernel(pf_requant_rot_L4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_int8.cl
                 DEFINES PF_REQUANT_ROT=1 LAYOUT=4 FWHT_FMA=1)
  endif()
endfunction()
if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4d)
    add_q4_shape_set(5120 640 24 4 16 48 16 256 0 0 0 0 0 17408 4 1 0)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    set(Q4_SET q4m)
    add_q4_shape_set(2048 256 16 2 16 32 4 128 256 8 512 16 128 0 0 0 1)
    if(B70_TP)
      add_q4_shape_set_tp(2048 256 16 2 16 32 256 8 512 16 0 1)
    endif()
  endif()
endif()
# ==== The qwen4_exp shape sets ==== (end) ====

add_subdirectory(prefill)
add_subdirectory(vision)

# ==== The qwen4_exp shape sets on the KV page pool (`--max-num-seqs`) ==== (begin) ====
# Each paged twin is its contiguous binary's command line (as add_ocloc_kernel recorded it) plus
# -DKV_PAGED, named kernels::kv_paged's `_PG<page>` - the pool block's rule above, at a set's heads: the decode / verify
# rows 1..4, the 16-row list and a drafter's 8-row lists 5..8 where the set builds them (attn_prep, its MTP head's _S1,
# q4_qsa_attn, the indexer), the prompt pass's indexer at
# its chunk widths (2048, 4096, 8192), its writer, dense flash and sparse flash, the MTP head's kv-only writer, and a MoE set's
# tensor-parallel card at half the heads (rows 1..4 and 16); with KV8 (a MoE set, B70_KV8) each of those writers and readers'
# int8 KV form too (the prompt pass's writer and sparse flash also as _I8S). A twin another block builds (a shared
# name) is that block's. B70_Q4EXP_POOL_KERNELS_<set> lists the set's (tests/kernels/qwen4exp_pool_names_test.cc).
function(add_paged_twin NAME PROP)
  set(_n ${NAME}_PG${KV_PAGE})
  set_property(GLOBAL APPEND PROPERTY ${PROP} kernel_${_n})
  if(TARGET kernel_${_n})
    return()
  endif()
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
  if(NOT _a)
    message(FATAL_ERROR "add_paged_twin(${NAME}): no add_ocloc_kernel line builds it")
  endif()
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(${_n} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} KV_PAGED=${KV_PAGE} OPTIONS ${P_OPTIONS}
                   INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
endfunction()
# Muse Glimmer 1.5's global layers on the pool, one card's widths and a card of two's: the kernels that read or write
# the cache by position (muse/muse_prep.cl's muse_attn_prep and muse_kv_widen, muse/muse_attn.cl).
foreach(_m 1 2 4 8 16)
  foreach(_n muse_prep_M${_m}_W0 muse_prep_M${_m}_W0_TP muse_attn_M${_m}_T128_Q32KV2_F muse_attn_M${_m}_T128_Q16KV1_F)
    add_paged_twin(${_n} B70_MUSE_POOL_TARGETS)
  endforeach()
endforeach()
add_paged_twin(muse_prep_M4096_W0 B70_MUSE_POOL_TARGETS)
add_paged_twin(muse_prep_M4096_W0_TP B70_MUSE_POOL_TARGETS)
get_property(_muse_pool_kernels GLOBAL PROPERTY B70_MUSE_POOL_TARGETS)
set(B70_MUSE_POOL_KERNELS ${_muse_pool_kernels} CACHE INTERNAL "Muse Glimmer 1.5 KV page pool device binaries")
# The list over several requests' verifies at a list's rows: NAME's paged twin over every run in one launch, its
# command line + RUNS=<N> (N 4, 8 for a tp card's 32-row list, 16 for its 64-row one; the segment table: attn.cl /
# kv8.cl's attn_prep, q4_qsa.cl's and q4_qsa_attn.cl's RUNS, src/kernels/runs_table.h), as NAME_RUNS<N>_PG<page>. With
# FROM (q4_qsa's 4-row decode form): FROM's command line at NAME's rows. A twin another block builds (a shared name)
# is that block's.
function(add_runs_twin NAME PROP N)
  set(_n ${NAME}_RUNS${N}_PG${KV_PAGE})
  set_property(GLOBAL APPEND PROPERTY ${PROP} kernel_${_n})
  if(TARGET kernel_${_n})
    return()
  endif()
  set(_from ${NAME})
  if(ARGC GREATER 3)
    set(_from ${ARGV3})
  endif()
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${_from})
  if(NOT _a)
    message(FATAL_ERROR "add_runs_twin(${_from}): no add_ocloc_kernel line builds it")
  endif()
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  if(ARGC GREATER 3)
    string(REGEX MATCH "_M([0-9]+)_" _m ${NAME})
    list(FILTER P_DEFINES EXCLUDE REGEX "^M=")
    list(APPEND P_DEFINES M=${CMAKE_MATCH_1})
  endif()
  add_ocloc_kernel(${_n} SOURCE ${P_SOURCE} DEFINES ${P_DEFINES} KV_PAGED=${KV_PAGE} RUNS=${N} OPTIONS ${P_OPTIONS}
                   INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
endfunction()
# (QH KVH: the set's heads; IDX: its indexer tag (kernels::qwen4exp::qsa_tag); TPQ TPKV: its card's heads, or 0; KV8:
# the int8 KV forms too; MR: the twins of the target's _MR binaries instead (the set's call with MR 0 makes the plain
# ones' and the shared ones'); RUNS: a MoE set's lists over several requests; then the indexer's width, the 16-row
# list's pitch)
function(add_q4_shape_set_pool SET QH KVH IDX TPQ TPKV KV8 MR RUNS)
  if(NOT B70_KV8)
    set(KV8 0)
  endif()
  set(_mr "")   # add_q4_shape_set's MR: the target's M-RoPE binaries carry the _MR tag
  if(MR)
    set(_mr _MR)
  endif()
  set(_p B70_Q4EXP_POOL_KERNELS_${SET})
  set(_a "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 2))
    set(_a _Q${QH}KV${KVH})
  endif()
  set(_f "")
  if(NOT (QH EQUAL 24 AND KVH EQUAL 4))
    set(_f _Q${QH}KV${KVH})
  endif()
  set(_rows 1)
  if(B70_MTP)
    list(APPEND _rows 2 3 4)
    if(B70_VERIFY_M8)
      list(APPEND _rows 16)
      # the drafter's 8-row verify lists (M = 5..8) where the set builds them (q4m: its DFlash 2 drafter)
      get_property(_v8 GLOBAL PROPERTY B70_OCLOC_ARGS_q4_qsa_attn_M8_T32${_a})
      if(_v8 AND NOT _a STREQUAL "")
        list(APPEND _rows 5 6 7 8)
      endif()
    endif()
  endif()
  foreach(MM IN LISTS _rows)
    foreach(n attn_prep_M${MM}${_f}${_mr} attn_prep_M${MM}${_f}_S1 q4_qsa_attn_M${MM}_T32${_a})
      add_paged_twin(${n} ${_p})
    endforeach()
    if(KV8)   # the int8 forms; a set with a heads tag binds the attention's DPAS one (kernels::qwen4exp::qsa_kv8_dpas)
      set(_qa q4_qsa_attn_M${MM}_T32${_a}_KV8)
      if(NOT _a STREQUAL "")
        set(_qa ${_qa}_DP)
      endif()
      foreach(n attn_prep_M${MM}${_f}${_mr}_KV8 attn_prep_M${MM}${_f}_S1_KV8 ${_qa})
        add_paged_twin(${n} ${_p})
      endforeach()
    endif()
    if(MM GREATER 4)
      add_paged_twin(q4_qsa_M${MM}_T512_W1024${IDX}${_mr}_PF_I4H_LD${ARGN} ${_p})
    else()
      add_paged_twin(q4_qsa_M${MM}_T512_W1024${IDX}${_mr}_I4H ${_p})
    endif()
    # the card's 5..8-row forms where its 8-row lists are built (q4m tp beside its drafter, several requests)
    set(_tp8 "")
    if(MM GREATER 4 AND MM LESS 9)
      get_property(_tp8 GLOBAL PROPERTY B70_OCLOC_ARGS_attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr})
    endif()
    if(TPQ GREATER 0 AND B70_TP AND (MM LESS 5 OR MM EQUAL 16 OR _tp8))
      foreach(n attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr} q4_qsa_attn_M${MM}_T32_Q${TPQ}KV${TPKV})
        add_paged_twin(${n} ${_p})
      endforeach()
      if(KV8)
        add_paged_twin(attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr}_KV8 ${_p})
        add_paged_twin(q4_qsa_attn_M${MM}_T32_Q${TPQ}KV${TPKV}_KV8_DP ${_p})
      endif()
    endif()
    # a MoE set's lists over several requests' verifies (16 rows, and 8 for two at 4 rows beside the drafter): the
    # K / V write, the indexer and selection (runs of at most 4 rows) and the attention one launch over every run
    # (RUNS), one card and its tp card
    if(RUNS AND (MM EQUAL 16 OR (MM EQUAL 8 AND _v8)))
      set(_r attn_prep_M${MM}${_f}${_mr} q4_qsa_attn_M${MM}_T32${_a})
      if(KV8)
        list(APPEND _r attn_prep_M${MM}${_f}${_mr}_KV8 q4_qsa_attn_M${MM}_T32${_a}_KV8_DP)
      endif()
      if(MM EQUAL 16)   # the MTP head's K / V write over the 16-row list's runs (its q||gate||k||v bf16: _S1)
        list(APPEND _r attn_prep_M16${_f}_S1)
        if(KV8)
          list(APPEND _r attn_prep_M16${_f}_S1_KV8)
        endif()
      endif()
      if(TPQ GREATER 0 AND B70_TP AND (MM EQUAL 16 OR _tp8))
        list(APPEND _r attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr} q4_qsa_attn_M${MM}_T32_Q${TPQ}KV${TPKV})
        if(KV8)
          list(APPEND _r attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr}_KV8 q4_qsa_attn_M${MM}_T32_Q${TPQ}KV${TPKV}_KV8_DP)
        endif()
      endif()
      foreach(n IN LISTS _r)
        add_runs_twin(${n} ${_p} 4)
      endforeach()
      add_runs_twin(q4_qsa_M${MM}_T512_W1024${IDX}${_mr}_I4H ${_p} 4 q4_qsa_M4_T512_W1024${IDX}${_mr}_I4H)
    endif()
  endforeach()
  # q4m's tp card's 32-row list over five to eight requests: the same three over up to 8 runs
  get_property(_tp32 GLOBAL PROPERTY B70_OCLOC_ARGS_attn_prep_M32_Q${TPQ}KV${TPKV}${_mr})
  if(RUNS AND _tp32)
    set(_r attn_prep_M32_Q${TPQ}KV${TPKV}${_mr} q4_qsa_attn_M32_T32_Q${TPQ}KV${TPKV})
    if(KV8)
      list(APPEND _r attn_prep_M32_Q${TPQ}KV${TPKV}${_mr}_KV8 q4_qsa_attn_M32_T32_Q${TPQ}KV${TPKV}_KV8_DP)
    endif()
    foreach(n IN LISTS _r)
      add_runs_twin(${n} ${_p} 8)
      string(REPLACE "_M32" "_M64" _n64 ${n})   # its 64-row list over nine to sixteen requests: up to 16 runs
      add_runs_twin(${_n64} ${_p} 16 ${n})
    endforeach()
    add_runs_twin(q4_qsa_M32_T512_W1024${IDX}${_mr}_I4H ${_p} 8 q4_qsa_M4_T512_W1024${IDX}${_mr}_I4H)
    add_runs_twin(q4_qsa_M64_T512_W1024${IDX}${_mr}_I4H ${_p} 16 q4_qsa_M4_T512_W1024${IDX}${_mr}_I4H)
  endif()
  # q4m's one-card 32-row list over five to eight requests beside the drafter: the same three at one card's heads,
  # each its 16-row list's command line at 32 rows over up to 8 runs (the indexer's twin is the tp card's: one name)
  if(RUNS AND SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    set(_r attn_prep_M16${_f}${_mr} q4_qsa_attn_M16_T32${_a})
    if(KV8)
      list(APPEND _r attn_prep_M16${_f}${_mr}_KV8 q4_qsa_attn_M16_T32${_a}_KV8_DP)
    endif()
    foreach(n IN LISTS _r)
      string(REPLACE "_M16" "_M32" _n32 ${n})
      add_runs_twin(${_n32} ${_p} 8 ${n})
    endforeach()
    add_runs_twin(q4_qsa_M32_T512_W1024${IDX}${_mr}_I4H ${_p} 8 q4_qsa_M4_T512_W1024${IDX}${_mr}_I4H)
  endif()
  # q4m's narrow lists beside those (every request at 1 or 2 rows): one card's 8 and 16 rows over up to 8 runs, the tp
  # card's 8 and 16 over up to 8, 16 and 32 over up to 16 - each its M-row command line over more runs
  if(RUNS AND SET STREQUAL "q4m" AND B70_MTP AND B70_VERIFY_M8)
    foreach(_mr_r 8:8 16:8 16:16 32:16)
      string(REPLACE ":" ";" _mr_r ${_mr_r})
      list(GET _mr_r 0 MM)
      list(GET _mr_r 1 R)
      set(_r "")
      if(R EQUAL 8 AND MM LESS 32)   # one card's
        list(APPEND _r attn_prep_M${MM}${_f}${_mr} q4_qsa_attn_M${MM}_T32${_a})
        if(KV8)
          list(APPEND _r attn_prep_M${MM}${_f}${_mr}_KV8 q4_qsa_attn_M${MM}_T32${_a}_KV8_DP)
        endif()
      endif()
      if(TPQ GREATER 0 AND B70_TP)
        list(APPEND _r attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr} q4_qsa_attn_M${MM}_T32_Q${TPQ}KV${TPKV})
        if(KV8)
          list(APPEND _r attn_prep_M${MM}_Q${TPQ}KV${TPKV}${_mr}_KV8 q4_qsa_attn_M${MM}_T32_Q${TPQ}KV${TPKV}_KV8_DP)
        endif()
      endif()
      foreach(n IN LISTS _r)
        add_runs_twin(${n} ${_p} ${R})
      endforeach()
      if(_r)
        add_runs_twin(q4_qsa_M${MM}_T512_W1024${IDX}${_mr}_I4H ${_p} ${R} q4_qsa_M4_T512_W1024${IDX}${_mr}_I4H)
      endif()
    endforeach()
  endif()
  foreach(C 2048 4096 8192 16384)   # the set's walk widths
    add_paged_twin(q4_qsa_M${C}_T512_W256${IDX}${_mr}_PF_I4H ${_p})
  endforeach()
  set(_pf pf_attn_prep_q16${_f}${_mr} pf_flash_attn${_f} q4_pf_sparse_attn_Q${QH}KV${KVH})
  if(B70_MTP)
    list(APPEND _pf pf_attn_prep_q16${_f}_KVO)
  endif()
  if(TPQ GREATER 0 AND B70_TP)
    list(APPEND _pf pf_attn_prep_q16_Q${TPQ}KV${TPKV}${_mr} pf_flash_attn_Q${TPQ}KV${TPKV} q4_pf_sparse_attn_Q${TPQ}KV${TPKV})
  endif()
  foreach(n IN LISTS _pf)
    add_paged_twin(${n} ${_p})
  endforeach()
  if(KV8)   # the int8 forms of the prompt pass's (kernels::kv8_variant's names)
    set(_t ${_f})
    if(TPQ GREATER 0 AND B70_TP)
      list(APPEND _t _Q${TPQ}KV${TPKV})
    endif()
    foreach(t IN LISTS _t)
      foreach(n pf_attn_prep_kv8${t}${_mr} pf_attn_prep_kv8${t}${_mr}_I8S pf_flash_attn_kv8${t})
        add_paged_twin(${n} ${_p})
      endforeach()
    endforeach()
    foreach(t Q${QH}KV${KVH} Q${TPQ}KV${TPKV})
      if(NOT t STREQUAL "Q0KV0" AND (t STREQUAL "Q${QH}KV${KVH}" OR B70_TP))
        add_paged_twin(q4_pf_sparse_attn_${t}_KV8 ${_p})
        add_paged_twin(q4_pf_sparse_attn_${t}_KV8_I8S ${_p})
        add_paged_twin(q4_pf_sparse_attn_${t}_KV8_I8SQ ${_p})
      endif()
    endforeach()
    if(B70_MTP)
      add_paged_twin(pf_attn_prep_kv8${_f}_KVO ${_p})
    endif()
  endif()
endfunction()
if(B70_Q4EXP)
  if("q4d" IN_LIST B70_Q4_SHAPES)
    add_q4_shape_set_pool(q4d 24 4 _H16D256 0 0 0 0 0 4352)
  endif()
  if("q4m" IN_LIST B70_Q4_SHAPES)
    add_q4_shape_set_pool(q4m 16 2 "" 8 1 1 0 1 640)
    add_q4_shape_set_pool(q4m 16 2 "" 8 1 1 1 1 640)   # the M-RoPE twins' (a start with a vision tower binds them)
  endif()
endif()
# Qwen4-35B-A3B: mirror the packed-cache readers and writers, including
# paged and multi-request variants. The gate and indexer use no K/V codes.
if(B70_Q4EXP AND B70_KV8 AND "q4m" IN_LIST B70_Q4_SHAPES)
  get_property(_names GLOBAL PROPERTY B70_KERNEL_NAMES)
  foreach(_v IN LISTS _names)
    if(_v MATCHES "^(attn_prep_M[0-9]+_Q(16KV2|8KV1).*_KV8|q4_qsa_attn_M[0-9]+_T32_Q(16KV2|8KV1)_KV8_DP|pf_(attn_prep|flash_attn)_kv8_Q(16KV2|8KV1)|q4_pf_sparse_attn_Q(16KV2|8KV1)_KV8)")
      get_property(_args GLOBAL PROPERTY B70_OCLOC_ARGS_${_v})
      cmake_parse_arguments(K "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_args})
      # The paged dense flash needs extra registers for page addressing and
      # nibble expansion. Halve its tile to avoid spilling on B580.
      if(_v MATCHES "^pf_flash_attn_kv8_.*_PG")
        list(TRANSFORM K_DEFINES REPLACE "^KT=64$" "KT=32")
      endif()
      add_ocloc_kernel(${_v}_INT4 SOURCE ${K_SOURCE} DEFINES ${K_DEFINES} KV4=1
                       DEPENDS ${K_DEPENDS} OPTIONS ${K_OPTIONS} INTERNAL_OPTIONS ${K_INTERNAL_OPTIONS})
    endif()
  endforeach()
endif()
# ==== The qwen4_exp shape sets on the KV page pool ==== (end) ====

b70_variant(kolibri_prefill NAME pf_gemm_T0 BUILD_IF B70_KOLIBRI)
b70_variant(kolibri_prefill NAME ${KOL_ROUTE} BUILD_IF B70_KOLIBRI)
b70_write_variant_table(kolibri_prefill kernels::kolibri kPrefillVariants B70_KOLIBRI_PREFILL_KERNELS)

# Release-format expert linears at Inkling's shapes. The route and activation
# variants are selected separately by the model runtime.
foreach(fmt NVFP4 MXFP8)
  if(fmt STREQUAL "NVFP4")
    set(wfmt 1)
  else()
    set(wfmt 2)
  endif()
  add_ocloc_kernel(kol_moe_E128_T8_D2304_I1152_${fmt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                   DEFINES WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1 MOE_SHARED=0)
  add_ocloc_kernel(pf_moe_q4gemm_K2304_N2304_SILU_${fmt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_q4gemm.cl
                   DEFINES WFMT=${wfmt} K=2304 N=2304 EXPERTS=128 SILU_EPI=1 WGN=4
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pf_moe_q4gemm_K1152_N2304_${fmt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_q4gemm.cl
                   DEFINES WFMT=${wfmt} K=1152 N=2304 EXPERTS=128 WGN=4
                   OPTIONS -cl-intel-256-GRF-per-thread)
  # The prompt pass's expert GEMMs: their sums stored rounded once to bf16.
  b70_variant(inkling2_prefill ROLE prefill_expert ${wfmt} 1 NAME pf_moe_q4gemm_K2304_N2304_BF16_INK_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_q4gemm.cl
              DEFINES WFMT=${wfmt} K=2304 N=2304 EXPERTS=128 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1 OUT_BF16_LANES=1
                           INK_PREFILL=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(inkling2_prefill ROLE prefill_expert ${wfmt} 0 NAME pf_moe_q4gemm_K1152_N2304_BF16_INK_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_q4gemm.cl
              DEFINES WFMT=${wfmt} K=1152 N=2304 EXPERTS=128 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1 OUT_BF16_LANES=1
                           INK_PREFILL=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(expert_fp_bytes_${fmt} SOURCE ${CMAKE_SOURCE_DIR}/tests/kernels/expert_fp_bytes.cl
                   DEFINES WFMT=${wfmt} DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/expert_fp.h)
endforeach()
b70_variant(inkling2_prefill ROLE prefill_sort NAME pf_moe_sort_mw_E128_T8_INK
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_sort_mw.cl
            DEFINES EXPERTS=128 TOP_K=8 TM=32 TB=32 MI=256 INK_PREFILL=1)
b70_variant(inkling2_prefill ROLE prefill_moe NAME kol_pf_moe_E128_T8_D2304_I1152_INK_BF16
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_moe.cl
            DEFINES PF_E=128 PF_K=8 PF_WG=128 PF_EPL=1 PF_D=2304 PF_INTER=1152 TM=32 KC=2048 INK_PREFILL=1)
foreach(window "W1024_R4096;1024;4096;1" "F;0;0;0")
  list(GET window 0 tag)
  list(GET window 1 w)
  list(GET window 2 ring)
  list(GET window 3 local)
  b70_variant(inkling2_prefill ROLE prefill_attn ${local} NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=${w} RING=${ring} INK_PREFILL=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  # the gated output as fp32 rows for o_proj's quantiser (OUT_F32, `_F32`: the int8 prompt pass's operands from fp32);
  # the `_F32` forms below likewise, bound by no table
  add_ocloc_kernel(kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                   DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=${w} RING=${ring} INK_PREFILL=1
                           OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(inkling2_prefill ROLE prefill_prep NAME ink_prep_Q24KV8_D128_REL16_PREFILL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1)
# the full visits' prompt prep and flash over the int8 cache (`--kv-cache int8`).
b70_variant(inkling2_prefill NAME ink_prep_Q24KV8_D128_REL16_PREFILL_KV8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_KV8=1)
# Several requests: a prompt chunk's full visits written into the request's pages.
b70_variant(inkling2_prefill NAME ink_prep_Q24KV8_D128_REL16_PREFILL_PAGED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 KV_PAGED=2048)
b70_variant(inkling2_prefill NAME ink_prep_Q24KV8_D128_REL16_PREFILL_KV8_PAGED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_KV8=1 KV_PAGED=2048)
b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
            DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
            OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                 DEFINES KT=64 RPW=8 HPW=1 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the PAIR form of the prompt flash, the one the prompt pass binds (two sub-groups on
# 16 rows of a head, each K / V tile feeding both row blocks; a kv head's three q heads a work-group), bitwise the 8-row
# form above (inkling2_pf_attn_test, inkling2_kv8_test).
# KV8_SHARE (int8 cache only): the three heads share one widened K / V tile in SLM.
# HEAVY_FIRST on the full visits: the causal walk's longest row blocks first.
foreach(window "W1024_R4096;1024;4096;0;0" "F;0;0;1;1")
  list(GET window 0 tag)
  list(GET window 1 w)
  list(GET window 2 ring)
  list(GET window 3 exp2)   # the log2 domain where the relative bias is rare (full visits)
  list(GET window 4 heavy)
  b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_PAIR
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                           INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_PAIR_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                           INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy} OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the int8 prompt pass, `--prefill-backend l0-int8`: the same form with int8 scores (KV8_I8S).
b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_I8S_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_KV8_I8S_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# the bf16 and int8-cache split forms as the verify lists' full-visit attention at depth, P as one bf16 operand as
# in the prompt forms.
foreach(v "F_PAIR|PAIR=1;PAIR_K2D=1;PAIR_V2D=1;PV_ONE=1" "F_KV8_PAIR|KV8=1;PAIR=1;KV8_SHARE=1;PV_ONE=1")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  b70_variant(inkling2 NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_VERIFY
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           SPLIT=1 VERIFY=1 ${CTRL_DEFINES}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(inkling2 NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_VERIFY_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           SPLIT=1 VERIFY=1 ${CTRL_DEFINES} KV_PAGED=2048
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# A row step's attention on DPAS (several requests' runs, any row count up to kStepRows: one build a visit kind): the
# verify form over the row table, the window visits on their requests' rings, the full ones through the page table.
# q and P as hi + lo halves (QSPLIT 1, PV_ONE 0): against kol_attn's fp32 q and P the outputs' cosine is 1 - 2e-10 (one
# bf16 q and P: 1 - 2e-7).
foreach(v "W1024_R4096|WINDOW=1024;RING=4096;PAIR_K2D=1;PAIR_V2D=1" "F|WINDOW=0;RING=0;PAIR_K2D=1;PAIR_V2D=1;KV_PAGED=2048"
          "F_KV8|WINDOW=0;RING=0;KV8=1;KV8_SHARE=1;KV_PAGED=2048")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  foreach(heads "Q24KV8|Q_HEADS=24;KV_HEADS=8" "Q12KV4|Q_HEADS=12;KV_HEADS=4")
    string(REPLACE "|" ";" heads "${heads}")
    list(GET heads 0 htag)
    list(REMOVE_AT heads 0)
    b70_variant(inkling2 NAME kol_pf_flash_attn_${htag}_REL16_SINK_GATE_${tag}_PAIR_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                DEFINES KT=64 RPW=16 HPW=3 ${heads} EXP2=0 EAGER=0 INK_PREFILL=1 PAIR=1 PV_ONE=0 QSPLIT=1 SPLIT=1 VERIFY=1
                        ${v} ${CTRL_DEFINES} ${INK_BROW_DEFINES}
                OPTIONS -cl-intel-256-GRF-per-thread)
  endforeach()
endforeach()
# Several requests: the full visits' bound prompt forms reading a request's pages.
foreach(v "F_PAIR|EXP2=1;PAIR=1;PAIR_K2D=1;PAIR_V2D=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_PAIR|EXP2=1;KV8=1;PAIR=1;KV8_SHARE=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_I8S_PAIR|EXP2=1;KV8=1;PAIR=1;KV8_SHARE=1;KV8_I8S=1;PV_ONE=1;HEAVY_FIRST=1")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                      KV_PAGED=2048
              OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_${tag}_PAGED_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           KV_PAGED=2048 OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# the int8 prompt pass's linears - the activation quantiser and the load-time weight rotation at the two Ks
# (hidden 2304, q_n 3072); the GEMM is pf_int8.cl's pf_gemm_i8.
foreach(kk 2304 3072)
  b70_variant(inkling2_prefill NAME ink_int8_K${kk}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_int8.cl DEFINES K=${kk})
  # the quantisers reading fp32 rows (QUANT_F32: the int8 prompt pass's operands from fp32); bound by no table
  add_ocloc_kernel(ink_int8_K${kk}_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_int8.cl
                   DEFINES K=${kk} QUANT_F32=1)
endforeach()
# Two cards' int8 prompt pass: the NVFP4 gate||up on its rotated s4 copy (ink_int8.cl's ink_s4_weight at load) and
# the rows rotated and quantised a row (ink_quant_rot; pf_moe_w4a8.cl INK_S4, its gather in the same binary) -
# whole experts (2,304 columns) and `tp`'s 1,152. A work item's 256 rows on 8 sub-groups along m (WGM), 2 x 32 columns
# along n; the copy has a step every 256 k.
foreach(n 2304 1152)
  b70_variant(inkling2_prefill ROLE prefill_expert_s4 ${n} NAME pf_moe_w4a8_K2304_N${n}_INK_S4
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_w4a8.cl
              DEFINES K=2304 N=${n} EXPERTS=128 INK_S4=1 S4_GK=256 NB=2 WGM=8 WGN=2
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# `tp`'s int8 gate||up: pf_moe_i8.cl's fused form (INK_S4: the rows read in place, rotated and quantised a 64-k group by
# ink_quant_rot_g64, the softcapped SwiGLU in the epilogue, bf16 h), 9 sub-groups of 32 columns a work-group.
# `tp`'s chunks are at most 4,096 rows. Each 32 columns two sub-groups of 32 rows (WGR 2, 128 GRF: 18
# threads a work-group, three an Xe-core's 64).
b70_variant(inkling2_prefill ROLE tp_prefill_expert_i8 NAME pf_moe_i8gu_K2304_N1152_INK_S4
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_i8.cl
            DEFINES PF_MOE_I8_GU=1 K=2304 N=1152 EXPERTS=128 INK_S4=1 WGN=9 WGR=2
            OPTIONS -cl-intel-128-GRF-per-thread)
b70_variant(inkling2_prefill NAME pf_ink_slab
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_dequant_slab.cl DEFINES INK_PREFILL=1)
b70_variant(inkling2_prefill NAME pf_gemm_T0_CS
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm.cl DEFINES TRANSB=0 COL_SCALE=1
            OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(inkling2_prefill NAME pf_gemm_small_A2_B2_S2_INK SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm_small.cl
            DEFINES NA=2 NB=2 SN=2 INK_PREFILL=1)
# the shared prompt-pass builds (prefill/CMakeLists.txt)
foreach(name pf_gemm_T0 pf_gemm_small_A2_B2_S4 pf_gemm_i8 pf_gemm_i8_M128)
  b70_variant(inkling2_prefill NAME ${name})
endforeach()
# the short chunks' int8 linears with their channel scales in the epilogue (no separate scale pass)
b70_variant(inkling2_prefill NAME pf_gemm_small_A2_B2_S4_CS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm_small.cl
            DEFINES NA=2 NB=2 SN=4 COL_SCALE=1)
b70_variant(inkling2_prefill NAME pf_gemm_small_A2_B2_S2_INK_CS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_gemm_small.cl
            DEFINES NA=2 NB=2 SN=2 INK_PREFILL=1 COL_SCALE=1)

# Inkling decode and verify: the rows of the inkling2 kernel table (cmake/kernel_table.cmake; kernels::inkling2's
# name functions read them). The format-only variants above are also used by the expert byte test. The capped variants
# here implement Inkling's epilogue.
set(INKLING_SMALL_M "")
foreach(M RANGE 1 8)
  # The controllers' down projection (K 4608 -> 64) is one column tile a work-group with 16 K slices
  # (kernels::inkling2::controller), the up projection (K 64) whole columns; both on the DPAS at every row count.
  foreach(ctrl "4608;64;1;16;16;_C16_S16;1" "64;2304;2;64;1;;0")
    list(GET ctrl 0 k)
    list(GET ctrl 1 n)
    list(GET ctrl 2 phase)
    list(GET ctrl 3 cols)
    list(GET ctrl 4 ksplit)
    list(GET ctrl 5 tag)
    list(GET ctrl 6 down)
    b70_variant(inkling2 ROLE controller ${M} ${down} ${cols} ${ksplit} NAME gemv_bf16_M${M}_K${k}_N${n}${tag}_INKCTRL
                SOURCE ${GEMV_BF16_CL}
                DEFINES M=${M} K=${k} N=${n} COLS_PER_WG=${cols} KSPLIT=${ksplit} INK_CONTROLLER=${phase}
                        GEMV_AHEAD=4 BF16_DPAS=1)
  endforeach()
  foreach(kn "2304;3072" "2304;1024" "2304;384" "2304;64" "2304;200064" "3072;2304")
    list(GET kn 0 k)
    list(GET kn 1 n)
    if(M EQUAL 1 AND (kn STREQUAL "2304;200064" OR kn STREQUAL "3072;2304"))
      # one row of the head and o_proj: gemm_sm, the row lists' form (kSmRows16Pool), so a row's bits do not depend
      # on the list that computes it (o_proj's one row: attn_post below, its epilogue the output convolution)
      set(wg "")
      set(wg_tag "")
      if(k EQUAL 3072)
        set(wg WG)
        set(wg_tag _wg)
      endif()
      add_gemm_sm_variant(1 ${k} ${n} 1 2 ${wg})
      b70_variant(inkling2 NAME gemm_sm_i8w_M1_K${k}_N${n}${wg_tag})
      list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M1_K${k}_N${n}${wg_tag})
    elseif(M EQUAL 1)
      # One row: the narrow linears (the taps) are too few work-groups to keep memory busy one read at a
      # time, so each sub-group has eight reads in flight (GEMV_AHEAD, bitwise); the wide ones (the fused q / k / v
      # projection) are faster without it.
      set(ahead GEMV_AHEAD=8)
      if(n GREATER 2304)
        set(ahead)
      endif()
      add_gemv_i8w_variant(${M} ${k} ${n} ${ahead})
      b70_variant(inkling2 NAME gemv_i8w_M${M}_K${k}_N${n})
    else()
      # o_proj (K 3072, N 2304, 36 column work-groups): the in-work-group K split (kSmallMTuning's wg row).
      set(wg "")
      set(wg_tag "")
      if(k EQUAL 3072)
        set(wg WG)
        set(wg_tag _wg)
      endif()
      add_gemm_sm_variant(${M} ${k} ${n} 1 2 ${wg})
      b70_variant(inkling2 NAME gemm_sm_i8w_M${M}_K${k}_N${n}${wg_tag})
      list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K${k}_N${n}${wg_tag})
    endif()
  endforeach()
  foreach(kn "2304;128" "4608;64" "64;2304" "2304;1024")
    list(GET kn 0 k)
    list(GET kn 1 n)
    add_gemv_bf16_variant(${M} ${k} ${n} 64 1)
    b70_variant(inkling2 NAME gemv_bf16_M${M}_K${k}_N${n})
  endforeach()
  if(M EQUAL 1)   # one row: the verify rows' form below
    b70_variant(inkling2 ROLE qkv 1 NAME gemm_sm_i8w_M1_K2304_N3072_QKV1024_FULL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
                DEFINES M=1 K=2304 N=3072 S=1 LAYOUT=2 QKV_NKV=1024 INK_ATTN_PROJECTIONS=1)
  else()
    # the verify rows' fused projections from 7 rows read the next k-group's tiles one iteration ahead (I8_AHEAD,
    # bitwise). tp's half-width builds below read ahead at every row count.
    set(ahead "")
    if(M GREATER_EQUAL 7)
      set(ahead I8_AHEAD=1)
    endif()
    set(g256 "")
    if(M EQUAL 8)   # 256 registers at 8 rows: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ROLE qkv ${M} NAME gemm_sm_i8w_M${M}_K2304_N3072_QKV1024_FULL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
                DEFINES M=${M} K=2304 N=3072 S=1 LAYOUT=2 QKV_NKV=1024 INK_ATTN_PROJECTIONS=1 ${ahead} ${g256})
  endif()
  if(NOT M EQUAL 1)   # the tap projections' verify rows (kernels::inkling2::kTapColumns)
    add_gemv_i8w_variant(${M} 2304 64 GEMV_AHEAD=3 GEMV_KSPLIT=16)   # kernels::inkling2::kTapKSplit
    b70_variant(inkling2 NAME gemv_i8w_M${M}_K2304_N64)
  else()   # and the one row's: the same K split
    b70_variant(inkling2 NAME gemv_i8w_M1_K2304_N64_KS
                SOURCE ${GEMV_I8W_CL} DEFINES M=1 K=2304 N=64 GEMV_AHEAD=3 GEMV_KSPLIT=16)
  endif()
  # the greedy head - the 2-bit candidate pass and the rescore at 512 columns with the full head's kernel.
  # The candidate pass on magic dequant (MG).
  add_gemm_sm_variant(${M} 2304 200064 1 3 MG XA)
  b70_variant(inkling2 NAME gemm_sm_M${M}_K2304_N200064_S1_L3_mg_xa)
  if(NOT M EQUAL 1)   # the table's row is kSmVerify8: built at M 2..8, not at the one-row pass
    list(APPEND INKLING_SMALL_M kernel_gemm_sm_M${M}_K2304_N200064_S1_L3_mg_xa)
  endif()
  add_gemm_sm_variant(${M} 2304 512 1 2)   # (one row too: kSmVerify8Pool)
  b70_variant(inkling2 NAME gemm_sm_i8w_M${M}_K2304_N512)
  list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K2304_N512)
  if(M EQUAL 1)
    # o_proj with the output convolution and partial sum in its epilogue (INK_ATTN_POST).
    b70_variant(inkling2 ROLE attn_post NAME gemm_sm_i8w_M1_K3072_N2304_wg_INKPOST
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
                DEFINES M=1 K=3072 N=2304 S=1 LAYOUT=2 SPLITK=1 INK_ATTN_POST=1
                OPTIONS -cl-intel-256-GRF-per-thread)   # 256 registers: faster, bitwise
  endif()
  b70_variant(inkling2 ROLE embed ${M} NAME ink_embed_gather_M${M}_D2304_V201024
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl DEFINES ${CTRL_DEFINES} M=${M} HIDDEN=2304 VOCAB=201024)
  b70_variant(inkling2 ROLE argmax ${M} NAME ink_argmax_stage1_M${M}_N200064_V200058
              SOURCE ${ARGMAX_CL} DEFINES ${CTRL_DEFINES} M=${M} VOCAB=200064 VOCAB_USED=200058)

  set(ink_union)
  set(ink_attn_split)
  if(M GREATER 1)
    set(ink_union MOE_UNION=1 INK_MOE_FINISH_RSPLIT=1)   # the finish a work-group a row (bitwise)
    set(ink_attn_split ATTN_SPLIT=1)
  endif()
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    set(name kol_moe_M${M}_E128_T8_D2304_I1152_CAP_${fmt})
    set(g256 "")
    if(M EQUAL 1 AND fmt STREQUAL "MXFP8")   # 256 registers: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ROLE moe ${M} ${wfmt} NAME ${name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 ${ink_union}
                ${g256})
    if(M EQUAL 1)
      b70_variant(inkling2 NAME ${name}_POST SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                  DEFINES M=1 WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                          MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f INK_MOE_POST=1
                          EXPERT_DPAS=1 ${g256})
    endif()
  endforeach()
  # The attention's partials: 32 a row (kernels::inkling2::kPartitions, a role number); the window visits' local 1.
  foreach(window "W1024_R4096;1024;4096;1" "F;0;0;0")
    list(GET window 0 tag)
    list(GET window 1 w)
    list(GET window 2 ring)
    list(GET window 3 local)
    b70_variant(inkling2 ROLE attn ${M} ${local} 32 NAME kol_attn_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=${w} RING=${ring}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${ink_attn_split})
  endforeach()
  # the full visits' reader over the int8 cache (`--kv-cache int8`).
  b70_variant(inkling2 NAME kol_attn_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_F_KV8
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
              DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=0 RING=0
                      REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 KV8=1 ${ink_attn_split})
  # 4..8 rows: a (kv head, block)'s rows over two work-groups (kernels::inkling2::kOneCardAttnRowSplitFrom), as tp's
  if(M GREATER_EQUAL 4)
    foreach(window "W1024_R4096;1024;4096;KV8=0" "F;0;0;KV8=0" "F_KV8;0;0;KV8=1")
      list(GET window 0 tag)
      list(GET window 1 w)
      list(GET window 2 ring)
      list(GET window 3 kv8)
      b70_variant(inkling2 NAME kol_attn_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}_RS2
                  SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                  DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=${w} RING=${ring}
                          REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} ATTN_RSPLIT=2)
      if(NOT w EQUAL 1024)
        b70_variant(inkling2 NAME kol_attn_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}_RS2_PAGED
                    SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                    DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=${w} RING=${ring}
                            REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split}
                            ATTN_RSPLIT=2 KV_PAGED=2048)
      endif()
    endforeach()
  endif()
  # Several requests on the KV page pool (`--max-num-seqs`): a request's own lists read its full visits through its
  # page table (_PAGED); a row step's attention is the prompt flash's row form (kol_pf_flash_attn_..._PAIR_ROWS).
  foreach(kv "" "_KV8")
    set(kv_def)
    if(kv)
      set(kv_def KV8=1)
    endif()
    b70_variant(inkling2 NAME kol_attn_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_F${kv}_PAGED
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 WINDOW=0 RING=0
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv_def} ${ink_attn_split}
                        KV_PAGED=2048)
  endforeach()
  if(M GREATER 1)
    foreach(row "NVFP4;1" "MXFP8;2")
      list(GET row 0 fmt)
      list(GET row 1 wfmt)
      b70_variant(inkling2 ROLE moe_rows ${M} ${wfmt} NAME kol_moe_M${M}_E128_T8_D2304_I1152_CAP_${fmt}_ROWS
                  SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                  DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                          MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 ${ink_union}
                          ${INK_BROW_DEFINES})
    endforeach()
  endif()
endforeach()

# The row steps of 9..16 rows (runtime::inkling2::kStepRows: three or four decoding requests' rows, a run at most 8): the
# controllers (gemv_bf16's DPAS on two operands), the fused projections, the taps (gemv_i8w), o_proj and the head
# (gemm_sm_i8w), the experts' row form (the union an item an expert a window of 8 rows), the argmax
# and the embedding with the ids in Control::wide_cur / wide_out (CTRL_CUR 32 / CTRL_OUT 48: every other list keeps the
# 8-id fields). A row's values are its one-row and 8-row builds'.
set(INK_WIDE_CTRL_DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=32 CTRL_OUT=48 CTRL_DEBUG=18)
b70_variant(inkling2 ROLE wide_glue NAME ink_glue_H2304_W16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${INK_WIDE_CTRL_DEFINES})
foreach(M RANGE 9 16)
  foreach(ctrl "4608;64;1;16;16;_C16_S16;1" "64;2304;2;64;1;;0")
    list(GET ctrl 0 k)
    list(GET ctrl 1 n)
    list(GET ctrl 2 phase)
    list(GET ctrl 3 cols)
    list(GET ctrl 4 ksplit)
    list(GET ctrl 5 tag)
    list(GET ctrl 6 down)
    b70_variant(inkling2 ROLE controller ${M} ${down} ${cols} ${ksplit} NAME gemv_bf16_M${M}_K${k}_N${n}${tag}_INKCTRL
                SOURCE ${GEMV_BF16_CL}
                DEFINES M=${M} K=${k} N=${n} COLS_PER_WG=${cols} KSPLIT=${ksplit} INK_CONTROLLER=${phase}
                        GEMV_AHEAD=4 BF16_DPAS=1)
  endforeach()
  add_gemm_sm_variant(${M} 3072 2304 1 2 WG)
  add_gemm_sm_variant(${M} 2304 200064 1 2)
  b70_variant(inkling2 NAME gemm_sm_i8w_M${M}_K3072_N2304_wg)
  b70_variant(inkling2 NAME gemm_sm_i8w_M${M}_K2304_N200064)
  list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K3072_N2304_wg kernel_gemm_sm_i8w_M${M}_K2304_N200064)
  b70_variant(inkling2 ROLE qkv ${M} NAME gemm_sm_i8w_M${M}_K2304_N3072_QKV1024_FULL SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
              DEFINES M=${M} K=2304 N=3072 S=1 LAYOUT=2 QKV_NKV=1024 INK_ATTN_PROJECTIONS=1 I8_AHEAD=1)
  add_gemv_i8w_variant(${M} 2304 64 GEMV_AHEAD=3 GEMV_KSPLIT=16)
  b70_variant(inkling2 NAME gemv_i8w_M${M}_K2304_N64)
  b70_variant(inkling2 ROLE argmax ${M} NAME ink_argmax_stage1_M${M}_N200064_V200058
              SOURCE ${ARGMAX_CL} DEFINES ${INK_WIDE_CTRL_DEFINES} M=${M} VOCAB=200064 VOCAB_USED=200058)
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    b70_variant(inkling2 ROLE moe_rows ${M} ${wfmt} NAME kol_moe_M${M}_E128_T8_D2304_I1152_CAP_${fmt}_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=1152 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 MOE_UNION=1
                        INK_MOE_FINISH_RSPLIT=1 ${INK_BROW_DEFINES})
  endforeach()
endforeach()
# A row step's forms that keep a row's one-request bits (2..16 rows of several requests):
#   kol_attn_..._ROWS            the decode attention over the row table (kol_attn.cl BATCH_ROWS: a work-group a run of
#                                one request's rows, its blocks, waves and sums the one-request build's, the 32 partials
#                                merged by kol_attn_reduce) - the window visits on the requests' rings (ATTN_SPLIT 1),
#                                the full ones through the page table, bf16 and int8 cache (ATTN_SPLIT 2: one barrier a
#                                wave, a pair's weights by its owner sub-group and read as one block, 256 registers)
#   gemm_sm_i8w_..._INKPOST_ROWS o_proj with the output convolution and partial sum in its epilogue at every row (a
#                                row's earlier rows of its run from the same work-group's sums, then its request's
#                                history): the one-row build's values
foreach(M RANGE 2 16)
  foreach(v "W1024_R4096|1|0|WINDOW=1024;RING=4096;ATTN_SPLIT=1" "F|0|0|WINDOW=0;RING=0;KV_PAGED=2048;ATTN_SPLIT=2"
            "F_KV8|0|1|WINDOW=0;RING=0;KV_PAGED=2048;KV8=1;ATTN_SPLIT=2")
    string(REPLACE "|" ";" v "${v}")
    list(GET v 0 tag)
    list(GET v 1 local)
    list(GET v 2 kv_bit)
    list(SUBLIST v 3 -1 visit)
    set(grf)
    if(NOT local)
      set(grf OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ROLE attn_rows ${M} ${local} ${kv_bit} NAME kol_attn_M${M}_T32_Q24KV8_REL16E1024_SINK_GATE_${tag}_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=24 KV_HEADS=8 ${visit}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${INK_BROW_DEFINES}
                ${grf})
  endforeach()
  b70_variant(inkling2 ROLE attn_post_rows ${M} NAME gemm_sm_i8w_M${M}_K3072_N2304_wg_INKPOST_ROWS
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
              DEFINES M=${M} K=3072 N=2304 S=1 LAYOUT=2 SPLITK=1 INK_ATTN_POST=1 ${INK_BROW_DEFINES})
endforeach()

b70_variant(inkling2 ROLE route NAME kol_route_E128_T8_N128_L128_RENORM
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
            DEFINES ROUTE_E=128 ROUTE_K=8 ROUTE_WG=128 ROUTE_EPL=1 ROUTE_LN=128 ROUTE_RENORM=1 ROUTE_SCALE=8.0f)
# only the candidates ranked (ROUTE_CAND), bitwise kol_route_E128_T8_N128_L128_RENORM.
b70_variant(inkling2 ROLE route_select NAME kol_route_E128_T8_N128_L128_RENORM_CAND
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
            DEFINES ROUTE_E=128 ROUTE_K=8 ROUTE_WG=128 ROUTE_EPL=1 ROUTE_LN=128 ROUTE_RENORM=1 ROUTE_SCALE=8.0f
                    ROUTE_CAND=1)
b70_variant(inkling2 NAME kol_route_E128_T8_N128_L128_RENORM_M1_FUSED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
            DEFINES ROUTE_E=128 ROUTE_K=8 ROUTE_WG=128 ROUTE_EPL=1 ROUTE_LN=128
                    ROUTE_RENORM=1 ROUTE_SCALE=8.0f INK_ROUTE_M1=1 ROUTE_KS=8)
# The drafter's bf16 linears (kernels::inkling2::bf16_tiling): K split in 16 slices up to 3072 columns.
foreach(kn "2304;3072;_C16_S16;16;16" "3072;2304;_C16_S16;16;16" "2304;9216;;64;1" "9216;2304;_C16_S16;16;16")
  list(GET kn 0 k)
  list(GET kn 1 n)
  list(GET kn 2 tag)
  list(GET kn 3 cols)
  list(GET kn 4 ksplit)
  add_gemv_bf16_variant(8 ${k} ${n} ${cols} ${ksplit})
  b70_variant(inkling2 NAME gemv_bf16_M8_K${k}_N${n}${tag})
endforeach()
foreach(M RANGE 1 8)   # the context k / v projections at every committed width
  add_gemv_bf16_variant(${M} 2304 1024 16 16)
  b70_variant(inkling2 NAME gemv_bf16_M${M}_K2304_N1024_C16_S16)
endforeach()
add_gemv_i8w_variant(1 256 200064)
add_gemv_bf16_variant(1 5120 768 16 16)
b70_variant(inkling2 NAME gemv_i8w_M1_K256_N200064)
b70_variant(inkling2 NAME gemv_bf16_M1_K5120_N768_C16_S16)
set(INKLING_DCTL DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5)
b70_variant(inkling2 ROLE draft_prep NAME df_prep_M8_H2304_I9216_Q24KV8_D128_R2048
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=9216 NH=24 NKV=8 HD=128 RING=2048 INK_CONTEXT=1)
b70_variant(inkling2 ROLE draft_window NAME df_attn_M8_Q24KV8_D128_R2048_W1024_P64
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=24 NKV=8 HD=128 RING=2048 WIN=1024 PB=64 WGA=128 FIXED_DRAFT_WINDOW=1)

b70_variant(inkling2 ROLE glue NAME ink_glue_H2304 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES})
b70_variant(inkling2 ROLE controller_glue NAME ink_glue_H2304_CTRL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1)
b70_variant(inkling2_prefill ROLE prefill_glue NAME ink_glue_H2304_PREFILL_BF16
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1)
# the prompt glue whose norms also rotate and quantise their rows from the fp32 value (INK_QUANT, `_Q`: one scale a
# row; INK_G64, `_Q64`: one a 64-k group, the NVFP4 experts' rows) - the int8 prompt pass's operands from fp32. Bound
# by no table; `_DUMP` test-only.
foreach(_q "_Q;INK_QUANT=1" "_Q64;INK_QUANT=1;INK_G64=1")
  list(GET _q 0 _qt)
  list(REMOVE_AT _q 0)
  add_ocloc_kernel(ink_glue_H2304_PREFILL_BF16${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 ${_q})
  add_ocloc_kernel(ink_glue_H2304_PREFILL_BF16${_qt}_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 ${_q} RQ_DUMP=1)
endforeach()
b70_variant(inkling2_prefill ROLE draft_context_prefill NAME df_prep_H2304_INK_CONTEXT_PREFILL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=9216 NH=24
                    NKV=8 HD=128 RING=2048 INK_CONTEXT=1 INK_PREFILL=1)
b70_variant(inkling2 ROLE split_glue NAME ink_glue_H2304_CTRL_SPLIT
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_GLUE_SPLIT=1)
b70_variant(inkling2 ROLE prep NAME ink_prep_Q24KV8_D128_REL16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES ${CTRL_DEFINES})
b70_variant(inkling2 NAME ink_prep_Q24KV8_D128_REL16_FUSED SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1)
b70_variant(inkling2 NAME ink_prep_Q24KV8_D128_REL16_FUSED_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 INK_KV8=1)
# Several requests: a request's own lists write its full visits through its page table (_PAGED); a row step's the
# rows of several requests (_ROWS); the glue's convolutions and commit over a row step's runs.
foreach(kv "" "_KV8")
  set(kv_def)
  if(kv)
    set(kv_def INK_KV8=1)
  endif()
  b70_variant(inkling2 NAME ink_prep_Q24KV8_D128_REL16_FUSED${kv}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} KV_PAGED=2048)
  b70_variant(inkling2 NAME ink_prep_Q24KV8_D128_REL16_FUSED${kv}_ROWS
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} KV_PAGED=2048 ${INK_BROW_DEFINES})
endforeach()
b70_variant(inkling2 NAME ink_glue_H2304_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} ${INK_BROW_DEFINES})
b70_variant(inkling2 ROLE draft_global NAME df_attn_M8_Q24KV8_D128_FULL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=24 NKV=8 HD=128 RING=0 WIN=0 PB=128 WGA=128
            FULL_TARGETS=128)   # runtime::inkling2::kDraftPartitions
# Its part on DPAS; the reduce stays the scalar binary's.
b70_variant(inkling2 ROLE draft_global_dpas NAME df_attn_M8_Q24KV8_D128_FULL_dpas
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_attn_dpas.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=24 NKV=8 HD=128 RING=0 WIN=0 PB=128 FULL_TARGETS=128)
b70_variant(inkling2 ROLE head_candidates NAME df_candidate_R7_N200064_U200058_K64
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_candidate.cl DEFINES R=7 N=200064 USED=200058)
i8_order_defs(200064 _ink_hc_km)   # the head's tile order (k-major at a head width)
b70_variant(inkling2 NAME head_cand_K2304_C64_NC512 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/head_cand.cl
            DEFINES K=2304 C=64 NC=512 N=200064 GROUPS=196 ${_ink_hc_km})
b70_variant(inkling2 ROLE draft_recurrent NAME df_inkling_markov_H2304_R256
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_draft.cl DEFINES ${CTRL_DEFINES} ${INKLING_DCTL})
# Several requests' batched draft: the block embedding over the draft row table (four blocks of 8 rows).
b70_variant(inkling2 NAME df_inkling_markov_H2304_R256_SEQS
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_draft.cl DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=32 SEQS=4)
# Inkling 2 Mini under `--parallel tp`: a card's half of every visit's heads (12 q / 4 kv: the fused q / k
# / v / gate / relative projection at its rows, o_proj at its K) and of every expert's width (576), then the all-reduce
# after o_proj and after the experts' down projection (tp.cl, the slices form at one slice: tp_send, then tp_sum into
# fp32; the verify rows M > 1 take the bf16 wire's _sum_BF16 variants). The I576 MoE builds are tp's alone, so their
# union finish stops at the card's part of the sum (INK_MOE_TP_SUM).
foreach(M RANGE 1 8)
  if(M EQUAL 1)
    # the verify rows' gemm_sm_i8w at one row too: a row's chain is the same whatever M, so a row step of several
    # requests (and a lone request's verify rows) keeps each row's one-row bits
    b70_variant(inkling2 ROLE tp_qkv 1 NAME gemm_sm_i8w_M1_K2304_N1536_QKV512_FULL
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
                DEFINES M=1 K=2304 N=1536 S=1 LAYOUT=2 QKV_NKV=512 INK_ATTN_PROJECTIONS=1 INK_REL_N=192 I8_AHEAD=1
                OPTIONS -cl-intel-256-GRF-per-thread)
    b70_variant(inkling2 ROLE tp_o_proj 1 NAME gemm_sm_i8w_M1_K1536_N2304_wg
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
                DEFINES M=1 K=1536 N=2304 S=1 LAYOUT=2 SPLITK=1
                OPTIONS -cl-intel-256-GRF-per-thread)   # faster, bitwise
  else()
    set(g256 "")
    if(M EQUAL 8)   # 256 registers at 8 rows: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ROLE tp_qkv ${M} NAME gemm_sm_i8w_M${M}_K2304_N1536_QKV512_FULL
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
                DEFINES M=${M} K=2304 N=1536 S=1 LAYOUT=2 QKV_NKV=512 INK_ATTN_PROJECTIONS=1 INK_REL_N=192 I8_AHEAD=1
                ${g256})
    add_gemm_sm_variant(${M} 1536 2304 1 2 WG)
    b70_variant(inkling2 ROLE tp_o_proj ${M} NAME gemm_sm_i8w_M${M}_K1536_N2304_wg)
    list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K1536_N2304_wg)
  endif()
  set(ink_tp_union)
  set(ink_attn_split)
  if(M GREATER 1)
    set(ink_tp_union MOE_UNION=1 INK_MOE_TP_SUM=1)
    set(ink_attn_split ATTN_SPLIT=1)
  endif()
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    set(g256 "")
    if(M EQUAL 1 AND fmt STREQUAL "MXFP8")   # 256 registers: faster, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ROLE tp_moe ${M} ${wfmt} NAME kol_moe_M${M}_E128_T8_D2304_I576_CAP_${fmt}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=576 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 ${ink_tp_union}
                ${g256})
  endforeach()
  foreach(window "W1024_R4096;1024;4096;KV8=0;1" "F;0;0;KV8=0;0" "F_KV8;0;0;KV8=1;")
    list(GET window 0 tag)
    list(GET window 1 w)
    list(GET window 2 ring)
    list(GET window 3 kv8)
    list(GET window 4 local)
    set(role)
    if(NOT local STREQUAL "")   # the int8 cache's build is tp_attn(m, false) + "_KV8"
      set(role ROLE tp_attn ${M} ${local} 32)
    endif()
    set(name kol_attn_M${M}_T32_Q12KV4_REL16E1024_SINK_GATE_${tag})
    set(g256 "")
    if(M EQUAL 1)   # 256 registers at one row, bitwise
      set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ${role} NAME ${name} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} ${g256})
    if(M GREATER 1)   # a (kv head, block)'s rows over two work-groups (kernels::inkling2::kTpAttnRowSplit)
      b70_variant(inkling2 NAME ${name}_RS2 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                  DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                          REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} ATTN_RSPLIT=2)
    endif()
    # Several requests: a request's own lists' full visits through its page table (_PAGED, with the row split at
    # 2..8 rows as above).
    if(NOT w EQUAL 1024)
      b70_variant(inkling2 NAME ${name}_PAGED SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                  DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                          REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split} KV_PAGED=2048)
      if(M GREATER 1)
        b70_variant(inkling2 NAME ${name}_RS2_PAGED SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                    DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 WINDOW=${w} RING=${ring}
                            REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${kv8} ${ink_attn_split}
                            ATTN_RSPLIT=2 KV_PAGED=2048)
      endif()
    endif()
  endforeach()
  # The all-reduce's crossing at 9 chunks a row (kernels::inkling2::kTpFoldG, a role number). The verify rows' bf16
  # wire (tp.cl TP_WIRE_BF16): half the crossing's bytes, the landing's layout unchanged, the sums' order kept but not
  # bitwise the fp32 wire. One row keeps the fp32 wire.
  set(wire "")
  set(wire_def "")
  if(M GREATER 1)
    set(wire _BF16)
    set(wire_def TP_WIRE_BF16=1)
  endif()
  foreach(R 0 1)
    b70_variant(inkling2 ROLE tp_cross ${M} ${R} 9 NAME tp_cross_M${M}_K2304_G9_S1_X_R${R}_sum${wire}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tp.cl
                DEFINES TP_CROSS=1 M=${M} K=2304 FOLD_G=9 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MAIL=1 ${wire_def})
  endforeach()
endforeach()

# tp's row steps of 9..16 rows: the card's fused projections, o_proj, the experts' union (stopping at the card's part of
# the sum), and the crossings on their own 16-row landing (TP_MROWS 16 at every row count,
# bf16 wire; Engine::record_all_reduce's wide buffers: the 8-row lists keep theirs).
foreach(M RANGE 9 16)
  set(g256 "")
  if(M EQUAL 16)   # 256 registers at 16 rows: faster, bitwise
    set(g256 OPTIONS -cl-intel-256-GRF-per-thread)
  endif()
  b70_variant(inkling2 ROLE tp_qkv ${M} NAME gemm_sm_i8w_M${M}_K2304_N1536_QKV512_FULL
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
              DEFINES M=${M} K=2304 N=1536 S=1 LAYOUT=2 QKV_NKV=512 INK_ATTN_PROJECTIONS=1 INK_REL_N=192 I8_AHEAD=1
              ${g256})
  add_gemm_sm_variant(${M} 1536 2304 1 2 WG)
  b70_variant(inkling2 ROLE tp_o_proj ${M} NAME gemm_sm_i8w_M${M}_K1536_N2304_wg)
  list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K1536_N2304_wg)
  foreach(row "NVFP4;1" "MXFP8;2")
    list(GET row 0 fmt)
    list(GET row 1 wfmt)
    b70_variant(inkling2 ROLE tp_moe ${M} ${wfmt} NAME kol_moe_M${M}_E128_T8_D2304_I576_CAP_${fmt}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_moe.cl
                DEFINES M=${M} WFMT=${wfmt} MOE_E=128 MOE_K=8 HIDDEN=2304 INTER=576 UP_KS=4 DN_KS=1
                        MOE_SHARED=0 MOE_OUT_F32=1 SWIGLU_CAP_G=4.0f SWIGLU_CAP_U=25.0f EXPERT_DPAS=1 MOE_UNION=1
                        INK_MOE_TP_SUM=1)
  endforeach()
  foreach(R 0 1)
    b70_variant(inkling2 ROLE tp_cross ${M} ${R} 9 NAME tp_cross_M${M}_K2304_G9_S1_X_R${R}_sum_BF16_W16
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tp.cl
                DEFINES TP_CROSS=1 M=${M} K=2304 FOLD_G=9 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_WIRE_BF16=1 TP_MROWS=16
                        TP_MAIL=1)
  endforeach()
endforeach()
# tp's row steps' forms that keep a row's one-request bits (2..16 rows of several requests): the card's heads' decode
# attention over the row table (kol_attn.cl BATCH_ROWS, as one card's above), and the all-reduce's crossing on the fp32
# wire at every row count (the one-row crossing's two fp32 parts and sum a row; 9..16 rows on the 16-row landing).
foreach(M RANGE 2 16)
  foreach(v "W1024_R4096|1|0|WINDOW=1024;RING=4096;ATTN_SPLIT=1" "F|0|0|WINDOW=0;RING=0;KV_PAGED=2048;ATTN_SPLIT=2"
            "F_KV8|0|1|WINDOW=0;RING=0;KV_PAGED=2048;KV8=1;ATTN_SPLIT=2")
    string(REPLACE "|" ";" v "${v}")
    list(GET v 0 tag)
    list(GET v 1 local)
    list(GET v 2 kv_bit)
    list(SUBLIST v 3 -1 visit)
    set(grf)
    if(NOT local)
      set(grf OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    b70_variant(inkling2 ROLE tp_attn_rows ${M} ${local} ${kv_bit} NAME kol_attn_M${M}_T32_Q12KV4_REL16E1024_SINK_GATE_${tag}_ROWS
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_attn.cl
                DEFINES ${CTRL_DEFINES} M=${M} TGT=32 Q_HEADS=12 KV_HEADS=4 ${visit}
                        REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${INK_BROW_DEFINES}
                ${grf})
  endforeach()
  set(wide "")
  set(wide_def "")
  if(M GREATER 8)
    set(wide _W16)
    set(wide_def TP_MROWS=16)
  endif()
  foreach(R 0 1)
    b70_variant(inkling2 ROLE tp_cross_f32 ${M} ${R} 9 NAME tp_cross_M${M}_K2304_G9_S1_X_R${R}_sum${wide}
                SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tp.cl
                DEFINES TP_CROSS=1 M=${M} K=2304 FOLD_G=9 S_LOC=1 FOLDED=0 RANK=${R} TP_SUM=1 TP_MAIL=1 ${wide_def})
  endforeach()
endforeach()
b70_variant(inkling2 ROLE tp_prep NAME ink_prep_Q12KV4_D128_REL16_FUSED
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 INK_TP=1)
b70_variant(inkling2 NAME ink_prep_Q12KV4_D128_REL16_FUSED_KV8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 INK_KV8=1 INK_TP=1)
b70_variant(inkling2 ROLE tp_glue NAME ink_glue_H2304_TP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_TP=1)
# Several requests under tp: the prep's and the glue's forms at the card's 12 q / 4 kv heads (one card's above).
foreach(kv "" "_KV8")
  set(kv_def)
  if(kv)
    set(kv_def INK_KV8=1)
  endif()
  b70_variant(inkling2 NAME ink_prep_Q12KV4_D128_REL16_FUSED${kv}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} INK_TP=1 KV_PAGED=2048)
  b70_variant(inkling2 NAME ink_prep_Q12KV4_D128_REL16_FUSED${kv}_ROWS
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
              DEFINES ${CTRL_DEFINES} INK_FUSED_PREP=1 ${kv_def} INK_TP=1 KV_PAGED=2048 ${INK_BROW_DEFINES})
endforeach()
b70_variant(inkling2 NAME ink_glue_H2304_TP_ROWS SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_TP=1 ${INK_BROW_DEFINES})
# The tp prompt pass: the glue at the card's k / v width with the all-reduce's sum, the 12 q / 4 kv head prep and
# flash (their PAIR forms, as one card binds), the experts' GEMMs at 576 columns (gate || up N 1,152, down K 576),
# the SwiGLU at 48-wide work-groups and the combine that stops at the card's part of the sum, the int8 pass's K 1,536
# rotation (o_proj's card half).
b70_variant(inkling2_prefill ROLE tp_prefill_glue NAME ink_glue_H2304_PREFILL_BF16_TP
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
            DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 INK_TP=1)
# the partial sums as int8 rows (runtime/prefill/tp_i8_sums.h): fp32 rows packed, the halves added in fp32
b70_variant(inkling2_prefill ROLE tp_prefill_sums_i8 NAME pf_tp_i8_K2304_IF32_OF32
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_tp_i8.cl DEFINES K=2304 IN_F32=1 OUT_F32=1)
# the card's glue quantising its norms' rows from the fp32 value (INK_QUANT / INK_G64, as one card's); bound by no
# table, `_DUMP` test-only
foreach(_q "_Q;INK_QUANT=1" "_Q64;INK_QUANT=1;INK_G64=1")
  list(GET _q 0 _qt)
  list(REMOVE_AT _q 0)
  add_ocloc_kernel(ink_glue_H2304_PREFILL_BF16_TP${_qt} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 INK_TP=1 ${_q})
  add_ocloc_kernel(ink_glue_H2304_PREFILL_BF16_TP${_qt}_DUMP SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_glue.cl
                   DEFINES H=2304 ${CTRL_DEFINES} INK_CONTROLLER_FUSION=1 INK_PREFILL=1 INK_TP=1 ${_q} RQ_DUMP=1)
endforeach()
b70_variant(inkling2_prefill ROLE tp_prefill_prep NAME ink_prep_Q12KV4_D128_REL16_PREFILL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_TP=1)
b70_variant(inkling2_prefill NAME ink_prep_Q12KV4_D128_REL16_PREFILL_KV8
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
            DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 INK_KV8=1 INK_TP=1)
foreach(kv "" "_KV8")   # several requests: a chunk's full visits into the request's pages
  set(kv_def)
  if(kv)
    set(kv_def INK_KV8=1)
  endif()
  b70_variant(inkling2_prefill NAME ink_prep_Q12KV4_D128_REL16_PREFILL${kv}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_prep.cl
              DEFINES INK_FUSED_PREP=1 INK_PREFILL=1 ${kv_def} INK_TP=1 KV_PAGED=2048)
endforeach()
# HEAVY_FIRST on the full visits: the causal walk's longest row blocks first (the one-card forms' define).
foreach(window "W1024_R4096;1024;4096;0;0" "F;0;0;1;1")   # tp_prefill_attn(local) + "_PAIR"
  list(GET window 0 tag)
  list(GET window 1 w)
  list(GET window 2 ring)
  list(GET window 3 exp2)   # the log2 domain where the relative bias is rare (full visits)
  list(GET window 4 heavy)
  b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_${tag}_PAIR
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                      INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy}
              OPTIONS -cl-intel-256-GRF-per-thread)
  # the card's gated output as fp32 rows for o_proj's quantiser (OUT_F32, `_F32`; bound by no table), below likewise
  add_ocloc_kernel(kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_${tag}_PAIR_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=${exp2} EAGER=0 WINDOW=${w} RING=${ring}
                           INK_PREFILL=1 PAIR=1 PAIR_K2D=1 PAIR_V2D=1 PV_ONE=1 HEAVY_FIRST=${heavy} OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_F_KV8_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                    PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1
            OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_F_KV8_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_F_KV8_I8S_PAIR
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
            DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                    PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1
            OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_F_KV8_I8S_PAIR_F32
                 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                 DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 KV8=1
                         PAIR=1 KV8_SHARE=1 KV8_I8S=1 PV_ONE=1 HEAVY_FIRST=1 OUT_F32=1
                 OPTIONS -cl-intel-256-GRF-per-thread)
# several requests under tp: the full visits' prompt flash forms over a request's pages
foreach(v "F_PAIR|PAIR=1;PAIR_K2D=1;PAIR_V2D=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_PAIR|KV8=1;PAIR=1;KV8_SHARE=1;PV_ONE=1;HEAVY_FIRST=1"
          "F_KV8_I8S_PAIR|KV8=1;PAIR=1;KV8_SHARE=1;KV8_I8S=1;PV_ONE=1;HEAVY_FIRST=1")
  string(REPLACE "|" ";" v "${v}")
  list(GET v 0 tag)
  list(REMOVE_AT v 0)
  b70_variant(inkling2_prefill NAME kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_${tag}_PAGED
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
              DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                      KV_PAGED=2048
              OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_${tag}_PAGED_F32
                   SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_attn.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=12 KV_HEADS=4 EXP2=1 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 ${v}
                           KV_PAGED=2048 OUT_F32=1
                   OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
foreach(fmt NVFP4 MXFP8)
  if(fmt STREQUAL "NVFP4")
    set(wfmt 1)
  else()
    set(wfmt 2)
  endif()
  b70_variant(inkling2_prefill ROLE tp_prefill_expert ${wfmt} 1 NAME pf_moe_q4gemm_K2304_N1152_BF16_INK_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_q4gemm.cl
              DEFINES WFMT=${wfmt} K=2304 N=1152 EXPERTS=128 OUT_BF16_LANES=1 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1
                      INK_PREFILL=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(inkling2_prefill ROLE tp_prefill_expert ${wfmt} 0 NAME pf_moe_q4gemm_K576_N2304_BF16_INK_${fmt}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/prefill/pf_moe_q4gemm.cl
              DEFINES WFMT=${wfmt} K=576 N=2304 EXPERTS=128 OUT_BF16_LANES=1 NA=4 NB=4 WGN=2 MS=8 NODB=1 PF_A=1
                      INK_PREFILL=1
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(inkling2_prefill ROLE tp_prefill_moe NAME kol_pf_moe_E128_T8_D2304_I576_INK_TP_BF16
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kolibri/kol_pf_moe.cl
            DEFINES PF_E=128 PF_K=8 PF_WG=128 PF_EPL=1 PF_D=2304 PF_INTER=576 TM=32 KC=2048 INK_PREFILL=1
                    SWIGLU_WG=48 INK_MOE_TP_SUM=1)
b70_variant(inkling2_prefill NAME ink_int8_K1536 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_int8.cl DEFINES K=1536)
add_ocloc_kernel(ink_int8_K1536_F32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_int8.cl
                 DEFINES K=1536 QUANT_F32=1)
# The drafter's layers under tp: a card's 12 q / 4 kv heads and 4,608 of the MLP's columns (q 1,536, k / v 512, o_proj
# K 1,536, gate / up 4,608, down K 4,608; kernels::inkling2::bf16_tiling), the context k / v at 512 at every committed
# width, the prep and the attention at 12 q / 4 kv heads; the prompt pass's context store at 4 kv heads.
foreach(kn "2304;1536;_C16_S16;16;16" "1536;2304;_C16_S16;16;16" "2304;4608;;64;1" "4608;2304;_C16_S16;16;16")
  list(GET kn 0 k)
  list(GET kn 1 n)
  list(GET kn 2 tag)
  list(GET kn 3 cols)
  list(GET kn 4 ksplit)
  add_gemv_bf16_variant(8 ${k} ${n} ${cols} ${ksplit})
  b70_variant(inkling2 NAME gemv_bf16_M8_K${k}_N${n}${tag})
endforeach()
foreach(M RANGE 1 8)
  add_gemv_bf16_variant(${M} 2304 512 16 16)
  b70_variant(inkling2 NAME gemv_bf16_M${M}_K2304_N512_C16_S16)
endforeach()
b70_variant(inkling2 ROLE tp_draft_prep NAME df_prep_M8_H2304_I4608_Q12KV4_D128_R2048
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=4608 NH=12 NKV=4 HD=128 RING=2048 INK_CONTEXT=1)
b70_variant(inkling2 ROLE tp_draft_window NAME df_attn_M8_Q12KV4_D128_R2048_W1024_P64
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=12 NKV=4 HD=128 RING=2048 WIN=1024 PB=64 WGA=128 FIXED_DRAFT_WINDOW=1)
b70_variant(inkling2 ROLE tp_draft_global NAME df_attn_M8_Q12KV4_D128_FULL
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_attn.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=12 NKV=4 HD=128 RING=0 WIN=0 PB=128 WGA=128
            FULL_TARGETS=128)   # runtime::inkling2::kDraftPartitions
b70_variant(inkling2 ROLE tp_draft_global_dpas NAME df_attn_M8_Q12KV4_D128_FULL_dpas
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_attn_dpas.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 NH=12 NKV=4 HD=128 RING=0 WIN=0 PB=128 FULL_TARGETS=128)
# The drafter's head and Markov fold under tp by rows: a card's 100,032 of the 200,064 (the head's k-major tiles read
# at the whole head's stride, I8_N_STRIDE), the 7 draft rows' head on gemm_sm's knobs for the whole head, the fold on
# gemv_i8w; each draft's pick over the card's rows, then the all-reduce and the same pick on both (TP_RANK).
i8_order_defs(200064 _ink_half_km)
b70_variant(inkling2 ROLE tp_draft_head NAME gemm_sm_i8w_M7_K2304_N100032_HS200064
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemm_sm.cl
            DEFINES M=7 K=2304 N=100032 S=1 LAYOUT=2 ${_ink_half_km} I8_N_STRIDE=200064)
b70_variant(inkling2 ROLE tp_draft_fold NAME gemv_i8w_M1_K256_N100032_HS200064 SOURCE ${GEMV_I8W_CL}
            DEFINES M=1 K=256 N=100032 ${_ink_half_km} I8_N_STRIDE=200064)
foreach(R 0 1)
  b70_variant(inkling2 ROLE tp_draft_recurrent ${R} NAME df_inkling_markov_H2304_R256_TP${R}
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_draft.cl
              DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} TP_RANK=${R} TP_HALF=100032)
  # the batched draft's candidate merge over its 31 rows (two cards' [31][16] lists in the all-reduce row)
  b70_variant(inkling2 ROLE tp_draft_recurrent_seqs ${R} NAME df_inkling_markov_H2304_R256_TP${R}_R31
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/ink_draft.cl
              DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} TP_RANK=${R} TP_HALF=100032 DF_ROWS=31)
endforeach()
b70_variant(inkling2_prefill ROLE tp_draft_context_prefill NAME df_prep_H2304_INK_CONTEXT_PREFILL_Q12KV4
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_prep.cl
            DEFINES ${CTRL_DEFINES} ${INKLING_DCTL} M=8 H=2304 WG=256 EPS=1e-06f INTER=4608 NH=12
                    NKV=4 HD=128 RING=2048 INK_CONTEXT=1 INK_PREFILL=1)
# ==== Inkling 2 Mini's DFlash 2 drafter ==== (begin) ====
# incoai/Inkling-2-Mini-DFlash2 (kernels::dflash::kInkling): hidden 2304, 32 / 8 heads x 128,
# FF 6912, block 8, the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256 with the softcap 30
# after the correction, four taps (fc K 9216). Built here: df_prep and df_proj_wide at its hidden and MLP, df_select's
# capped walk over its 201024 codebook rows, df_rerank over the target head's 200064 rows (200058 live), the drafter's
# int8 linears at M 8 and the context projection's (fc, k||v) at every committed width; bound by name from the DFlash drafter's
# block: df_attn (Qwen3.8's drafter has the same 32 / 8 x 128 attention). The int8 head at the 7 draft rows is the
# DSpark drafter's.
b70_variant(dflash ROLE prep 2304 32 8 0 NAME df_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2304 WG=256 EPS=1e-06f VOCAB=201024 GROUP=16 CTAPS=2
                         INTER=6912 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1)
b70_variant(dflash ROLE prep 2304 32 8 1 NAME df_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024_F8Q4R4U4C12H12K4 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2304 WG=256 EPS=1e-06f VOCAB=201024 GROUP=16 CTAPS=2
                         INTER=6912 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1
                         FOLD=1 FOLD_GATE=4 FOLD_CO=12 FOLD_KV=4 CTX_DYNAMIC_ROWS=1)
# L5: both take the RoPE angles on the card from inv_freq (ROPE_INV), no per-position table
b70_variant(dflash ROLE proj_wide 2304 8 NAME df_proj_wide_H2304_KV8_D128_R2048 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_proj_wide.cl
                 DEFINES H=2304 WG=256 EPS=1e-06f NKV=8 HD=128 RING=2048 ROPE_INV=1)
b70_variant(dflash ROLE select 201024 0 30 8 NAME df_select_M8_K16_Q16_RK256_V201024_CAP30 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=201024
                         SEL_CAP=30.0f)
b70_variant(dflash ROLE select 201024 1 30 8 NAME df_select_M8_K16_Q16_RK256_V201024_H12_CAP30 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 TOPK=16 QS=16 V2=1 RANK=256 VROWS=201024
                         SEL_CAP=30.0f FOLD=1 FOLD_HID=12)
if(DFLASH_BUILT)
  # The packed drafter's layout-1 linears. Match the producers' slices to the prep / selector folds above. The block's
  # gemv builds at 8 rows stay as gemm_sm_test's comparison.
  foreach(kns "2304 6144 4 XA" "4096 2304 4 CSG 2 PF XA" "2304 13824 4" "6912 2304 4 XA" "2304 576 12 XA"
              "2304 256 12 XA")
    separate_arguments(_kn UNIX_COMMAND "${kns}")
    list(POP_FRONT _kn _k _n _s)
    add_gemv_variant(8 ${_k} ${_n} ${_s} 1)
    add_gemm_sm_variant(8 ${_k} ${_n} ${_s} 1 MG ${_kn})   # kSmallMTuning's int4 rows: what the block binds
    list(APPEND INKLING_SMALL_M kernel_${GEMM_SM_NAME})
  endforeach()
  foreach(M RANGE 1 8)
    add_gemv_variant(${M} 9216 2304 8 1)
    add_gemv_variant(${M} 2304 2048 4 1)
    if(M GREATER 1)   # the context projection at 2..8 committed rows on gemm_sm, one row on gemv
      add_gemm_sm_variant(${M} 9216 2304 8 1 MG)
      add_gemm_sm_variant(${M} 2304 2048 4 1 MG)
      list(APPEND INKLING_SMALL_M kernel_gemm_sm_M${M}_K9216_N2304_S8_L1_mg kernel_gemm_sm_M${M}_K2304_N2048_S4_L1_mg)
    endif()
  endforeach()
  foreach(M RANGE 9 16)   # ... and a row step's of several requests (their rows committed together)
    add_gemm_sm_variant(${M} 9216 2304 8 1 MG)
    add_gemm_sm_variant(${M} 2304 2048 4 1 MG)
    list(APPEND INKLING_SMALL_M kernel_gemm_sm_M${M}_K9216_N2304_S8_L1_mg kernel_gemm_sm_M${M}_K2304_N2048_S4_L1_mg)
  endforeach()
endif()
# Several requests' batched draft (runtime::inkling2::Engine::draft_rows, the packed int4 drafter): every drafting
# request its own block of 8 rows, up to four (M 32) - df_prep and the selector walk in their SEQS forms at Inkling's
# shapes and folds, the linears at 32 rows by gemm_sm_wide's row chunk, the 2-bit head's pass at 31 at 256 GRF (gemm_sm
# spills at 128 GRF there); the attention's SEQS part and reduce are Qwen3.8's
# drafter's (the same 32 / 8 x 128 heads over a 2048 ring); the candidate select and rerank are row-wise (the R 7 builds).
b70_variant(dflash ROLE prep_seqs_inkling 32 NAME df_prep_M32_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024_F8Q4R4U4C12H12K4_SEQS
                 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 H=2304 WG=256 EPS=1e-06f VOCAB=201024 GROUP=16 CTAPS=2
                         INTER=6912 NH=32 NKV=8 HD=128 RING=2048 ROPE_INV=1
                         FOLD=1 FOLD_GATE=4 FOLD_CO=12 FOLD_KV=4 CTX_DYNAMIC_ROWS=1 SEQS=4)
b70_variant(dflash ROLE select_seqs_inkling 32 NAME df_select_M32_K16_Q16_RK256_V201024_H12_CAP30_SEQS BUILD_IF DFLASH_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=201024
                         SEL_CAP=30.0f FOLD=1 FOLD_HID=12 SEQS=4)
if(DFLASH_BUILT)
  foreach(kns "2304;6144;4" "4096;2304;4" "2304;13824;4" "6912;2304;4" "2304;576;12" "2304;256;12")
    list(GET kns 0 _k)
    list(GET kns 1 _n)
    list(GET kns 2 _s)
    add_gemm_sm_wide_variant(32 ${_k} ${_n} ${_s} 1 rc32 MG)
    list(APPEND INKLING_SMALL_M kernel_gemm_sm_wide_M32_K${_k}_N${_n}_S${_s}_L1_mg_rc32_pf1_g256)
  endforeach()
  add_gemm_sm_variant(31 2304 200064 1 3 MG XA G256)
  list(APPEND INKLING_SMALL_M kernel_gemm_sm_M31_K2304_N200064_S1_L3_mg_g256_xa_rs)
endif()
# L3: the 2-bit head's 64 candidates a row (df_candidate_R7_N200064_U200058_K64) rescored on the int8 head's tiles
i8_order_defs(200064 _ink_rr_km)
b70_variant(dflash ROLE rerank 2304 200058 64 0 NAME df_rerank_R7_K2304_U200058_C64_Q4 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                 DEFINES K=2304 USED=200058 N=200064 ${_ink_rr_km})
# tp: one card's form on a card's 100032 of the head's rows (card 1's 100026 live) - the 2-bit pass over the half,
# its 64 candidates a row, their exact rescore on the half's int8 tiles (ids the half's) - the lists merged on both
if(DFLASH_BUILT)
  add_gemm_sm_variant(7 2304 100032 1 3 MG XA)
  list(APPEND INKLING_SMALL_M kernel_gemm_sm_M7_K2304_N100032_S1_L3_mg_xa)
  add_gemm_sm_variant(31 2304 100032 1 3 MG XA G256)   # the batched draft's 31 rows (256 GRF from 31, the whole head's)
  list(APPEND INKLING_SMALL_M kernel_gemm_sm_M31_K2304_N100032_S1_L3_mg_g256_xa_rs)
endif()
foreach(U 100032 100026)
  b70_variant(dflash ROLE candidate 100032 ${U} 64 NAME df_candidate_R7_N100032_U${U}_K64 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_candidate.cl DEFINES R=7 N=100032 USED=${U})
  b70_variant(dflash ROLE rerank 2304 ${U} 64 0 NAME df_rerank_R7_K2304_U${U}_C64_Q4 BUILD_IF DFLASH_BUILT SOURCE ${DF_DIR}/df_rerank.cl
                   DEFINES K=2304 USED=${U} N=200064 ${_ink_rr_km})
endforeach()
if(DFLASH_BUILT)
  # L1: the drafter's linears int8 (one scale a row) on gemm_sm_i8w's in-work-group K split (kSmallMTuning's
  # rows, wg_ksl the last field): q||k||v, o, gate||up, down, the conv kernel projections and the selector's at the
  # block's 8 rows; the context projection of a step's committed rows (fc over the four taps, a layer's k||v) at 1..8
  # rows (gemv_i8w at one). All read the next k-group's tiles ahead (bitwise against the same split).
  foreach(kn "2304;6144;12" "4096;2304;4" "2304;13824;12" "6912;2304;12" "2304;576;12" "2304;256;12")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    list(GET kn 2 _ksl)
    if(NOT TARGET kernel_gemm_sm_i8w_M8_K${_k}_N${_n}_wg${_ksl})
      add_gemm_sm_variant(8 ${_k} ${_n} 1 2 WG KSL ${_ksl} AHEAD)
      list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M8_K${_k}_N${_n}_wg${_ksl})
    endif()
  endforeach()
  foreach(M RANGE 1 8)
    foreach(kn "9216;2304;16" "2304;2048;12")
      list(GET kn 0 _k)
      list(GET kn 1 _n)
      list(GET kn 2 _ksl)
      if(M EQUAL 1)
        if(NOT TARGET kernel_gemv_i8w_M1_K${_k}_N${_n})
          add_gemv_i8w_variant(1 ${_k} ${_n})
        endif()
      elseif(NOT TARGET kernel_gemm_sm_i8w_M${M}_K${_k}_N${_n}_wg${_ksl})
        add_gemm_sm_variant(${M} ${_k} ${_n} 1 2 WG KSL ${_ksl} AHEAD)
        list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K${_k}_N${_n}_wg${_ksl})
      endif()
    endforeach()
  endforeach()
  foreach(M RANGE 9 16)   # ... and a row step's of several requests
    foreach(kn "9216;2304;16" "2304;2048;12")
      list(GET kn 0 _k)
      list(GET kn 1 _n)
      list(GET kn 2 _ksl)
      add_gemm_sm_variant(${M} ${_k} ${_n} 1 2 WG KSL ${_ksl} AHEAD)
      list(APPEND INKLING_SMALL_M kernel_gemm_sm_i8w_M${M}_K${_k}_N${_n}_wg${_ksl})
    endforeach()
  endforeach()
endif()
# ==== Inkling 2 Mini's DFlash 2 drafter ==== (end) ====
# ==== Qwen4-35B-A3B's DFlash 2 drafter ==== (begin) ====
# RadixArk/Qwen4-35B-A3B-Dflash2 (kernels::dflash::kQwen4Moe): hidden 2048, 16 / 2 heads x
# 128, FF 6144, block 8, the 2048 window over a 2048-slot ring, causal inside the block, conv group 16 x 2 taps, selector
# rank 256, the target's 248320-row head. Built here (after the shape sets: q4m's): df_prep and df_proj_wide at its
# hidden, MLP and heads; the attention's H1 / B4 reduce with CAUSAL=1 and the KS 2 DPAS part (2D reads, 256 GRF) at its
# 8 q heads a kv head; df_rerank at K 2048; the taps kernel at hidden 2048; the int8 linears at the block's 8 rows
# (kSmallMTuning's kQwen4Moe rows; 2048 x 512 and the 2-bit head at 7 rows are the hidden-2048 head block's builds). df_select and
# df_candidate are Qwen3.8's (the same vocabulary).
set(DFLASH_Q4M_BUILT OFF)
if(DFLASH_Q4_BUILT AND B70_Q4M)
  set(DFLASH_Q4M_BUILT ON)
endif()
set(_q4m_df M=8 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(dflash ROLE prep 2048 16 8 0 NAME df_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048)
b70_variant(dflash ROLE proj_wide 2048 2 NAME df_proj_wide_H2048_KV2_D128_R2048 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_proj_wide.cl DEFINES H=2048 WG=256 EPS=1e-06f NKV=2 HD=128 RING=2048)
b70_variant(dflash ROLE attn_causal 16 2 1 4 NAME df_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} WGA=128 CAUSAL=1 HPW=1 RPW=4)
# SLMKV: the 8 q heads of a KV head read its block's K / V once from SLM, not 8 times from the ring (bitwise;
# slower at 4 q heads a KV head, Qwen3.8's and tp's).
b70_variant(dflash ROLE attn_dpas 16 2 2 NAME df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} KS=2 BLK2D=1 SLMKV=1 OPTIONS -cl-intel-256-GRF-per-thread)
# the batched draft of several requests (one card, the blocks packed into the 8 rows; kernels::dflash::
# qwen4_moe_seqs_variants): df_prep's SEQS form, the DPAS part at KS 1 over the four rings and its causal H1 / B4
# reduce (Qwen3.8's SEQS lines at its hidden, MLP and heads); the selector walk is Qwen3.8's.
b70_variant(dflash ROLE prep_seqs 8 0 16 2048 NAME df_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=8 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 8 16 2 NAME df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} KS=1 SEQS=4 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 8 16 2 NAME df_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=4)
# the same at 16 rows (kernels::dflash::kSeqsRowsHalf) for the packed int4 drafter: up to four blocks in two 8-row DPAS
# row blocks, a block's DPAS rows the 8-row block that holds its row0, the selector walk over the 16-row table
set(_q4m_df16 M=16 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(dflash ROLE prep_seqs 16 0 16 2048 NAME df_prep_M16_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=16 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 16 16 2 NAME df_attn_M16_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df16} KS=1 SEQS=4 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 16 16 2 NAME df_attn_M16_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df16} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=4)
b70_variant(dflash ROLE select_seqs 16 0 NAME df_select_M16_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=16 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
# the same at four blocks of up to 8 rows (M 32, kernels::dflash::kSeqsRows) for the packed int4 drafter: a block's DPAS
# rows the 8-row block that holds its row0, the selector walk over the 32-row table (MAXR the readback's 8)
set(_q4m_df32 M=32 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(dflash ROLE prep_seqs 32 0 16 2048 NAME df_prep_M32_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=32 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 32 16 2 NAME df_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df32} KS=1 SEQS=4 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 32 16 2 NAME df_attn_M32_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df32} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=4)
b70_variant(dflash ROLE select_seqs 32 0 NAME df_select_M32_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=4)
# and eight blocks in those 32 rows (a tp card's up to eight requests in one pass, kernels::dflash::kSeqsWide): the DPAS
# part over eight rings and the selector walk over eight Controls (SEQS 8; the prep and the reduce read only the table)
b70_variant(dflash ROLE attn_seqs_part 32 16 2 8 NAME df_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS8
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df32} KS=1 SEQS=8 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE select_seqs 32 0 8 NAME df_select_M32_K16_Q16_RK256_V248320_SEQS8 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=32 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=8)
# the rows projection over eight requests' rings (df_ctx_store at SEQS 8; a committed row's bits are the four-ring
# build's): at the 8-row list and the 32-row one, whose table then holds eight blocks
foreach(_m 8 32)
  b70_variant(dflash ROLE prep_seqs8 ${_m} 0 16 2048 NAME df_prep_M${_m}_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS8
                   BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_prep.cl
                   DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=${_m} H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                           INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=8)
endforeach()
# the same at eight blocks (M 64, kernels::dflash::kSeqsRowsWide): a tp card's eight requests in one pass of the int4
# drafter, the DPAS part over eight rings and the selector walk over eight Controls (SEQS 8)
set(_q4m_df64 M=64 NH=16 NKV=2 HD=128 RING=2048 WIN=2048 PB=64)
b70_variant(dflash ROLE prep_seqs 64 0 16 2048 NAME df_prep_M64_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_prep.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} M=64 H=2048 WG=256 EPS=1e-06f VOCAB=248320 GROUP=16 CTAPS=2
                         INTER=6144 NH=16 NKV=2 HD=128 RING=2048 SEQS=4)
b70_variant(dflash ROLE attn_seqs_part 64 16 2 NAME df_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_dpas.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df64} KS=1 SEQS=8 OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(dflash ROLE attn_seqs_reduce 64 16 2 NAME df_attn_M64_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_rows.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df64} WGA=128 CAUSAL=1 HPW=1 RPW=4 SEQS=8)
b70_variant(dflash ROLE select_seqs 64 0 NAME df_select_M64_K16_Q16_RK256_V248320_SEQS BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_select.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=64 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=8)
# and up to sixteen blocks in those 64 rows (kernels::dflash::kSeqsMost: more than eight requests on two cards in one
# pass): the DPAS part over sixteen rings - 128 registers, K and V by 2D block reads (BLK2D's default) - and the selector
# walk over sixteen Controls; the prep and the reduce read only the table
b70_variant(dflash ROLE attn_seqs_part 64 16 2 16 NAME df_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_SEQS16
                 BUILD_IF DFLASH_Q4M_BUILT SOURCE ${DF_DIR}/df_attn_seqs16.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} ${_q4m_df64} KS=1 SEQS=16)
b70_variant(dflash ROLE select_seqs 64 0 16 NAME df_select_M64_K16_Q16_RK256_V248320_SEQS16 BUILD_IF DFLASH_Q4_BUILT
                 SOURCE ${DF_DIR}/df_select_seqs16.cl
                 DEFINES ${CTRL_DEFINES} ${DCTL_DEFINES} MAXR=8 ROWS=64 TOPK=16 QS=16 V2=1 RANK=256 VROWS=248320 SEQS=16)
i8_order_defs(248320 _q4m_rr_km)
b70_variant(dflash ROLE rerank 2048 248077 64 0 NAME df_rerank_R7_K2048_U248077_C64_Q4 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=2048 USED=248077 C=64 N=248320 ${_q4m_rr_km})
# `--parallel tp`: a card's half (Qwen3.8-Flash-Next's block has the merge)
b70_variant(dflash ROLE rerank 2048 124160 64 0 NAME df_rerank_R7_K2048_U124160_C64_Q4_B0 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=2048 USED=124160 C=64 ID_BASE=0u N=124160 ${_tp_rr_km})
b70_variant(dflash ROLE rerank 2048 123917 64 124160 NAME df_rerank_R7_K2048_U123917_C64_Q4_B124160 BUILD_IF DFLASH_Q4M_BUILT
                 SOURCE ${DF_DIR}/df_rerank.cl DEFINES K=2048 USED=123917 C=64 ID_BASE=124160u N=124160 ${_tp_rr_km})
if(DFLASH_Q4M_BUILT)
  add_ocloc_kernel(tap_mean_H2048_HC4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tap_mean.cl DEFINES H=2048 HC=4)
  # its drafter's taps are the next layer's attention read (kernels::qwen4exp::taps_at_read): one row copied
  add_ocloc_kernel(tap_mean_H2048_HC1 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/tap_mean.cl DEFINES H=2048 HC=1)
  set(_q4m_small_m "")
  foreach(kn "2048;2560" "2048;2048" "2048;12288" "6144;2048" "10240;2048" "2048;256")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 2 WG)
    list(APPEND _q4m_small_m kernel_gemm_sm_i8w_M8_K${_k}_N${_n}_wg)
  endforeach()
  # its packed int4 g64 export at the same 8 rows (kSmallMTuning's layout-1 rows: one slice, magic dequant, each with
  # its row's knobs)
  foreach(kn "2048 2560" "2048 2048" "2048 12288 XA" "6144 2048" "10240 2048 PF" "2048 256 CSG 1 PF XA"
             "2048 512 CSG 1 PF XA")
    separate_arguments(_kn UNIX_COMMAND "${kn}")
    list(POP_FRONT _kn _k _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 1 WG MG ${_kn})
    list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
    if(NOT _k EQUAL 10240)   # the draft list's rows also at the 16-row batched pass (kSmDraft8W64; fc is the projection's)
      add_gemm_sm_variant(16 ${_k} ${_n} 1 1 WG MG ${_kn})
      list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
    endif()
  endforeach()
  # the batched pass of four requests' blocks (kSmDraft8W): the draft list's int4 rows at 32 by gemm_sm_wide's row
  # chunk, the 2-bit candidate head at its 31 rows at 256 GRF (kSmVerify8D31, g256_from 31)
  foreach(kn "2048;2560" "2048;2048" "2048;12288" "6144;2048" "2048;256" "2048;512")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    add_gemm_sm_wide_variant(32 ${_k} ${_n} 1 1 rc32 WG MG)
    list(APPEND _q4m_small_m kernel_gemm_sm_wide_M32_K${_k}_N${_n}_S1_L1_wg_mg_rc32_pf1_g256)
    add_gemm_sm_wide_variant(64 ${_k} ${_n} 1 1 rc32 WG MG)   # eight blocks (kSmDraft8W64)
    list(APPEND _q4m_small_m kernel_gemm_sm_wide_M64_K${_k}_N${_n}_S1_L1_wg_mg_rc32_pf1_g256)
  endforeach()
  # the rows projection's fc at 32 rows (kSmDraft8W: several requests' committed rows in one list)
  add_gemm_sm_wide_variant(32 10240 2048 1 1 rc32 WG MG)
  list(APPEND _q4m_small_m kernel_gemm_sm_wide_M32_K10240_N2048_S1_L1_wg_mg_rc32_pf1_g256)
  add_gemm_sm_variant(15 2048 248320 1 3 MG XA)   # the 16-row pass's 15 (kSmVerify8D63)
  list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
  add_gemm_sm_variant(31 2048 248320 1 3 MG XA G256)
  list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
  add_gemm_sm_variant(63 2048 248320 1 3 MG XA G256)   # the 63 rows of eight blocks (kSmVerify8D63)
  list(APPEND _q4m_small_m kernel_${GEMM_SM_NAME})
  set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${_q4m_small_m})   # gemm_sm_names_test's list
endif()
# ==== Qwen4-35B-A3B's DFlash 2 drafter ==== (end) ====
# Qwen3.8-Flash-Next's DFlash 2 drafter, its served form (kernels::dflash::flash_next_draft_variants(.., true)) - here,
# below add_gemm_sm_variant: the packed int4 linears at the block's 8 rows on gemm_sm's in-work-group split
# (kSmallMTuning's rows: one slice, so the plain df_prep / df_select read them) and the target head's 2-bit candidate
# pass at the 7 draft rows; df_candidate is Qwen3.8's (the same head rows), df_rerank at K 2560 is in its block above.
if(DFLASH_Q4_BUILT)
  set(_fn_small_m kernel_gemm_sm_M7_K2560_N248320_S1_L3_mg_xa)
  # (each with its kSmallMTuning row's knobs)
  foreach(kn "2560 6144" "4096 2560 PF XA" "2560 15360 XA" "7680 2560" "2560 640 XA" "2560 256 XA" "12800 2560"
             "2560 2048")
    separate_arguments(_kn UNIX_COMMAND "${kn}")
    list(POP_FRONT _kn _k _n)
    add_gemm_sm_variant(8 ${_k} ${_n} 1 1 WG MG ${_kn})
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  endforeach()
  add_gemm_sm_variant(7 2560 248320 1 3 MG XA)
  # beside several requests (kSmDraft8W64 / kSmDraft8W / kSmDraft7W63): the draft list's rows at the batched passes'
  # 16 rows (their row's knobs) and at 32 and 64 by gemm_sm_wide's row chunk, fc at the rows projection's 32, the 2-bit
  # candidate head at 15, and at 31 and 63 at 256 GRF
  foreach(kn "2560 6144" "4096 2560 PF XA" "2560 15360 XA" "7680 2560" "2560 640 XA" "2560 256 XA" "2560 2048")
    separate_arguments(_kn UNIX_COMMAND "${kn}")
    list(POP_FRONT _kn _k _n)
    add_gemm_sm_variant(16 ${_k} ${_n} 1 1 WG MG ${_kn})
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
    foreach(_m 32 64)
      add_gemm_sm_wide_variant(${_m} ${_k} ${_n} 1 1 rc32 WG MG)
      list(APPEND _fn_small_m kernel_gemm_sm_wide_M${_m}_K${_k}_N${_n}_S1_L1_wg_mg_rc32_pf1_g256)
    endforeach()
  endforeach()
  add_gemm_sm_wide_variant(32 12800 2560 1 1 rc32 WG MG)
  list(APPEND _fn_small_m kernel_gemm_sm_wide_M32_K12800_N2560_S1_L1_wg_mg_rc32_pf1_g256)
  add_gemm_sm_variant(15 2560 248320 1 3 MG XA)
  list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  foreach(_m 31 63)
    add_gemm_sm_variant(${_m} 2560 248320 1 3 MG XA G256)
    list(APPEND _fn_small_m kernel_${GEMM_SM_NAME})
  endforeach()
  set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${_fn_small_m})   # gemm_sm_names_test's list
endif()
b70_write_variant_table(dflash kernels::dflash kVariants B70_DFLASH_KERNELS)
b70_write_variant_table(tp kernels::tp kVariants B70_TP_KERNELS)
set_property(GLOBAL APPEND PROPERTY B70_GEMM_SM_KERNELS ${INKLING_SMALL_M})
b70_write_variant_table(inkling2 kernels::inkling2 kVariants B70_INKLING_KERNELS)
b70_write_variant_table(inkling2_prefill kernels::inkling2 kPrefillVariants B70_INKLING_PREFILL_KERNELS)

# ==== LFM3 text model (d1-Omni-2B) one-pass prompt ==== (begin) ====
# d1 reads its answers off one pass (no decode): one sequence a pass, at most kernels::lfm3::kRows rows, every layer's
# rows before the next layer. Shared sources at LFM3's shapes, each change behind the LFM3 define (every other
# binary's command line and source unchanged): kol_prep.cl (the norm, the sandwich's post norm + add, the attention
# prep with LFM3's gate and one-rounding RoPE, eps 1e-5), kol_pf_attn.cl (the flash over the pass's own rows: window
# 256 in the 8-row form, `set` on the full layers in the query-in-the-lane form QLANE, its 8-row form kept for the
# kernels test), prefill/pf_embed.cl and prefill/pf_prep.cl's pf_res_fold at hidden 2048; the
# GEMMs are the shape-free pf_gemm builds over resident bf16 slabs. New: lfm3/lfm3_conv.cl, the short convolution.
option(B70_LFM3 "build the LFM3 (d1-Omni-2B) prompt-pass variants" ON)
set(LFM3_ROWS 65536)
set(LFM3_PF ${CMAKE_CURRENT_SOURCE_DIR}/prefill)
set(LFM3_HEADS Q_HEADS=16 KV_HEADS=4 HD=128)
b70_variant(lfm3 ROLE embed NAME lfm3_embed_gather_D2048_V128000 BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_embed.cl DEFINES HIDDEN=2048 VOCAB=128000)
b70_variant(lfm3 ROLE fold 0 NAME pf_res_fold_K2048_SP0_G16 BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_prep.cl DEFINES K=2048 S_PREV=0 FOLD_G=16)
b70_variant(lfm3 ROLE fold 1 NAME pf_res_fold_K2048_SP1_G16_Z BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_prep.cl DEFINES K=2048 S_PREV=1 FOLD_G=16 ZERO_RESID=1)
b70_variant(lfm3 ROLE norm NAME lfm3_norm_M${LFM3_ROWS}_K2048_G16_W16 BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=${LFM3_ROWS} K=2048 NORM_G=16 NORM_WGS=16 KOL_EPS=1e-5f)
b70_variant(lfm3 ROLE post_add NAME lfm3_post_add_M${LFM3_ROWS}_K2048_G16 BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=${LFM3_ROWS} K=2048 POST_G=16 KOL_EPS=1e-5f)
# attn_prep and conv: 0 over the bf16 GEMM's fp32 sums, 1 over the W8A8 GEMM's bf16 store (PART_BF16)
b70_variant(lfm3 ROLE attn_prep 0 NAME lfm3_attn_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4 BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f)
b70_variant(lfm3 ROLE attn_prep 1 NAME lfm3_attn_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4_B16 BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f PART_BF16=1)
# SEGS (a last role number of 1): several sequences one after another in one pass, each kernel that reads across rows
# stopping at a sequence's bounds (the row table `seg`, its last argument): RoPE from the sequence's first row, the
# convolution's taps zero before it, the flash's keys and key tiles within it. Each sequence's rows are its own pass's
# bytes
b70_variant(lfm3 ROLE attn_prep 0 1 NAME lfm3_attn_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4_SEGS BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f SEGS=1)
b70_variant(lfm3 ROLE attn_prep 1 1 NAME lfm3_attn_prep_M${LFM3_ROWS}_N3088_LD3328_Q16KV4_B16_SEGS BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_ROWS} QKV_N=3088 QKV_LD=3328 QKV_S=1 ${LFM3_HEADS} SLIDING=0 RING=0
                    LFM3=1 KOL_EPS=1e-5f PART_BF16=1 SEGS=1)
foreach(SL 1 0)
  if(SL)
    set(_n lfm3_flash_attn_Q16KV4_W256)
    set(_w WINDOW=256)
  else()
    set(_n lfm3_flash_attn_Q16KV4_SET)
    set(_w WINDOW=0)
  endif()
  b70_variant(lfm3 ROLE flash ${SL} NAME ${_n} BUILD_IF B70_LFM3 SOURCE ${KOL_CL}/kol_pf_attn.cl
              DEFINES KT=64 RPW=8 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 ${_w}
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
b70_variant(lfm3 ROLE flash 1 1 NAME lfm3_flash_attn_Q16KV4_W256_SEGS BUILD_IF B70_LFM3 SOURCE ${KOL_CL}/kol_pf_attn.cl
            DEFINES KT=64 RPW=8 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=256 SEGS=1
            OPTIONS -cl-intel-256-GRF-per-thread)
# the full layers' `set` mask on the transposed walk (kol_pf_attn.cl QLANE: the query in the lane, 16 rows a sub-group,
# key tile 32): P as hi + lo bf16 halves (0, the pass's), or as one bf16 (1, PV_ONE)
foreach(P1 0 1)
  if(P1)
    set(_n lfm3_flash_attn_Q16KV4_SET_QL_PV1)
  else()
    set(_n lfm3_flash_attn_Q16KV4_SET_QL)
  endif()
  b70_variant(lfm3 ROLE flash_set ${P1} NAME ${_n} BUILD_IF B70_LFM3 SOURCE ${KOL_CL}/kol_pf_attn.cl
              DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=0 QLANE=1
                      PV_ONE=${P1} CVT=1
              OPTIONS -cl-intel-256-GRF-per-thread)
  b70_variant(lfm3 ROLE flash_set ${P1} 1 NAME ${_n}_SEGS BUILD_IF B70_LFM3 SOURCE ${KOL_CL}/kol_pf_attn.cl
              DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=0 QLANE=1
                      PV_ONE=${P1} CVT=1 SEGS=1
              OPTIONS -cl-intel-256-GRF-per-thread)
endforeach()
# the sliding layers' window of 256 on the same transposed walk (QLANE, P hi + lo; key tile 64).
# CVT 1 in both: the hardware bf16 convert (bitwise)
b70_variant(lfm3 ROLE flash_window NAME lfm3_flash_attn_Q16KV4_W256_QL BUILD_IF B70_LFM3 SOURCE ${KOL_CL}/kol_pf_attn.cl
            DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=256 QLANE=1 PV_ONE=0
                    CVT=1
            OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(lfm3 ROLE flash_window 1 NAME lfm3_flash_attn_Q16KV4_W256_QL_SEGS BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_pf_attn.cl
            DEFINES KT=32 RPW=16 HPW=4 Q_HEADS=16 KV_HEADS=4 EXP2=0 EAGER=0 RING=0 LFM3=1 WINDOW=256 QLANE=1 PV_ONE=0
                    CVT=1 SEGS=1
            OPTIONS -cl-intel-256-GRF-per-thread)
b70_variant(lfm3 ROLE conv 0 NAME lfm3_short_conv_D2048 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl DEFINES HIDDEN=2048 CVT=1)
b70_variant(lfm3 ROLE conv 1 NAME lfm3_short_conv_D2048_B16 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl DEFINES HIDDEN=2048 PART_BF16=1 CVT=1)
b70_variant(lfm3 ROLE conv 0 1 NAME lfm3_short_conv_D2048_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl DEFINES HIDDEN=2048 CVT=1 SEGS=1)
b70_variant(lfm3 ROLE conv 1 1 NAME lfm3_short_conv_D2048_B16_SEGS BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl DEFINES HIDDEN=2048 PART_BF16=1 CVT=1 SEGS=1)
# W8A8: the convolution ending in out_proj's rotation and quantisation (CONV_QUANT, pf_quant_had's bytes; y not
# written), at 1 or 4 sub-groups a 1024-block (HAD_SG; the pass binds 4 below 8k rows)
foreach(HS 1 4)
  b70_variant(lfm3 ROLE conv_quant ${HS} NAME lfm3_short_conv_quant_D2048_S${HS} BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl
              DEFINES HIDDEN=2048 PART_BF16=1 CONV_QUANT=1 FWHT_FMA=1 HAD_SG=${HS} CVT=1)
  b70_variant(lfm3 ROLE conv_quant ${HS} 1 NAME lfm3_short_conv_quant_D2048_S${HS}_SEGS BUILD_IF B70_LFM3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl
              DEFINES HIDDEN=2048 PART_BF16=1 CONV_QUANT=1 FWHT_FMA=1 HAD_SG=${HS} CVT=1 SEGS=1)
endforeach()
# W8A8: a linear's bf16 input rotated by R_K and quantised a row (pf_quant_had; K 7680 zero-extended to 8192)
b70_variant(lfm3 ROLE quant 2048 NAME lfm3_quant_had_K2048 BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_int8.cl DEFINES PF_QUANT_HAD=1 NBLK=2 FWHT_FMA=1)
b70_variant(lfm3 ROLE quant 7680 NAME lfm3_quant_had_K7680 BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_int8.cl DEFINES PF_QUANT_HAD=1 NBLK=8 PAD_K=1 FWHT_FMA=1)
# W8A8: the norm before a linear ending in the same rotation and quantisation (pf_norm_fused.cl NORM_QUANT, Kolibri's
# norm): layer 0's (0: the embedded residual as it is) and the sandwich + next norm (1, over the GEMM's bf16 store);
# the sandwich + next norm into bf16 x (pf_sandwich_norm: the bf16 pass over fp32 sums, W8A8's last sandwich over the
# bf16 store, _B16); bitwise the launches they replace. Each at 1 or 4 sub-groups a 1024-block (HAD_SG; the pass binds
# 4 below 1024 rows).
foreach(HS 1 4)
  b70_variant(lfm3 ROLE norm_quant 0 ${HS} NAME lfm3_norm_quant_K2048_G16_S${HS} BUILD_IF B70_LFM3
              SOURCE ${LFM3_PF}/pf_norm_fused.cl
              DEFINES K=2048 S_PREV=0 FOLD_G=16 NORM_QUANT=1 FWHT_FMA=1 KOL_NORM=1 KOL_EPS=1e-5f HAD_SG=${HS})
  b70_variant(lfm3 ROLE norm_quant 1 ${HS} NAME lfm3_sandwich_quant_K2048_G16_S${HS} BUILD_IF B70_LFM3
              SOURCE ${LFM3_PF}/pf_norm_fused.cl
              DEFINES K=2048 S_PREV=1 FOLD_G=16 NORM_QUANT=1 FWHT_FMA=1 KOL_NORM=1 KOL_EPS=1e-5f SANDWICH=1 HAD_SG=${HS}
                      PART_BF16=1)
  b70_variant(lfm3 ROLE sandwich ${HS} 0 NAME lfm3_sandwich_K2048_G16_S${HS} BUILD_IF B70_LFM3
              SOURCE ${LFM3_PF}/pf_norm_fused.cl
              DEFINES K=2048 S_PREV=1 FOLD_G=16 KOL_NORM=1 KOL_EPS=1e-5f SANDWICH=1 HAD_SG=${HS})
  b70_variant(lfm3 ROLE sandwich ${HS} 1 NAME lfm3_sandwich_K2048_G16_S${HS}_B16 BUILD_IF B70_LFM3
              SOURCE ${LFM3_PF}/pf_norm_fused.cl
              DEFINES K=2048 S_PREV=1 FOLD_G=16 KOL_NORM=1 KOL_EPS=1e-5f SANDWICH=1 HAD_SG=${HS} PART_BF16=1)
endforeach()
# d1-Omni-2B's audio encoder (an LFM2: hidden 768, 8 / 4 heads x 96, a causal window of 32, a 3-tap short convolution;
# a clip is at most LFM3_AUDIO_ROWS rows) and its downsampler, the shapes the shared sources did not have:
# lfm3/lfm3_audio_conv.cl (the 3x3 stride-2 convolutions, 256 channels - conv_in with SiLU, the depthwise ones
# without), lfm3_conv.cl at 768 channels and 3 taps, kol_prep.cl's attention prep and kol_pf_attn.cl's window walk in
# their LFM2 forms (head 96, no gate, RoPE with torch's three bf16 roundings).
set(LFM3_AUDIO_ROWS 7680)
b70_variant(lfm3 ROLE audio_conv 0 NAME lfm3_audio_conv_in_C256 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_audio_conv.cl DEFINES CH=256 IN_CH=1 SILU=1)
b70_variant(lfm3 ROLE audio_conv 1 NAME lfm3_audio_conv_dw_C256 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_audio_conv.cl DEFINES CH=256 IN_CH=256)
b70_variant(lfm3 ROLE audio_short_conv NAME lfm3_short_conv_D768_T3 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/lfm3/lfm3_conv.cl DEFINES HIDDEN=768 TAPS=3 CVT=1)
b70_variant(lfm3 ROLE audio_attn_prep NAME lfm3_audio_attn_prep_M${LFM3_AUDIO_ROWS}_N1536_Q8KV4 BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=${LFM3_AUDIO_ROWS} QKV_N=1536 QKV_LD=1536 QKV_S=1 Q_HEADS=8 KV_HEADS=4 HD=96
                    SLIDING=0 RING=0 LFM3=1 LFM2=1 KOL_EPS=1e-5f)
b70_variant(lfm3 ROLE audio_flash NAME lfm3_audio_flash_attn_Q8KV4_W32_QL BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_pf_attn.cl
            DEFINES KT=32 RPW=16 HPW=2 Q_HEADS=8 KV_HEADS=4 HD=96 EXP2=0 EAGER=0 RING=0 LFM3=1 LFM2=1 WINDOW=32 QLANE=1
                    PV_ONE=0 CVT=1
            OPTIONS -cl-intel-256-GRF-per-thread)
# the encoder's residual add and norm at hidden 768, three 256-column chunks a row: pf_res_fold (0: the downsampler's
# output as it is, 1: a linear's fp32 sums folded in) and kol_norm_finish over a clip's rows; the projector's
# LayerNorm (vis_ln at 768, eps 1e-5)
b70_variant(lfm3 ROLE audio_fold 0 NAME pf_res_fold_K768_SP0_G3 BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_prep.cl DEFINES K=768 S_PREV=0 FOLD_G=3)
b70_variant(lfm3 ROLE audio_fold 1 NAME pf_res_fold_K768_SP1_G3 BUILD_IF B70_LFM3
            SOURCE ${LFM3_PF}/pf_prep.cl DEFINES K=768 S_PREV=1 FOLD_G=3)
b70_variant(lfm3 ROLE audio_norm NAME lfm3_audio_norm_M${LFM3_AUDIO_ROWS}_K768_G3_W3 BUILD_IF B70_LFM3
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=${LFM3_AUDIO_ROWS} K=768 NORM_G=3 NORM_WGS=3 KOL_EPS=1e-5f)
b70_variant(lfm3 ROLE audio_ln NAME lfm3_audio_ln_D768 BUILD_IF B70_LFM3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/vision/vis_ln.cl DEFINES HIDDEN=768 EPS=1e-5f)
b70_write_variant_table(lfm3 kernels::lfm3 kVariants B70_LFM3_KERNELS)
# ==== LFM3 text model (d1-Omni-2B) one-pass prompt ==== (end) ====

# ==== Qwen3-8B (model::qwen3_8b()) decode and prefill ============= (begin) ====
option(B70_QWEN3 "build the Qwen3-8B decode and prefill variants" ON)
if(B70_QWEN3)
  add_gemv_variant(1 4096 6144 2 1)            # q||k||v int4 S2 L1
  add_gemv_variant(1 4096 4096 4 1)            # o_proj int4 S4 L1
  add_gemv_variant(1 4096 24576 2 1)           # gate||up int4 S2 L1
  add_gemv_variant(1 12288 4096 8 1)           # down_proj int4 S8 L1
  add_gemv_variant(1 4096 151936 1 1)          # lm_head int4 S1 L1
  add_gemv_bf16_variant(1 4096 151936 64 1)    # lm_head bf16
  add_gemv_i8w_variant(1 4096 151936)          # lm_head int8
  add_prep_res_fold(1 4096 0 16)
  add_prep_res_fold(1 4096 4 16)
  add_prep_res_fold(1 4096 8 16)
endif()
b70_variant(qwen3 NAME gemv_M1_K4096_N6144_S2_L1 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME gemv_M1_K4096_N4096_S4_L1 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME gemv_M1_K4096_N24576_S2_L1 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME gemv_M1_K12288_N4096_S8_L1 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME gemv_M1_K4096_N151936_S1_L1 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME gemv_bf16_M1_K4096_N151936 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME gemv_i8w_M1_K4096_N151936 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME prep_res_fold_M1_K4096_SP0_G16 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME prep_res_fold_M1_K4096_SP4_G16 BUILD_IF B70_QWEN3)
b70_variant(qwen3 NAME prep_res_fold_M1_K4096_SP8_G16 BUILD_IF B70_QWEN3)
b70_variant(qwen3 ROLE embed 1 NAME q3_embed_gather_M1_D4096_V151936 BUILD_IF B70_QWEN3
            SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
            DEFINES ${CTRL_DEFINES} M=1 HIDDEN=4096 VOCAB=151936)
set(Q3_ARGMAX_DEFINES ${CTRL_DEFINES} VOCAB=151936 VOCAB_USED=151936)
b70_variant(qwen3 ROLE candidate NAME df_candidate_R1_N151936_U151669_K64 BUILD_IF B70_QWEN3
            SOURCE ${DF_DIR}/df_candidate.cl DEFINES R=1 N=151936 USED=151669 C=64)
b70_variant(qwen3 ROLE argmax1 1 NAME q3_argmax_stage1_M1_N151936_V151936 BUILD_IF B70_QWEN3
            SOURCE ${ARGMAX_CL} DEFINES ${Q3_ARGMAX_DEFINES} M=1)
b70_variant(qwen3 ROLE argmax2 NAME q3_argmax_stage2_N151936 BUILD_IF B70_QWEN3
            SOURCE ${ARGMAX_CL} DEFINES ${Q3_ARGMAX_DEFINES})
b70_variant(qwen3 ROLE norm 1 NAME q3_norm_M1_K4096_G16_W16 BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=1 K=4096 NORM_G=16 NORM_WGS=16)
b70_variant(qwen3 ROLE silu 1 2 NAME q3_silu_mul_M1_I12288_S2 BUILD_IF B70_QWEN3
            SOURCE ${PREP_CL} DEFINES M=1 INTERMEDIATE=12288 SILU_S=2)
b70_variant(qwen3 ROLE attn_prep 1 2 NAME q3_attn_prep_M1_N6144_S2_Q32KV8 BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=1 QKV_N=6144 QKV_S=2 Q_HEADS=32 KV_HEADS=8 HD=128 SLIDING=0 ROPE=1 RING=0)
b70_variant(qwen3 ROLE attn 1 ${ATTN_V2_TGT} NAME q3_attn_M1_T${ATTN_V2_TGT}_Q32KV8_F BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_attn.cl
            DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} Q_HEADS=32 KV_HEADS=8 WINDOW=0 RING=0)
# Batched multi-sequence decode (M = 2, 4, 8): shares all weights across active slots; one Q3_BATCH_SLOTS attention binary serves all M.
b70_variant(qwen3 ROLE attn_batch NAME q3_attn_batch_T${ATTN_V2_TGT}_Q32KV8_F BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_attn.cl
            DEFINES ${CTRL_DEFINES} M=1 TGT=${ATTN_V2_TGT} Q_HEADS=32 KV_HEADS=8 WINDOW=0 RING=0 Q3_BATCH_SLOTS=1)
b70_variant(qwen3 ROLE attn_prep_batch 1 2 NAME q3_attn_prep_batch_M1_N6144_S2_Q32KV8 BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=1 QKV_N=6144 QKV_S=2 Q_HEADS=32 KV_HEADS=8 HD=128 SLIDING=0 ROPE=1 RING=0 Q3_BATCH_SLOTS=1)
foreach(BM 2 4 8)
  if(B70_QWEN3)
    add_gemv_variant(${BM} 4096 6144 2 1)
    add_gemv_variant(${BM} 4096 4096 4 1)
    add_gemv_variant(${BM} 4096 24576 2 1)
    add_gemv_variant(${BM} 12288 4096 8 1)
    add_gemv_variant(${BM} 4096 151936 1 1)
    add_gemv_bf16_variant(${BM} 4096 151936 64 1)
    add_gemv_i8w_variant(${BM} 4096 151936)
    add_prep_res_fold(${BM} 4096 0 16)
    add_prep_res_fold(${BM} 4096 4 16)
    add_prep_res_fold(${BM} 4096 8 16)
  endif()
  b70_variant(qwen3 NAME gemv_M${BM}_K4096_N6144_S2_L1 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME gemv_M${BM}_K4096_N4096_S4_L1 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME gemv_M${BM}_K4096_N24576_S2_L1 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME gemv_M${BM}_K12288_N4096_S8_L1 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME gemv_M${BM}_K4096_N151936_S1_L1 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME gemv_bf16_M${BM}_K4096_N151936 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME gemv_i8w_M${BM}_K4096_N151936 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME prep_res_fold_M${BM}_K4096_SP0_G16 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME prep_res_fold_M${BM}_K4096_SP4_G16 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 NAME prep_res_fold_M${BM}_K4096_SP8_G16 BUILD_IF B70_QWEN3)
  b70_variant(qwen3 ROLE embed ${BM} NAME q3_embed_gather_M${BM}_D4096_V151936 BUILD_IF B70_QWEN3
              SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/embed_gather.cl
              DEFINES ${CTRL_DEFINES} M=${BM} HIDDEN=4096 VOCAB=151936)
  b70_variant(qwen3 ROLE argmax1 ${BM} NAME q3_argmax_stage1_M${BM}_N151936_V151936 BUILD_IF B70_QWEN3
              SOURCE ${ARGMAX_CL} DEFINES ${Q3_ARGMAX_DEFINES} M=${BM})
  b70_variant(qwen3 ROLE norm ${BM} NAME q3_norm_M${BM}_K4096_G16_W16 BUILD_IF B70_QWEN3
              SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=${BM} K=4096 NORM_G=16 NORM_WGS=16)
  b70_variant(qwen3 ROLE silu ${BM} 2 NAME q3_silu_mul_M${BM}_I12288_S2 BUILD_IF B70_QWEN3
              SOURCE ${PREP_CL} DEFINES M=${BM} INTERMEDIATE=12288 SILU_S=2)
  b70_variant(qwen3 ROLE attn_prep_batch ${BM} 2 NAME q3_attn_prep_batch_M${BM}_N6144_S2_Q32KV8 BUILD_IF B70_QWEN3
              SOURCE ${KOL_CL}/kol_prep.cl
              DEFINES ${CTRL_DEFINES} M=${BM} QKV_N=6144 QKV_S=2 Q_HEADS=32 KV_HEADS=8 HD=128 SLIDING=0 ROPE=1 RING=0 Q3_BATCH_SLOTS=1)
endforeach()
b70_write_variant_table(qwen3 kernels::qwen3 kDecodeVariants B70_QWEN3_DECODE_KERNELS)

set(Q3_PF_REUSE ${CMAKE_CURRENT_SOURCE_DIR}/prefill)
b70_variant(qwen3_prefill ROLE embed NAME q3_pf_embed_gather_D4096_V151936 BUILD_IF B70_QWEN3
            SOURCE ${Q3_PF_REUSE}/pf_embed.cl DEFINES HIDDEN=4096 VOCAB=151936)
b70_variant(qwen3_prefill NAME pf_res_fold_K4096_SP0_G16 BUILD_IF B70_QWEN3
            SOURCE ${Q3_PF_REUSE}/pf_prep.cl DEFINES K=4096 S_PREV=0 FOLD_G=16)
b70_variant(qwen3_prefill NAME pf_res_fold_K4096_SP1_G16 BUILD_IF B70_QWEN3
            SOURCE ${Q3_PF_REUSE}/pf_prep.cl DEFINES K=4096 S_PREV=1 FOLD_G=16)
b70_variant(qwen3_prefill ROLE norm 2048 NAME q3_norm_M2048_K4096_G16_W16 BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_prep.cl DEFINES M=2048 K=4096 NORM_G=16 NORM_WGS=16)
b70_variant(qwen3_prefill ROLE silu NAME q3_pf_silu_mul_I12288 BUILD_IF B70_QWEN3
            SOURCE ${Q3_PF_REUSE}/pf_prep.cl DEFINES INTERMEDIATE=12288)
b70_variant(qwen3_prefill ROLE attn_prep 2048 1 NAME q3_attn_prep_M2048_N6144_S1_Q32KV8 BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_prep.cl
            DEFINES ${CTRL_DEFINES} M=2048 QKV_N=6144 QKV_S=1 Q_HEADS=32 KV_HEADS=8 HD=128 SLIDING=0 ROPE=1 RING=0)
b70_variant(qwen3_prefill ROLE flash NAME q3_pf_flash_attn_Q32KV8_F BUILD_IF B70_QWEN3
            SOURCE ${KOL_CL}/kol_pf_attn.cl
            DEFINES KT=64 RPW=8 HPW=4 Q_HEADS=32 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0
            OPTIONS -cl-intel-256-GRF-per-thread)
foreach(row "4096 6144" "4096 4096" "4096 24576" "12288 4096")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  b70_variant(qwen3_prefill ROLE dequant_slab ${K} ${N} NAME pf_dequant_slab_K${K}_N${N}_L1_BS BUILD_IF B70_QWEN3
              SOURCE ${Q3_PF_REUSE}/pf_dequant_slab.cl DEFINES K=${K} N=${N} LAYOUT=1 BLOCK_STORE=1)
endforeach()
b70_variant(qwen3_prefill NAME pf_gemm_q4_A4_B1_S1_L1 BUILD_IF B70_QWEN3)
b70_variant(qwen3_prefill NAME pf_gemm_q4_A8_B1_S2_L1 BUILD_IF B70_QWEN3)
foreach(name pf_gemm_T0 pf_gemm_T0_SILU pf_gemm_small_A2_B2_S4_SILU pf_gemm_small_A4_B2_S4_SILU)
  b70_variant(qwen3_prefill NAME ${name} BUILD_IF B70_QWEN3)
endforeach()
b70_write_variant_table(qwen3_prefill kernels::qwen3 kPrefillVariants B70_QWEN3_PREFILL_KERNELS)
# ==== Qwen3-8B decode and prefill =================================== (end) ====

# ==== Mistral 5 (NemoChonk) ====================================================
set(M5_CL ${CMAKE_CURRENT_SOURCE_DIR}/mistral5)
add_custom_target(m5_kernels)
add_dependencies(m5_kernels kernel_m5_wide_res kernel_m5_gdp kernel_m5_dsa kernel_m5_moe kernel_m5_linear)
add_ocloc_kernel(m5_wide_res SOURCE ${M5_CL}/m5_wide_res.cl)
add_ocloc_kernel(m5_gdp SOURCE ${M5_CL}/m5_gdp.cl)
add_ocloc_kernel(m5_dsa SOURCE ${M5_CL}/m5_dsa.cl)
add_ocloc_kernel(m5_moe SOURCE ${M5_CL}/m5_moe.cl)
add_ocloc_kernel(m5_linear SOURCE ${M5_CL}/m5_linear.cl)
foreach(MM 1 2 3 4)
  add_ocloc_kernel(m5_funnel_q2_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q2_funnel.cl
                   DEFINES M=${MM} K=3072 N=262144 GEMV_KMAJOR=1 GEMV_KMAJOR_B=4 GEMV_AHEAD=2)
  add_dependencies(m5_kernels kernel_m5_funnel_q2_M${MM})
endforeach()
add_ocloc_kernel(m5_candidate_262144_K64 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/dflash/df_candidate.cl
                 DEFINES R=7 N=262144 USED=262144 C=64)
add_dependencies(m5_kernels kernel_m5_candidate_262144_K64)
# ==== Mistral 5 (NemoChonk) ========================================= (end) ====

# ==== Extra kernel forms ====
# A folder kernels-extra/ at the tree's root, when present, adds forms through its CMakeLists.txt:
# add_extra_form(<variant> SOURCE <file>) builds <variant>'s own command line (its defines and options) from another
# source as extra_<variant>. kernels::path() loads extra_<variant>.bin where it is built in
# place of <variant>.bin: the same entries and arguments, every output byte the same.
function(add_extra_form NAME)
  cmake_parse_arguments(X "" "SOURCE" "" ${ARGN})
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${NAME})
  if(NOT _a OR NOT X_SOURCE)
    message(FATAL_ERROR "add_extra_form(${NAME}): needs a variant an add_ocloc_kernel line builds, and SOURCE")
  endif()
  cmake_parse_arguments(P "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(extra_${NAME} SOURCE ${X_SOURCE} DEFINES ${P_DEFINES} DEPENDS ${P_DEPENDS} OPTIONS ${P_OPTIONS}
                   INTERNAL_OPTIONS ${P_INTERNAL_OPTIONS})
  add_dependencies(kernel_${NAME} kernel_extra_${NAME})   # whatever builds the variant builds its extra form
  # <kernel dir>/extra_forms.txt: one line a variant with an extra form, "<variant> <its source, from the tree root>",
  # so a check can tell when a change to a source is only ever run through its extra form (B70_EXTRA_KERNELS=0 runs it)
  get_filename_component(_s "${P_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  file(RELATIVE_PATH _s "${CMAKE_SOURCE_DIR}" "${_s}")
  file(APPEND "${B70_KERNEL_DIR}/extra_forms.txt" "${NAME} ${_s}\n")
endfunction()
file(REMOVE "${B70_KERNEL_DIR}/extra_forms.txt")
if(EXISTS "${CMAKE_SOURCE_DIR}/kernels-extra/CMakeLists.txt")
  add_subdirectory("${CMAKE_SOURCE_DIR}/kernels-extra" "${CMAKE_BINARY_DIR}/kernels-extra")
endif()
