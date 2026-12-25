# Every probe here is g++ / Level Zero. The one icpx probe (oneDNN's W4A16 matmul, a
# reference target) has its own stand-alone build: tools/probe/onednn/CMakeLists.txt.
add_executable(probe_bw probe_bw.cc)
target_include_directories(probe_bw PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_bw PRIVATE b70_l0)
b70_target_kernel_dir(probe_bw)
add_dependencies(probe_bw kernel_bw_sum kernel_bw_sum_sweep kernel_bw_sum_lsc)

# zeCommandListAppendMemoryCopyRegion between a device allocation and host memory, below and past 4 GiB into it
add_executable(probe_copy_region probe_copy_region.cc)
target_include_directories(probe_copy_region PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_copy_region PRIVATE b70_l0)
add_executable(probe_replay probe_replay.cc)
target_include_directories(probe_replay PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_replay PRIVATE b70_l0)
b70_target_kernel_dir(probe_replay)
add_dependencies(probe_replay kernel_noop kernel_ctrl_read)

add_executable(probe_gemv probe_gemv.cc)
target_include_directories(probe_gemv PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_gemv PRIVATE b70_l0)
b70_target_kernel_dir(probe_gemv)
# depends on every gemv variant; the kernels target list is in src/kernels
get_property(ALL_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_gemv ${ALL_KERNELS})
# `probe_gemv --tiles i8head` - every int8 output head's kernel at the M its model binds, in today's
# n-major tile order (_NM) and k-major (_KM), each order spelled out so the pair does not depend on the
# production switch (loader::kInt8HeadKMajor). The rows are probe_gemv.cc's kI8HeadCells, in its order:
# "kernel K N M [wg [g256]]" - gemv_i8w.cl or gemm_sm.cl's int8 form (the verify path, LAYOUT 2, S 1; g256: 256 GRF,
# as the deep lists' 32 / 64 rows build it).
set(PI8H_CELLS
    "gemv 5120 248320 1" "gemv 5120 248320 4" "gemv 5120 248320 8" "gemv 5120 248320 16"
    "gemm 5120 248320 4 wg" "gemm 5120 248320 8 wg" "gemm 5120 248320 16 wg" "gemm 5120 248320 32 wg g256"
    "gemm 5120 248320 64 wg g256"
    "gemv 5120 124160 1" "gemm 5120 124160 4 wg" "gemm 5120 124160 8 wg"
    "gemv 5120 32768 1" "gemm 5120 32768 7 wg"
    "gemv 2560 248320 1" "gemm 2560 248320 4 wg" "gemv 2560 124160 1" "gemv 2560 124160 4"
    "gemv 2048 248320 1" "gemm 2048 248320 4" "gemm 2048 248320 32 wg g256" "gemm 2048 248320 64 wg g256"
    "gemv 2560 128000 1" "gemv 2560 128000 4" "gemv 2560 128000 8"
    "gemv 2304 200064 1" "gemm 2304 200064 8" "gemv 256 200064 1")
foreach(cell IN LISTS PI8H_CELLS)
  separate_arguments(f UNIX_COMMAND "${cell}")
  list(GET f 0 kind)
  list(GET f 1 K)
  list(GET f 2 N)
  list(GET f 3 M)
  list(LENGTH f nf)
  # _KB<B>: the K-blocked form, B k16 steps of a tile together, the blocks k-major (GEMV_KMAJOR_B); a trailing A:
  # gemm_sm's I8_AHEAD 1 (the next k-group's tiles read one iteration ahead; gemv_i8w ignores it)
  foreach(o "NM;0;1;0" "KM;1;1;0" "KB4;1;4;0" "KB8;1;8;0" "KB16;1;16;0" "KB32;1;32;0"
            "NMA;0;1;1" "KMA;1;1;1" "KB8A;1;8;1" "KB16A;1;16;1" "KB32A;1;32;1")
    list(GET o 0 tag)
    list(GET o 1 km)
    list(GET o 2 kb)
    list(GET o 3 ahead)
    # A block that does not divide the K walk (Inkling's K 2304 = 144 k16 steps; its fold's 256 = 16) is not built:
    # probe_gemv prints n/a for it.
    math(EXPR steps "${K} / 16")
    math(EXPR rest "${steps} % ${kb}")
    if(NOT rest EQUAL 0)
      continue()
    endif()
    set(km "${km};GEMV_KMAJOR_B=${kb};I8_AHEAD=${ahead}")
    if(kind STREQUAL "gemv")
      set(name pi8h_gemv_i8w_M${M}_K${K}_N${N}_${tag})
      add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemv_i8w.cl
                       DEFINES M=${M} K=${K} N=${N} GEMV_KMAJOR=${km})
    elseif(nf GREATER 5)
      set(name pi8h_gemm_sm_i8w_M${M}_K${K}_N${N}_wg_${tag})
      add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl
                       DEFINES M=${M} K=${K} N=${N} S=1 LAYOUT=2 SPLITK=1 GEMV_KMAJOR=${km}
                       OPTIONS -cl-intel-256-GRF-per-thread)
    elseif(nf GREATER 4)
      set(name pi8h_gemm_sm_i8w_M${M}_K${K}_N${N}_wg_${tag})
      add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl
                       DEFINES M=${M} K=${K} N=${N} S=1 LAYOUT=2 SPLITK=1 GEMV_KMAJOR=${km})
    else()
      set(name pi8h_gemm_sm_i8w_M${M}_K${K}_N${N}_${tag})
      add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl
                       DEFINES M=${M} K=${K} N=${N} S=1 LAYOUT=2 GEMV_KMAJOR=${km})
    endif()
    add_dependencies(probe_gemv kernel_${name})
    set_property(GLOBAL APPEND PROPERTY B70_PI8H_KERNELS kernel_${name})   # tests' n-major twins
  endforeach()
endforeach()

# P3 is a plain g++/Level Zero probe: no SYCL dependency and no prefill runtime
# dependency. It consumes every prefill dequant binary, including both store
# orientations, as an independent Stage-0 target.
add_executable(probe_dequant probe_dequant.cc)
target_include_directories(probe_dequant PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_dequant PRIVATE b70_l0)
b70_target_kernel_dir(probe_dequant)
get_property(PF_DEQUANT_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
             PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_dequant ${PF_DEQUANT_KERNELS})

# The dequant-overlap lever: pf_dequant_tile on the L0
# immediate list. `runtime::prefill::Context` lives in b70_prefill_host.
add_executable(probe_dequant_overlap probe_dequant_overlap.cc)
target_include_directories(probe_dequant_overlap PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_dequant_overlap PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(probe_dequant_overlap)
add_dependencies(probe_dequant_overlap kernel_pf_dequant_tile_K5120_N34816_L0_T0)

# The L2-resident slab lever. Same shape as the overlap probe (gate‖up,
# K=5120, N=34816, M=2048), so it links the same way.
#
# `pds_*` are PROBE kernels: `src/kernels/prefill/dequant.cl` is not touched,
# no runtime path binds them, and at NS == N with n0 == 0 the source IS that
# kernel's layout-0 / [K][N] path -- which is what makes the probe's C1'
# equivalence cell a control rather than a paraphrase. The width list here and
# `kWidths` in probe_dequant_slab.cc are two lists nothing checks against each
# other; a width whose binary is missing is named and refused at `l0::Module`.
set(PROBE_SLAB_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_dequant_slab.cl)
set(PROBE_SLAB_TARGETS "")
foreach(NS 1024 2048 4096 34816)
  add_ocloc_kernel(pds_K5120_N34816_NS${NS} SOURCE ${PROBE_SLAB_CL}
                   DEFINES K=5120 N=34816 NS=${NS})
  list(APPEND PROBE_SLAB_TARGETS kernel_pds_K5120_N34816_NS${NS})
endforeach()

add_executable(probe_dequant_slab probe_dequant_slab.cc)
target_include_directories(probe_dequant_slab PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_dequant_slab PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(probe_dequant_slab)
add_dependencies(probe_dequant_slab kernel_pf_dequant_tile_K5120_N34816_L0_T0
                 ${PROBE_SLAB_TARGETS})

# P-A (docs/08-decode-vs-prefill.md ("How prefill got here")):
# our own OpenCL C bf16 DPAS GEMM on the Level Zero list -- the go/no-go
# candidate for dropping sycl-tla from the prefill path. AOT at 256 GRF is
# MANDATORY (§A4.8): P2 measured a 33x loss without it, and zero spill does
# not mean good code. `pf_gemm_bf16.cl` is a probe-only kernel: no runtime
# path binds it and no existing kernel is touched.
add_ocloc_kernel(pf_gemm_bf16 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/pf_gemm_bf16.cl
                 OPTIONS -cl-intel-256-GRF-per-thread)

add_executable(probe_pf_gemm probe_pf_gemm.cc)
target_include_directories(probe_pf_gemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_pf_gemm PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(probe_pf_gemm)
add_dependencies(probe_pf_gemm kernel_pf_gemm_bf16)

# P-B (docs/08-decode-vs-prefill.md ("How prefill got here")): slab dequant +
# P-A's GEMM on ONE in-order L0 list, zero host waits. Runs only because
# P-A measured >= 128 (committed: 156.53 TFLOP/s). `pf_gemm_bf16_slab` is a
# second entry point in the SAME pf_gemm_bf16.cl / kernel_pf_gemm_bf16
# binary as P-A's already-gated kernel -- pf_gemm_bf16 itself is untouched.
add_executable(probe_pf_gemm_slab probe_pf_gemm_slab.cc)
target_include_directories(probe_pf_gemm_slab PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_pf_gemm_slab PRIVATE b70_prefill_host b70_l0)
b70_target_kernel_dir(probe_pf_gemm_slab)
add_dependencies(probe_pf_gemm_slab kernel_pf_dequant_tile_K5120_N34816_L0_T0
                 kernel_pf_gemm_bf16 ${PROBE_SLAB_TARGETS})

# T6's M=2048 small-kernel check. These are probe-only ocloc binaries: no
# runtime variant helper names them, so the decode and future prefill bindings
# cannot select them by accident.
set(PREFILL_SMALL_PROBE_CL ${CMAKE_SOURCE_DIR}/src/kernels/prep.cl)
function(add_prefill_small_probe_kernel TAG)
  add_ocloc_kernel(pfs_${TAG}_M2048 SOURCE ${PREFILL_SMALL_PROBE_CL}
                   DEFINES M=2048 ${ARGN})
  list(APPEND PREFILL_SMALL_PROBE_TARGETS kernel_pfs_${TAG}_M2048)
  set(PREFILL_SMALL_PROBE_TARGETS ${PREFILL_SMALL_PROBE_TARGETS} PARENT_SCOPE)
endfunction()
add_prefill_small_probe_kernel(res_fold_sp4 S_PREV=4 FOLD_G=20)
add_prefill_small_probe_kernel(norm_finish NORM_G=20 NORM_WGS=20)
add_prefill_small_probe_kernel(silu_mul)
add_prefill_small_probe_kernel(gated_head)

add_executable(probe_prefill_small probe_prefill_small.cc)
target_include_directories(probe_prefill_small PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_prefill_small PRIVATE b70_l0)
b70_target_kernel_dir(probe_prefill_small)
# Both batteries: the probe-only decode-S binaries above AND the production
# prefill ones from src/kernels/prefill. The second list is deliberately spelled
# out rather than taken as that directory's whole BUILDSYSTEM_TARGETS (which
# would also drag in every pf_dequant variant probe_dequant owns).
add_dependencies(probe_prefill_small ${PREFILL_SMALL_PROBE_TARGETS}
  kernel_pf_res_fold_K5120_SP1_G20 kernel_pf_norm_finish_K5120_G20_W20
  kernel_pf_silu_mul kernel_pf_gated_head kernel_pf_attn_prep kernel_pf_ab_proj
  kernel_pf_embed_gather)

# probe_attn - `attn_decode` with one term removed at a
# time, so what the 224 us/launch buys is a subtraction between measurements
# rather than a fifth cost model (four have died on that kernel already).
#
# One tag = one binary = one row of the probe's table. The tags below and the
# `kVariants` table in probe_attn.cc are two lists nothing checks against each
# other; a tag with a missing binary throws by name at `l0::Module`, which is
# the guard ATTN_BLOCK uses across its own three homes (src/kernels).
#
# These are PROBE kernels. They compute wrong answers on purpose, no runtime
# path binds them, and `src/kernels/attn.cl` is not touched by any of them.
set(PROBE_ATTN_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_attn.cl)
function(add_probe_attn TAG)
  add_ocloc_kernel(probe_attn_${TAG} SOURCE ${PROBE_ATTN_CL} DEFINES ${ARGN})
  list(APPEND PROBE_ATTN_TARGETS kernel_probe_attn_${TAG})
  set(PROBE_ATTN_TARGETS ${PROBE_ATTN_TARGETS} PARENT_SCOPE)
endfunction()
add_probe_attn(base)                                     # the control: attn_decode, verbatim
add_probe_attn(earlyout    PB_STAGE=1)                   # the grid floor
add_probe_attn(qstage      PB_STAGE=2)                   # + the 6 q-head stagings
add_probe_attn(nok         PB_NO_K=1)                    # - the K global load
add_probe_attn(nov         PB_NO_V=1)                    # - the V global load
add_probe_attn(noloads     PB_NO_K=1 PB_NO_V=1)          # - both
add_probe_attn(hotk        PB_HOT_K=1)                   # same K messages, all L1-resident
add_probe_attn(hotv        PB_HOT_V=1)
add_probe_attn(hotkv       PB_HOT_K=1 PB_HOT_V=1)
# The LICM control (review issue I2). `hotk`/`hotv`/`hotkv` hold the address
# constant across the wave loop, which IGC may legally hoist; these three keep
# the 8 KB L1-resident footprint but make the row a function of `w`, so the
# message COUNT is provably the base kernel's. hotkv2 == hotkv means no
# hoisting happened and the cache/issue split stands.
add_probe_attn(hotk2       PB_HOT_K=1 PB_HOT_W=1)
add_probe_attn(hotv2       PB_HOT_V=1 PB_HOT_W=1)
add_probe_attn(hotkv2      PB_HOT_K=1 PB_HOT_V=1 PB_HOT_W=1)
add_probe_attn(kt          PB_KT=1)                      # K from a [head][pos][dim] cache
add_probe_attn(vt          PB_VT=1)                      # V from a [head][pos][dim] cache
add_probe_attn(kvt         PB_KT=1 PB_VT=1)              # both
add_probe_attn(kvt_vec2    PB_KT=1 PB_VT=1 PB_VEC=2)     # both, plus 64 B K messages
add_probe_attn(nopart      PB_NO_PART=1)                 # - the attn_part stores
add_probe_attn(vec2        PB_VEC=2)                     # 64 B K messages instead of 32 B
add_probe_attn(vec4        PB_VEC=4)                     # 128 B K messages
add_probe_attn(natexp      PB_EXP=1)                     # exp -> native_exp
add_probe_attn(noexp       PB_EXP=2)                     # exp -> a multiply-add
add_probe_attn(notree      PB_NO_TREE=1)                 # - the 4 tree steps and 4 barriers
add_probe_attn(nobar       PB_NO_BARRIER=1)              # - all 6 barriers per wave
add_probe_attn(sgtree      PB_SG_TREE=1)                   # 3 of 4 tree barriers -> subgroup scope
add_probe_attn(nosoftmax   PB_NO_SOFTMAX=1)              # - the whole online update
add_probe_attn(depbreak    PB_DEP_BREAK=1)               # - the loop-carried chain
add_probe_attn(prefetch    PB_PREFETCH=1)                # K loads one wave ahead
add_probe_attn(mathonly    PB_NO_K=1 PB_NO_V=1 PB_EXP=2) # - memory AND transcendental
add_probe_attn(loadsonly   PB_NO_SOFTMAX=1 PB_NO_TREE=1) # loads + dot + V sum only
add_probe_attn(gqa1        PB_GQA=1)
add_probe_attn(gqa2        PB_GQA=2)
add_probe_attn(gqa3        PB_GQA=3)
# Correctness-candidate GQA packing: 2, 3 or all 6 Q heads share each staged
# K/V wave. Unlike the ablations above, all three must reproduce base's bytes.
add_probe_attn(gpack2      PB_GPACK=2)
add_probe_attn(gpack3      PB_GPACK=3)
add_probe_attn(gpack6      PB_GPACK=6)
# Same loop inversion with each work-item's K/V slice retained privately.
add_probe_attn(greg2       PB_GREG=2)
add_probe_attn(greg3       PB_GREG=3)
add_probe_attn(greg6       PB_GREG=6)
# P3-prep: the GEMV battery's 2D-block technique transferred to the
# KV walk. 16 messages of 32 B per K row become 2 (`b2d`) or 1 (`b2d1`), with
# the SAME values in the SAME fma order -- the only probe_attn variants that are
# bit-identical to `base` rather than deliberately wrong.
add_probe_attn(b2d         PB_B2D=1)
add_probe_attn(b2d1        PB_B2D=2)
add_probe_attn(kvt_b2d     PB_KT=1 PB_VT=1 PB_B2D=1)
add_probe_attn(b32         PB_BLOCK=32)                  # the L5 sweep, transplanted
add_probe_attn(b128        PB_BLOCK=128)
add_probe_attn(b256        PB_BLOCK=256)

add_executable(probe_attn probe_attn.cc)
target_include_directories(probe_attn PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_attn PRIVATE b70_l0)
b70_target_kernel_dir(probe_attn)
add_dependencies(probe_attn ${PROBE_ATTN_TARGETS})

# probe_gemv_loads - P1 battery: the SAME arithmetic as the
# production int4 GEMV with a different number of load messages under it, at
# the six production shapes. `tools/probe/probe_gemv_loads.cl` states the
# message-count model each tag moves; `probe_gemv --loads` runs them.
#
# One tag = one `-D` set = one binary = one row, and the tag list here and the
# `kVariants` table in probe_gemv.cc are two lists nothing checks against each
# other -- a tag whose binary is missing throws by name at `l0::Module`, which
# is the same guard probe_attn uses one directory up.
#
# These are PROBE kernels. `src/kernels/gemv.cl` is not touched by any of them,
# no runtime path binds them, and with every PGL_* knob at 0 the source IS
# gemv.cl -- which is what makes `base` a control rather than a paraphrase.
set(PROBE_GEMV_LOADS_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_gemv_loads.cl)
function(add_probe_gemv_loads TAG K N S L)
  add_ocloc_kernel(pgl_${TAG}_M1_K${K}_N${N}_S${S}_L${L} SOURCE ${PROBE_GEMV_LOADS_CL}
                   DEFINES M=1 K=${K} N=${N} S=${S} LAYOUT=${L} ${ARGN})
  list(APPEND PROBE_GEMV_LOADS_TARGETS kernel_pgl_${TAG}_M1_K${K}_N${N}_S${S}_L${L})
  set(PROBE_GEMV_LOADS_TARGETS ${PROBE_GEMV_LOADS_TARGETS} PARENT_SCOPE)
endfunction()

# The six production shapes at the S the engine binds (model/qwen35.cc), plus
# the S layout 0 picks for itself -- the
# layout-0 rows are the battery's only apples-to-apples message-count contrast
# (17 messages per subgroup-step against layout 1's 10, byte-identical traffic).
#   K N S_prod S_l0best  blk2d16-able (G/S even)
set(PGL_SHAPES "6144 5120 16 4 1" "5120 14336 1 2 1" "5120 16384 1 16 1"
               "5120 34816 4 8 1" "17408 5120 16 4 0" "5120 248320 1 1 1")
foreach(row IN LISTS PGL_SHAPES)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 SP)
  list(GET f 3 S0)
  list(GET f 4 B16)
  # layout 1 - the production load path and the four things that can be done to it
  add_probe_gemv_loads(base    ${K} ${N} ${SP} 1)
  add_probe_gemv_loads(xwide   ${K} ${N} ${SP} 1 PGL_XWIDE=1)
  add_probe_gemv_loads(deq     ${K} ${N} ${SP} 1 PGL_DEQ_SHIFT=1)
  add_probe_gemv_loads(pf1     ${K} ${N} ${SP} 1 PGL_PREFETCH=1)
  add_probe_gemv_loads(pf2     ${K} ${N} ${SP} 1 PGL_PREFETCH=2)  # bestla's production distance
  add_probe_gemv_loads(pf4     ${K} ${N} ${SP} 1 PGL_PREFETCH=4)
  add_probe_gemv_loads(pfbuf   ${K} ${N} ${SP} 1 PGL_PFBUF=1)
  add_probe_gemv_loads(ballast ${K} ${N} ${SP} 1 PGL_BALLAST=1)   # pfbuf's register control
  # No PGL_CACHECTL variants are built. The knob still exists and is documented
  # in probe_gemv_loads.cl, but it was MEASURED BROKEN 2026-08-26 -- the builtin
  # compiles and does not reproduce block_read8's data mapping under the
  # signature we declared, so its GB/s is meaningless. Dead binaries would only
  # invite someone to read them.
  # layout 0 - where a 2D block read has messages to remove, at both S values
  add_probe_gemv_loads(l0base  ${K} ${N} ${SP} 0)
  add_probe_gemv_loads(l0b2d   ${K} ${N} ${SP} 0 PGL_BLK2D=8)
  add_probe_gemv_loads(l0b2dx  ${K} ${N} ${SP} 0 PGL_BLK2D=8 PGL_XWIDE=1)
  if(B16)
    add_probe_gemv_loads(l0b2d16 ${K} ${N} ${SP} 0 PGL_BLK2D=16)
  endif()
  add_probe_gemv_loads(l0deq   ${K} ${N} ${SP} 0 PGL_DEQ_SHIFT=1)
  if(NOT S0 EQUAL SP)
    add_probe_gemv_loads(l0base ${K} ${N} ${S0} 0)
    add_probe_gemv_loads(l0b2d  ${K} ${N} ${S0} 0 PGL_BLK2D=8)
    # The composed cell (fix round I1): the retuned layout+S AND the dequant
    # change together, because `deq`'s gain shrinks as a shape approaches the
    # wall and the retuned cells sit at 94-97% of it. Composing them by
    # multiplication would over-count.
    add_probe_gemv_loads(l0deq    ${K} ${N} ${S0} 0 PGL_DEQ_SHIFT=1)
    add_probe_gemv_loads(l0b2ddeq ${K} ${N} ${S0} 0 PGL_BLK2D=8 PGL_DEQ_SHIFT=1)
    # Layout 1 at the SAME alternate S (fix round I2): layout and S were varied
    # together in the first battery, so this is the row that separates them --
    # an S-table one-liner inside layout 1 against the layout-0 rider.
    add_probe_gemv_loads(base   ${K} ${N} ${S0} 1)
    add_probe_gemv_loads(deq    ${K} ${N} ${S0} 1 PGL_DEQ_SHIFT=1)
  endif()
endforeach()
add_dependencies(probe_gemv ${PROBE_GEMV_LOADS_TARGETS})

# `probe_gemv --variants K N S <kernel>...`: a Flash-Next tp card's half-width GEMVs and their
# one-card shapes, built from src/kernels/gemv.cl with the load knobs that keep the arithmetic: `pgv_base` is the
# production define set, `d` the 2D block read + xor/shift dequant, `aA` GEMV_AHEAD=A k-groups in flight.
# Qwen4-35B-A3B's one-card qkv||z, q||gate||k||v and out_proj / o_proj at each split-K S, and its tp card's halves.
set(PGV_GEMV_CL ${CMAKE_SOURCE_DIR}/src/kernels/gemv.cl)
set(PGV_TARGETS "")
foreach(row IN ITEMS "2560 8192 1" "2560 16384 1" "2560 6656 2" "2560 13312 2" "3072 2560 2" "6144 2560 4"
                     "2048 12288 1" "2048 12288 2" "2048 12288 4" "2048 9216 1" "2048 9216 2" "2048 9216 4"
                     "4096 2048 2" "4096 2048 4" "4096 2048 8" "4096 2048 16"
                     "2048 6144 1" "2048 4608 2" "2048 2048 4")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 S)
  math(EXPR GPS "${K} / 64 / ${S}")
  set(_n M1_K${K}_N${N}_S${S})
  add_ocloc_kernel(pgv_base_${_n} SOURCE ${PGV_GEMV_CL} DEFINES M=1 K=${K} N=${N} S=${S} LAYOUT=0)
  add_ocloc_kernel(pgv_d_${_n} SOURCE ${PGV_GEMV_CL} DEFINES M=1 K=${K} N=${N} S=${S} LAYOUT=0 GEMV_BLOCK2D=8
                   GEMV_DEQ_SHIFT=1)
  list(APPEND PGV_TARGETS kernel_pgv_base_${_n} kernel_pgv_d_${_n})
  foreach(A 2 4 8)
    math(EXPR R "${GPS} % ${A}")
    if(R EQUAL 0)
      add_ocloc_kernel(pgv_a${A}_${_n} SOURCE ${PGV_GEMV_CL} DEFINES M=1 K=${K} N=${N} S=${S} LAYOUT=0 GEMV_AHEAD=${A})
      add_ocloc_kernel(pgv_da${A}_${_n} SOURCE ${PGV_GEMV_CL} DEFINES M=1 K=${K} N=${N} S=${S} LAYOUT=0 GEMV_BLOCK2D=8
                       GEMV_DEQ_SHIFT=1 GEMV_AHEAD=${A})
      list(APPEND PGV_TARGETS kernel_pgv_a${A}_${_n} kernel_pgv_da${A}_${_n})
    endif()
  endforeach()
endforeach()
# a tp card's qkv||z at one row with K split over Q sub-groups in the unsplit chain's order (GEMV_KSL_ORDER, bitwise):
# `pgv_dao<Q>a<A>` with the 2D read, the shift dequant and A k-groups ahead; the work-group is 64 x Q (`name:wg`)
# (and Qwen4-35B-A3B's one-card qkv||z, 768 sub-groups)
foreach(N 6144 12288)
  foreach(Q 2 4 8)
    foreach(A 1 2)
      set(_n M1_K2048_N${N}_S1)
      add_ocloc_kernel(pgv_dao${Q}a${A}_${_n} SOURCE ${PGV_GEMV_CL} DEFINES M=1 K=2048 N=${N} S=1 LAYOUT=0
                       GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1 GEMV_KSL=${Q} GEMV_KSL_ORDER=1 GEMV_AHEAD=${A})
      list(APPEND PGV_TARGETS kernel_pgv_dao${Q}a${A}_${_n})
    endforeach()
  endforeach()
endforeach()
# `pgvx0_<tag>` / `pgvx1_<tag>`: each model's M = 1 production gemv cell (its defines copied from add_gemv_variant)
# without and with GEMV_XBCAST (the activations by sub_group_broadcast), for `probe_gemv --variants K N S[:L]`.
# Row: tag K N S L defines (comma-separated).
foreach(row IN ITEMS "q4m_qkvz 2048 12288 1 0 GEMV_KSL=2,GEMV_KSL_ORDER=1,GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q4m_qgkv 2048 9216 2 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "q4m_out 4096 2048 8 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q4mtp_qkvz 2048 6144 1 0 GEMV_KSL=4,GEMV_KSL_ORDER=1,GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q4mtp_qgkv 2048 4608 2 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "q4mtp_out 2048 2048 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "fn_qkvz 2560 16384 1 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "fn_qgkv 2560 13312 2 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "fn_out 6144 2560 8 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "fntp_qkvz 2560 8192 1 0 GEMV_KSL=4,GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=5"
                     "fntp_qgkv 2560 6656 2 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "fntp_out 3072 2560 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "q38_qkvz 5120 16384 1 1 LAYOUT=1"
                     "q38_qkv 5120 14336 2 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q38_out 6144 5120 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q38_gu 5120 34816 8 0 GEMV_DEQ_SHIFT=1"
                     "q38_down 17408 5120 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q38tp_qkvz 5120 8192 1 1 GEMV_KSL=4,GEMV_AHEAD=5"
                     "q38tp_qkv 5120 7168 2 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q38tp_gu 5120 17408 8 0 GEMV_DEQ_SHIFT=1"
                     "q38tp_out 3072 5120 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "q38tp_down 8704 5120 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1"
                     "kol_qkv 2560 7168 2 0 LAYOUT=0"
                     "kol_o 6144 2560 4 0 GEMV_BLOCK2D=8,GEMV_DEQ_SHIFT=1,GEMV_AHEAD=2"
                     "q38_head 5120 248320 1 1 GEMV_DEQ_SHIFT=1")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 tag)
  list(GET f 1 K)
  list(GET f 2 N)
  list(GET f 3 S)
  list(GET f 4 L)
  list(GET f 5 d)
  string(REPLACE "," ";" d "${d}")
  foreach(X 0 1)
    add_ocloc_kernel(pgvx${X}_${tag} SOURCE ${PGV_GEMV_CL} DEFINES M=1 K=${K} N=${N} S=${S} LAYOUT=${L} ${d}
                     GEMV_XBCAST=${X})
    list(APPEND PGV_TARGETS kernel_pgvx${X}_${tag})
  endforeach()
endforeach()
add_dependencies(probe_gemv ${PGV_TARGETS})
# `probe_gemv --sm M K N S <kernel>:<wg>:<cols>:<grid y>...`: gemm_sm.cl's int4 builds of a tp card's linears (q4m's,
# Flash-Next's) at the 8- and 16-row verify, against the first named: `psm_base` the production knobs (magic dequant; the
# out_proj's in-work-group split without its send), `b2d` the 2D read, `o<Q>` the ordered in-work-group split over Q K
# sub-groups (SPLITK 2)
set(PSM_TARGETS "")
set(PSM_GEMM_SM ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl)
foreach(row IN ITEMS "8 2048 6144 1" "8 2048 4608 2" "16 2048 6144 1" "16 2048 4608 2" "8 2560 8192 1" "8 2560 6656 2"
                     "16 2560 8192 1" "8 2048 12288 1" "8 2048 9216 2" "8 5120 7168 2")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 MM)
  list(GET f 1 K)
  list(GET f 2 N)
  list(GET f 3 S)
  math(EXPR GPS "${K} / 64 / ${S}")
  set(_n M${MM}_K${K}_N${N}_S${S})
  set(_d M=${MM} K=${K} N=${N} S=${S} LAYOUT=0 DEQ=1)
  add_ocloc_kernel(psm_base_${_n} SOURCE ${PSM_GEMM_SM} DEFINES ${_d})
  add_ocloc_kernel(psm_b2d_${_n} SOURCE ${PSM_GEMM_SM} DEFINES ${_d} BLK2D=1)
  list(APPEND PSM_TARGETS kernel_psm_base_${_n} kernel_psm_b2d_${_n})
  foreach(Q 2 4 8)
    math(EXPR R "${GPS} % ${Q}")
    if(R EQUAL 0)
      add_ocloc_kernel(psm_o${Q}_${_n} SOURCE ${PSM_GEMM_SM} DEFINES ${_d} SPLITK=2 WG_KSL=${Q})
      add_ocloc_kernel(psm_b2do${Q}_${_n} SOURCE ${PSM_GEMM_SM} DEFINES ${_d} SPLITK=2 WG_KSL=${Q} BLK2D=1)
      list(APPEND PSM_TARGETS kernel_psm_o${Q}_${_n} kernel_psm_b2do${Q}_${_n})
    endif()
  endforeach()
endforeach()
foreach(row IN ITEMS "8 2048 2048" "8 3072 2560")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 MM)
  list(GET f 1 K)
  list(GET f 2 N)
  set(_n M${MM}_K${K}_N${N}_S1)
  add_ocloc_kernel(psm_base_${_n} SOURCE ${PSM_GEMM_SM} DEFINES M=${MM} K=${K} N=${N} S=1 LAYOUT=0 DEQ=1 SPLITK=1)
  add_ocloc_kernel(psm_b2d_${_n} SOURCE ${PSM_GEMM_SM} DEFINES M=${MM} K=${K} N=${N} S=1 LAYOUT=0 DEQ=1 SPLITK=1 BLK2D=1)
  list(APPEND PSM_TARGETS kernel_psm_base_${_n} kernel_psm_b2d_${_n})
endforeach()
add_dependencies(probe_gemv ${PSM_TARGETS})

# --- probe_dpas_rate: the per-type DPAS issue rate (2026-09-22) -------------
# `probe_dpas_rate.cl` is a PROBE
# kernel -- no runtime path binds `dpas_rate`, no production file is touched,
# and it computes a deliberately meaningless dot product. One binary per data
# type; `kVariants` in probe_dpas_rate.cc and the tag list below are two lists
# nothing checks against each other, so a tag whose binary is missing is named
# and skipped at `l0::Module` (the probe prints NO BINARY rather than dying).
#
# 256 GRF is mandatory here for the same reason it is for pf_gemm: eight live
# float8/int8 accumulators plus eight operand registers is ~112 GRF, which
# spills at the 128-GRF default and would measure the spill, not the pipe.
#
# THE TYPES THAT ARE NOT HERE ARE NOT AN OVERSIGHT. On bmg-g31 with ocloc
# 26.35.39758.10 the backend REFUSES them, and the record quotes the output:
#   * every FP4 form (`e2m1_e2m1_matrix_mad_k64`, scaled or not) --
#     "error: FP4 Dpas instruction is not supported on this device!";
#   * every `*_scaled_matrix_mad_*` form (bf16, f16, hf8, bf8, e2m1) --
#     "IGC: Internal Compiler Error: Abnormal termination", reproduced from a
#     single-call kernel, so it is the builtin and not this loop;
#   * `intel_sub_group_e4m3_e4m3_matrix_mad_k32` and every other unscaled FP8
#     spelling -- undeclared identifier; the family exists in libigc's strings
#     but this compiler declares no OpenCL C entry point for it.
# Adding any of them back turns the whole build red, which is the point.
set(PROBE_DPAS_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_dpas_rate.cl)
set(PROBE_DPAS_TARGETS "")
foreach(row IN ITEMS "bf16 1" "f16 2" "i8 3" "i4i8 4" "i4 5" "i2 6" "i8i4 11" "u4 12")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 TAG)
  list(GET f 1 DT)
  add_ocloc_kernel(pdr_${TAG} SOURCE ${PROBE_DPAS_CL} DEFINES DT=${DT}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND PROBE_DPAS_TARGETS kernel_pdr_${TAG})
endforeach()

add_executable(probe_dpas_rate probe_dpas_rate.cc)
target_include_directories(probe_dpas_rate PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_dpas_rate PRIVATE b70_l0)
b70_target_kernel_dir(probe_dpas_rate)
add_dependencies(probe_dpas_rate ${PROBE_DPAS_TARGETS})

# --- probe_w4a8: W4A8 on the mixed 4-bit x 8-bit k32 DPAS (2026-09-23) -------
#
# `probe_w4a8.cl` is a PROBE kernel file with two entry points -- `pw4a8_gemm`
# and `pw4a8_quant`. No runtime path binds either, and no production file is
# touched: the probe's CONTROL runs the production `pf_dequant_slab` and
# `pf_gemm_T0` binaries themselves, and its inputs are the real gate||up
# weights and the real activations one prefill chunk fed them (the --capture
# mode reaches those through `loader::load` and `runtime::Engine::prefill`).
#
# 256 GRF is mandatory, as for everything else that shares this tile shape:
# `pw4a8_gemm` holds EIGHT int32 accumulators and EIGHT fp32 accumulators live
# at once (the int32 one is reset at every g64 boundary, the fp32 one is not),
# which is 128 GRF of accumulator before a single operand register. At the
# 128-GRF default it would measure the spill instead of the pipe.
add_ocloc_kernel(pw4a8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_w4a8.cl
                 OPTIONS -cl-intel-256-GRF-per-thread)

add_executable(probe_w4a8 probe_w4a8.cc)
target_include_directories(probe_w4a8 PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_w4a8 PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0
                      b70_model)
b70_target_kernel_dir(probe_w4a8)
# --capture drives the whole engine, so it needs every kernel binary, not
# just this probe's three. Taken as the two kernel directories' own target
# lists (probe_dequant's pattern) because `B70_PREFILL_KERNELS` is defined in
# tests/, which CMake adds after this directory.
get_property(W4A8_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels
             PROPERTY BUILDSYSTEM_TARGETS)
get_property(W4A8_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
             PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_w4a8 kernel_pw4a8 ${W4A8_KERNELS} ${W4A8_PF_KERNELS})

# --- probe_w8a8: i8 x i8 k32 DPAS, per-channel int8 weights (2026-09-23) -----
#
# The one W4A8-family path the CPU accuracy study left standing: int4 g64
# weights requantised per 1024-column slab to per-channel int8 (`pw8_requant`),
# the i8 x i8 GEMM with the scales only in its epilogue (`pw8_gemm`), and the
# per-token activation quantiser with and without a 1024-block Hadamard
# (`pw8_quant`, `pw8_quant_had`). Speed probe; no runtime path binds any of it.
# 256 GRF: 64 int32 accumulator registers plus two 16-dword B fragments per lane.
add_ocloc_kernel(pw8a8 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_w8a8.cl
                 OPTIONS -cl-intel-256-GRF-per-thread)
# The same source again at the default 128 GRF: the helpers (requant,
# quantisers) do not need 256, and 256 halves the threads per EU.
add_ocloc_kernel(pw8a8_g128 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_w8a8.cl)

add_executable(probe_w8a8 probe_w8a8.cc)
target_include_directories(probe_w8a8 PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_w8a8 PRIVATE b70_prefill_host b70_runtime b70_loader
                      b70_l0 b70_model)
b70_target_kernel_dir(probe_w8a8)
get_property(W8A8_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels
             PROPERTY BUILDSYSTEM_TARGETS)
get_property(W8A8_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
             PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_w8a8 kernel_pw8a8 kernel_pw8a8_g128 ${W8A8_KERNELS} ${W8A8_PF_KERNELS})

# --- probe_flash_attn: the flash-attention tile probe (2026-09-25) ---
#
# The control is the production composed path (`runtime::prefill::attn_chunk`, L0
# backend) on the same inputs; every arm is checked against an fp64 CPU reference
# before it is timed. Probe-only: no runtime path binds `pfa`.
# One binary per arm: KT (KV positions per tile), RPW (query rows per work-group per
# head), HPW (q-heads per work-group), QREG (Q held in registers). 256 GRF: the O
# accumulator alone is 128 GRF per sub-group. The list and `kArms` in
# probe_flash_attn.cc are two lists nothing checks against each other; a missing
# binary is reported by name.
set(PFA_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_flash_attn.cl)
set(PFA_TARGETS "")
foreach(arm "32 16 6 1" "32 32 6 1" "64 16 6 1" "32 16 3 1" "32 16 1 1" "32 16 6 0" "64 16 6 0" "32 32 3 1")
  separate_arguments(f UNIX_COMMAND "${arm}")
  list(GET f 0 KT)
  list(GET f 1 R)
  list(GET f 2 H)
  list(GET f 3 QR)
  add_ocloc_kernel(pfa_KT${KT}_R${R}_H${H}_Q${QR} SOURCE ${PFA_CL}
                   DEFINES KT=${KT} RPW=${R} HPW=${H} QREG=${QR} OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND PFA_TARGETS kernel_pfa_KT${KT}_R${R}_H${H}_Q${QR})
endforeach()

add_executable(probe_flash_attn probe_flash_attn.cc)
target_include_directories(probe_flash_attn PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_flash_attn PRIVATE b70_prefill_host b70_runtime b70_loader
                      b70_l0 b70_model pthread)
b70_target_kernel_dir(probe_flash_attn)
get_property(PFA_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels
             PROPERTY BUILDSYSTEM_TARGETS)
get_property(PFA_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill
             PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_flash_attn ${PFA_TARGETS} ${PFA_KERNELS} ${PFA_PF_KERNELS})

# --- (2026-09-27): pinned host copies and the tail-prefill floor ---
add_executable(probe_host_copy probe_host_copy.cc)
target_include_directories(probe_host_copy PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_host_copy PRIVATE b70_l0)
add_executable(probe_tail probe_tail.cc)
target_include_directories(probe_tail PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_tail PRIVATE b70_prefill_host b70_runtime b70_loader b70_model b70_l0 pthread)
b70_target_kernel_dir(probe_tail)
get_property(PT_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
get_property(PT_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_tail ${PT_KERNELS} ${PT_PF_KERNELS})
# --- the write-through cost of block snapshots ---
add_executable(probe_writethrough probe_writethrough.cc)
target_include_directories(probe_writethrough PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_writethrough PRIVATE b70_prefill_host b70_runtime b70_loader b70_model b70_l0 pthread)
b70_target_kernel_dir(probe_writethrough)
add_dependencies(probe_writethrough ${PT_KERNELS} ${PT_PF_KERNELS})
# --- time to first token at 60k through PrefixSession ---
if(TARGET b70_tokenizer)
  add_executable(probe_prefix_s12 probe_prefix_s12.cc)
  target_include_directories(probe_prefix_s12 PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_prefix_s12 PRIVATE b70_server b70_tokenizer b70_prefill_host b70_runtime
    b70_loader b70_model b70_l0 pthread)
  b70_target_kernel_dir(probe_prefix_s12)
  add_dependencies(probe_prefix_s12 ${PT_KERNELS} ${PT_PF_KERNELS})
endif()
# the tie-aware rule at a replay divergence (tools/prefix/replay_ab.sh)
add_executable(probe_tie_judge probe_tie_judge.cc)
target_include_directories(probe_tie_judge PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_tie_judge PRIVATE b70_prefill_host b70_runtime b70_loader b70_model b70_l0 pthread)
b70_target_kernel_dir(probe_tie_judge)
add_dependencies(probe_tie_judge ${PT_KERNELS} ${PT_PF_KERNELS})
# the engine's plain decode row + per-layer taps at a forced-context position (tools/oracle/row_taps_ref.py)
add_executable(probe_row_taps probe_row_taps.cc)
target_include_directories(probe_row_taps PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_row_taps PRIVATE b70_prefill_host b70_runtime b70_loader b70_model b70_l0 pthread)
b70_target_kernel_dir(probe_row_taps)
add_dependencies(probe_row_taps ${PT_KERNELS} ${PT_PF_KERNELS})
# The prompt's KV / state after prefill, saved, swapped between KV forms and restored before a decision row
add_executable(probe_kv_state probe_kv_state.cc)
target_include_directories(probe_kv_state PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_kv_state PRIVATE b70_prefill_host b70_runtime b70_loader b70_model b70_l0 pthread)
b70_target_kernel_dir(probe_kv_state)
add_dependencies(probe_kv_state ${PT_KERNELS} ${PT_PF_KERNELS})
# --- probe_verify_m: the MTP verify step at M = 1..4 (2026-09-27) ---
# Needs B70_MTP (the default: the M = 2..4
# decode-list variants and the head's bf16 GEMV shapes, src/kernels/CMakeLists.txt).
if(B70_MTP)
  add_executable(probe_verify_m probe_verify_m.cc)
  target_include_directories(probe_verify_m PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_verify_m PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  b70_target_kernel_dir(probe_verify_m)
  get_property(VM_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  get_property(VM_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
  add_dependencies(probe_verify_m ${VM_KERNELS} ${VM_PF_KERNELS})
endif()
# --- probe_mtp_steps: the production MTP lists' wall time per call ---
# Needs B70_MTP (the default).
if(B70_MTP)
  add_executable(probe_longctx_decode probe_longctx_decode.cc)
  target_include_directories(probe_longctx_decode PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_longctx_decode PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  add_executable(probe_mtp_steps probe_mtp_steps.cc)
  target_include_directories(probe_mtp_steps PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_mtp_steps PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  get_property(MS_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  get_property(MS_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
  add_dependencies(probe_mtp_steps ${MS_KERNELS} ${MS_PF_KERNELS})
  # the 16-row verify list run repeatedly from one state, compared bitwise.
  add_executable(probe_wide_repeat probe_wide_repeat.cc)
  target_include_directories(probe_wide_repeat PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_wide_repeat PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  add_dependencies(probe_wide_repeat ${MS_KERNELS} ${MS_PF_KERNELS})
  add_dependencies(probe_longctx_decode ${MS_KERNELS} ${MS_PF_KERNELS})
  # A short turn's whole-chunk wall time deep in a session, the split-K attention against today's.
  add_executable(probe_turn_chunks probe_turn_chunks.cc)
  target_include_directories(probe_turn_chunks PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_turn_chunks PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  add_dependencies(probe_turn_chunks ${MS_KERNELS} ${MS_PF_KERNELS})
endif()
# --- probe_batch_step: rows of different sequences in one decode step ---
# built by default (the row builds and runtime::build_rows are the batched engine's).
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_executable(probe_batch_step probe_batch_step.cc)
  target_include_directories(probe_batch_step PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_batch_step PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  get_property(BS_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  get_property(BS_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
  add_dependencies(probe_batch_step ${BS_KERNELS} ${BS_PF_KERNELS})
endif()
# --- probe_pool_speed: the decode speed of the engine's sequence slots (the engine API) ---
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_executable(probe_pool_speed probe_pool_speed.cc)
  target_include_directories(probe_pool_speed PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_pool_speed PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
  add_dependencies(probe_pool_speed ${BS_KERNELS} ${BS_PF_KERNELS})
endif()
# --- probe_qwen_rows_step: Qwen3.8 one card, a row step of several requests beside the DFlash drafter against one
# request's round (the parts of a round, and the row lists' kernels) ---
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_executable(probe_qwen_rows_step probe_qwen_rows_step.cc)
  target_include_directories(probe_qwen_rows_step PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_qwen_rows_step PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader b70_l0
    b70_model)
  add_dependencies(probe_qwen_rows_step ${BS_KERNELS} ${BS_PF_KERNELS})
endif()
# --- probe_tp_rows_step: Qwen3.8 on --parallel tp, a row step of several requests (DFlash or MTP) against one
# request's round (the parts of a round) ---
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_executable(probe_tp_rows_step probe_tp_rows_step.cc)
  target_include_directories(probe_tp_rows_step PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_tp_rows_step PRIVATE b70_dflash_runtime b70_prefill_host b70_runtime b70_loader b70_l0
    b70_model)
  add_dependencies(probe_tp_rows_step ${BS_KERNELS} ${BS_PF_KERNELS})
endif()
# --- probe_kv_paged_attn: the decode attention's paged twin against the contiguous one ---
if(B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  add_executable(probe_kv_paged_attn probe_kv_paged_attn.cc)
  target_include_directories(probe_kv_paged_attn PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_kv_paged_attn PRIVATE b70_l0)
  b70_target_kernel_dir(probe_kv_paged_attn)
  add_dependencies(probe_kv_paged_attn ${BS_KERNELS})
endif()
# --- probe_df_attn_pack: the batched draft's attention with blocks packed into 8-row DPAS blocks, each bitwise alone ---
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(probe_df_attn_pack probe_df_attn_pack.cc)
  target_include_directories(probe_df_attn_pack PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_df_attn_pack PRIVATE b70_l0 b70_dflash_plan)
  b70_target_kernel_dir(probe_df_attn_pack)
endif()
# --- probe_df_attn_seqs: the drafter's attention as blocks of several slots over their own rings ---
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(probe_df_attn_seqs probe_df_attn_seqs.cc)
  target_include_directories(probe_df_attn_seqs PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_df_attn_seqs PRIVATE b70_l0)
  b70_target_kernel_dir(probe_df_attn_seqs)
  foreach(V dpas_k4 dpas_k4_g256 dpas_g256 dpas_g256_SEQS H1_B4 H1_B4_SEQS)
    add_dependencies(probe_df_attn_seqs kernel_df_attn_M8_Q32KV8_D128_R2048_W2048_P64_${V})
  endforeach()
  # the KS 4 part with its K / V atoms by 2D block reads (BLK2D), at KS 1 / 2 / 4, 256 GRF
  foreach(_ks 1 2 4)
    add_ocloc_kernel(pdfa_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k${_ks}_g256_blk SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_attn_dpas.cl
                     DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2
                             DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5 M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64
                             KS=${_ks} BLK2D=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_dependencies(probe_df_attn_seqs kernel_pdfa_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k${_ks}_g256_blk)
  endforeach()
  # and KS 2 without the 2D reads (256 GRF) / with them at 128 GRF
  add_ocloc_kernel(pdfa_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_g256 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_attn_dpas.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2
                           DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5 M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=2
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pdfa_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_blk SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_attn_dpas.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2
                           DCTL_TEMP=3 DCTL_SEED_LO=4 DCTL_SEED_HI=5 M=8 NH=32 NKV=8 HD=128 RING=2048 WIN=2048 PB=64 KS=2
                           BLK2D=1)
  add_dependencies(probe_df_attn_seqs kernel_pdfa_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_g256
                   kernel_pdfa_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k2_blk)
endif()
# --- probe_draft_cost: one DFlash2 block's GEMVs (int8 / bf16 / int4) ---
# Random weights of
# the drafter's shapes (draft_cost_shapes.h); the binaries are B70_VERIFY_M8's
# (src/kernels/CMakeLists.txt), which also gives probe_mtp_steps its verify M = 5..8 arms.
if(B70_VERIFY_M8 AND B70_MTP)
  add_executable(probe_draft_cost probe_draft_cost.cc)
  target_include_directories(probe_draft_cost PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_draft_cost PRIVATE b70_l0)
  b70_target_kernel_dir(probe_draft_cost)
  get_property(DC_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  add_dependencies(probe_draft_cost ${DC_KERNELS})
endif()

# --- probe_decode_attn: decode attention at depth (2026-09-28) ---
# Arm 0 (`pda_v1_M<M>`) is
# src/kernels/attn.cl ITSELF at max_len 131072 and the probe's M (no production build
# compiles M = 4 at 131072); every other arm is probe_decode_attn.cl at one tag
# P<ppw>_L<load>_D<dot>_F<prefetch>_R<reduce>. This list and the harness's --arms are two
# lists nothing checks against each other: a missing binary is named and skipped.
set(PDA_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_decode_attn.cl)
set(PDA_TAGS
    P64_L0_D0_F0_R0 P256_L0_D0_F0_R0 P512_L0_D0_F0_R0 P1024_L0_D0_F0_R0 P2048_L0_D0_F0_R0
    P0_L0_D0_F0_R0
    P64_L1_D0_F0_R0 P64_L2_D0_F0_R0 P64_L2_D1_F0_R0
    P256_L1_D0_F0_R0 P256_L2_D0_F0_R0 P256_L2_D1_F0_R0 P256_L2_D1_F1_R0 P256_L2_D1_F0_R1
    P512_L1_D0_F0_R0 P512_L2_D0_F0_R0 P512_L2_D1_F0_R0 P512_L2_D1_F1_R0 P512_L2_D1_F0_R1
    P1024_L2_D0_F0_R0 P1024_L2_D1_F0_R0 P1024_L2_D1_F1_R0 P1024_L2_D1_F0_R1
    P0_L1_D0_F0_R0 P0_L2_D0_F0_R0 P0_L2_D1_F0_R0 P0_L2_D1_F1_R0 P0_L2_D1_F0_R1
    P0_L2_D1_F1_R1
    P0_L2_D1_F0_R0_Q1_G0_E0 P0_L2_D1_F1_R0_Q1_G0_E0 P0_L2_D1_F0_R0_Q1_G1_E0
    P0_L2_D1_F1_R0_Q1_G1_E0 P0_L2_D1_F0_R0_Q1_G0_E1 P0_L2_D1_F1_R0_Q1_G1_E1
    P1024_L2_D1_F0_R0_Q1_G0_E0 P0_L2_D1_F1_R0_Q1_G0_E1)
set(PDA_TARGETS)
foreach(MM 1 4)
  add_ocloc_kernel(pda_v1_M${MM} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/attn.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 QNORM_OFF=0 KNORM_OFF=256 ATTN_BLOCK=64
                           M=${MM} MAXLEN=131072)
  list(APPEND PDA_TARGETS kernel_pda_v1_M${MM})
  foreach(tag IN LISTS PDA_TAGS)
    string(REGEX MATCH "^P([0-9]+)_L([0-9])_D([0-9])_F([0-9])_R([0-9])(_Q([0-9])_G([0-9])_E([0-9]))?$"
           _m ${tag})
    set(_q 0)
    set(_g 0)
    set(_e 0)
    if(CMAKE_MATCH_6)
      set(_q ${CMAKE_MATCH_7})
      set(_g ${CMAKE_MATCH_8})
      set(_e ${CMAKE_MATCH_9})
    endif()
    set(_opts)
    if(_g)
      set(_opts OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    add_ocloc_kernel(pda_${tag}_M${MM} SOURCE ${PDA_CL}
                     DEFINES M=${MM} MAXLEN=131072 PPW=${CMAKE_MATCH_1} LOAD=${CMAKE_MATCH_2}
                             DOT=${CMAKE_MATCH_3} PREFETCH=${CMAKE_MATCH_4} REDUCE=${CMAKE_MATCH_5}
                             QBLK=${_q} EXP2=${_e}
                     ${_opts})
    list(APPEND PDA_TARGETS kernel_pda_${tag}_M${MM})
  endforeach()
endforeach()
add_executable(probe_decode_attn probe_decode_attn.cc)
target_include_directories(probe_decode_attn PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_decode_attn PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_decode_attn)
get_property(PDA_PROD_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_decode_attn ${PDA_TARGETS} ${PDA_PROD_KERNELS})
get_property(PDA_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_decode_attn ${PDA_PF_KERNELS})

# --- probe_lm_head_l1: on the card (int8 head vs bf16 head, same
# hidden, golden prompts teacher-forced). Record: the benchmark record "int8 lm_head".
add_executable(probe_lm_head_l1 probe_lm_head_l1.cc)
target_include_directories(probe_lm_head_l1 PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
  ${CMAKE_SOURCE_DIR}/tests/golden)
target_link_libraries(probe_lm_head_l1 PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_lm_head_l1)
get_property(LH_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_lm_head_l1 ${LH_KERNELS})

# --- (2026-10-10): the expert-offload probe ---
# probe_offload: copy-engine rates, zero-copy expert reads from pinned host USM mixed with VRAM,
# replayed visibility, host RAM under load, pinned capacity, the alias check. Its expert kernels are q4_moe.cl
# token for token with the two address macros as a pointer-table read (probe_offload_moe.cl, generated by
# mk_offload_kernel.py, drift-checked by probe_offload_kernel_drift_test) at the _SH4 binary's defines; arm A binds
# own q4_moe_M1_E512_T10_D2560_I640_SH4. 
if(B70_Q4EXP)
  add_ocloc_kernel(po_moe_M1_E512_T10_D2560_I640_SH4 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_offload_moe.cl
                   DEFINES M=1 MOE_E=512 MOE_K=10 HIDDEN=2560 INTER=640 UP_KS=4 DN_KS=2 SHARED_BF16=0)
  add_ocloc_kernel(po_kernels SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_offload.cl
                   DEFINES GU_BYTES=1740800 DN_BYTES=870400 MOE_E=512 MOE_K=10 RW=32 PO_CHUNKS=32)
  add_executable(probe_offload probe_offload.cc)
  target_include_directories(probe_offload PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_offload PRIVATE b70_l0 b70_qwen4exp_model pthread)
  b70_target_kernel_dir(probe_offload)
  add_dependencies(probe_offload kernel_po_moe_M1_E512_T10_D2560_I640_SH4 kernel_po_kernels
                   kernel_q4_moe_M1_E512_T10_D2560_I640_SH4)
endif()

# --- dflash_d1: the engine's half ---
# The DFlash drafter beside the loaded target drafts at teacher-forced anchors of tap dumps; tools/oracle/dflash_d1.py
# holds every draft to tools/oracle/dflash_ref.py on the same taps.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(dflash_d1 dflash_d1.cc)
  target_include_directories(dflash_d1 PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(dflash_d1 PRIVATE b70_dflash_runtime b70_loader b70_l0)
  b70_target_kernel_dir(dflash_d1)
  get_property(D1_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
  add_dependencies(dflash_d1 ${D1_KERNELS})
endif()

# production DFlash timings and engine-tap acceptance dumps.
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  add_executable(probe_dflash_iter probe_dflash_iter.cc)
  target_include_directories(probe_dflash_iter PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_dflash_iter PRIVATE b70_dflash_runtime b70_prefill_host b70_server b70_third_party_json)
  b70_target_kernel_dir(probe_dflash_iter)
  add_dependencies(probe_dflash_iter ${D1_KERNELS})
endif()

# --- probe_small_m: small-M DPAS stand-ins against gemv ---------
# `probe_small_m.cl` is a PROBE kernel: no runtime path
# binds `psm` / `psm_quant`, no production file is touched. One binary per knob set, named
#   psm_<t><o>[_wg<NSGN>x<KSL>][_mg][_pf<G>][_g256]_M<M>_K<K>_N<N>_S<S>_L<L>
# t = b (bf16 DPAS) | i (int DPAS on int8 rows), o = B (weights on B) | A (weights on A);
# the kVariants logic in probe_small_m.cc builds the same names (a missing one is reported
# by name at l0::Module). The M = 16 controls are today's gemv / gemv_i8w / gemv_bf16
# sources at M = 16 with the production cells' defines (probe-only names, psm_ctl_*).
set(PSM_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_small_m.cl)
set(PSM_TARGETS "")
# K N S_prod L BLK2D(wB, layout 0, as the production cell)   - out_proj and o_proj share 6144x5120
set(PSM_SHAPES "5120 16384 1 1 0" "6144 5120 4 0 1" "5120 14336 2 0 1" "5120 34816 8 0 0"
               "17408 5120 4 0 1" "5120 248320 1 2 0")
function(psm_variant T O M K N S L B2D)   # ARGN: extra tag, then extra defines / OPTIONS
  cmake_parse_arguments(P "" "TAG" "DEFS;OPTS" ${ARGN})
  if(T STREQUAL "b")
    set(defs TYPE=1)
  else()
    set(defs TYPE=2)
  endif()
  if(O STREQUAL "B")
    list(APPEND defs ORIENT=0)
    if(B2D)
      list(APPEND defs BLK2D=1)
    endif()
  else()
    list(APPEND defs ORIENT=1)
  endif()
  if(L EQUAL 2)
    i8_order_defs(${N} km)
    list(APPEND defs ${km})
  endif()
  set(name psm_${T}${O}${P_TAG}_M${M}_K${K}_N${N}_S${S}_L${L})
  if(NOT TARGET kernel_${name})
    if(P_OPTS)
      add_ocloc_kernel(${name} SOURCE ${PSM_CL} DEFINES M=${M} K=${K} N=${N} S=${S} LAYOUT=${L} ${defs} ${P_DEFS}
                       OPTIONS ${P_OPTS})
    else()
      add_ocloc_kernel(${name} SOURCE ${PSM_CL} DEFINES M=${M} K=${K} N=${N} S=${S} LAYOUT=${L} ${defs} ${P_DEFS})
    endif()
    list(APPEND PSM_TARGETS kernel_${name})
    set(PSM_TARGETS ${PSM_TARGETS} PARENT_SCOPE)
  endif()
endfunction()
foreach(row IN LISTS PSM_SHAPES)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 SP)
  list(GET f 3 L)
  list(GET f 4 B2D)
  # the sweep: both types, both orientations, M = 1 / 2 / 4 / 8 / 16 (property R: + 3, 5, 6, 7 for bf16)
  foreach(O B A)
    foreach(M 1 2 4 8 16)
      psm_variant(b ${O} ${M} ${K} ${N} ${SP} ${L} ${B2D})
      psm_variant(i ${O} ${M} ${K} ${N} ${SP} ${L} ${B2D})
    endforeach()
    foreach(M 3 5 6 7)
      psm_variant(b ${O} ${M} ${K} ${N} ${SP} ${L} ${B2D})
    endforeach()
    # the oneDNN levers at M = 8, bf16, one at a time
    psm_variant(b ${O} 8 ${K} ${N} 1 ${L} 0 TAG _wg2x8 DEFS SPLITK=1 NSGN=2 KSL=8)
    psm_variant(b ${O} 8 ${K} ${N} 1 ${L} 0 TAG _wg8x4 DEFS SPLITK=1 NSGN=8 KSL=4)
    psm_variant(b ${O} 8 ${K} ${N} ${SP} ${L} ${B2D} TAG _mg DEFS DEQ=1)
    foreach(PG 1 2 3)
      psm_variant(b ${O} 8 ${K} ${N} ${SP} ${L} ${B2D} TAG _pf${PG} DEFS PF_G=${PG})
    endforeach()
    psm_variant(b ${O} 8 ${K} ${N} ${SP} ${L} ${B2D} TAG _g256 OPTS -cl-intel-256-GRF-per-thread)
    # one in-work-group shape for every M (property R) - its cost at 2 / 4 / 16, and 8x4 at 16
    foreach(M 2 4 16)
      psm_variant(b ${O} ${M} ${K} ${N} 1 ${L} 0 TAG _wg2x8 DEFS SPLITK=1 NSGN=2 KSL=8)
    endforeach()
    psm_variant(b ${O} 16 ${K} ${N} 1 ${L} 0 TAG _wg8x4 DEFS SPLITK=1 NSGN=8 KSL=4)
    # the S sweep at M = 8 (grid split-K; the head has none)
    if(NOT L EQUAL 2)
      foreach(S 1 2 4 8 16)
        psm_variant(b ${O} 8 ${K} ${N} ${S} ${L} ${B2D})
      endforeach()
    endif()
  endforeach()
endforeach()
# The M = 16 controls: today's kernels, probe-only builds (gemv.cl / gemv_i8w.cl / gemv_bf16.cl
# are generic in M; production stops at 8). Defines copied from src/kernels' production cells.
set(PSM_GEMV_CL ${CMAKE_SOURCE_DIR}/src/kernels/gemv.cl)
add_ocloc_kernel(psm_ctl_gemv_M16_K5120_N16384_S1_L1 SOURCE ${PSM_GEMV_CL}
                 DEFINES M=16 K=5120 N=16384 S=1 LAYOUT=1)
add_ocloc_kernel(psm_ctl_gemv_M16_K6144_N5120_S4_L0 SOURCE ${PSM_GEMV_CL}
                 DEFINES M=16 K=6144 N=5120 S=4 LAYOUT=0 GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
add_ocloc_kernel(psm_ctl_gemv_M16_K5120_N14336_S2_L0 SOURCE ${PSM_GEMV_CL}
                 DEFINES M=16 K=5120 N=14336 S=2 LAYOUT=0 GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
add_ocloc_kernel(psm_ctl_gemv_M16_K5120_N34816_S8_L0 SOURCE ${PSM_GEMV_CL}
                 DEFINES M=16 K=5120 N=34816 S=8 LAYOUT=0 GEMV_DEQ_SHIFT=1)
add_ocloc_kernel(psm_ctl_gemv_M16_K17408_N5120_S4_L0 SOURCE ${PSM_GEMV_CL}
                 DEFINES M=16 K=17408 N=5120 S=4 LAYOUT=0 GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
i8_order_defs(248320 _psm_km)
add_ocloc_kernel(psm_ctl_gemv_i8w_M16_K5120_N248320 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemv_i8w.cl
                 DEFINES M=16 K=5120 N=248320 ${_psm_km})
add_ocloc_kernel(psm_ctl_gemv_bf16_M16_K5120_N128_C16_S16 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemv_bf16.cl
                 DEFINES M=16 K=5120 N=128 COLS_PER_WG=16 KSPLIT=16)
list(APPEND PSM_TARGETS kernel_psm_ctl_gemv_M16_K5120_N16384_S1_L1 kernel_psm_ctl_gemv_M16_K6144_N5120_S4_L0
     kernel_psm_ctl_gemv_M16_K5120_N14336_S2_L0 kernel_psm_ctl_gemv_M16_K5120_N34816_S8_L0
     kernel_psm_ctl_gemv_M16_K17408_N5120_S4_L0 kernel_psm_ctl_gemv_i8w_M16_K5120_N248320
     kernel_psm_ctl_gemv_bf16_M16_K5120_N128_C16_S16)
# the lever alternates of the production gemm_sm rows (tests/kernels/gemm_sm_levers.h, the
# same order) at M = 2..8 and 16, from src/kernels/gemm_sm.cl (add_gemm_sm_variant / gemm_sm_rows, src/kernels/
# CMakeLists.txt) - probe_small_m prod times them against the production rows, gemm_sm_test --levers holds them to
# N2 / N3. Probe-only names: nothing binds one unless kernels::kSmallMTuning adopts it (src/kernels builds it then).
set(GEMM_SM_TARGETS "")
set(GEMM_SM_LEVERS "5120 16384 1 1" "5120 16384 1 1 MG G256" "6144 5120 4 0 B2D" "5120 14336 2 0 B2D" "5120 34816 8 0"
                   "5120 34816 8 0 MG" "17408 5120 4 0 B2D" "5120 248320 1 2"
                   "6144 5120 4 0 MG G256 B2D" "6144 5120 4 0 MG" "5120 34816 1 0 WG MG G256" "5120 34816 1 0 WG MG")
set(_psm_lever_m 2 3 4 5 6 7 8 16)
gemm_sm_rows(GEMM_SM_LEVERS _psm_lever_m)
# Qwen3.8's production rows (src/kernels/CMakeLists.txt's GEMM_SM_QWEN38) at 32 and 64 rows at both GRF
# modes - probe_small_m prod --m 16,32,64 picks each shape's mode (kernels::SmallMTuning::g256_from).
set(_psm_deep_rows "5120 16384 1 1 MG" "6144 5120 4 0 MG B2D" "5120 14336 2 0 MG B2D" "5120 34816 1 0 WG MG B2D"
                   "17408 5120 4 0 MG B2D" "5120 248320 1 2 WG" "5120 16384 1 1 MG G256" "6144 5120 4 0 MG G256 B2D"
                   "5120 14336 2 0 MG G256 B2D" "5120 34816 1 0 WG MG G256 B2D" "17408 5120 4 0 MG G256 B2D"
                   "5120 248320 1 2 WG G256")
set(_psm_deep_m 32 64)
gemm_sm_rows(_psm_deep_rows _psm_deep_m)
list(APPEND PSM_TARGETS ${GEMM_SM_TARGETS})
# The DFlash drafters' int4 linears at the block's 8 rows (tests/kernels/gemm_sm_levers.h drafter_rows / drafter_arms -
# the same rows and arms, in order): each row's plain form (main's binary before the table took any arm) and its arms,
# all bitwise the plain form. probe_gemv --sm-arms times them; gemm_sm_test holds a table row with any of them bitwise
# to its plain form. "K N S form": WG the in-work-group split-K (half: 1 column sub-group), GRID the grid split-K (half:
# 2). An arm whose work-group's columns do not divide N is not built (the probe skips it the same way).
set(GEMM_SM_TARGETS "")
set(GEMM_SM_DRAFTER "2048 2560 1 WG" "2048 2048 1 WG" "2048 12288 1 WG" "6144 2048 1 WG" "2048 512 1 WG" "2048 256 1 WG"
                    "10240 2048 1 WG"
                    "2560 6144 1 WG" "4096 2560 1 WG" "2560 15360 1 WG" "7680 2560 1 WG" "2560 640 1 WG" "2560 256 1 WG"
                    "12800 2560 1 WG" "2560 2048 1 WG"
                    "5120 6144 4 GRID" "4096 5120 4 GRID" "5120 34816 8 GRID" "17408 5120 4 GRID" "5120 1280 16 GRID"
                    "5120 256 16 GRID" "25600 5120 8 GRID" "5120 2048 8 GRID"
                    "5120 3072 4 GRID" "2048 5120 4 GRID" "5120 17408 8 GRID" "8704 5120 4 GRID" "5120 1024 8 GRID"
                    "2304 6144 4 GRID" "4096 2304 4 GRID" "2304 13824 4 GRID" "6912 2304 4 GRID" "2304 576 12 GRID"
                    "2304 256 12 GRID")
foreach(row IN LISTS GEMM_SM_DRAFTER)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 _k)
  list(GET f 1 _n)
  list(GET f 2 _s)
  list(GET f 3 _form)
  if(_form STREQUAL "WG")
    set(_base WG MG)
    set(_sg 2)
    set(_half 1)
  else()
    set(_base MG)
    set(_sg 4)
    set(_half 2)
  endif()
  foreach(arm "-" "XA" "PF" "XA PF" "XA PF CSG ${_half}" "XA PF NT 2 CSG ${_half}" "XA PF NT 2")
    set(_csg ${_sg})
    set(_nt 1)
    if(arm MATCHES "CSG ([0-9]+)")
      set(_csg ${CMAKE_MATCH_1})
    endif()
    if(arm MATCHES "NT ([0-9]+)")
      set(_nt ${CMAKE_MATCH_1})
    endif()
    math(EXPR _rem "${_n} % (16 * ${_csg} * ${_nt})")
    if(_rem EQUAL 0)
      set(_a "")
      if(NOT arm STREQUAL "-")
        separate_arguments(_a UNIX_COMMAND "${arm}")
      endif()
      add_gemm_sm_variant(8 ${_k} ${_n} ${_s} 1 ${_base} ${_a})
    endif()
  endforeach()
endforeach()
add_dependencies(probe_gemv ${GEMM_SM_TARGETS})
# psm_v2, gemm_sm_wide's stand-ins at 32 and 64 rows, from probe_small_m.cl with V2 set -
# each Qwen3.8 int4 row's production knobs (magic dequant, the 2D read, gate||up's 2x8 in-work-group split-K):
#   psm_v2_<arm>[_pf<G>][_g256]_M<M>_K<K>_N<N>_S<S out>_L<L>
# arm rc16 (16 rows a sub-group, 128 GRF), rc32 (32 rows, 256 GRF), swap (every row in one sub-group, both GRF modes);
# each without and with a weight prefetch one / two groups ahead.
set(_psm_v2_rows "5120 16384 1 1 0 0" "6144 5120 4 0 1 0" "5120 14336 2 0 1 0" "5120 34816 1 0 1 1"
                 "17408 5120 4 0 1 0")   # K N S(out) L BLK2D WG
foreach(row IN LISTS _psm_v2_rows)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 S)
  list(GET f 3 L)
  list(GET f 4 B2D)
  list(GET f 5 WGK)
  set(defs K=${K} N=${N} S=${S} LAYOUT=${L} TYPE=1 ORIENT=0 DEQ=1 BLK2D=${B2D})
  if(WGK)
    list(APPEND defs SPLITK=1 NSGN=2 KSL=8)
  endif()
  foreach(MM 32 64)
    foreach(arm rc16 rc32 swap swap_g256)
      foreach(PG 0 1 2)
        set(adefs ${defs} M=${MM} PF_G=${PG})
        set(opts "")
        if(arm STREQUAL "rc16")
          list(APPEND adefs V2=1 RC=16)
        elseif(arm STREQUAL "rc32")
          list(APPEND adefs V2=1 RC=32)
          set(opts OPTIONS -cl-intel-256-GRF-per-thread)
        else()
          list(APPEND adefs V2=2)
          if(arm STREQUAL "swap_g256")
            set(opts OPTIONS -cl-intel-256-GRF-per-thread)
          endif()
        endif()
        string(REPLACE "_g256" "" aname ${arm})
        set(tag ${aname})
        if(PG)
          string(APPEND tag _pf${PG})
        endif()
        if(arm STREQUAL "rc32" OR arm STREQUAL "swap_g256")
          string(APPEND tag _g256)
        endif()
        set(name psm_v2_${tag}_M${MM}_K${K}_N${N}_S${S}_L${L})
        add_ocloc_kernel(${name} SOURCE ${PSM_CL} DEFINES ${adefs} ${opts})
        list(APPEND PSM_TARGETS kernel_${name})
      endforeach()
    endforeach()
    # the A operands by 2D block reads (A2D=1) - swap_a2d (128 GRF) without and with the
    # weight prefetch, rc32_a2d_pf1 (256 GRF); at 64 rows the timing-only ablation swap_a2d_nodq (NODQ=1)
    set(a2d_arms "swap_a2d V2=2 PF_G=0" "swap_a2d_pf1 V2=2 PF_G=1" "swap_a2d_pf2 V2=2 PF_G=2"
                 "rc32_a2d_pf1_g256 V2=1 RC=32 PF_G=1")
    if(MM EQUAL 64)
      list(APPEND a2d_arms "swap_a2d_nodq V2=2 PF_G=0 NODQ=1")
    endif()
    foreach(arm IN LISTS a2d_arms)
      separate_arguments(af UNIX_COMMAND "${arm}")
      list(POP_FRONT af tag)
      set(opts "")
      if(tag MATCHES "_g256$")
        set(opts OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      set(name psm_v2_${tag}_M${MM}_K${K}_N${N}_S${S}_L${L})
      add_ocloc_kernel(${name} SOURCE ${PSM_CL} DEFINES ${defs} M=${MM} A2D=1 ${af} ${opts})
      list(APPEND PSM_TARGETS kernel_${name})
    endforeach()
  endforeach()
endforeach()
# src/kernels/gemm_sm_wide.cl itself at 64 rows under other knobs, each Qwen3.8 int4 row's production flags
# (src/kernels/CMakeLists.txt's GEMM_SM_WIDE_64) plus the arm's: psm_wide_<arm>_M64_K<K>_N<N>_S<S>_L<L>, arm
# rc<RC>, _ah (AHALF), _u<UNR>, _sb (SCB), _pf<G>, _g256. probe_small_m prod --wide <arm,...> times them beside the production row.
set(_psm_wide_rows "5120 16384 1 1 0 0" "6144 5120 4 0 1 0" "5120 14336 2 0 1 0" "5120 34816 1 0 1 1"
                   "17408 5120 4 0 1 0")   # K N S(out) L BLK2D WG
set(_psm_wide_arms "rc32_pf1_g256 RC=32 PF_G=1" "rc32_u2_sb_pf1_g256 RC=32 PF_G=1 UNR=2 SCB=1"
                   "rc32_ah_u2_sb_pf1 RC=32 PF_G=1 UNR=2 SCB=1 AHALF=1")
foreach(row IN LISTS _psm_wide_rows)
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 S)
  list(GET f 3 L)
  list(GET f 4 B2D)
  list(GET f 5 WGK)
  set(defs M=64 K=${K} N=${N} S=${S} LAYOUT=${L} DEQ=1 BLK2D=${B2D} SPLITK=${WGK})
  foreach(arm IN LISTS _psm_wide_arms)
    separate_arguments(af UNIX_COMMAND "${arm}")
    list(POP_FRONT af tag)
    set(opts "")
    if(tag MATCHES "_g256$")
      set(opts OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    set(name psm_wide_${tag}_M64_K${K}_N${N}_S${S}_L${L})
    add_ocloc_kernel(${name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm_wide.cl DEFINES ${defs} ${af} ${opts})
    list(APPEND PSM_TARGETS kernel_${name})
  endforeach()
endforeach()
# probe_small_m m1: the other models' one-row linears' gemm_sm rows at M = 1 (Qwen4-35B-A3B, Flash-Next, Inkling; Qwen3.8's
# are production builds), each row's knobs as kernels::kSmallMTuning's
set(GEMM_SM_TARGETS "")
foreach(row "2048 12288 1 0 MG B2D" "4096 2048 8 0 MG G256" "2048 9216 2 0 MG" "2048 248320 1 2"
            "2560 16384 1 0 MG G256" "2560 13312 2 0 MG" "6144 2560 8 0 MG" "2560 248320 1 2 WG"
            "2304 3072 1 2" "2304 1024 1 2" "2304 384 1 2" "2304 64 1 2" "3072 2304 1 2 WG" "2304 200064 1 2"
            "1536 2304 1 2 WG")
  separate_arguments(f UNIX_COMMAND "${row}")
  add_gemm_sm_variant(1 ${f})
endforeach()
list(APPEND PSM_TARGETS ${GEMM_SM_TARGETS})
add_custom_target(psm_kernels DEPENDS ${PSM_TARGETS})

add_executable(probe_small_m probe_small_m.cc)
target_include_directories(probe_small_m PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_SOURCE_DIR}/tests/kernels ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_small_m PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model pthread)
b70_target_kernel_dir(probe_small_m)
get_property(PSM_SRC_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
get_property(PSM_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_small_m psm_kernels ${PSM_SRC_KERNELS} ${PSM_PF_KERNELS})

# --- probe_verify_attn: the verify attention - v2 against attn_verify_dpas ---------
# `pvd_<tag>_M<M>[_KV8]` is src/kernels/attn_verify_dpas.cl itself at one lever tag
# K<KT>_P<g|h>_S<KS>_D<DSPLIT>_Q<QSPLIT>_G<128|256>[_P<PSPLIT>] (G: the ocloc 256-GRF option or not; PSPLIT 0 when the
# suffix is absent - the sweep's kernel, P in bf16), M = 2..8 and 16, both KV
# forms; a (tag, M) whose work-group exceeds the GRF mode's lanes (512 at 256 GRF, 1024 at 128) or whose SLM exceeds
# 128 KB is not built (the kernel's own #error for the latter). `pvd_v2kv8_M<M>` (M = 5..8) is the int8 v2 control
# where production stops at M = 4: kv8.cl's KV8_DEC under BATCH_ROWS (row build, one slot = the plain
# decode), no source edit. The tag list and the harness's --arms are two lists nothing checks against each other: a
# missing binary is named and skipped. No production binary binds any of these.
set(PVD_CL ${CMAKE_SOURCE_DIR}/src/kernels/attn_verify_dpas.cl)
set(PVD_TAGS
    K32_Pg_S4_D256_Q1_G256                                               # the provisional setting
    K64_Pg_S4_D256_Q1_G256 K32_Ph_S4_D256_Q1_G256                        # KT, PACK
    K32_Pg_S1_D256_Q1_G256 K32_Pg_S2_D256_Q1_G256 K32_Pg_S8_D256_Q1_G128 # KS
    K32_Pg_S2_D128_Q1_G256 K32_Pg_S4_D128_Q1_G128                        # DSPLIT
    K32_Pg_S4_D256_Q0_G256                                               # QSPLIT
    K32_Pg_S4_D256_Q1_G128                                               # GRF
    K32_Pg_S4_D256_Q1_G256_P1                                            # the production line since 2026-11-04
    K32_Pg_S1_D256_Q1_G256_P1 K32_Pg_S1_D128_Q1_G256_P1)                 # what builds at M = 16 with P1
set(PVD_TARGETS)
foreach(tag IN LISTS PVD_TAGS)
  string(REGEX MATCH "^K([0-9]+)_P([gh])_S([0-9]+)_D([0-9]+)_Q([01])_G(128|256)(_P([01]))?$" _m ${tag})
  if(NOT _m)
    message(FATAL_ERROR "probe_verify_attn: bad lever tag ${tag}")
  endif()
  set(_kt ${CMAKE_MATCH_1})
  set(_ks ${CMAKE_MATCH_3})
  set(_dsplit ${CMAKE_MATCH_4})
  set(_q ${CMAKE_MATCH_5})
  set(_g ${CMAKE_MATCH_6})
  set(_p 0)
  if(CMAKE_MATCH_8)
    set(_p ${CMAKE_MATCH_8})
  endif()
  set(_ph 0)
  if(CMAKE_MATCH_2 STREQUAL "h")
    set(_ph 1)
  endif()
  set(_opts)
  set(_maxl 1024)
  if(_g EQUAL 256)
    set(_opts OPTIONS -cl-intel-256-GRF-per-thread)
    set(_maxl 512)
  endif()
  foreach(MM 2 3 4 5 6 7 8 16)
    if(_ph)
      math(EXPR _rb "6 * ((${MM} + 7) / 8)")
    else()
      math(EXPR _rb "(6 * ${MM} + 7) / 8")
    endif()
    math(EXPR _ds "256 / ${_dsplit}")
    math(EXPR _lanes "16 * ${_rb} * ${_ds} * ${_ks}")
    math(EXPR _slm "${_rb} * 16 * 128 * 2 * (1 + ${_q})")
    if(_ks GREATER 1)
      math(EXPR _slm "${_slm} + ${_rb} * 8 * 256 * 4 + ${_rb} * ${_ds} * 8 * 2 * 4")
    endif()
    if(_lanes GREATER _maxl OR _slm GREATER 131072)
      continue()
    endif()
    foreach(KV 0 1)
      set(_sfx "")
      if(KV)
        set(_sfx _KV8)
      endif()
      add_ocloc_kernel(pvd_${tag}_M${MM}${_sfx} SOURCE ${PVD_CL}
                       DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=32 KT=${_kt} PACK_H=${_ph} KS=${_ks}
                               DSPLIT=${_dsplit} QSPLIT=${_q} PSPLIT=${_p} KV8=${KV}
                       ${_opts})
      list(APPEND PVD_TARGETS kernel_pvd_${tag}_M${MM}${_sfx})
    endforeach()
  endforeach()
endforeach()
foreach(MM 5 6 7 8)
  add_ocloc_kernel(pvd_v2kv8_M${MM} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/kv8.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 BATCH_ROWS=1 BROW_WORDS=8 BROW_POS=0 BROW_KVB=1 BROW_SRC=2
                           BROW_DST=3 BROW_SLOT=4 KV8_DEC=1 M=${MM} TGT=32)
  list(APPEND PVD_TARGETS kernel_pvd_v2kv8_M${MM})
endforeach()
# the 16-row line's PAIR split at KS 1 before CMake's production line takes it, at PVR 1 / 2
# (`vdpas_wide_pvr<N>_M16`: attn_verify_bitwise_test --cand vdpas_wide_pvr<N>_, probe_kv8_decode arms).
foreach(_pvr 1 2)
  add_ocloc_kernel(vdpas_wide_pvr${_pvr}_M16 SOURCE ${PVD_CL}
                   DEFINES CTRL_POS=0 CTRL_NACT=1 M=16 TGT=32 KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1
                           PVX=8 PVR=${_pvr} KV8=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND PVD_TARGETS kernel_vdpas_wide_pvr${_pvr}_M16)
endforeach()
# The 5..8-row lines' PAIR split at KS 4 as SOLO (DSPLIT 256: S by key atom and SRB row blocks, one softmax owner a row
# block, P V by dim atom over the slice), PVX to 8 sub-groups a slice (32 a work-group): `vdpas_solo_M<M>[_KV8]` SRB 2,
# `vdpas_solo3_M8[_KV8]` SRB 3 (attn_verify_bitwise_test --cand vdpas_solo_, probe_kv8_decode arms).
if(B70_VERIFY_M8 AND B70_KV8)
  set(_solo_pvx_5 4)
  set(_solo_pvx_6 3)
  set(_solo_pvx_7 2)
  set(_solo_pvx_8 2)
  foreach(_arm "solo;5;2" "solo;6;2" "solo;7;2" "solo;8;2" "solo3;8;3")
    list(GET _arm 0 _tag)
    list(GET _arm 1 MM)
    list(GET _arm 2 _srb)
    foreach(_kv 0 1)
      set(_sfx "")
      if(_kv)
        set(_sfx _KV8)
      endif()
      add_ocloc_kernel(vdpas_${_tag}_M${MM}${_sfx} SOURCE ${PVD_CL}
                       DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=32 KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1
                               PAIR=1 PVX=${_solo_pvx_${MM}} SRB=${_srb} KV8=${_kv}
                       OPTIONS -cl-intel-256-GRF-per-thread)
      list(APPEND PVD_TARGETS kernel_vdpas_${_tag}_M${MM}${_sfx})
    endforeach()
  endforeach()
  # bf16 SOLO at the 8-row line's 8 key blocks and the row lists' 4 (`vdpas_solo_M8_T<T>`, probe_kv8_decode under
  # PKD_BLOCKS=<T>)
  foreach(TT 4 8)
    add_ocloc_kernel(vdpas_solo_M8_T${TT} SOURCE ${PVD_CL}
                     DEFINES CTRL_POS=0 CTRL_NACT=1 M=8 TGT=${TT} KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1
                             PAIR=1 PVX=2 SRB=2 KV8=0
                     OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PVD_TARGETS kernel_vdpas_solo_M8_T${TT})
  endforeach()
endif()
# bf16 / int8 SOLO at a tensor-parallel card's 12 / 2 heads, 5..8 rows (`vdpas_solo_M<M>_T<T>_Q12KV2[_KV8]`,
# probe_kv8_decode under PKD_TP=1, PKD_BLOCKS=<T>)
if(B70_VERIFY_M8 AND B70_TP)
  foreach(_arm "5;32" "6;32" "7;32" "8;8")
    list(GET _arm 0 MM)
    list(GET _arm 1 TT)
    foreach(_kv 0 1)
      set(_sfx "")
      if(_kv)
        set(_sfx _KV8)
      endif()
      add_ocloc_kernel(vdpas_solo_M${MM}_T${TT}_Q12KV2${_sfx} SOURCE ${PVD_CL}
                       DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=${TT} KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1
                               PAIR=1 PVX=${_solo_pvx_${MM}} SRB=2 KV8=${_kv} FA_Q_HEADS=12 FA_KV_HEADS=2
                       OPTIONS -cl-intel-256-GRF-per-thread)
      list(APPEND PVD_TARGETS kernel_vdpas_solo_M${MM}_T${TT}_Q12KV2${_sfx})
    endforeach()
  endforeach()
endif()
# One DPAS form at every row count of a one-card list (a verified row's bits then do not depend on its list), bf16,
# probe_kv8_decode arms: `vdpas_k1_M<M>` the 16-row line's KS 1 at 32 key blocks, M = 1..8 (the M 16 line is
# attn_verify_dpas_M16_T32 itself); `vdpas_t8_M1` + `pv2_M1_T8` the pool's one-row form (KS 4, 8 blocks) unpaged.
if(B70_VERIFY_M8)
  foreach(MM 1 2 3 4 5 6 7 8)
    if(MM EQUAL 1)
      set(_k1_lv DSPLIT=256)
    else()
      set(_k1_lv DSPLIT=128 PAIR=1 PVX=8)
    endif()
    add_ocloc_kernel(vdpas_k1_M${MM} SOURCE ${PVD_CL}
                     DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=32 KT=32 PACK_H=0 KS=1 QSPLIT=1 PSPLIT=1 KV8=0 ${_k1_lv}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PVD_TARGETS kernel_vdpas_k1_M${MM})
  endforeach()
  add_ocloc_kernel(vdpas_t8_M1 SOURCE ${PVD_CL}
                   DEFINES CTRL_POS=0 CTRL_NACT=1 M=1 TGT=8 KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1 KV8=0
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pv2_M1_T8 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/attn_v2.cl
                   DEFINES CTRL_POS=0 CTRL_NACT=1 M=1 TGT=8 EXP2=0)   # attn_v2_M1_T32's EXP2
  list(APPEND PVD_TARGETS kernel_vdpas_t8_M1 kernel_pv2_M1_T8)
endif()
add_custom_target(pvd_kernels DEPENDS ${PVD_TARGETS})
add_executable(probe_verify_attn probe_verify_attn.cc)
target_include_directories(probe_verify_attn PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                           ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_verify_attn PRIVATE b70_l0 b70_model pthread)
b70_target_kernel_dir(probe_verify_attn)
get_property(PVD_SRC_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels PROPERTY BUILDSYSTEM_TARGETS)
get_property(PVD_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_verify_attn pvd_kernels ${PVD_SRC_KERNELS} ${PVD_PF_KERNELS})

# --- probe_vattn_ab: open error (docs/07-open-questions.md, "Recently answered"), attn_verify_dpas against v2 on a real
# DFlash run - every verify twice (DPAS, then v2), the flagged iterations replayed layer by layer on v2's inputs
# (CaptureOptions::attn_dump) against fp64. `pvab_<arm>` are attn_verify_dpas.cl at the production bf16 lever line, M = 8,
# built differently for the compiler / precision A/B (build-time only; no production binary binds them):
#   P0_G256  P in bf16 alone (PSPLIT=0, the kernel before 2026-11-04), the production command line
#   P0_G128  the same without -cl-intel-256-GRF-per-thread (no spill)
#   P0_O0    the same with -cl-opt-disable
#   P0_EAGER the scalar walk (EAGER=1: same blocks, tiles, masks, P rounding and merge order, no DPAS / sub-groups)
#   P1_EAGER the scalar walk at PSPLIT=1 (the production line's P as hi + lo)
# Pass them with --bins (the production binary is always the first arm).
if(B70_MTP AND B70_VERIFY_M8 AND B70_VERIFY_DPAS)
  set(PVAB_DEFS CTRL_POS=0 CTRL_NACT=1 M=8 TGT=32 KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 KV8=0)
  add_ocloc_kernel(pvab_P0_G256 SOURCE ${PVD_CL} DEFINES ${PVAB_DEFS} PSPLIT=0 OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(pvab_P0_G128 SOURCE ${PVD_CL} DEFINES ${PVAB_DEFS} PSPLIT=0)
  add_ocloc_kernel(pvab_P0_O0 SOURCE ${PVD_CL} DEFINES ${PVAB_DEFS} PSPLIT=0
                   OPTIONS -cl-intel-256-GRF-per-thread -cl-opt-disable)
  add_ocloc_kernel(pvab_P0_EAGER SOURCE ${PVD_CL} DEFINES ${PVAB_DEFS} PSPLIT=0 EAGER=1)
  add_ocloc_kernel(pvab_P1_EAGER SOURCE ${PVD_CL} DEFINES ${PVAB_DEFS} PSPLIT=1 EAGER=1)
  set(PVAB_ARMS P0_G256 P0_G128 P0_O0 P0_EAGER P1_EAGER)
  list(TRANSFORM PVAB_ARMS PREPEND kernel_pvab_)
  add_executable(probe_vattn_ab probe_vattn_ab.cc)
  target_include_directories(probe_vattn_ab PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(probe_vattn_ab PRIVATE b70_runtime b70_dflash_runtime b70_loader b70_model b70_l0 b70_prefill_host)
  b70_target_kernel_dir(probe_vattn_ab)
  add_dependencies(probe_vattn_ab ${PVAB_ARMS} ${PVD_SRC_KERNELS} ${PVD_PF_KERNELS})
  # probe_verify_rows (dflash_gpu_test t5_test-box): an M = 8 verify row against the M = 1 plain row on the
  # same state - the plain history and the DFlash history, the verify at the rule / v2 / gemv arms.
  add_executable(probe_verify_rows probe_verify_rows.cc)
  target_include_directories(probe_verify_rows PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
  target_link_libraries(probe_verify_rows PRIVATE b70_runtime b70_dflash_runtime b70_loader b70_model b70_l0
    b70_prefill_host)
  b70_target_kernel_dir(probe_verify_rows)
  add_dependencies(probe_verify_rows ${PVD_SRC_KERNELS} ${PVD_PF_KERNELS})
endif()

# --- probe_chunk_rows: the prefill linears at a 4096-row chunk ------------------
# Production kernels only (pf_int8 / pf_dequant_slab /
# pf_gemm), M = 4096 against 2 x 2048; no production file is touched.
add_executable(probe_chunk_rows probe_chunk_rows.cc)
target_include_directories(probe_chunk_rows PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_chunk_rows PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_chunk_rows)
get_property(PCR_PF_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_chunk_rows ${PCR_PF_KERNELS})

# --- probe_small_chunk: the prefill linears at short chunks ------------------------
# The production walk (pf_int8) at M = 16 .. 256 itemised (requant / GEMM), against the split GEMM
# (pf_gemm_i8_part + pf_gemm_i8_fold, bit-checked) and gemm_sm where built.
add_executable(probe_small_chunk probe_small_chunk.cc)
target_include_directories(probe_small_chunk PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_small_chunk PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_small_chunk)
add_dependencies(probe_small_chunk ${PCR_PF_KERNELS} ${ALL_KERNELS})

# --- probe_int8_short: l0-int8's MLP at short chunks, the h8 walk against the bf16 walk ------------
add_executable(probe_int8_short probe_int8_short.cc)
target_include_directories(probe_int8_short PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_int8_short PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_int8_short)
add_dependencies(probe_int8_short ${PCR_PF_KERNELS})

# --- probe_int8_kl: an int8 prompt pass's top-1 agreement and KL against the bf16 pass at long depth ------
add_executable(probe_int8_kl probe_int8_kl.cc)
target_include_directories(probe_int8_kl PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_int8_kl PRIVATE b70_prefill_host b70_runtime b70_loader b70_model b70_l0 pthread)
b70_target_kernel_dir(probe_int8_kl)
add_dependencies(probe_int8_kl ${PT_KERNELS} ${PT_PF_KERNELS})
if(B70_KV8)   # the int8 pass's int8 KV and int8-score attention
  add_dependencies(probe_int8_kl kernel_pf_attn_prep_kv8 kernel_pf_flash_attn_kv8_raw kernel_pf_attn_gate_kv8
    kernel_pf_attn_prep_kv8_I8S kernel_pf_flash_attn_kv8_raw_pair_I8S)
endif()

# --- probe_fused_small: short chunks' int4 linears without the bf16 slab ------------
# pf_gemm_q4 (src/kernels/prefill/
# pf_gemm_q4.cl) against the slab walk (pf_dequant_slab + gemm_l0), bitwise, then timed interleaved.
# -DB70_PF_Q4_SWEEP=ON builds every tile it sweeps; a tile the build lacks is skipped with a line.
add_executable(probe_fused_small probe_fused_small.cc)
target_include_directories(probe_fused_small PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_fused_small PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_fused_small)
add_dependencies(probe_fused_small ${PCR_PF_KERNELS})
add_test(NAME probe_fused_small_cli_test COMMAND python3
  ${CMAKE_CURRENT_SOURCE_DIR}/test_fused_small_cli.py $<TARGET_FILE:probe_fused_small>)
set_tests_properties(probe_fused_small_cli_test PROPERTIES LABELS host TIMEOUT 30)

# --- probe_i8_tile: pf_gemm_i8's tiles at the int8 pass's dense linear shapes, words compared, timed ------
# The production pf_gemm_i8 against its 128-row work-groups (pf_gemm_i8_M128: kernels::pf_gemm_i8_wg_m's table).
set(_pit_kernels "")
# the hyper-connection up-mix's GEMM (HC8_FIN, 128-row work-groups) with every weight column prefetched
if(B70_Q4EXP)
  foreach(D 2048 2560)
    add_ocloc_kernel(pf_gemm_i8_PF_HCFIN_D${D} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_int8.cl
                     DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 HC8_FIN=${D} I8_B_PF_ALL=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND _pit_kernels kernel_pf_gemm_i8_PF_HCFIN_D${D} kernel_pf_gemm_i8_HCFIN_D${D})
  endforeach()
endif()
# the raster order over groups of G row blocks (I8_RASTER_G), at 256 and 128 rows a work-group, each epilogue (the
# production pf_gemm_i8_M128_RG8 / _SILU are src/kernels/prefill's)
foreach(G 4 8 16)
  foreach(epi "" _B16 _RES _SILU)
    set(_epi_def "")
    if(epi STREQUAL _B16)
      set(_epi_def B16_EPI=1)
    elseif(epi STREQUAL _RES)
      set(_epi_def RESID_EPI=1)
    elseif(epi STREQUAL _SILU)
      set(_epi_def SILU_EPI=1 SILU_SIG=1)
    endif()
    add_ocloc_kernel(pf_gemm_i8_RG${G}${epi} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_int8.cl
                     DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_RASTER_G=${G} ${_epi_def}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    if(NOT TARGET kernel_pf_gemm_i8_M128_RG${G}${epi})
      add_ocloc_kernel(pf_gemm_i8_M128_RG${G}${epi} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_int8.cl
                       DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_RASTER_G=${G} I8_WG_M=128 I8_B_PF_ALL=1
                               ${_epi_def}
                       OPTIONS -cl-intel-256-GRF-per-thread)
    endif()
    list(APPEND _pit_kernels kernel_pf_gemm_i8_RG${G}${epi} kernel_pf_gemm_i8_M128_RG${G}${epi})
  endforeach()
endforeach()
add_ocloc_kernel(pf_gemm_i8_SK SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_int8.cl
                 DEFINES PF_GEMM_I8=1 I8_WIDE=1 I8_RASTER=1 I8_SPLITK=1 OPTIONS -cl-intel-256-GRF-per-thread)
list(APPEND _pit_kernels kernel_pf_gemm_i8_SK kernel_pf_gemm_i8_M128_SK kernel_pf_gemm_i8_skred)
add_executable(probe_i8_tile probe_i8_tile.cc)
target_include_directories(probe_i8_tile PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_i8_tile PRIVATE b70_prefill_host b70_runtime b70_l0)
b70_target_kernel_dir(probe_i8_tile)
add_dependencies(probe_i8_tile kernel_pf_gemm_i8 kernel_pf_gemm_i8_B16 kernel_pf_gemm_i8_RES kernel_pf_gemm_i8_SILU
  kernel_pf_gemm_i8_M128 kernel_pf_gemm_i8_M128_B16 kernel_pf_gemm_i8_M128_RES kernel_pf_gemm_i8_M128_SILU ${_pit_kernels})

# --- probe_prefill_split: a full chunk's int4 linears on l0 and l0-int8, itemised ------
# Production kernels only (pf_dequant_slab +
# gemm_l0; pf_quant_had + pf_requant_rot + pf_gemm_i8) over the distinct-layer walk; no candidate.
add_executable(probe_prefill_split probe_prefill_split.cc)
target_include_directories(probe_prefill_split PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_prefill_split PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_prefill_split)
add_dependencies(probe_prefill_split ${PCR_PF_KERNELS})

# --- probe_fma_rate: the sustained fp32 vector fma rate (the GDN vector kernels' bound) ---
# `probe_fma_rate.cl` is a PROBE kernel: no runtime
# path binds `fma_rate`, and it computes a meaningless value.
add_ocloc_kernel(pfr_f32 SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_fma_rate.cl)
add_executable(probe_fma_rate probe_fma_rate.cc)
target_include_directories(probe_fma_rate PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_fma_rate PRIVATE b70_l0)
b70_target_kernel_dir(probe_fma_rate)
add_dependencies(probe_fma_rate kernel_pfr_f32)

# --- probe_gdn_scan_occ: the production GDN scan over the first h heads (residency) ---
# Production kernel only; no candidate.
add_executable(probe_gdn_scan_occ probe_gdn_scan_occ.cc)
target_include_directories(probe_gdn_scan_occ PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_gdn_scan_occ PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_gdn_scan_occ)
add_dependencies(probe_gdn_scan_occ kernel_pf_gdn_scan)

# --- probe_tp: the tensor-parallel probe on two cards, Qwen3.8 first -----------------
# `probe_tp.cl` is a PROBE kernel (tp_send / tp_wait / tp_ping; the protocol is tp_protocol.h's): no runtime
# path binds it. The ptp_gemv_* binaries are today's gemv.cl / gemv_i8w.cl at the PER-CARD TP shapes of
# tp_shapes.h, each with its one-card production cell's defines (src/kernels/CMakeLists.txt):
# probe-only names, no production binary changes.
add_ocloc_kernel(ptp_kernels SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_tp.cl)
set(PTP_GEMV_CL ${CMAKE_SOURCE_DIR}/src/kernels/gemv.cl)
set(PTP_TARGETS kernel_ptp_kernels)
# name-suffix K N S L extra-defines   (qkv‖z L1 S1; out_proj / o_proj 3072 x 5120 as the 6144 x 5120 S4 cell;
# q‖k‖v 7168 as the 14336 S2 cell; gate‖up as the 34816 S8 cell; down as the 17408 S4 cell)
foreach(row "5120 8192 1 1 -" "3072 5120 4 0 B" "5120 7168 2 0 B" "5120 17408 8 0 D" "8704 5120 4 0 B")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 S)
  list(GET f 3 L)
  list(GET f 4 X)
  set(defs M=1 K=${K} N=${N} S=${S} LAYOUT=${L})
  if(X STREQUAL "B")
    list(APPEND defs GEMV_BLOCK2D=8 GEMV_DEQ_SHIFT=1)
  elseif(X STREQUAL "D")
    list(APPEND defs GEMV_DEQ_SHIFT=1)
  endif()
  add_ocloc_kernel(ptp_gemv_M1_K${K}_N${N}_S${S}_L${L} SOURCE ${PTP_GEMV_CL} DEFINES ${defs})
  list(APPEND PTP_TARGETS kernel_ptp_gemv_M1_K${K}_N${N}_S${S}_L${L})
endforeach()
i8_order_defs(124160 _ptp_km)
add_ocloc_kernel(ptp_gemv_i8w_M1_K5120_N124160 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemv_i8w.cl
                 DEFINES M=1 K=5120 N=124160 ${_ptp_km})
list(APPEND PTP_TARGETS kernel_ptp_gemv_i8w_M1_K5120_N124160)
add_custom_target(ptp_kernel_set DEPENDS ${PTP_TARGETS})

add_executable(probe_tp probe_tp.cc)
target_include_directories(probe_tp PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_tp PRIVATE b70_l0 b70_model pthread)
b70_target_kernel_dir(probe_tp)
add_dependencies(probe_tp ptp_kernel_set)
# the one-card production binaries `probe_tp step` times beside the per-card ones (only these: a new tree
# builds probe_tp without the whole kernel set)
foreach(v gemv_M1_K5120_N16384_S1_L1 gemv_M1_K6144_N5120_S4_L0 gemv_M1_K5120_N14336_S2_L0
          gemv_M1_K5120_N34816_S8_L0 gemv_M1_K17408_N5120_S4_L0 gemv_i8w_M1_K5120_N248320)
  if(TARGET kernel_${v})
    add_dependencies(probe_tp kernel_${v})
  endif()
endforeach()
# `probe_gemv --pair 5120 8192 1 1 ptp_gemv_M1_K5120_N8192_S1_L1` times the tp card's qkv||z as it was
# against the engine's _KS4 build (Flash-Next's control is pgv_da2_M1_K2560_N8192_S1, above)
add_dependencies(probe_gemv kernel_ptp_gemv_M1_K5120_N8192_S1_L1)
# --- probe_tp_pf: tensor-parallel prefill's 2048-row crossing ----------------------------
# `probe_tp_pf.cl` is a PROBE kernel (ptpf_copy, the
# kernel push / pull arms): no runtime path binds it. The GEMM load is the production pf_gemm_T0.
add_ocloc_kernel(ptpf_kernels SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_tp_pf.cl)
add_executable(probe_tp_pf probe_tp_pf.cc)
target_include_directories(probe_tp_pf PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_tp_pf PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_tp_pf)
add_dependencies(probe_tp_pf kernel_ptpf_kernels kernel_pf_gemm_T0)
# --- probe_reset: what Engine::reset()'s persistent fills cost at max_len small vs auto (branch cheap-reset) ---
add_executable(probe_reset probe_reset.cc)
target_include_directories(probe_reset PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_reset PRIVATE b70_runtime b70_model b70_l0)

# --- probe_kv8_decode: plain decode attention at depth, production pairs beside the int8 reader's ablations ---
# kv8_abl_<tag>_M<M>: tools/probe/kv8_decode_ablate.cl (today's reader with one part of the work dropped), timing only.
set(PKD_TARGETS)
if(B70_KV8)
  foreach(_abl "full;" "nok;ABL_K=1" "nov;ABL_V=1" "nokv;ABL_K=1;ABL_V=1" "nosc;ABL_SCALE=1"
               "nodot;ABL_DOT=1" "nosoft;ABL_SOFT=1" "nokvsc;ABL_K=1;ABL_V=1;ABL_SCALE=1")
    list(GET _abl 0 _tag)
    list(REMOVE_AT _abl 0)
    foreach(MM 1 4)
      add_ocloc_kernel(kv8_abl_${_tag}_M${MM} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/kv8_decode_ablate.cl
                       DEFINES CTRL_POS=0 CTRL_NACT=1 KV8_DEC=1 M=${MM} TGT=32 ${_abl})
      list(APPEND PKD_TARGETS kernel_kv8_abl_${_tag}_M${MM})
    endforeach()
  endforeach()
endif()
# vdpas_abl_<tag>_M<M>[_KV8]: tools/probe/verify_dpas_ablate.cl (main 865da900's attn_verify_dpas with one part of
# the work dropped, the production levers and 256 GRF), timed against the production pair by probe_kv8_decode.
if(B70_VERIFY_DPAS AND B70_MTP)
  foreach(_abl "full;" "nok;ABL_K=1" "nokcvt;ABL_KCVT=1" "nov;ABL_V=1" "novcvt;ABL_VCVT=1" "nosc;ABL_SCALE=1"
               "noloads;ABL_K=1;ABL_V=1;ABL_SCALE=1" "noqk;ABL_QK=1" "nosoft;ABL_SOFT=1" "nopv;ABL_PV=1")
    list(GET _abl 0 _tag)
    list(REMOVE_AT _abl 0)
    foreach(MM 2 4)
      foreach(_kv 0 1)
        if(_kv)
          set(_sfx _KV8)
        else()
          set(_sfx "")
        endif()
        if(NOT _kv AND (_tag STREQUAL "nokcvt" OR _tag STREQUAL "novcvt" OR _tag STREQUAL "nosc"))
          continue()
        endif()
        add_ocloc_kernel(vdpas_abl_${_tag}_M${MM}${_sfx} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/verify_dpas_ablate.cl
                         DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=32 KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1
                                 PSPLIT=1 KV8=${_kv} ${_abl}
                         OPTIONS -cl-intel-256-GRF-per-thread)
        list(APPEND PKD_TARGETS kernel_vdpas_abl_${_tag}_M${MM}${_sfx})
      endforeach()
    endforeach()
  endforeach()
endif()
# vdpas_vad_<tag>_M<M>[_KV8], tools/probe/verify_dpas_ablate.cl (today's attn_verify_dpas) at
# the production lever line of each row count - 4 rows the PAIR line (PVX 2), 8 rows the plain KS 4 line, 16 rows the
# KS 1 line - unablated (`full`, bitwise production) and with one part removed; the bound arms (16 rows: ABL_SDUP +
# ABL_VONE; 8 rows: ABL_VONE), the 16-row `sdup` / `vone` halves and `noloads` (the repeats of a 32 / 64-row chunk
# with no reads), `shalf` / `bhalf16` (each sub-group computes only its own key atom of S: option B's halved score
# chain, alone and with ABL_VONE); int8 at 4 and 8 rows with the two widening removals. Timed by probe_kv8_decode.
if(B70_VERIFY_DPAS AND B70_MTP AND B70_VERIFY_M8 AND B70_KV8)
  set(_vad_lv_4 KT=32 PACK_H=0 KS=4 DSPLIT=128 QSPLIT=1 PSPLIT=1 PAIR=1 PVX=2)
  set(_vad_lv_8 KT=32 PACK_H=0 KS=4 DSPLIT=256 QSPLIT=1 PSPLIT=1)
  set(_vad_lv_16 KT=32 PACK_H=0 KS=1 DSPLIT=128 QSPLIT=1 PSPLIT=1)
  foreach(_abl "full;" "nok;ABL_K=1" "nov;ABL_V=1" "noqk;ABL_QK=1" "nosoft;ABL_SOFT=1" "nopv;ABL_PV=1"
               "noout;ABL_OUT=1" "nokcvt;ABL_KCVT=1" "novcvt;ABL_VCVT=1" "bound8;ABL_VONE=1"
               "bound16;ABL_SDUP=1;ABL_VONE=1" "sdup;ABL_SDUP=1" "vone;ABL_VONE=1" "noloads;ABL_K=1;ABL_V=1"
               "shalf;ABL_SHALF=1" "bhalf16;ABL_SHALF=1;ABL_VONE=1")
    list(GET _abl 0 _tag)
    list(REMOVE_AT _abl 0)
    foreach(MM 4 8 16)
      foreach(_kv 0 1)
        set(_sfx "")
        if(_kv)
          set(_sfx _KV8)
        endif()
        # which (tag, rows, KV form) the session times
        if(_tag MATCHES "^(nokcvt|novcvt)$" AND (NOT _kv OR MM EQUAL 16))
          continue()
        endif()
        if(_kv AND (MM EQUAL 16 OR _tag MATCHES "^(bound8|bound16|sdup|vone|noloads|shalf|bhalf16)$"))
          continue()
        endif()
        if((_tag STREQUAL "bound8" AND NOT MM EQUAL 8) OR
           (_tag MATCHES "^(bound16|sdup|vone|noloads|shalf|bhalf16)$" AND NOT MM EQUAL 16))
          continue()
        endif()
        add_ocloc_kernel(vdpas_vad_${_tag}_M${MM}${_sfx} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/verify_dpas_ablate.cl
                         DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=32 ${_vad_lv_${MM}} KV8=${_kv} ${_abl}
                         OPTIONS -cl-intel-256-GRF-per-thread)
        list(APPEND PKD_TARGETS kernel_vdpas_vad_${_tag}_M${MM}${_sfx})
      endforeach()
    endforeach()
  endforeach()
endif()
add_executable(probe_kv8_decode probe_kv8_decode.cc)
target_include_directories(probe_kv8_decode PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_kv8_decode PRIVATE b70_l0)
b70_target_kernel_dir(probe_kv8_decode)
foreach(v attn_v2_M1_T32 attn_v2_M4_T32 attn_v2_M1_T32_KV8 attn_v2_M4_T32_KV8 attn_v2_M2_T32 attn_v2_M2_T32_KV8
          attn_v2_M3_T32 attn_v2_M3_T32_KV8 attn_verify_dpas_M2_T32 attn_verify_dpas_M3_T32 attn_verify_dpas_M4_T32
          attn_verify_dpas_M2_T32_KV8 attn_verify_dpas_M3_T32_KV8 attn_verify_dpas_M4_T32_KV8
          attn_v2_M8_T32 attn_v2_M8_T32_KV8 attn_v2_M16_T32 attn_verify_dpas_M8_T32 attn_verify_dpas_M8_T32_KV8
          attn_verify_dpas_M16_T32)
  if(TARGET kernel_${v})
    list(APPEND PKD_TARGETS kernel_${v})
  endif()
endforeach()
if(PKD_TARGETS)
  add_dependencies(probe_kv8_decode ${PKD_TARGETS})
endif()

# --- probe_moe_prefill: the fused int4 grouped GEMM arms and the ---------
# multi-work-group sort on real routes. `probe_moe_prefill.cl`
# is a PROBE kernel: no runtime path binds `pmp_gemm`; the control runs the production binaries. PMP_ARMS is
# "FORM NA NB WGM WGN CVT XSG OPT", the same list in the same order as kArms in probe_moe_prefill.cc; each arm is built
# at Flash-Next's gate||up (SiLU epilogue) and down shapes, FORM 3 also with EPI 2 (the fp32 check).
if(B70_Q4EXP)
  set(PMP_CL ${CMAKE_CURRENT_SOURCE_DIR}/probe_moe_prefill.cl)
  set(PMP_ARMS "1 4 4 1 4 0 0 0" "1 4 4 1 4 2 0 0" "1 4 4 1 4 2 0 1" "2 4 4 4 4 2 0 0" "2 4 4 4 4 2 0 1"
               "2 4 4 4 4 2 0 2" "2 4 4 4 4 2 0 3" "2 4 4 8 4 2 0 3" "2 4 4 2 4 2 0 3" "3 4 4 1 4 0 0 0"
               "3 4 4 1 4 0 0 1" "3 4 2 4 8 0 0 0" "3 4 2 4 8 0 0 1" "3 4 4 1 4 0 1 1" "3 4 2 4 8 0 1 1"
               "1 4 4 1 4 9 0 1" "1 4 4 1 4 2 0 5" "2 4 4 4 4 9 0 3" "2 4 4 4 4 2 0 7"
               "1 8 2 1 8 2 0 1" "1 8 2 2 8 2 0 1" "2 8 2 2 8 2 0 3" "1 8 2 1 8 9 0 1"
               "1 4 4 1 4 3 0 1" "1 8 2 1 8 3 0 1" "2 4 4 4 4 3 0 3"
               "1 4 2 1 8 4 0 1" "1 4 4 1 4 4 0 1" "1 8 2 1 8 2 0 9"
               "1 4 2 1 8 2 0 49" "1 4 2 1 8 9 0 49" "1 4 2 1 8 2 0 53"
               "1 4 2 1 8 2 0 17" "1 4 2 1 8 9 0 17" "1 4 2 1 8 2 0 21")
  set(PMP_SHAPES "2560 1280 1" "640 2560 0")
  set(PMP_TARGETS "")
  foreach(arm ${PMP_ARMS})
    separate_arguments(a UNIX_COMMAND "${arm}")
    list(GET a 0 F)
    list(GET a 1 NA)
    list(GET a 2 NB)
    list(GET a 3 WM)
    list(GET a 4 WN)
    list(GET a 5 CV)
    list(GET a 6 XS)
    list(GET a 7 OP)
    foreach(shape ${PMP_SHAPES})
      separate_arguments(s UNIX_COMMAND "${shape}")
      list(GET s 0 K)
      list(GET s 1 N)
      list(GET s 2 EP)
      set(_epis ${EP})
      if(F EQUAL 3 OR CV EQUAL 4)
        list(APPEND _epis 2)
      endif()
      math(EXPR _g128 "${OP} & 32")
      set(_grf -cl-intel-256-GRF-per-thread)
      if(_g128)
        set(_grf "")
      endif()
      foreach(E ${_epis})
        set(_n pmp_F${F}_A${NA}B${NB}M${WM}N${WN}_C${CV}X${XS}O${OP}_K${K}_N${N}_E${E})
        add_ocloc_kernel(${_n} SOURCE ${PMP_CL}
                         DEFINES K=${K} N=${N} FORM=${F} NA=${NA} NB=${NB} WGM=${WM} WGN=${WN} CVT=${CV}
                                 XSG=${XS} OPT=${OP} EPI=${E}
                         OPTIONS ${_grf})
        list(APPEND PMP_TARGETS kernel_${_n})
      endforeach()
    endforeach()
  endforeach()
  add_executable(probe_moe_prefill probe_moe_prefill.cc)
  target_include_directories(probe_moe_prefill PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests
                             ${CMAKE_SOURCE_DIR}/tests/kernels)
  target_link_libraries(probe_moe_prefill PRIVATE b70_prefill_host b70_l0)
  b70_target_kernel_dir(probe_moe_prefill)
  add_dependencies(probe_moe_prefill ${PMP_TARGETS} ${PCR_PF_KERNELS} ${ALL_KERNELS})
endif()

# --- probe_fn_tp_moe: Flash-Next's tp card expert GEMMs (gate||up 2560 x 640 _SHX, down 320 x 2560) on real
# routes, the production binaries against pf_moe_q4gemm.cl at other work-group shapes. PFT_ARMS is "tag gate||up WGN,
# down WGN" - the same tags as kArms in probe_fn_tp_moe.cc; every arm keeps the production register plan.
if(B70_Q4EXP AND B70_TP)
  set(PFT_E1 NODB=1 PF_W=2 PF_A=1 AK16=1)
  set(PFT_ARMS "w2 2 4" "w5 5 10" "w10 10 16")
  set(PFT_TARGETS "")
  foreach(arm ${PFT_ARMS})
    separate_arguments(a UNIX_COMMAND "${arm}")
    list(POP_FRONT a tag gwn dwn)
    set(_e1 ${PFT_E1})
    add_ocloc_kernel(pft_${tag}_GU SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_moe_q4gemm.cl
                     DEFINES K=2560 N=640 EXPERTS=512 SILU_EPI=1 SILU_SIG=1 Q4_EXPERT_TABLE=0 SH_X=1 WGN=${gwn} ${_e1}
                             ${a}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    add_ocloc_kernel(pft_${tag}_DN SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_moe_q4gemm.cl
                     DEFINES K=320 N=2560 EXPERTS=512 Q4_EXPERT_TABLE=0 WGN=${dwn} ${_e1} ${a}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PFT_TARGETS kernel_pft_${tag}_GU kernel_pft_${tag}_DN)
  endforeach()
  add_executable(probe_fn_tp_moe probe_fn_tp_moe.cc)
  target_include_directories(probe_fn_tp_moe PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_fn_tp_moe PRIVATE b70_prefill_host b70_l0)
  b70_target_kernel_dir(probe_fn_tp_moe)
  add_dependencies(probe_fn_tp_moe ${PFT_TARGETS} kernel_pf_gemm_T0_SILU kernel_pf_moe_sort_mw_E512_T10 kernel_pf_moe_q4gemm_K2560_N640_SILU_SHX
                   kernel_pf_moe_q4gemm_K320_N2560)
endif()

# --- probe_gdn_intra: the GDN intra-chunk stages on real inputs ---------
# Control: today's pf_gdn_wy entries; D-a: pf_gdn_intra (src/kernels/prefill/pf_gdn_intra.cl), and its
# INTRA_DBG build (A and T written out for the per-stage error). 
add_executable(probe_gdn_intra probe_gdn_intra.cc)
target_include_directories(probe_gdn_intra PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_gdn_intra PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_gdn_intra)
# Qwen3.8's 16 / 48 heads (a dump of the one-card walk)
add_ocloc_kernel(pf_gdn_intra_dbg SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_gdn_intra.cl DEFINES INTRA_DBG=1)
add_dependencies(probe_gdn_intra kernel_pf_gdn_intra_dbg kernel_pf_gdn_intra kernel_pf_gdn_wy kernel_pf_gdn_scan)
# Qwen3.8-Flash-Next's tensor-parallel card at 8 / 24 heads (--synth 8,24,C; its one card is the 16 / 48 above)
if(B70_Q4EXP AND B70_TP)
  add_ocloc_kernel(pf_gdn_intra_dbg_GK8V24 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_gdn_intra.cl
                   DEFINES INTRA_DBG=1 GDN_K_HEADS=8 GDN_V_HEADS=24)
  add_dependencies(probe_gdn_intra kernel_pf_gdn_intra_dbg_GK8V24 kernel_pf_gdn_intra_GK8V24 kernel_pf_gdn_wy_GK8V24
                   kernel_pf_gdn_scan_GK8V24)
endif()

# --- probe_gdn_arms: Qwen3.8's GDN scan / W-U / gated head against candidate builds of the same entries, bitwise ---
add_executable(probe_gdn_arms probe_gdn_arms.cc)
target_include_directories(probe_gdn_arms PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_gdn_arms PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_gdn_arms)
add_dependencies(probe_gdn_arms kernel_pf_gdn_scan kernel_pf_gdn_scan_OB kernel_pf_gdn_wy kernel_pf_gated_head
                 kernel_pf_gated_head_OB kernel_pf_gdn_wy_WB)

# --- probe_qwen_pf_gemm: Qwen3.8's bf16 slab walk at a full chunk, candidate arms -----------------------
# Arms built from the production sources with one extra
# define each: pf_gemm.cl RASTER=1 (the work-group order N-fastest) and pf_dequant_slab.cl BLOCK_STORE=1 (2D
# block stores). Checked bitwise against the production binaries, then timed interleaved.
set(_qpg_targets)
# GEMM arm R1: RASTER=1. (Round 2's PF_DIST 1/3/4 and NO_BARRIER arms were removed with their defines after
# missing their gate; the record has their numbers.)
foreach(V "T0;TRANSB=0" "T0_SILU;TRANSB=0;SILU_EPI=1")
  list(GET V 0 TAG)
  list(SUBLIST V 1 -1 DEFS)
  foreach(A "R1;RASTER=1")
    list(GET A 0 ARM)
    list(GET A 1 ADEF)
    add_ocloc_kernel(qpg_gemm_${TAG}_${ARM} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_gemm.cl
                     DEFINES ${DEFS} ${ADEF} OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND _qpg_targets kernel_qpg_gemm_${TAG}_${ARM})
  endforeach()
endforeach()
foreach(row "5120 16384 1" "6144 5120 0" "5120 34816 0" "17408 5120 0" "5120 14336 0")
  separate_arguments(f UNIX_COMMAND "${row}")
  list(GET f 0 K)
  list(GET f 1 N)
  list(GET f 2 L)
  add_ocloc_kernel(qpg_dqbs_K${K}_N${N}_L${L} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_dequant_slab.cl
                   DEFINES K=${K} N=${N} LAYOUT=${L} BLOCK_STORE=1)
  list(APPEND _qpg_targets kernel_qpg_dqbs_K${K}_N${N}_L${L})
endforeach()
add_executable(probe_qwen_pf_gemm probe_qwen_pf_gemm.cc)
target_include_directories(probe_qwen_pf_gemm PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_qwen_pf_gemm PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model)
b70_target_kernel_dir(probe_qwen_pf_gemm)
add_dependencies(probe_qwen_pf_gemm ${PCR_PF_KERNELS} ${_qpg_targets})
# --- probe_gdn_slots: the GDN step's excess at 8 rows split into the row chain and the
# per-row snapshots. probe_gdn_plain_M8 is the shipped gdn_step.cl without SPEC_SLOTS at M = 8 (gdn_step's
# Qwen3.8 defines, src/kernels/CMakeLists.txt): no runtime path binds it.
add_ocloc_kernel(probe_gdn_plain_M8 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gdn_step.cl
                 DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 NEGA_OFF=40960 DTBIAS_OFF=41008 M=8)
# the 16-row verify: the same at M = 16 over a 32-deep conv ring (RING is overridable for these two
# probe builds only) - probe_gdn_plain_M16 (the chain, the state written once) and probe_gdn_slots_M16_N16 (16
# snapshot slots, the NORMS_BATCHED build the M >= 2 slots lists bind).
add_ocloc_kernel(probe_gdn_plain_M16 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gdn_step.cl
                 DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 NEGA_OFF=40960 DTBIAS_OFF=41008 M=16
                         RING=32)
add_ocloc_kernel(probe_gdn_slots_M16_N16 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gdn_step.cl
                 DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 NEGA_OFF=40960 DTBIAS_OFF=41008 M=16
                         RING=32 SPEC_SLOTS=1 CTRL_LIVE=19 SPEC_SLOT_STRIDE=37748736 N_SLOTS=16)
add_executable(probe_gdn_slots probe_gdn_slots.cc)
target_include_directories(probe_gdn_slots PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_gdn_slots PRIVATE b70_l0)
b70_target_kernel_dir(probe_gdn_slots)
add_dependencies(probe_gdn_slots kernel_probe_gdn_plain_M8 kernel_gdn_step_slots_M1_N8 kernel_gdn_step_slots_M8_N8
                 kernel_probe_gdn_plain_M16 kernel_probe_gdn_slots_M16_N16)

# --- probe_pf_attn_long: the full-chunk prefill attention deep in the cache, today's binary against PAIR ---------
# `pfal_H<hpw>` is src/kernels/prefill/pf_flash_attn.cl's PAIR form (two sub-groups share 16 rows of a head) at
# HPW q-heads a work-group. No production binary binds these.
set(PFAL_TARGETS "")
foreach(H 1 2 3 6)
  add_ocloc_kernel(pfal_H${H} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_attn.cl
                   DEFINES KT=64 RPW=16 HPW=${H} QREG=0 EXP2=1 PAIR=1 OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND PFAL_TARGETS kernel_pfal_H${H})
endforeach()
# `pfal_kv8_H<hpw>` (--kv8): src/kernels/kv8.cl's KV8_PAIR form over the widened int8 rows at HPW q-heads a work-group.
if(B70_KV8)
  foreach(H 1 2 3 6)
    add_ocloc_kernel(pfal_kv8_H${H} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/kv8.cl
                     DEFINES KV8_FLASH=1 KV8_RAW=1 KT=64 RPW=16 HPW=${H} QREG=0 EXP2=1 KV8_PAIR=1
                     OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PFAL_TARGETS kernel_pfal_kv8_H${H})
  endforeach()
endif()
# Qwen3.8's heads. `pfaw*`: the WIDE form (src/kernels/prefill/pf_flash_wide.h: 32 rows of a
# head over four sub-groups), `pfaw_H<hpw>` with the score product a tile ahead (WIDE_AHEAD 1), `pfaw0_H1` one tile at
# a time, `pfawq1_H1` with one 32-row Q read a dim atom (the spill fallback). `pfas_*`: the same and today's PAIR at
# FA_SKELETON 1 (softmax arithmetic stubbed; timed, not compared). `pfaq_pair_H2`: PAIR with Q's first 8 dim atoms
# read from SLM (PAIR_QSLM 4: is SLM a second read port?). No production binary binds any of these.
set(PFAW_COMMON KT=64 QREG=0 EXP2=1)
set(PFAW_HDR DEPENDS ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_wide.h)
foreach(SK "" "s")
  set(_pre pfaw)
  set(_def "")
  if(SK STREQUAL "s")
    set(_pre pfas_wide)
    set(_def FA_SKELETON=1)
  endif()
  foreach(H 1 2)
    add_ocloc_kernel(${_pre}_H${H} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_attn.cl ${PFAW_HDR}
                     DEFINES ${PFAW_COMMON} RPW=32 HPW=${H} WIDE=1 WIDE_AHEAD=1 ${_def}
                     OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PFAL_TARGETS kernel_${_pre}_H${H})
  endforeach()
  add_ocloc_kernel(${_pre}0_H1 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_attn.cl ${PFAW_HDR}
                   DEFINES ${PFAW_COMMON} RPW=32 HPW=1 WIDE=1 WIDE_AHEAD=0 ${_def}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_ocloc_kernel(${_pre}q1_H1 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_attn.cl ${PFAW_HDR}
                   DEFINES ${PFAW_COMMON} RPW=32 HPW=1 WIDE=1 WIDE_AHEAD=1 WIDE_Q1=1 ${_def}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  list(APPEND PFAL_TARGETS kernel_${_pre}0_H1 kernel_${_pre}q1_H1)
endforeach()
add_ocloc_kernel(pfas_pair_H2 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_attn.cl
                 DEFINES ${PFAW_COMMON} RPW=16 HPW=2 PAIR=1 FA_SKELETON=1 OPTIONS -cl-intel-256-GRF-per-thread)
add_ocloc_kernel(pfaq_pair_H2 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_flash_attn.cl
                 DEFINES ${PFAW_COMMON} RPW=16 HPW=2 PAIR=1 PAIR_QSLM=4 OPTIONS -cl-intel-256-GRF-per-thread)
list(APPEND PFAL_TARGETS kernel_pfas_pair_H2 kernel_pfaq_pair_H2)
add_executable(probe_pf_attn_long probe_pf_attn_long.cc)
target_include_directories(probe_pf_attn_long PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_pf_attn_long PRIVATE b70_prefill_host b70_runtime b70_loader b70_l0 b70_model pthread)
b70_target_kernel_dir(probe_pf_attn_long)
get_property(PFAL_KERNELS DIRECTORY ${CMAKE_SOURCE_DIR}/src/kernels/prefill PROPERTY BUILDSYSTEM_TARGETS)
add_dependencies(probe_pf_attn_long ${PFAL_TARGETS} ${PFAL_KERNELS})

# one host-RAM expert on the CPU, cold in RAM (src/cpu). No GPU.
add_executable(cpu_expert_bench cpu_expert_bench.cc)
target_include_directories(cpu_expert_bench PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(cpu_expert_bench PRIVATE b70_cpu)

# the GPU -> CPU -> GPU hand-off of one MoE layer, per layer (cards: card 0 only, via tools/gpu_lock.sh).
add_executable(probe_cpu_roundtrip probe_cpu_roundtrip.cc)
target_include_directories(probe_cpu_roundtrip PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_cpu_roundtrip PRIVATE b70_cpu b70_l0)
b70_target_kernel_dir(probe_cpu_roundtrip)
add_dependencies(probe_cpu_roundtrip kernel_rt_probe)

# Inkling: the NVFP4 expert GEMMs at the 4k chunk's shape, today's bf16 form against int8 DPAS forms
# (ARM 1 exact per-16 block scales, 2 the refused per-32 fold, 3 the int8 core alone).
set(PIW_TARGETS)
foreach(kk 2304 1152)
  foreach(arm 1 2 3)
    add_ocloc_kernel(probe_ink_w4a8_K${kk}_A${arm} SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_ink_w4a8.cl
                     DEFINES K=${kk} N=2304 ARM=${arm} OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PIW_TARGETS kernel_probe_ink_w4a8_K${kk}_A${arm})
  endforeach()
endforeach()
add_executable(probe_ink_w4a8 probe_ink_w4a8.cc)
target_include_directories(probe_ink_w4a8 PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_w4a8 PRIVATE b70_l0)
b70_target_kernel_dir(probe_ink_w4a8)
add_dependencies(probe_ink_w4a8 ${PIW_TARGETS} kernel_pf_moe_q4gemm_K2304_N2304_BF16_INK_NVFP4
                 kernel_pf_moe_q4gemm_K1152_N2304_BF16_INK_NVFP4)

# --- probe_ink_replay: Inkling one card, a replayed decode list's time outside its kernels (host, launches).
add_executable(probe_ink_replay probe_ink_replay.cc)
target_include_directories(probe_ink_replay PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_replay PRIVATE b70_inkling2_runtime)
add_dependencies(probe_ink_replay kernel_noop)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(probe_ink_replay kernel_${name})
endforeach()

# --- probe_ink_attn_depth: Inkling's full-visit decode / verify attention at depth (one card): the
# production kol_attn pairs beside builds of the same source at more key blocks (TGT 64 / 128).
add_executable(probe_ink_attn_depth probe_ink_attn_depth.cc)
target_include_directories(probe_ink_attn_depth PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_attn_depth PRIVATE b70_l0)
b70_target_kernel_dir(probe_ink_attn_depth)
set(PIAD_TARGETS)
foreach(MM 1 8)
  foreach(_v "T64|64|" "T128|128|")
    string(REPLACE "|" ";" _v "${_v}")
    list(GET _v 0 _tag)
    list(GET _v 1 _t)
    list(GET _v 2 _extra)
    foreach(_kv "" "_KV8")
      set(_kvdef "")
      if(_kv)
        set(_kvdef KV8=1)
      endif()
      set(_n kol_attn_M${MM}_${_tag}_Q24KV8_REL16E1024_SINK_GATE_F${_kv})
      add_ocloc_kernel(${_n} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/kolibri/kol_attn.cl
                       DEFINES CTRL_POS=0 CTRL_NACT=1 M=${MM} TGT=${_t} Q_HEADS=24 KV_HEADS=8 WINDOW=0 RING=0
                               REL_BIAS=1024 REL_DIM=16 SINK_TOK=1 SINK_PITCH=64 GATE=1 ${_kvdef} ${_extra})
      list(APPEND PIAD_TARGETS kernel_${_n})
    endforeach()
  endforeach()
endforeach()
foreach(name IN LISTS B70_INKLING_KERNELS)
  if(name MATCHES "^kol_attn_M[18]_T32_.*_F(_KV8)?$")
    list(APPEND PIAD_TARGETS kernel_${name})
  endif()
endforeach()
add_dependencies(probe_ink_attn_depth ${PIAD_TARGETS})
foreach(name IN LISTS B70_INKLING_PREFILL_KERNELS)
  if(name MATCHES "^kol_pf_flash_attn_.*_F(_KV8|_KV8_I8S)?_PAIR$")
    add_dependencies(probe_ink_attn_depth kernel_${name})
  endif()
endforeach()
# a row step's attention (rows<R>x<N>): kol_attn's row form at 2 / 4 / 8 / 16 rows (one fma chain a head and row: a
# row's one-request bits) beside the DPAS row forms and a request's own paged builds at 2 / 3 / 4 / 8 rows, one card's
# heads and a tp card's half.
foreach(name IN LISTS B70_INKLING_KERNELS)
  if(name MATCHES "^kol_attn_M(2|3|4|8|16)_T32_Q(24KV8|12KV4)_.*_ROWS$" OR
     name MATCHES "^kol_attn_M(2|3|4|8)_T32_Q(24KV8|12KV4)_.*_PAGED$")
    add_dependencies(probe_ink_attn_depth kernel_${name})
  endif()
endforeach()
foreach(name IN LISTS B70_INKLING_KERNELS)
  if(name MATCHES "^kol_pf_flash_attn_Q24KV8_.*_PAIR_ROWS$")
    add_dependencies(probe_ink_attn_depth kernel_${name})
  endif()
endforeach()
# Inkling: the bf16 full PAIR form's K / V operand reads - ROW the rows a lane (before PAIR_K2D / PAIR_V2D,
# kol_pf_attn.cl), K2D / V2D each 2D read alone; the production build has both.
foreach(_v "ROW|PAIR_K2D=0" "K2D|PAIR_K2D=1" "V2D|PAIR_V2D=1")
  string(REPLACE "|" ";" _v "${_v}")
  list(GET _v 0 _tag)
  list(SUBLIST _v 1 -1 _defs)
  set(_n kol_pf_flash_attn_Q24KV8_REL16_SINK_GATE_F_PAIR_${_tag})
  add_ocloc_kernel(${_n} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/kolibri/kol_pf_attn.cl
                   DEFINES KT=64 RPW=16 HPW=3 Q_HEADS=24 KV_HEADS=8 EXP2=0 EAGER=0 WINDOW=0 RING=0 INK_PREFILL=1 PAIR=1
                           ${_defs}
                   OPTIONS -cl-intel-256-GRF-per-thread)
  add_dependencies(probe_ink_attn_depth kernel_${_n})
endforeach()

# --- probe_ink_forms: Inkling's hot decode kernels at 1 / 8 / 16 rows, one card and a tp card (the fused q / k / v /
# gate / relative projection, o_proj, the routed experts of both formats, the window and full attention), each
# production build beside two builds of its own command line with one option more: <name>_g256
# (-cl-intel-256-GRF-per-thread) and <name>_nosched (IGC's pre-RA scheduler off, -cl-intel-no-prera-scheduling, read
# from -internal_options alone). Same source and defines: the probe holds every output to the production build's bits
# and times the three.
add_executable(probe_ink_forms probe_ink_forms.cc)
target_include_directories(probe_ink_forms PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_forms PRIVATE b70_l0)
b70_target_kernel_dir(probe_ink_forms)
set(_pif_names)
foreach(_card "3072;N3072_QKV1024;Q24KV8;I1152" "1536;N1536_QKV512;Q12KV4;I576")   # one card, a tp card
  list(GET _card 0 _qn)
  list(GET _card 1 _qkv)
  list(GET _card 2 _heads)
  list(GET _card 3 _inter)
  foreach(MM 1 8 16)
    list(APPEND _pif_names gemm_sm_i8w_M${MM}_K2304_${_qkv}_FULL)   # gemm_sm at every row count, both card forms
    if(MM EQUAL 1 AND _qn EQUAL 3072)
      list(APPEND _pif_names gemm_sm_i8w_M1_K3072_N2304_wg_INKPOST)
    else()
      list(APPEND _pif_names gemm_sm_i8w_M${MM}_K${_qn}_N2304_wg)
    endif()
    foreach(_fmt NVFP4 MXFP8)
      set(_moe kol_moe_M${MM}_E128_T8_D2304_${_inter}_CAP_${_fmt})
      if(MM EQUAL 16 AND _qn EQUAL 3072)   # one card's 16 rows: the row step's build alone
        list(APPEND _pif_names ${_moe}_ROWS)
      else()
        list(APPEND _pif_names ${_moe})
      endif()
      if(MM EQUAL 1 AND _qn EQUAL 3072)
        list(APPEND _pif_names ${_moe}_POST)
      endif()
    endforeach()
    if(NOT MM EQUAL 16)   # a 16-row step's attention is the prompt flash's row form
      foreach(_tag W1024_R4096 F F_KV8)
        set(_attn kol_attn_M${MM}_T32_${_heads}_REL16E1024_SINK_GATE_${_tag})
        list(APPEND _pif_names ${_attn})
        if(MM EQUAL 8)
          list(APPEND _pif_names ${_attn}_RS2)
        endif()
      endforeach()
    endif()
  endforeach()
endforeach()
foreach(_n IN LISTS _pif_names)
  get_property(_a GLOBAL PROPERTY B70_OCLOC_ARGS_${_n})
  if(NOT _a)
    message(FATAL_ERROR "probe_ink_forms: no add_ocloc_kernel line builds ${_n}")
  endif()
  cmake_parse_arguments(_t "" "SOURCE" "DEFINES;DEPENDS;OPTIONS;INTERNAL_OPTIONS" ${_a})
  add_ocloc_kernel(${_n}_g256 SOURCE ${_t_SOURCE} DEFINES ${_t_DEFINES} DEPENDS ${_t_DEPENDS}
                   OPTIONS ${_t_OPTIONS} -cl-intel-256-GRF-per-thread INTERNAL_OPTIONS ${_t_INTERNAL_OPTIONS})
  add_ocloc_kernel(${_n}_nosched SOURCE ${_t_SOURCE} DEFINES ${_t_DEFINES} DEPENDS ${_t_DEPENDS}
                   OPTIONS ${_t_OPTIONS} INTERNAL_OPTIONS ${_t_INTERNAL_OPTIONS} -cl-intel-no-prera-scheduling)
  add_dependencies(probe_ink_forms kernel_${_n} kernel_${_n}_g256 kernel_${_n}_nosched)
endforeach()

# --- probe_ink_draft_attn: the Inkling drafter's full-layer attention at depth, scalar part against DPAS.
add_executable(probe_ink_draft_attn probe_ink_draft_attn.cc)
target_include_directories(probe_ink_draft_attn PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_draft_attn PRIVATE b70_l0)
b70_target_kernel_dir(probe_ink_draft_attn)
add_dependencies(probe_ink_draft_attn kernel_df_attn_M8_Q24KV8_D128_FULL kernel_df_attn_M8_Q24KV8_D128_FULL_dpas)
# Other partition counts a kv head (the production binaries' 128): the DPAS part and the scalar binary (its reduce).
set(_pida_defs CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 DCTL_K=0 DCTL_PPOS=1 DCTL_PN=2 DCTL_TEMP=3
    DCTL_SEED_LO=4 DCTL_SEED_HI=5 M=8 NH=24 NKV=8 HD=128 RING=0 WIN=0 PB=128)   # src/kernels' CTRL / INKLING_DCTL
foreach(_t 32 64 256)
  add_ocloc_kernel(df_attn_M8_Q24KV8_D128_FULL_T${_t} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_attn.cl
                   DEFINES ${_pida_defs} WGA=128 FULL_TARGETS=${_t})
  add_ocloc_kernel(df_attn_M8_Q24KV8_D128_FULL_dpas_T${_t} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/dflash/df_attn_dpas.cl
                   DEFINES ${_pida_defs} FULL_TARGETS=${_t})
  add_dependencies(probe_ink_draft_attn kernel_df_attn_M8_Q24KV8_D128_FULL_T${_t}
                   kernel_df_attn_M8_Q24KV8_D128_FULL_dpas_T${_t})
endforeach()

# --- probe_d2h_check: each card's copies into host memory checked byte for byte (both cards).
add_executable(probe_d2h_check probe_d2h_check.cc)
target_include_directories(probe_d2h_check PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_d2h_check PRIVATE b70_l0)

# --- probe_event_pool_check: the host's event resets / signals checked against the process's own heap, per
# event-pool kind and list lifetime (both cards).
add_executable(probe_event_pool_check probe_event_pool_check.cc)
target_include_directories(probe_event_pool_check PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_event_pool_check PRIVATE b70_l0)

# --- probe_df2_linears: Inkling's DFlash 2 drafter's linears at the block's 8 rows - the int8 gemm_sm_i8w
# under other in-work-group K splits (WG_KSL, 2 column sub-groups x KSL) and the next k-group's tiles read ahead
# (I8_AHEAD), the packed int4 gemm_sm against gemv. pdf2_i8_M8_K<K>_N<N>_k<KSL 0: unsplit>_a<ahead>.
add_executable(probe_df2_linears probe_df2_linears.cc)
target_include_directories(probe_df2_linears PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_df2_linears PRIVATE b70_l0)
b70_target_kernel_dir(probe_df2_linears)
if(B70_DFLASH AND B70_VERIFY_M8 AND B70_MTP)
  foreach(kn "2304;6144;4 12" "4096;2304;4 8 16" "2304;13824;4 12" "6912;2304;4 12" "2304;576;4 12" "2304;256;4 12"
             "9216;2304;4 8 16" "2304;2048;4 12")
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    list(GET kn 2 _ksl)
    separate_arguments(_ksl UNIX_COMMAND "${_ksl}")
    foreach(_s 0 ${_ksl})
      foreach(_a 0 1)
        set(_defs M=8 K=${_k} N=${_n} S=1 LAYOUT=2 I8_AHEAD=${_a})
        if(NOT _s EQUAL 0)
          list(APPEND _defs SPLITK=1 WG_KSL=${_s})
        endif()
        set(_name pdf2_gemm_sm_i8w_M8_K${_k}_N${_n}_k${_s}_a${_a})
        add_ocloc_kernel(${_name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl DEFINES ${_defs})
        add_dependencies(probe_df2_linears kernel_${_name})
      endforeach()
    endforeach()
  endforeach()
  foreach(kn "9216;2304" "2304;2048")   # the context projection at 4 committed rows, unsplit, with and without read-ahead
    list(GET kn 0 _k)
    list(GET kn 1 _n)
    foreach(_a 0 1)
      set(_name pdf2_gemm_sm_i8w_M4_K${_k}_N${_n}_k0_a${_a})
      add_ocloc_kernel(${_name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl
                       DEFINES M=4 K=${_k} N=${_n} S=1 LAYOUT=2 I8_AHEAD=${_a})
      add_dependencies(probe_df2_linears kernel_${_name})
    endforeach()
  endforeach()
  # every 2-bit candidate head (kernels::kSmallMTuning's layout-3 rows) at its built draft rows, the production GRF mode
  # (256 from 31 rows): the rows by 2D block reads (XA2D, bitwise) and the rows' DPAS(a, ones) sums read from a table
  # instead of run a column tile (ROWSUM; timing arm here: the probe's table is the weights' bytes). gemm_sm_test holds
  # every such row bitwise to its rs0_xa0 build (the head's form before both).
  # pdf2_gemm_sm_l3_M<M>_K<K>_N<N>_rs<0|1>_xa<0|1>
  foreach(row "2048;248320;7 31" "2048;124160;7" "2304;200064;7 31" "2304;100032;7 31" "2560;248320;7"
              "2560;124160;7" "5120;248320;7 15 31" "5120;124160;7 15 31")
    list(GET row 0 _k)
    list(GET row 1 _n)
    list(GET row 2 _ms)
    separate_arguments(_ms UNIX_COMMAND "${_ms}")
    foreach(_m ${_ms})
      set(_opt "")
      if(_m GREATER_EQUAL 31)
        set(_opt OPTIONS -cl-intel-256-GRF-per-thread)
      endif()
      foreach(_r 0 1)
        foreach(_x 0 1)
          set(_name pdf2_gemm_sm_l3_M${_m}_K${_k}_N${_n}_rs${_r}_xa${_x})
          add_ocloc_kernel(${_name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl
                           DEFINES M=${_m} K=${_k} N=${_n} S=1 LAYOUT=3 DEQ=1 ROWSUM=${_r} XA2D=${_x} ${_opt})
          add_dependencies(probe_df2_linears kernel_${_name})
        endforeach()
      endforeach()
    endforeach()
  endforeach()
  foreach(_m 1 7)   # the 2-bit candidate head (layout 3) at the plain step's row and the draft's 7, with the magic dequant
    foreach(_l 0 1)
      set(_name pdf2_gemm_sm_M${_m}_K2304_N200064_L3_mg${_l})
      add_ocloc_kernel(${_name} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemm_sm.cl
                       DEFINES M=${_m} K=2304 N=200064 S=1 LAYOUT=3 DEQ=${_l})
      add_dependencies(probe_df2_linears kernel_${_name})
    endforeach()
  endforeach()
endif()

# --- probe_fn_wide_step ---
# Qwen3.8-Flash-Next's prefill chunks of 4 / 8 / 16 / 32 rows with context in place, beside the plain step and the
# 4-row verify, the whole model planned and loaded as b70-serve does (pp or tp). b70-decode's libraries and kernels.
if(B70_Q4EXP)
  add_executable(probe_fn_wide_step probe_fn_wide_step.cc)
  target_include_directories(probe_fn_wide_step PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_fn_wide_step PRIVATE b70_runtime b70_loader b70_model b70_l0 b70_prefill_host
                        b70_qwen4exp_prefill)
  b70_target_kernel_dir(probe_fn_wide_step)
  add_dependencies(probe_fn_wide_step b70-decode)
endif()

# --- qwen4_dflash_rounds ---
# Qwen4-35B-A3B's DFlash 2 rounds on one card or tp timed by part (draft, verify, commit), beside the plain step, and
# the 8-row verify list's launches on the device by kernel. The model and drafter planned and loaded as b70-serve does.
if(B70_Q4EXP)
  add_executable(qwen4_dflash_rounds qwen4_dflash_rounds.cc)
  target_include_directories(qwen4_dflash_rounds PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(qwen4_dflash_rounds PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_dflash_runtime b70_l0
    b70_server)
  target_compile_options(qwen4_dflash_rounds PRIVATE -freflection)
  b70_target_kernel_dir(qwen4_dflash_rounds)
  add_dependencies(qwen4_dflash_rounds b70-decode)
endif()
# step_budget.py --draft's bytes of the drafter's attention (a ring a request, the partials written and read again)
add_test(NAME step_budget_draft_test COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/test_step_budget.py)
set_tests_properties(step_budget_draft_test PROPERTIES LABELS host TIMEOUT 30)

# --- qwen4_kv_rows ---
# Qwen4-35B-A3B's logits rows on a forced continuation after a prompt (bf16 or int8 KV cache), loaded as b70-serve
# does on one card: the engine's side of the f32 judge of a KV cache form at depth.
if(B70_Q4EXP)
  add_executable(qwen4_kv_rows qwen4_kv_rows.cc)
  target_include_directories(qwen4_kv_rows PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(qwen4_kv_rows PRIVATE b70_qwen4exp_runtime b70_qwen4exp_prefill b70_l0 b70_server)
  target_compile_options(qwen4_kv_rows PRIVATE -freflection)
  b70_target_kernel_dir(qwen4_kv_rows)
  add_dependencies(qwen4_kv_rows b70-decode)
endif()

# The PLE table's reads from the drive (--n-gram-location ssd's reader), no GPU: rows/s and a batch's time at a depth.
add_executable(probe_ple_reads probe_ple_reads.cc)
target_include_directories(probe_ple_reads PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ple_reads PRIVATE b70_qwen4exp_loader)

# --- probe_qsa_select: Flash-Next's prompt-pass QSA select at an 8192-row chunk, production against other work-group
# sizes. PSEL_ARMS is "tag defines", kArms' order.
if(B70_Q4EXP)
  set(PSEL_ARMS "w1024 SEL_WG=1024" "w512 SEL_WG=512")
  set(PSEL_TARGETS "")
  foreach(arm ${PSEL_ARMS})
    separate_arguments(a UNIX_COMMAND "${arm}")
    list(POP_FRONT a tag)
    add_ocloc_kernel(psel_${tag}_M8192 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/qwen4exp/q4_qsa.cl
                     DEFINES CTRL_POS=0 CTRL_NACT=1 CTRL_CUR=2 CTRL_OUT=10 CTRL_DEBUG=18 M=8192 TOPB=512 LIST_ROW=2064
                             COUNT_W=2052 QSA_PF=1 SCORE_R=4 QSA_I4H=1 ${a})
    list(APPEND PSEL_TARGETS kernel_psel_${tag}_M8192)
  endforeach()
  add_executable(probe_qsa_select probe_qsa_select.cc)
  target_include_directories(probe_qsa_select PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_qsa_select PRIVATE b70_prefill_host b70_l0)
  b70_target_kernel_dir(probe_qsa_select)
  add_dependencies(probe_qsa_select ${PSEL_TARGETS} kernel_q4_qsa_M8192_T512_W256_PF_I4H)
endif()

# --- probe_hc_fin: Flash-Next's prompt up-mix GEMM with the fin in its epilogue (pf_gemm_T0_HCFIN[_R]) against arms
# built from pf_gemm.cl with other defines (inl: the gate's inline sigmoid). PHF_ARMS is "tag defines", kArms' order in
# probe_hc_fin.cc.
if(B70_Q4EXP)
  set(PHF_ARMS "inl HC_SIG=0" "inl_R HC_SIG=0 RASTER=1")
  set(PHF_TARGETS "")
  foreach(arm ${PHF_ARMS})
    separate_arguments(a UNIX_COMMAND "${arm}")
    list(POP_FRONT a tag)
    add_ocloc_kernel(phf_${tag} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_gemm.cl
                     DEFINES TRANSB=0 HC_FIN=2560 WG_M=128 ${a} OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PHF_TARGETS kernel_phf_${tag})
  endforeach()
  foreach(r "" "_R")
    set(_ras "")
    if(r STREQUAL "_R")
      set(_ras RASTER=1)
    endif()
    add_ocloc_kernel(phf_silu${r} SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/prefill/pf_gemm.cl
                     DEFINES TRANSB=0 SILU_EPI=1 ${_ras} OPTIONS -cl-intel-256-GRF-per-thread)
    list(APPEND PHF_TARGETS kernel_phf_silu${r})
  endforeach()
  add_executable(probe_hc_fin probe_hc_fin.cc)
  target_include_directories(probe_hc_fin PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(probe_hc_fin PRIVATE b70_prefill_host b70_qwen4exp_loader b70_l0)
  b70_target_kernel_dir(probe_hc_fin)
  add_dependencies(probe_hc_fin ${PHF_TARGETS} kernel_pf_gemm_T0_HCFIN kernel_pf_gemm_T0_HCFIN_R kernel_pf_gemm_T0_SILU
                   kernel_pf_gemm_T0_SILU_R)
endif()

# --- probe_ink_pool_step: Inkling one card, a lone request's decode on the one-request engine against the pool's.
add_executable(probe_ink_pool_step probe_ink_pool_step.cc)
target_include_directories(probe_ink_pool_step PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_pool_step PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(probe_ink_pool_step kernel_${name})
endforeach()

# --- probe_ink_rows_step: Inkling one card, a row step of several requests against one request's round (DFlash 2).
add_executable(probe_ink_rows_step probe_ink_rows_step.cc)
target_include_directories(probe_ink_rows_step PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(probe_ink_rows_step PRIVATE b70_inkling2_runtime)
foreach(name IN LISTS B70_INKLING_KERNELS B70_INKLING_PREFILL_KERNELS)
  add_dependencies(probe_ink_rows_step kernel_${name})
endforeach()

# a logged request's generated ids through the loop guard (host only)
add_executable(loop_guard_replay loop_guard_replay.cc)
target_link_libraries(loop_guard_replay PRIVATE b70_server b70_tokenizer)

# --- probe_queues: can two compute queues run at once on one card? -----------------
# `probe_queues.cl` is a PROBE kernel: no runtime path binds `pq_busy`, no production file
# is touched. probe_queues prints the card's command-queue group table, then times one busy
# launch alone / two launches in one list / two lists on two queues of one compute group /
# two immediate lists / one list per compute group, at 4, 16 and 1024 work-groups, plus the
# host submit cost and one cross-queue signal-wait pair.
add_ocloc_kernel(pq_busy SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/probe_queues.cl)

add_executable(probe_queues probe_queues.cc)
target_include_directories(probe_queues PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_queues PRIVATE b70_l0)
b70_target_kernel_dir(probe_queues)
add_dependencies(probe_queues kernel_pq_busy)

# --- probe_funnel_lmhead: 2-bit Lloyd-Max Funnel lm_head (128 MB VRAM) + CPU Stage-2 vs full int8 (509 MB VRAM) ---
set(PFH_TARGETS "")
foreach(MM 1 4 8)
  add_ocloc_kernel(probe_i8w_M${MM}_K2048_N248320 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemv_i8w.cl
                   DEFINES M=${MM} K=2048 N=248320 GEMV_KMAJOR=1 GEMV_KMAJOR_B=8)
  add_ocloc_kernel(probe_q2_funnel_M${MM}_K2048_N248320 SOURCE ${CMAKE_SOURCE_DIR}/src/kernels/gemv_q2_funnel.cl
                   DEFINES M=${MM} K=2048 N=248320 GEMV_KMAJOR=1 GEMV_KMAJOR_B=4 GEMV_AHEAD=2)
  list(APPEND PFH_TARGETS kernel_probe_i8w_M${MM}_K2048_N248320 kernel_probe_q2_funnel_M${MM}_K2048_N248320)
endforeach()
add_executable(probe_funnel_lmhead probe_funnel_lmhead.cc)
target_include_directories(probe_funnel_lmhead PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(probe_funnel_lmhead PRIVATE b70_l0 b70_loader b70_cpu)
b70_target_kernel_dir(probe_funnel_lmhead)
add_dependencies(probe_funnel_lmhead ${PFH_TARGETS})

# --- probe_k8v4: asymmetric K8/V4 rotated PolarQuant KV accuracy, spill check & decode bandwidth ---
if(B70_KV8)
  set(KV4_CL ${CMAKE_SOURCE_DIR}/src/kernels/kv4_polar.cl)
  set(KV8_HDR ${CMAKE_SOURCE_DIR}/src/kernels/kv8_scheme.h)
  add_ocloc_kernel(kv4_polar_pack_ols SOURCE ${KV4_CL} DEPENDS ${KV8_HDR} DEFINES KV4_PACK=1 KV4_SCALE_NORM=0)
  add_ocloc_kernel(kv4_polar_pack_norm SOURCE ${KV4_CL} DEPENDS ${KV8_HDR} DEFINES KV4_PACK=1 KV4_SCALE_NORM=1)
  add_ocloc_kernel(attn_v2_M1_T32_K8V4 SOURCE ${KV4_CL} DEPENDS ${KV8_HDR} DEFINES CTRL_POS=0 CTRL_NACT=1 KV4_DEC=1 M=1 TGT=32 SPARSE_V=0)
  add_ocloc_kernel(attn_v2_M1_T32_K8V4_SPARSE SOURCE ${KV4_CL} DEPENDS ${KV8_HDR} DEFINES CTRL_POS=0 CTRL_NACT=1 KV4_DEC=1 M=1 TGT=32 SPARSE_V=1)
  add_executable(probe_k8v4 probe_k8v4.cc)
  target_include_directories(probe_k8v4 PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(probe_k8v4 PRIVATE b70_l0)
  b70_target_kernel_dir(probe_k8v4)
  add_dependencies(probe_k8v4 kernel_kv4_polar_pack_ols kernel_kv4_polar_pack_norm
                   kernel_attn_v2_M1_T32_K8V4 kernel_attn_v2_M1_T32_K8V4_SPARSE
                   kernel_attn_v2_M1_T32 kernel_attn_v2_M1_T32_KV8)
endif()
