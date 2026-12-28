// gdn_step.cl - the gated delta-rule decode step: one GDN layer's depthwise
// conv1d update + SiLU, the q/k l2norm, and the recurrent state update. 48 of
// the model's 64 layers run this.
//
// The maths is docs/03-models.md, "Layer math"
// (the GDN block), a transcription of `torch_recurrent_gated_delta_rule` and
// `causal_conv1d_update`. docs/03-models.md wins over any other text, this comment
// included. `tests/kernels/gdn_ref.h` is the same chain on the host and repeats
// every ordering statement below verbatim; the two must be edited together.
//
//   gdn_step(ctrl, qkvz_partials, ab_out, gdn_small, conv_ring, state, gdn_o)
//     ctrl            uint[]  runtime::Control: pos at CTRL_POS, n_active at CTRL_NACT
//     qkvz_partials   fp32 [1][M][16384]   the qkv‖z GEMV's partials (S = 1)
//     ab_out          fp32 [M][128]        a at [0,48), b at [48,96)
//     gdn_small       fp32                 the layer's GDN block: conv[10240][4]
//                                          at 0, negA[48] at NEGA_OFF, dt_bias[48]
//                                          at DTBIAS_OFF (loader/small_layout.h;
//                                          the gated norm is prep_gated_head's)
//     conv_ring       bf16 [16][10240]     this layer's conv ring, slot-major
//     state           fp32 [48][128][128]  this layer's S, k-major rows, v columns
//     gdn_o           fp32 [M][48][128]    written fp32; prep_gated_head rounds it
//
// ---------------------------------------------------------------------------
// Grid and the tile mapping
// ---------------------------------------------------------------------------
// Grid = (48 heads, 4 chunks), work-group 256 = **16 subgroups of 16 lanes**
// (SIMD16, the project's width). Work-group `(h, c)` owns state columns
// `[32c, 32c+32)` of head `h` - 192 work-groups per layer instead of the 48 a
// head-per-group decomposition would give. With
// `lid = get_local_id(0)`, `sgid = lid / 16` and `lane = lid % 16`, work-item
// `(sgid, lane)` owns the 8x2 state tile
//
//     k-rows   8·sgid .. 8·sgid+7                  (subgroup sgid owns k-band sgid)
//     columns  32c + lane   and   32c + lane + 16  (lane owns two of the 32)
//
// = **16 fp32 of state per work-item** in registers, 16 x 16 x 16 = 128 k x 32 v
// per work-group. Two properties pay for this exact shape:
//
//   * **Coalescing.** `state` is k-major, so the 128 v of a row are contiguous.
//     At a fixed (k-row, column-of-the-pair) the 16 lanes of a subgroup read
//     `32c + lane`, i.e. 16 *consecutive* fp32 = one 64 B cache line, and the
//     second column of the pair is the next line. Letting the lane index pick
//     the k-row instead would have made every subgroup access a 16-way gather
//     at a 4 KB stride for 8 bytes each.
//   * **No atomics.** Columns are independent under the rank-1 update
//     `S[k][v] += kf[k]·Δ[v]`, so the update itself needs no communication at
//     all. Only the two contractions cross work-items, and for a fixed column
//     they cross exactly the 16 subgroups - a fixed SLM tree, stated below.
//
// ---------------------------------------------------------------------------
// The reduction trees (stated identically in tests/kernels/gdn_ref.h)
// ---------------------------------------------------------------------------
//   * `kv[v] = Σ_k S[k][v]·kf[k]`: band `sgid` contributes
//     `Σ_{kk=0..7} S[8·sgid+kk][v]·kf[8·sgid+kk]`, accumulated in **ascending
//     kk** with explicit `fma`, into `kv_red[sgid][v−32c]`. The 16 band partials
//     then collapse with a fixed pairwise tree: for `stride = 8, 4, 2, 1`, the
//     work-items with `sgid < stride` do
//     `kv_red[sgid][j] += kv_red[sgid+stride][j]`, with a barrier after every
//     step. `kv_red[0][j]` is the column's `kv`.
//   * `o[v] = Σ_k qf[k]·S[k][v]`: identical shape in `o_red`, with `qf`.
//   * the two l2norm sums are a differently shaped tree: lane `lid < 128`
//     contributes `f32(q_b[lid])²` (one term per lane, so a plain multiply and
//     no `fma`) and lane `128+i` the k term; each 128-wide array then collapses
//     with `stride = 64, 32, …, 1`, `r[i] += r[i+stride]`, barrier per step.
//
// The order of a tree is a property of the *bands*, not of `c` or `lane`, which
// is what lets the host reference walk whole 128-column heads and still land on
// the same bits. Nothing here is data-dependent and no atomic appears anywhere,
// so a replayed command list reproduces its own output exactly.
//
// ---------------------------------------------------------------------------
// Ring ownership - why this is safe without a cross-work-group barrier
// ---------------------------------------------------------------------------
// Every work-group convolves the same 384 channels for its head (128 q and
// 128 k of k-head `h/3`, 128 v of head `h`), so the same raw value is computed
// by up to 12 work-groups. Exactly one of them stores it:
//
//   * `c == 0` writes this head's **v** channels, `4096 + 128h .. +128`;
//   * `c == 0 && h % 3 == 0` also writes the **q** and **k** channels of k-head
//     `h/3`, which the three v-heads of that triple share.
//
// Together those cover all 10240 qkv channels exactly once. The value written
// is identical wherever it is recomputed (it is `rne_bf16` of a buffer nobody
// writes during this step), so the choice of owner is a bandwidth decision, not
// a correctness one. What *is* a correctness argument is the slot disjointness:
// a work-group writes slots `(pos+m) % 16` for `m < n_active` and reads slots
// `(pos−1) % 16`, `(pos−2) % 16`, `(pos−3) % 16`; with ring depth 16 >= M + 3
// those sets cannot intersect, so **no work-group ever reads a
// slot any work-group is writing this step** and the missing cross-work-group
// barrier is not needed. Within a work-group each work-item reads its own
// channel's history before the loop that writes it, and the newer window slots
// come from its own registers, not from the ring.
//
// ---------------------------------------------------------------------------
// Rounding discipline (preamble, op by op)
// ---------------------------------------------------------------------------
//   * `raw_b = rne_bf16(qkvz_partials[…])` - the qkv linear's bf16 output (S = 1,
//     so the split-K sum is a single term; it is still rounded, because that
//     rounding is the linear's). The ring stores `raw_b`, matching the
//     reference's conv state, which holds the *input* sequence and not the
//     convolved one;
//   * the conv accumulates fp32 over widened bf16 inputs and fp32 weights, taps
//     **ascending** (t = 0 the oldest, t = 3 the current token), with explicit
//     `fma` so neither compiler's contraction default matters. That tap order is
//     `causal_conv1d_update`'s: it rolls the conv state left by one and drops
//     the new input into the last column, then multiplies column `i` by
//     `weight[i]` - so `conv_state[..., -1]` (the newest value) meets weight
//     index `width − 1`, i.e. tap 3 here;
//   * `x_b = rne_bf16(silu_f32(conv))` - the activation's bf16 output;
//   * l2norm sums squares of the widened bf16 in fp32 (tree above),
//     `inv = 1.0f / sqrt(sum + 1e-6f)` - **never `rsqrt`**, which is a ~2 ulp
//     approximation with no cross-implementation guarantee - and rounds the
//     normalised value to bf16; `q` is then widened and scaled by `1/√128` in
//     fp32, because the reference applies `query * scale` after `.float()`;
//   * `a`/`b` are rounded to bf16 (they are the a‖b linear's outputs) and β and
//     g come from them in fp32 - the reference's `.float()` path;
//   * the recurrence is pure fp32 and rounds nothing;
//   * `gdn_o` is written fp32; `prep_gated_head` (prep.cl) does that rounding.
//
// Every kernel is built with `-cl-fp32-correctly-rounded-divide-sqrt`
// (cmake/ocloc.cmake), so `/` and `sqrt` match the host bit for bit. `exp` (3
// ulp) and `log1p` (2 ulp) do not, and that slack - in the decay, the sigmoid,
// the conv's SiLU and the softplus - is the entire reason gdn_step_test carries
// a tolerance rather than a bit-exact bar on `state` and `gdn_o`.

#ifndef M
#define M 1
#endif
#ifndef NEGA_OFF
#error "gdn_step: NEGA_OFF must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef DTBIAS_OFF
#error "gdn_step: DTBIAS_OFF must be defined (src/kernels/CMakeLists.txt)"
#endif

// The qkv‖z GEMV's split-K slice count (model::Qwen35's table).
// At S = 1 the fp32 `[S][M][N]` partials collapse to `[M][N]` and a token's row
// base is `m·QKVZ_N`, which is what the `raw_b` load below assumes. If qkv‖z is
// ever re-tuned to a wider split-K, that load must sum the slices the way
// prep_gated_head does for `z` - and the reference and the ring's bit-exact bar
// with it. Fail the build here rather than silently read slice 0.
// The `#error` below can only check this file against itself; the other half of
// the pairing - that QKVZ_S still equals `model::Qwen35`'s QkvZ.S - is asserted
// at capture time by runtime::Capture::check_sizes (src/runtime/capture.cc),
// which is the only place that can see both numbers.
#define QKVZ_S 1
#if QKVZ_S != 1
#error "gdn_step assumes qkv||z runs S=1; the partials index must loop s otherwise"
#endif

// The model's dimensions (model::ModelDesc). Unset GDN_K_HEADS / GDN_V_HEADS they are Qwen3.8's.
// Another model's heads come in as
// -DGDN_K_HEADS / -DGDN_V_HEADS and the widths follow from them (16 / 32:
// conv rows 8192, qkv||z 12288, b at column 32, 2 v-heads per k-head) - the binary is
// named `_GK<k>V<v>` (kernels::gdn_suffix).
#ifndef GDN_V_HEADS
#define HEADS 48          /* v-heads = the grid's x extent */
#define DIM 128           /* head dim, k and v alike */
#define QKVZ_N 16384      /* qkv‖z row width; z lives at 10240 and is not read here */
#define CONV_ROWS 10240   /* the qkv channels the depthwise conv covers */
#define CONV_TAPS 4
#define Q_OFF 0           /* flat qkv channel bases: q 16x128, k 16x128, v 48x128 */
#define K_OFF 2048
#define V_OFF 4096
#ifndef RING
#define RING 32           /* conv ring depth (runtime::DecodeBuffers::kConvRing; 32 for the 16-row verify) */
#endif
#define AB_STRIDE 128     /* ab_out row: a at [0,48), b at [48,96), zero-padded to 128 */
#define B_OFF 48
#define V_PER_K 3         /* repeat_interleave(·, 48 / 16): v-heads per k-head */
#else
#ifndef GDN_K_HEADS
#error "gdn_step: GDN_V_HEADS needs GDN_K_HEADS"
#endif
#define HEADS GDN_V_HEADS
#define DIM 128
#define CONV_ROWS ((2 * GDN_K_HEADS + GDN_V_HEADS) * DIM)
#define QKVZ_N (CONV_ROWS + GDN_V_HEADS * DIM)
#define CONV_TAPS 4
#define Q_OFF 0
#define K_OFF (GDN_K_HEADS * DIM)
#define V_OFF (2 * GDN_K_HEADS * DIM)
#define RING 32
#define AB_STRIDE 128     /* the a||b GEMV's padded row (model_desc.cc kAbPaddedN) */
#define B_OFF GDN_V_HEADS
#define V_PER_K (GDN_V_HEADS / GDN_K_HEADS)
#if GDN_V_HEADS % GDN_K_HEADS != 0 || 2 * GDN_V_HEADS > AB_STRIDE
#error "gdn_step: v-heads must be a multiple of k-heads, and a||b must fit its 128-column row"
#endif
#endif

#define WG_GDN 256
#define SG 16             /* SIMD16: 16 subgroups of 16 lanes */
#define BAND_K 8          /* k-rows per subgroup band: 128 / 16 */
#define CHUNK_V 32        /* state columns per work-group: 128 / 4 */
#define VPW 2             /* v columns per work-item: 32 / 16 */
#define CH_PER_WG 384     /* channels convolved per work-group: 128 q + 128 k + 128 v */
#define Q_SCALE 0.08838834764831845f   /* 1/sqrt(128), applied to q in fp32 */

#if M + 3 > RING
#error "gdn_step: the conv ring must be at least M + 3 deep"
#endif

// ---------------------------------------------------------------------------
// SPEC_SLOTS: the MTP verify step's per-row state
// ---------------------------------------------------------------------------
// Undefined, this file is byte for byte the kernel above: the state is read from
// `state` and written back once, after the last row. Defined, the kernel takes an
// eighth argument `state_spec` and the state lives in N_SLOTS slots: slot 0 is
// `state` (the layer's slice of PersistentBuffers::gdn_state), slot s > 0 is
// `state_spec + (s - 1) * SPEC_SLOT_STRIDE` (MtpBuffers::gdn_spec, slot-major over the
// 48 layers, so the stride is a whole slot). The tile is read from the LIVE slot
// `ctrl[CTRL_LIVE]` and, after row m, written to slot `(live + m) % N_SLOTS` - so the
// state after every verify row survives, and committing j accepted drafts is the host
// setting live = (live + j) % N_SLOTS (P0's "Control index" mechanism; no copy).
// At M = 1 row 0 writes the live slot itself: the in-place step, from any live slot.
//
// Safe without a cross-work-group barrier for the same reason the in-place kernel is:
// every work-item reads its own 16 cells of the live slot in step 2, before any write,
// and writes exactly those 16 offsets in the other slots - no work-item ever touches
// another's cells, in any slot.
#ifdef SPEC_SLOTS
#ifndef CTRL_LIVE
#error "gdn_step SPEC_SLOTS: CTRL_LIVE must be defined (Control::gdn_live)"
#endif
#ifndef SPEC_SLOT_STRIDE
#error "gdn_step SPEC_SLOTS: SPEC_SLOT_STRIDE (floats per slot) must be defined"
#endif
// N_SLOTS: 4 for lists (every existing command line leaves it unset); the
// verify probe at M = 5..8 builds `gdn_step_slots_M<M>_N8` with -DN_SLOTS=8
// (kernels::gdn_step_slots_variant's `slots`).
#ifndef N_SLOTS
#define N_SLOTS 4
#endif
#if M > N_SLOTS
#error "gdn_step SPEC_SLOTS: M rows need M slots"
#endif
inline __global float* slot_base(__global float* s0, __global float* spec, uint s) {
  return s == 0 ? s0 : spec + (size_t)(s - 1) * SPEC_SLOT_STRIDE;
}
#endif

// ---------------------------------------------------------------------------
// BATCH_ROWS: rows of different sequences
// ---------------------------------------------------------------------------
// Undefined, this file is byte for byte the kernels above (no existing command line defines it). Defined, the
// kernel takes three more arguments - `state_pool`, `ring_pool` and the row table `rows` (runtime::BatchRowTable,
// words BROW_* - src/kernels/CMakeLists.txt) - and row m is (position, src, dst, slot) from the table instead of
// (Control::pos + m, the one state, the one ring):
//
//   * the conv ring is the row's SLOT's: slot 0 is `conv_ring` (the layer's slice of PersistentBuffers::conv_ring),
//     slot s > 0 is `ring_pool + (s - 1) * RING_SLOT_STRIDE` (one whole-model ring a slot, slot-major); a slot's
//     FIRST row reads the window from its ring at its position - 1 .. - 3, its later rows take the taps from
//     registers exactly as the plain kernel's rows m >= 1 do; row m writes its slot's ring at its position % RING;
//   * the state tile is loaded at a slot's first row from GDN state index `src` (0 = `state`, i > 0 =
//     `state_pool + (i - 1) * SPEC_SLOT_STRIDE`, SPEC_SLOTS' slot_base) and written after EVERY row to index `dst`.
//
// A slot's rows are one run at consecutive positions (runtime::check_rows), so a run is the plain kernel's M loop
// over that slot and a 1-row run is the M = 1 kernel: the same operations in the same order, row for row - the
// probe's bitwise claim. Safe without a cross-work-group
// barrier for the in-place kernel's two reasons: each work-item reads and writes only its own 16 cells of any state
// (a dst is never another run's src - check_rows), and within one slot's ring the written positions (the run's) and
// the read ones (its first position - 1 .. - 3) are disjoint at RING >= M + 3; two slots never share a ring.
#ifdef BATCH_ROWS
#ifdef SPEC_SLOTS
#error "gdn_step: BATCH_ROWS and SPEC_SLOTS are two different builds"
#endif
#if !defined(SPEC_SLOT_STRIDE) || !defined(RING_SLOT_STRIDE)
#error "gdn_step BATCH_ROWS: SPEC_SLOT_STRIDE (floats per GDN state) and RING_SLOT_STRIDE (ushorts per ring) must be defined"
#endif
#if !defined(BROW_WORDS) || !defined(BROW_POS) || !defined(BROW_SRC) || !defined(BROW_DST) || !defined(BROW_SLOT)
#error "gdn_step BATCH_ROWS: the row table's BROW_* words must be defined (src/kernels/CMakeLists.txt)"
#endif
inline __global float* state_at(__global float* s0, __global float* pool, uint i) {
  return i == 0 ? s0 : pool + (size_t)(i - 1) * SPEC_SLOT_STRIDE;
}
inline __global ushort* ring_at(__global ushort* r0, __global ushort* pool, uint s) {
  return s == 0 ? r0 : pool + (size_t)(s - 1) * RING_SLOT_STRIDE;
}
// Row m starts a run when it is the first row or the previous row is another slot's.
inline bool run_start(__global const uint* rows, uint m) {
  return m == 0 || rows[m * BROW_WORDS + BROW_SLOT] != rows[(m - 1) * BROW_WORDS + BROW_SLOT];
}
#endif

// ---------------------------------------------------------------------------
// DEFERRED (verify-cost-m8): the one-card verify lists' state, committed by replay
// ---------------------------------------------------------------------------
// Undefined, this file is the kernels above. Defined, the kernel takes an eighth argument `pend` (this layer's slice of
// the engine's pending-row buffer, two parities of PEND_PAR bytes) and writes NO per-row state: the rows' recurrence
// inputs - kf (bf16, k-head-major), v (bf16) and the head's decay and beta (fp32) - go to parity `par ^ 1`, where
// par = (ctrl[CTRL_PEND] >> 8) & 1. Committing j accepted drafts is the host setting ctrl[CTRL_PEND] = (j + 1) |
// ((par ^ 1) << 8); the NEXT launch reads the tile from `state`, replays those j + 1 rows from parity par (decay, the
// kv band tree, the rank-1 update - the chain's own operations on the chain's own values, so the state is bitwise the
// state after row j of the step that wrote them), stores it back in place, and only then runs its own rows. One state
// read and one write a step at every M, instead of a read and M writes. The host clears the count after every launch
// of a list (Engine::verify), so a list replayed twice does not replay the rows twice; n_active 0 (Engine's flush
// list) replays and stores only. Safe without a cross-work-group barrier: a work-item reads and writes its own 16
// cells of `state`; the pending rows it reads (parity par) are written by no work-group of this launch (they write
// par ^ 1); the replay's kf rows reach SLM before any work-item uses them.
#ifdef DEFERRED
#ifdef SPEC_SLOTS
#error "gdn_step: DEFERRED and SPEC_SLOTS are two different builds"
#endif
#if defined(BATCH_ROWS) && (!defined(BROW_PEND) || !defined(PEND_SEQ) || defined(ROW0))
#error "gdn_step BATCH_ROWS with DEFERRED: BROW_PEND and PEND_SEQ (bytes a sequence's pending rows) must be defined, no ROW0"
#endif
#if !defined(CTRL_PEND) || !defined(PEND_PAR)
#error "gdn_step DEFERRED: CTRL_PEND and PEND_PAR (bytes a parity) must be defined"
#endif
#define PR 64                                      /* rows a step can leave: the verify lists' up to 64 */
#if M > PR
#error "gdn_step DEFERRED: at most PR rows a step"
#endif
// ROW0 (undefined on every other command line): a link of the 32- / 64-row lists' chain of 16-row
// launches. The build is M 16; launch ROW0 runs the list's rows ROW0 .. ROW0 + 15 (the host binds the partials, a||b
// and gdn_o at that row) at position pos + ROW0, and takes two more arguments: `state_x`, the scratch state, and
// `conv_x`, the conv scratch [48 rows][CONV_ROWS] of rows 16.. (the 32-deep ring keeps rows 0..15 only, so a rejected
// row never overwrites the window the next step reads). ROW0 0 is the list's first launch (the replay, then its rows)
// and
// stores the state after its rows to state_x; ROW0 > 0 starts from state_x, replays nothing, reads its window from
// the ring (rows < 16) or conv_x, writes its rows' conv inputs to conv_x and stores its state back to state_x. Every
// row's recurrence inputs go to the pending rows at ROW0 + m. The recurrence, the norms and their order are the
// 16-row build's, so every row is bitwise the 16-row list's row at the same state and position.
#ifdef ROW0
#if M != 16 || (ROW0 != 0 && ROW0 != 16 && ROW0 != 32 && ROW0 != 48)
#error "gdn_step DEFERRED ROW0: an M 16 link at row 0, 16, 32 or 48"
#endif
#define PROW(m) (ROW0 + (m))
#else
#define PROW(m) (m)
#endif
#define KHEADS (HEADS / V_PER_K)
#define PEND_V_OFF (PR * KHEADS * DIM)             /* ushorts: kf [PR][KHEADS][DIM], then v [PR][HEADS][DIM] */
#define PEND_S_OFF (PR * (KHEADS + HEADS) * DIM / 2)   /* floats: then {decay, beta} [PR][HEADS] */
inline __global ushort* pend_at(__global uchar* p, uint par) { return (__global ushort*)(p + (size_t)par * PEND_PAR); }
#endif
// BATCH_ROWS with DEFERRED: a row step whose sequences keep their state by replay. Each run - a
// sequence's rows - is the one-sequence DEFERRED build's step on that sequence: at its first row the tile is read from
// its ONE state (index `src`), the sequence's committed rows are replayed from its own pending rows (`pend` + slot x
// PEND_SEQ, the layer's slice there; count and parity from the row's word BROW_PEND, the sequence's Control::gdn_pend
// as the host copied it) and the tile goes back, then the run's rows run on it and their recurrence inputs go to the
// sequence's other parity at the run's row index. No per-row state is written (`dst` is unused). The replay, the
// batched norms and the recurrence are the DEFERRED build's operations in its order, so a run is bitwise what that
// sequence's own DEFERRED verify list computes for the same rows. Safe without a cross-work-group barrier as both
// builds are: a work-item reads and writes only its own cells of a state, a run's pending rows (parity par) are
// written by no work-group of this launch, and two runs never share a sequence (check_rows).
//
// WIDE_ROWS (with BATCH_ROWS and DEFERRED at M 8 or 16): the row lists of 16 and 32 rows. Their SLM
// at 32 rows (the rows' q / k / v and norms) passes a work-group's 64 KB, so the build stays at M rows a work-group and
// the list's runs (each at most 8 rows) go in chunks of whole runs: grid dimension 2 is the chunk, chunk z the z-th of
// the runs packed greedily in row order into at most M rows (a chunk closes before the run that would pass M). Every
// work-group finds its chunk from the table itself (n_active <= WIDE_ROWS rows) and runs it as the M build runs its
// rows - the partials, a||b, gdn_o and the table at the chunk's first row - so a run's arithmetic is the deferred row
// build's at any width. At M 8 a work-group is a run of up to 8 rows (34 KB of SLM, three work-groups an Xe
// core); the host launches a chunk a
// sequence (a chunk holds at least one run).
#ifdef WIDE_ROWS
#if !defined(BATCH_ROWS) || !defined(DEFERRED) || (M != 8 && M != 16)
#error "gdn_step WIDE_ROWS: the deferred row build at M 8 or 16"
#endif
#endif

// RUNS (with DEFERRED, not BATCH_ROWS): the one-sequence DEFERRED step of up to RUNS (4, 8 or 16) requests in one launch,
// grid dimension 2 the request. The segment table is two words after the pointers (src/kernels/runs_table.h): byte z
// of `run_r0` is request z's first row in the list and byte z of `run_n` its rows (the list's runs, back to back: 4
// rows each, or beside the drafter 8 and 4); request z's rows are rows run_r0 .. run_r0 + run_n - 1 of the partials,
// a||b and gdn_o, at most M (the build's rows: the widest run's), and its Control, conv ring, state and pending rows are the z-th of the pointer
// arguments (request 0 the plain arguments, 1.. the RUNS - 1 after them). A work-group runs exactly the one-sequence
// kernel's code on its request's buffers at its run's rows, so every request is bitwise its own launch at its rows;
// the requests' work-groups share nothing. One launch a layer in place of one a request: q4m's row list ran 4 x 30
// launches of 192 work-groups.
#ifdef RUNS
#if !defined(DEFERRED) || defined(BATCH_ROWS) || defined(ROW0)
#error "gdn_step RUNS: the one-sequence DEFERRED build"
#endif
#include "runs_table.h"
// request z's four pointers, z = 1..RUNS - 1 in turn, then the segment table
#define GDN_RUN_ARGS(z)                                                                                          \
  , __global const uint *restrict ctrl##z, __global ushort *restrict conv_ring##z, __global float *restrict state##z, \
      __global uchar *restrict pend##z
#if RUNS == 16
#define RUNS_PTRS4                                                                                                 \
  GDN_RUN_ARGS(1) GDN_RUN_ARGS(2) GDN_RUN_ARGS(3) GDN_RUN_ARGS(4) GDN_RUN_ARGS(5) GDN_RUN_ARGS(6) GDN_RUN_ARGS(7)  \
  GDN_RUN_ARGS(8) GDN_RUN_ARGS(9) GDN_RUN_ARGS(10) GDN_RUN_ARGS(11) GDN_RUN_ARGS(12) GDN_RUN_ARGS(13)             \
  GDN_RUN_ARGS(14) GDN_RUN_ARGS(15) RUNS_TABLE_ARGS
#elif RUNS == 8
#define RUNS_PTRS4 \
  GDN_RUN_ARGS(1) GDN_RUN_ARGS(2) GDN_RUN_ARGS(3) GDN_RUN_ARGS(4) GDN_RUN_ARGS(5) GDN_RUN_ARGS(6) GDN_RUN_ARGS(7) RUNS_TABLE_ARGS
#else
#define RUNS_PTRS4 GDN_RUN_ARGS(1) GDN_RUN_ARGS(2) GDN_RUN_ARGS(3) RUNS_TABLE_ARGS
#endif
#endif

// GDN_COLS (with DEFERRED, not BATCH_ROWS or ROW0): a work-item a whole state column. Work-group (h, c) owns columns
// [GDN_COLS c, GDN_COLS c + GDN_COLS) of head h, the grid (HEADS, DIM / GDN_COLS) - 64 or 128 columns, whichever keeps
// the grid in one wave (kernels::gdn_defer_cols; a column's arithmetic is the same at both); work-item lid < GDN_COLS
// holds its column's 128 k-rows in registers (the 256-register file) and takes both contractions alone: the 16 bands'
// ascending-kk fma chains side by side, then band_sum's pairwise tree over them in registers - the band-tree kernel's
// values, bit for bit, with no SLM and no barrier a row. A row's kf and qf reach the column work-items a word a lane
// and every lane by sub_group_broadcast; row m's update, its o and row m + 1's decay and kv are one pass over the
// column. The column work-items read their columns and replay the committed rows (kf, v and scalars straight from the
// pending rows) while the other work-items convolve; each row's two l2norms are then a sub-group's (section 3a's tree,
// its last strides by xor shuffle) and its decay and beta one lane's, shared through SLM - two barriers a step.
// With BATCH_ROWS (the 2..8-row lists of several sequences): the first run's sequence is read and replayed before
// section 1 as the one sequence's is, each later run's at its turn in section 3 (its state from `src`, its pending rows
// from its slot's), and every run's rows go through the same column chain - no barrier between runs, the rows' SLM
// being theirs alone. With WIDE_ROWS and GDN_PREP a work-group's chunk is its rows, their qf / kf, v, decay and beta
// read from `prep` by the other work-items while the column ones replay.
#ifdef GDN_COLS
#if !defined(DEFERRED) || defined(ROW0) || (defined(WIDE_ROWS) && !defined(GDN_PREP))
#error "gdn_step GDN_COLS: the DEFERRED build, one sequence or the row lists (the wide ones with GDN_PREP)"
#endif
#if GDN_COLS % SG != 0 || DIM % GDN_COLS != 0 || GDN_COLS > WG_GDN || M > WG_GDN
#error "gdn_step GDN_COLS: whole sub-groups of columns dividing the head"
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define NBAND (DIM / BAND_K)
#endif

// TREE (with GDN_COLS, the one-sequence DEFERRED build, not BATCH_ROWS / ROW0 / RUNS / GDN_PREP): the list's rows are a
// draft tree (src/kernels/tree_desc.h, in ctrl's words from CTRL_TREE) - row 0 the anchor, each other row a child of
// an earlier one. The kernel takes a ninth argument after `pend`: `tree_x`, fp32 [TREE_SLOTS][HEADS][DIM][DIM], the
// saved states (reused by every layer: the layers run in order). The committed rows' replay is the DEFERRED build's
// (the commit leaves the accepted path in rows 0..j). Then only the tree's TREE_ROWS rows run: each row's conv window
// is its ancestors - the rows at depth d - 3 .. d - 1, TREE_ANC's bits (their raw bf16 from the partials), the ring
// at position pos + d - k where that is below the anchor's depth (below position 0: 0) - and its recurrence starts
// from its parent's state after the parent's row. The column chain follows TREE_SCHED: a step with a restore slot
// first loads the column saved there, a step with a save slot stores the column after its row (heavy-last
// depth-first order, runtime::tree_schedule: at most TREE_SLOTS saved at once). Each row's outputs - gdn_o, its
// pending recurrence inputs and its conv input to the ring at (pos + m) % RING - stay at its list index m. A row's
// operations are the chain's: its decay and kv on the carried column, then its update and o (col_rows fuses the
// next row's decay and kv into the same pass over the column; per cell the same operations in the same order), so a
// chain tree (parent m - 1, depth m, steps 0..n - 1 with no save or restore) is bitwise gdn_step_defer_M<M>.
#ifdef TREE
#if !defined(GDN_COLS) || !defined(DEFERRED) || defined(BATCH_ROWS) || defined(ROW0) || defined(RUNS) || \
    defined(GDN_PREP) || !defined(CTRL_TREE) || M > 16
#error "gdn_step TREE: the one-sequence DEFERRED column build at up to 16 rows, with CTRL_TREE"
#endif
#include "tree_desc.h"
#endif

// GDN_PREP (with WIDE_ROWS): the 16- and 32-row steps in two launches. gdn_rows_prep - a work-group a (k-head, row) -
// runs section 1's conv1d + SiLU for the row's channels of that k-head (its q, its k, its V_PER_K heads' v), the conv
// ring's write, the row's two l2norms (section 3a's terms, tree and rounding) and its heads' decay and beta, into
// `prep`; then gdn_step reads them instead of computing them. The one-launch build runs that part in every work-group, so
// each k-head's q / k conv and norms 4 x V_PER_K times. A row's conv window is section 1's: its run's earlier rows from the qkv partials (their
// raw bf16), the positions before its run from the ring (below position 0: 0). The values are the one-launch build's,
// bit for bit. `prep` (fp32 words): qf [WIDE_ROWS][KHEADS][DIM], kf the same, {decay, beta} [WIDE_ROWS][HEADS], then
// v as bf16 [WIDE_ROWS][HEADS][DIM].
#ifdef GDN_PREP
#ifndef WIDE_ROWS
#error "gdn_step GDN_PREP: the 16- and 32-row steps' build (WIDE_ROWS)"
#endif
#define PREP_KF (WIDE_ROWS * (HEADS / V_PER_K) * DIM)
#define PREP_S (2 * PREP_KF)
#define PREP_V (2 * (PREP_S + WIDE_ROWS * HEADS * 2))   /* in ushorts */
#endif

// GDN_ROW1 (default on in the one-row plain step: M 1, not DEFERRED, SPEC_SLOTS, BATCH_ROWS or ROW0 - every model's
// plain decode list, one card and tp): the step's barriers and memory waits cut the way the column builds cut them,
// every value the per-row form's. (1) The state tile is read before section 1, so its loads are in flight under the
// conv's reads of the partials and the ring instead of after section 1's barrier. (2) The q and k l2norms are a
// sub-group each (GDN_COLS' section 3a: word strides 64 .. 16, then lanes by xor - the same tree), one barrier in place
// of nine. (3) The kv and o trees are band_sum's in registers (NORMS_BATCHED), one barrier each in place of five. The
// recurrence and its rounding are unchanged: bitwise (GDN_ROW1 0 is the form before, the _T0 twins of
// qwen4exp_kernels_test --bench-gdn-row1).
#ifndef GDN_ROW1
#if M == 1 && !defined(DEFERRED) && !defined(SPEC_SLOTS) && !defined(BATCH_ROWS) && !defined(ROW0)
#define GDN_ROW1 1
#else
#define GDN_ROW1 0
#endif
#endif
#if GDN_ROW1
#if M != 1 || defined(DEFERRED) || defined(SPEC_SLOTS) || defined(BATCH_ROWS) || defined(ROW0) || defined(GDN_COLS)
#error "gdn_step GDN_ROW1: the one-row plain step"
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif

// ---------------------------------------------------------------------------
// NORMS_BATCHED: the SPEC_SLOTS builds at M >= 2, and every DEFERRED build
// ---------------------------------------------------------------------------
// The rows' l2norms do not depend on the state, so these builds take every row's two trees before the recurrence:
// the same terms, the same pairwise tree and the same rounding as a row's own (each row keeps its own SLM row), with
// one set of barriers for all rows. The recurrence then double-buffers kv_red / o_red by row
// parity, so their reuse needs no barrier: a row writes the buffer row m - 2 used, and every work-item
// has passed row m - 1's barriers - after its last read of row m - 2's - before that write. Arithmetic, and so every
// row's state, gdn_o and ring, is bitwise the per-row form's (gdn_step_slots_test). In every other build (M = 1 but
// DEFERRED's, the plain and BATCH_ROWS builds) QF / KF / KVR / OR are the plain names.
#if (defined(SPEC_SLOTS) && M > 1) || defined(DEFERRED) || GDN_ROW1
#define NORMS_BATCHED 1
#define QF(i) rq[m][i]
#define KF(i) rk[m][i]
#define KVR kv_red[m & 1]
#define OR o_red[m & 1]
#else
#define QF(i) qf_s[i]
#define KF(i) kf_s[i]
#define KVR kv_red
#define OR o_red
#endif
#if defined(NORMS_BATCHED) || defined(DEFERRED)
// The band tree of one column pair (header, "The reduction trees"), read from SLM into registers: the same pairwise
// adds in the same order, without a barrier between the steps.
inline void band_sum(__local float (*r)[CHUNK_V], uint lane, float* x0, float* x1) {
  float a[SG], b[SG];
  for (uint s = 0; s < SG; ++s) {
    a[s] = r[s][lane];
    b[s] = r[s][lane + SG];
  }
  for (uint stride = SG / 2; stride > 0; stride >>= 1)
    for (uint s = 0; s < stride; ++s) {
      a[s] += a[s + stride];
      b[s] += b[s + stride];
    }
  *x0 = a[0];
  *x1 = b[0];
}
#endif

#if defined(DEFERRED) && defined(BATCH_ROWS) && defined(WIDE_ROWS)
// LANE_BANDS (the 16- and 32-row steps of several sequences): a work-item's k band is its LANE and its two columns
// 32c + sgid and 32c + sgid + 16, so a column's 16 band partials sit in one sub-group and its tree is a butterfly of
// shuffles - no SLM and no barrier a row (the 8-row step is faster on the
// band tree and keeps it). Each step adds a value and its xor partner's, so after the stride-8 step lane s holds
// band s + band s + 8 (s < 8) or its commuted twin, after stride 4 band_sum's a[s] at stride 4, and so on: every lane
// ends with band_sum's a[0], bit for bit (IEEE addition commutes). The per-band fma chains (ascending kk) are band_sum's
// inputs unchanged, so every value is the band-tree kernel's.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define LANE_BANDS 1
inline float band_xor(float x) {
  for (uint stride = SG / 2; stride > 0; stride >>= 1) x += intel_sub_group_shuffle_xor(x, stride);
  return x;
}
#endif

#include "bf16.h"

#ifdef GDN_COLS
// One pass over a column's 128 k-rows (row vectors kf / qf: word k at lane k % SG of d[k / SG]): S += kf Δ when upd,
// then o = qf . S when want_o, then S *= dec1 and kv = kf1 . S when want_kv - each k-row's operations in the band-tree
// kernel's order. A dot is 16 band chains in ascending kk (fma(S, kf, p) for kv, fma(qf, S, r) for o, that kernel's
// operand order), stepped side by side, then band_sum's tree.
#define BC(d, k) sub_group_broadcast((d)[(k) / SG], (k) % SG)
inline void col_pass(float* S, bool upd, const float* kd, float dl, bool want_o, const float* qd, float* o,
                     bool want_kv, float dec1, const float* kd1, float* kv) {
  float r[NBAND], p[NBAND];
  __attribute__((opencl_unroll_hint))
  for (uint b = 0; b < NBAND; ++b) r[b] = p[b] = 0.0f;
  __attribute__((opencl_unroll_hint))
  for (uint kk = 0; kk < BAND_K; ++kk)
    __attribute__((opencl_unroll_hint))
    for (uint b = 0; b < NBAND; ++b) {
      const uint k = b * BAND_K + kk;
      if (upd) S[k] = fma(BC(kd, k), dl, S[k]);
      if (want_o) r[b] = fma(BC(qd, k), S[k], r[b]);
      if (want_kv) {
        S[k] *= dec1;
        p[b] = fma(S[k], BC(kd1, k), p[b]);
      }
    }
  __attribute__((opencl_unroll_hint))
  for (uint stride = NBAND / 2; stride > 0; stride >>= 1)
    __attribute__((opencl_unroll_hint))
    for (uint s = 0; s < stride; ++s) {
      r[s] += r[s + stride];
      p[s] += p[s + stride];
    }
  if (want_o) *o = r[0];
  if (want_kv) *kv = p[0];
}
// A column's state read from `st`, then its n_rep committed rows replayed from the pending rows `pr` - kf, v and the
// scalars straight from there, the next row's read ahead - and the column stored back when there were any.
inline void col_load_replay(float* S, __global float* restrict st, const __global ushort* restrict pr, uint n_rep,
                            uint h, uint kh, uint col, uint lane) {
  __attribute__((opencl_unroll_hint))
  for (uint k = 0; k < DIM; ++k) S[k] = st[(size_t)h * DIM * DIM + (size_t)k * DIM + col];
  if (n_rep) {
    const __global float* restrict ps = (const __global float*)pr + PEND_S_OFF;
    float kd[DIM / SG], kd1[DIM / SG], kv, o;
    __attribute__((opencl_unroll_hint))
    for (uint j = 0; j < DIM / SG; ++j) kd[j] = bf16f(pr[kh * DIM + j * SG + lane]);
    float bet = ps[h * 2 + 1], v = bf16f(pr[PEND_V_OFF + h * DIM + col]);
    col_pass(S, false, kd, 0.0f, false, kd, &o, true, ps[h * 2], kd, &kv);
    for (uint r = 0; r < n_rep; ++r) {
      const float dl = (v - kv) * bet;
      if (r + 1 < n_rep) {   // row r's update with row r + 1's decay and kv
        const uint rn = r + 1;
        __attribute__((opencl_unroll_hint))
        for (uint j = 0; j < DIM / SG; ++j) kd1[j] = bf16f(pr[(rn * KHEADS + kh) * DIM + j * SG + lane]);
        bet = ps[(rn * HEADS + h) * 2 + 1];
        v = bf16f(pr[PEND_V_OFF + (rn * HEADS + h) * DIM + col]);
        col_pass(S, true, kd, dl, false, kd, &o, true, ps[(rn * HEADS + h) * 2], kd1, &kv);
        __attribute__((opencl_unroll_hint))
        for (uint j = 0; j < DIM / SG; ++j) kd[j] = kd1[j];
      } else {
        col_pass(S, true, kd, dl, false, kd, &o, false, 0.0f, kd, &kv);
      }
    }
    __attribute__((opencl_unroll_hint))
    for (uint k = 0; k < DIM; ++k) st[(size_t)h * DIM * DIM + (size_t)k * DIM + col] = S[k];
  }
}
// Rows m0 .. m1 - 1 on a column: row m0's decay and kv, then each row's update and o with the next row's decay and kv.
inline void col_rows(float* S, uint m0, uint m1, __local const float (*rk)[DIM], __local const float (*rq)[DIM],
                     __local const ushort (*xv)[DIM], __local const float (*hs)[M], __global float* restrict gdn_o,
                     uint h, uint col, uint lane) {
  float kd[DIM / SG], qd[DIM / SG], kd1[DIM / SG], kv, o;
  __attribute__((opencl_unroll_hint))
  for (uint j = 0; j < DIM / SG; ++j) kd[j] = rk[m0][j * SG + lane];
  col_pass(S, false, kd, 0.0f, false, kd, &o, true, hs[0][m0], kd, &kv);
  for (uint m = m0; m < m1; ++m) {
    __attribute__((opencl_unroll_hint))
    for (uint j = 0; j < DIM / SG; ++j) qd[j] = rq[m][j * SG + lane];
    const float dl = (bf16f(xv[m][col]) - kv) * hs[1][m];
    if (m + 1 < m1) {
      __attribute__((opencl_unroll_hint))
      for (uint j = 0; j < DIM / SG; ++j) kd1[j] = rk[m + 1][j * SG + lane];
      col_pass(S, true, kd, dl, true, qd, &o, true, hs[0][m + 1], kd1, &kv);
      __attribute__((opencl_unroll_hint))
      for (uint j = 0; j < DIM / SG; ++j) kd[j] = kd1[j];
    } else {
      col_pass(S, true, kd, dl, true, qd, &o, false, 0.0f, kd, &kv);
    }
    gdn_o[((size_t)m * HEADS + h) * DIM + col] = o;
  }
}
#ifdef TREE
// The tree's rows on a column in the schedule's order (header, TREE): a restore loads the column saved in its slot,
// then the row's decay and kv, its update and o, and a save stores the column after it. Where the next step continues
// on this row's column (no save here, no restore there) its decay and kv ride in this row's pass, as col_rows' do: a
// pass a row, not two.
inline void col_tree(float* S, __global const uchar* restrict tr, uint n, __local const float (*rk)[DIM],
                     __local const float (*rq)[DIM], __local const ushort (*xv)[DIM], __local const float (*hs)[M],
                     __global float* restrict gdn_o, __global float* restrict tree_x, uint h, uint col, uint lane) {
  float kd[DIM / SG], qd[DIM / SG], kd1[DIM / SG], kv, o;
  bool have_kv = false;   // this row's decay and kv already applied (the previous step's pass)
  for (uint s = 0; s < n; ++s) {
    const uint m = tr[TREE_SCHED + 4 * s], rs = tr[TREE_SCHED + 4 * s + 1], sv = tr[TREE_SCHED + 4 * s + 2];
    if (rs != TREE_NONE) {
      __global const float* restrict x = tree_x + ((size_t)rs * HEADS + h) * DIM * DIM + col;
      __attribute__((opencl_unroll_hint))
      for (uint k = 0; k < DIM; ++k) S[k] = x[(size_t)k * DIM];
    }
    __attribute__((opencl_unroll_hint))
    for (uint j = 0; j < DIM / SG; ++j) qd[j] = rq[m][j * SG + lane];
    if (!have_kv) {
      __attribute__((opencl_unroll_hint))
      for (uint j = 0; j < DIM / SG; ++j) kd[j] = rk[m][j * SG + lane];
      col_pass(S, false, kd, 0.0f, false, kd, &o, true, hs[0][m], kd, &kv);
    }
    const float dl = (bf16f(xv[m][col]) - kv) * hs[1][m];
    const uint m1 = s + 1 < n ? tr[TREE_SCHED + 4 * (s + 1)] : 0u;
    have_kv = s + 1 < n && sv == TREE_NONE && tr[TREE_SCHED + 4 * (s + 1) + 1] == TREE_NONE;
    if (have_kv) {
      __attribute__((opencl_unroll_hint))
      for (uint j = 0; j < DIM / SG; ++j) kd1[j] = rk[m1][j * SG + lane];
      col_pass(S, true, kd, dl, true, qd, &o, true, hs[0][m1], kd1, &kv);
      __attribute__((opencl_unroll_hint))
      for (uint j = 0; j < DIM / SG; ++j) kd[j] = kd1[j];
    } else {
      col_pass(S, true, kd, dl, true, qd, &o, false, 0.0f, kd, &kv);
    }
    gdn_o[((size_t)m * HEADS + h) * DIM + col] = o;
    if (sv != TREE_NONE) {
      __global float* restrict x = tree_x + ((size_t)sv * HEADS + h) * DIM * DIM + col;
      __attribute__((opencl_unroll_hint))
      for (uint k = 0; k < DIM; ++k) x[(size_t)k * DIM] = S[k];
    }
  }
}
#endif
#endif

// silu(x) = x / (1 + exp(-x)), plain `exp` (not `native_exp`) - prep.cl's.
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }

// torch's softplus, threshold and all: above 20 the function is its own
// argument to far more than fp32 can resolve. Spelled identically in gdn_ref.h.
inline float softplus_f32(float x) { return x > 20.0f ? x : log1p(exp(x)); }

__attribute__((reqd_work_group_size(WG_GDN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gdn_step(__global const uint* restrict ctrl,
                       __global const float* restrict qkvz_partials,
                       __global const float* restrict ab_out,
                       __global const float* restrict gdn_small,
                       __global ushort* restrict conv_ring,
                       __global float* restrict state,
                       __global float* restrict gdn_o
#ifdef SPEC_SLOTS
                       , __global float* restrict state_spec
#endif
#ifdef BATCH_ROWS
                       , __global float* restrict state_pool, __global ushort* restrict ring_pool,
                       __global const uint* restrict rows
#endif
#ifdef DEFERRED
                       , __global uchar* restrict pend
#endif
#ifdef TREE
                       , __global float* restrict tree_x
#endif
#ifdef GDN_PREP
                       , __global const float* restrict prep
#endif
#ifdef ROW0
                       , __global float* restrict state_x, __global ushort* restrict conv_x
#endif
#ifdef RUNS   // requests 1..RUNS - 1 (header, RUNS): Control, conv ring, state, pending rows
                       RUNS_PTRS4
#endif
                       ) {
#ifdef RUNS
  // request z's buffers and rows (header, RUNS); uniform across the work-group
  const uint run_z = get_group_id(2), run_rows = RUN_BYTE(run_n, run_z);
  {
    const uint r0 = RUN_BYTE(run_r0, run_z);
    RUN_PICK(ctrl, ctrl, run_z);
    RUN_PICK(conv_ring, conv_ring, run_z);
    RUN_PICK(state, state, run_z);
    RUN_PICK(pend, pend, run_z);
    qkvz_partials += (size_t)r0 * QKVZ_N;   // QKVZ_S 1: the partials are [rows][QKVZ_N]
    ab_out += (size_t)r0 * AB_STRIDE;
    gdn_o += (size_t)r0 * HEADS * DIM;
  }
#endif
  const uint h = get_group_id(0);          // v-head
  const uint c = get_group_id(1);          // state-column chunk
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;              // owns k-rows [8·sgid, 8·sgid+8)
  const uint lane = lid % SG;              // owns columns 32c+lane and 32c+lane+16

  __local ushort xs[3][M][DIM];            // conv+silu outputs: [0] q, [1] k, [2] v
#ifdef NORMS_BATCHED
  __local float rq[M][DIM], rk[M][DIM];    // every row's two l2norm sums of squares, then its qf / kf in place
  __local float inv_qs[M], inv_ks[M];
  __local float kv_red[2][SG][CHUNK_V];    // by row parity
  __local float o_red[2][SG][CHUNK_V];
#else
  __local float rq[DIM], rk[DIM];          // the two l2norm sums of squares
  __local float qf_s[DIM], kf_s[DIM];      // normalised q (scaled) and k, fp32
  __local float kv_red[SG][CHUNK_V];       // kv band partials: [band][column − 32c]
  __local float o_red[SG][CHUNK_V];        // o  band partials
#endif
#ifdef DEFERRED
  // the replayed rows' kf, REP_ROWS at a time (a replay of up to PR = 64 rows reloads it every REP_ROWS rows; the
  // rows run in the same order; [PR] rows of SLM would halve the 16-row and first-link builds' speed).
#define REP_ROWS 16
  __local float rep_k[REP_ROWS][DIM];
  __local float rep_red[2][SG][CHUNK_V];   // their kv band partials, by row parity
#endif
#ifdef GDN_COLS
  __local float hs[2][M];                  // the rows' decay and beta (header, GDN_COLS)
#endif
#ifdef TREE
  __local ushort raw_s[M][CH_PER_WG];      // the rows' raw conv inputs, each channel's by its work-item (header, TREE)
#endif

#if defined(ROW0)
  const uint pos = ctrl[CTRL_POS] + ROW0;   // the link's rows (header, ROW0)
  uint n_act = ctrl[CTRL_NACT];
  n_act = n_act > ROW0 ? n_act - ROW0 : 0u;
#if ROW0 > 0
  if (n_act == 0) return;                  // uniform: no rows of this link (nothing to replay here)
#endif
#elif !defined(BATCH_ROWS)
  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
#else
  uint n_act = ctrl[CTRL_NACT];
#endif
#ifdef GDN_PREP
  uint row0 = 0;                           // the chunk's first row in the list (prep's row index)
#endif
#ifdef WIDE_ROWS
  {   // this work-group's chunk of whole runs (header, WIDE_ROWS); uniform across the work-group
    const uint n_tot = min(n_act, (uint)WIDE_ROWS), z = get_group_id(2);
    uint c0 = 0, ci = 0, m = 0;
    while (m < n_tot) {
      uint m1 = m + 1;
      while (m1 < n_tot && !run_start(rows, m1)) ++m1;
      if (m1 - c0 > M) {
        if (ci == z) break;
        ++ci;
        c0 = m;
      }
      m = m1;
    }
    if (ci != z) return;
    n_act = m - c0;
    rows += (size_t)c0 * BROW_WORDS;
    qkvz_partials += (size_t)c0 * QKVZ_N;   // QKVZ_S 1: the partials are [rows][QKVZ_N]
    ab_out += (size_t)c0 * AB_STRIDE;
    gdn_o += (size_t)c0 * HEADS * DIM;
#ifdef GDN_PREP
    row0 = c0;
#endif
  }
#endif
  if (n_act > M) n_act = M;                // the compiled variant is the ceiling
#ifdef RUNS
  if (n_act > run_rows) n_act = run_rows;  // and the run's rows (header, RUNS)
  // a request with no rows here and none pending (a tp card's 32-row list: a request that does not step) reads
  // nothing: its state would be read for no replay and no row (a layer's 1 MB at q4m's card heads)
  if (n_act == 0 && (ctrl[CTRL_PEND] & 0xFFu) == 0) return;   // uniform across the work-group
#endif
#ifdef TREE
  __global const uchar* restrict tr = (__global const uchar*)(ctrl + CTRL_TREE);
  n_act = min(n_act, *(__global const uint*)(tr + TREE_ROWS));   // the tree's rows only (header, TREE)
  uint td[4], ta[8];                       // its depths and ancestor masks, in registers for the conv
  __attribute__((opencl_unroll_hint))
  for (uint i = 0; i < 4; ++i) td[i] = ((__global const uint*)(tr + TREE_DEPTH))[i];
  __attribute__((opencl_unroll_hint))
  for (uint i = 0; i < 8; ++i) ta[i] = ((__global const uint*)(tr + TREE_ANC))[i];
#endif
#ifndef DEFERRED
  if (n_act == 0) return;                  // uniform across the work-group
#endif

  // -------------------------------------------------------------------------
  // 1. conv1d update + SiLU for this work-group's 384 channels, all tokens.
  // One work-item owns one channel for every token, so the window's newer slots
  // are its own registers and only the pre-step history touches the ring.
  // -------------------------------------------------------------------------
  const uint kh = h / V_PER_K;             // repeat_interleave(·, V_PER_K): v-head -> k-head
#if GDN_ROW1
  // the state tile now, under section 1's reads (header, GDN_ROW1); section 2's cells
  const size_t sbase = (size_t)h * DIM * DIM + (size_t)(sgid * BAND_K) * DIM + (c * CHUNK_V + lane);
  float S[BAND_K][VPW];
  for (uint kk = 0; kk < BAND_K; ++kk) {
    S[kk][0] = state[sbase + (size_t)kk * DIM];
    S[kk][1] = state[sbase + (size_t)kk * DIM + SG];
  }
#endif
#if defined(DEFERRED) && !defined(BATCH_ROWS)
  // The previous step's committed rows (header, DEFERRED): their kf into SLM now, read after section 1's barrier.
  const uint pend_word = ctrl[CTRL_PEND];
  const uint par = (pend_word >> 8) & 1u;
#if defined(ROW0) && ROW0 > 0
  const uint n_rep = 0u;                   // a later link starts from state_x (header, ROW0)
#else
  const uint n_rep = min(pend_word & 0xFFu, (uint)PR);
#endif
#ifndef GDN_COLS
  for (uint i = lid; i < min(n_rep, (uint)REP_ROWS) * DIM; i += WG_GDN)
    rep_k[i / DIM][i % DIM] = bf16f(pend_at(pend, par)[((i / DIM) * KHEADS + kh) * DIM + i % DIM]);
#endif
#endif
#ifdef GDN_COLS
  // The column work-items (header, GDN_COLS) read their columns and replay the committed rows - their kf, v and
  // scalars straight from the pending rows, the next row's read ahead - while the others convolve.
  const bool own_col = lid < GDN_COLS;
  const uint col = c * GDN_COLS + lid;
  float S[DIM];
#ifdef BATCH_ROWS
  if (own_col && n_act) {   // the first run's sequence (header, GDN_COLS); the later runs' in section 3
    const uint pend_word = rows[BROW_PEND];
    col_load_replay(S, state_at(state, state_pool, rows[BROW_SRC]),
                    pend_at(pend + (size_t)rows[BROW_SLOT] * PEND_SEQ, (pend_word >> 8) & 1u),
                    min(pend_word & 0xFFu, (uint)PR), h, kh, col, lane);
  }
#else
  if (own_col) col_load_replay(S, state, pend_at(pend, par), n_rep, h, kh, col, lane);
#endif
#endif
#ifdef GDN_PREP
  // section 1 and 3a ran in gdn_rows_prep (header, GDN_PREP): the rows' v of this head, their qf / kf
#ifdef GDN_COLS
  if (lid >= WG_GDN - SG && lid - (WG_GDN - SG) < n_act) {   // and their decay and beta (header, GDN_COLS)
    const uint m = lid - (WG_GDN - SG);
    hs[0][m] = prep[PREP_S + ((size_t)(row0 + m) * HEADS + h) * 2];
    hs[1][m] = prep[PREP_S + ((size_t)(row0 + m) * HEADS + h) * 2 + 1];
  }
  for (uint i = lid - GDN_COLS; lid >= GDN_COLS && i < n_act * DIM; i += WG_GDN - GDN_COLS) {
#else
  for (uint i = lid; i < n_act * DIM; i += WG_GDN) {
#endif
    const uint m = i / DIM, d = i % DIM;
    xs[2][m][d] = ((const __global ushort*)prep)[PREP_V + ((size_t)(row0 + m) * HEADS + h) * DIM + d];
    rq[m][d] = prep[((size_t)(row0 + m) * (HEADS / V_PER_K) + kh) * DIM + d];
    rk[m][d] = prep[PREP_KF + ((size_t)(row0 + m) * (HEADS / V_PER_K) + kh) * DIM + d];
  }
  for (uint cid = lid; cid < 0u; cid += WG_GDN) {
#elif defined(GDN_COLS)
  for (uint cid = lid - GDN_COLS; lid >= GDN_COLS && cid < CH_PER_WG; cid += WG_GDN - GDN_COLS) {
#else
  for (uint cid = lid; cid < CH_PER_WG; cid += WG_GDN) {
#endif
    const uint which = cid >> 7;           // 0 = q, 1 = k, 2 = v
    const uint i = cid & (DIM - 1);
    const uint ch = which == 0 ? (Q_OFF + kh * DIM + i)
                  : which == 1 ? (K_OFF + kh * DIM + i)
                               : (V_OFF + h * DIM + i);
    const __global float* restrict w = gdn_small + (size_t)ch * CONV_TAPS;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    // Ring ownership, argued in the header.
    const bool own_ring = (c == 0) && (which == 2 || (h % V_PER_K) == 0);
#ifndef BATCH_ROWS

    // The window's three older slots: absolute positions pos−3, pos−2, pos−1.
    // A position below zero contributes 0 - the reference's conv state is
    // zero-initialised, so a sequence's first tokens convolve against zeros.
    const int p3 = (int)pos - 3, p2 = (int)pos - 2, p1 = (int)pos - 1;
#if defined(ROW0) && ROW0 > 0
    // The window's list rows ROW0 - 3 .. ROW0 - 1: from the ring below row 16, from conv_x after (header, ROW0).
#define CONV_WIN(p, r) ((r) >= 16 ? bf16f(conv_x[(size_t)((r) - 16) * CONV_ROWS + ch]) \
                                  : bf16f(conv_ring[((size_t)((uint)(p) % RING)) * CONV_ROWS + ch]))
    float win0 = CONV_WIN(p3, ROW0 - 3), win1 = CONV_WIN(p2, ROW0 - 2), win2 = CONV_WIN(p1, ROW0 - 1);
#undef CONV_WIN
#else
    float win0 = p3 < 0 ? 0.0f : bf16f(conv_ring[((size_t)((uint)p3 % RING)) * CONV_ROWS + ch]);
    float win1 = p2 < 0 ? 0.0f : bf16f(conv_ring[((size_t)((uint)p2 % RING)) * CONV_ROWS + ch]);
    float win2 = p1 < 0 ? 0.0f : bf16f(conv_ring[((size_t)((uint)p1 % RING)) * CONV_ROWS + ch]);
#endif

#ifdef TREE
    const float ring3 = win0, ring2 = win1, ring1 = win2;   // positions pos - 3 .. pos - 1 (header, TREE)
#endif
#ifdef GDN_COLS
    // every row's partial read before the chain (header, GDN_COLS): the list binds M rows, so rows past n_active are
    // in bounds; a read a row inside the loop waited out its latency once a row
    float rawp[M];
    __attribute__((opencl_unroll_hint))
    for (uint m = 0; m < M; ++m) rawp[m] = qkvz_partials[((size_t)(QKVZ_S - 1) * M + m) * QKVZ_N + ch];
    __attribute__((opencl_unroll_hint))
    for (uint m = 0; m < M; ++m) {
      if (m >= n_act) break;
      const ushort raw_b = rne_bf16(rawp[m]);
#ifdef TREE
      raw_s[m][cid] = raw_b;   // read back by this work-item alone: no barrier
      {   // the row's ancestors at depth d - 3 .. d - 1 (header, TREE): win2 the parent, win0 the great-grandparent.
          // Its ancestors are anc[m]'s other bits, deepest the highest; their raw bf16 from SLM, where this work-item
          // left its channel's rows; below the anchor the ring's three positions read before the rows. The tree's
          // words come from registers (td / ta, read once): a load a row costs more than the row's recurrence.
        const int dm = (int)((td[m / 4] >> (8 * (m % 4))) & 0xFFu);
        uint an = ((ta[m / 2] >> (16 * (m % 2))) & 0xFFFFu) & ~(1u << m);
        float w[3];
        __attribute__((opencl_unroll_hint))
        for (int k = 1; k <= 3; ++k) {
          if (dm - k >= 0) {
            const uint a = 31u - clz(an);
            an &= ~(1u << a);
            w[3 - k] = bf16f(raw_s[a][cid]);
          } else {
            const int b = dm - k + 3;   // 0, 1, 2: positions pos - 3, pos - 2, pos - 1
            w[3 - k] = b == 0 ? ring3 : b == 1 ? ring2 : ring1;
          }
        }
        win0 = w[0];
        win1 = w[1];
        win2 = w[2];
      }
#endif
#else
    for (uint m = 0; m < n_act; ++m) {
      // The qkv linear's bf16 output (gdn_ref.h: `raw_b`). The slice index is
      // `QKVZ_S - 1 == 0`: with one slice there is nothing to sum, which the
      // `#if QKVZ_S != 1` above is what keeps true.
      const ushort raw_b =
          rne_bf16(qkvz_partials[((size_t)(QKVZ_S - 1) * M + m) * QKVZ_N + ch]);
#endif
#if defined(ROW0) && ROW0 > 0
      if (own_ring) conv_x[(size_t)(ROW0 - 16 + m) * CONV_ROWS + ch] = raw_b;
#else
      if (own_ring) conv_ring[((size_t)((pos + m) % RING)) * CONV_ROWS + ch] = raw_b;
#endif
      const float win3 = bf16f(raw_b);            // tap 3 is the current token
      float acc = 0.0f;                           // taps ascending, explicit fma
      acc = fma(w0, win0, acc);
      acc = fma(w1, win1, acc);
      acc = fma(w2, win2, acc);
      acc = fma(w3, win3, acc);
      xs[which][m][i] = rne_bf16(silu_f32(acc));  // the activation's bf16 output (ref: xb)
      win0 = win1;
      win1 = win2;
      win2 = win3;
    }
#else
    // BATCH_ROWS: the same chain per row; a slot's first row reloads the window from that slot's ring.
    float win0 = 0.0f, win1 = 0.0f, win2 = 0.0f;
    __global ushort* ring = conv_ring;
    for (uint m = 0; m < n_act; ++m) {
      const uint pm = rows[m * BROW_WORDS + BROW_POS];
      if (run_start(rows, m)) {
        ring = ring_at(conv_ring, ring_pool, rows[m * BROW_WORDS + BROW_SLOT]);
        const int p3 = (int)pm - 3, p2 = (int)pm - 2, p1 = (int)pm - 1;
        win0 = p3 < 0 ? 0.0f : bf16f(ring[((size_t)((uint)p3 % RING)) * CONV_ROWS + ch]);
        win1 = p2 < 0 ? 0.0f : bf16f(ring[((size_t)((uint)p2 % RING)) * CONV_ROWS + ch]);
        win2 = p1 < 0 ? 0.0f : bf16f(ring[((size_t)((uint)p1 % RING)) * CONV_ROWS + ch]);
      }
      const ushort raw_b =
          rne_bf16(qkvz_partials[((size_t)(QKVZ_S - 1) * M + m) * QKVZ_N + ch]);
      if (own_ring) ring[((size_t)(pm % RING)) * CONV_ROWS + ch] = raw_b;
      const float win3 = bf16f(raw_b);
      float acc = 0.0f;
      acc = fma(w0, win0, acc);
      acc = fma(w1, win1, acc);
      acc = fma(w2, win2, acc);
      acc = fma(w3, win3, acc);
      xs[which][m][i] = rne_bf16(silu_f32(acc));
      win0 = win1;
      win1 = win2;
      win2 = win3;
    }
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // -------------------------------------------------------------------------
  // 2. This work-item's 8x2 state tile into registers. `sbase` is the tile's
  // first cell; +DIM steps one k-row, +SG the column pair's second column.
  // -------------------------------------------------------------------------
#if defined(LANE_BANDS)
  const size_t sbase = (size_t)h * DIM * DIM + (size_t)(lane * BAND_K) * DIM + (c * CHUNK_V + sgid);
#elif !defined(GDN_COLS) && !GDN_ROW1   // (GDN_COLS and GDN_ROW1 read theirs before section 1)
  const size_t sbase = (size_t)h * DIM * DIM + (size_t)(sgid * BAND_K) * DIM + (c * CHUNK_V + lane);
#endif
#if !defined(GDN_COLS) && !GDN_ROW1
  float S[BAND_K][VPW];
#ifdef SPEC_SLOTS
  const uint live = ctrl[CTRL_LIVE] % N_SLOTS;
  const __global float* restrict src = slot_base(state, state_spec, live);
#elif defined(ROW0) && ROW0 > 0
  const __global float* restrict src = state_x;   // the previous link's state (header, ROW0)
#elif !defined(BATCH_ROWS)
  const __global float* restrict src = state;
#endif
#ifndef BATCH_ROWS
  for (uint kk = 0; kk < BAND_K; ++kk) {
    S[kk][0] = src[sbase + (size_t)kk * DIM];
    S[kk][1] = src[sbase + (size_t)kk * DIM + SG];
  }
#endif
#endif

  const float negA = gdn_small[NEGA_OFF + h];      // the loader's -exp(A_log), fp32
  const float dt_bias = gdn_small[DTBIAS_OFF + h];

#if defined(DEFERRED) && !defined(BATCH_ROWS)
  // 2a. The previous step's committed rows (header, DEFERRED): its recurrence on its stored inputs, then the tile back.
#ifndef GDN_COLS
  if (n_rep) {   // the rows' kf reached rep_k before section 1's barrier
    const __global ushort* restrict pr = pend_at(pend, par);
    const __global float* restrict ps = (const __global float*)pr + PEND_S_OFF;
    for (uint r = 0; r < n_rep; ++r) {
      if (r > 0 && r % REP_ROWS == 0) {   // the next REP_ROWS rows' kf (n_rep is uniform: so are the barriers)
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint i = lid; i < min(n_rep - r, (uint)REP_ROWS) * DIM; i += WG_GDN)
          rep_k[i / DIM][i % DIM] = bf16f(pr[((r + i / DIM) * KHEADS + kh) * DIM + i % DIM]);
        barrier(CLK_LOCAL_MEM_FENCE);
      }
      const float decay = ps[(r * HEADS + h) * 2], beta = ps[(r * HEADS + h) * 2 + 1];
      for (uint kk = 0; kk < BAND_K; ++kk) {
        S[kk][0] *= decay;
        S[kk][1] *= decay;
      }
      float p0 = 0.0f, p1 = 0.0f;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rep_k[r % REP_ROWS][sgid * BAND_K + kk];
        p0 = fma(S[kk][0], kfv, p0);
        p1 = fma(S[kk][1], kfv, p1);
      }
      rep_red[r & 1][sgid][lane] = p0;
      rep_red[r & 1][sgid][lane + SG] = p1;
      barrier(CLK_LOCAL_MEM_FENCE);
      float kv0, kv1;
      band_sum(rep_red[r & 1], lane, &kv0, &kv1);
      const __global ushort* restrict pv = pr + PEND_V_OFF + (r * HEADS + h) * DIM + c * CHUNK_V;
      const float d0 = (bf16f(pv[lane]) - kv0) * beta;
      const float d1 = (bf16f(pv[lane + SG]) - kv1) * beta;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rep_k[r % REP_ROWS][sgid * BAND_K + kk];
        S[kk][0] = fma(kfv, d0, S[kk][0]);
        S[kk][1] = fma(kfv, d1, S[kk][1]);
      }
    }
    for (uint kk = 0; kk < BAND_K; ++kk) {
      state[sbase + (size_t)kk * DIM] = S[kk][0];
      state[sbase + (size_t)kk * DIM + SG] = S[kk][1];
    }
  }
#endif
  __global ushort* restrict pw = pend_at(pend, par ^ 1u);   // this step's rows' inputs
#endif

#if (defined(GDN_COLS) || GDN_ROW1) && !defined(GDN_PREP)
  // 3a. Every row's two l2norms, a sub-group a (row, q or k) (header, GDN_COLS): element i's square at lane i % SG,
  // word i / SG; the tree's strides 64, 32 and 16 add words within the lane, 8 .. 1 lanes by xor (lane i < stride adds
  // i + stride, the others the commuted sum, unread) - section 3a's terms, tree and rounding with no SLM between. Then
  // the rows' decay and beta, lane m of the last sub-group row m.
  for (uint t = sgid; t < 2 * n_act; t += WG_GDN / SG) {
#if GDN_ROW1
#pragma OPENCL FP_CONTRACT OFF
#endif
    const uint m = t >> 1, q = (t & 1) == 0;
    float x[DIM / SG], v[DIM / SG];
    __attribute__((opencl_unroll_hint))
    for (uint j = 0; j < DIM / SG; ++j) {
      x[j] = bf16f(xs[q ? 0 : 1][m][j * SG + lane]);
      v[j] = x[j] * x[j];
    }
    __attribute__((opencl_unroll_hint))
    for (uint stride = DIM / SG / 2; stride > 0; stride >>= 1)
      __attribute__((opencl_unroll_hint))
      for (uint j = 0; j < stride; ++j) v[j] += v[j + stride];
    float sum = v[0];
    __attribute__((opencl_unroll_hint))
    for (uint stride = SG / 2; stride > 0; stride >>= 1) sum += intel_sub_group_shuffle_xor(sum, stride);
    const float inv = 1.0f / sqrt(sub_group_broadcast(sum, 0) + 1e-6f);   // never rsqrt
    __attribute__((opencl_unroll_hint))
    for (uint j = 0; j < DIM / SG; ++j) {
      if (q) rq[m][j * SG + lane] = bf16f(rne_bf16(x[j] * inv)) * Q_SCALE;
      else rk[m][j * SG + lane] = bf16f(rne_bf16(x[j] * inv));
    }
  }
#ifdef GDN_COLS
  if (lid >= WG_GDN - SG && lid - (WG_GDN - SG) < n_act) {
    const uint m = lid - (WG_GDN - SG);
    const ushort a_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + h]);
    const ushort b_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + B_OFF + h]);
    hs[1][m] = 1.0f / (1.0f + exp(-bf16f(b_b)));
    hs[0][m] = exp(negA * softplus_f32(bf16f(a_b) + dt_bias));
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#elif defined(NORMS_BATCHED) && !defined(GDN_PREP)
  // 3a. Every row's l2norm (header, NORMS_BATCHED): section 3's terms, tree and rounding, row by row in SLM.
  for (uint m = 0; m < n_act; ++m) {
    if (lid < DIM) {
      const float t = bf16f(xs[0][m][lid]);
      rq[m][lid] = t * t;
    } else {
      const float t = bf16f(xs[1][m][lid - DIM]);
      rk[m][lid - DIM] = t * t;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // A step's 2 x n_act x stride sums are spread over the work-group (one each from stride 16 down), so the rows'
  // trees run side by side rather than one after another in a work-item.
  for (uint stride = DIM / 2; stride > 0; stride >>= 1) {
    const uint per = n_act * stride;
    for (uint w = lid; w < 2 * per; w += WG_GDN) {
      const uint r = w < per ? w : w - per, m = r / stride, i = r % stride;
      if (w < per) rq[m][i] += rq[m][i + stride];
      else rk[m][i] += rk[m][i + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid < n_act) {
    inv_qs[lid] = 1.0f / sqrt(rq[lid][0] + 1e-6f);   // never rsqrt
    inv_ks[lid] = 1.0f / sqrt(rk[lid][0] + 1e-6f);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint m = 0; m < n_act; ++m) {
    if (lid < DIM)
      rq[m][lid] = bf16f(rne_bf16(bf16f(xs[0][m][lid]) * inv_qs[m])) * Q_SCALE;
    else
      rk[m][lid - DIM] = bf16f(rne_bf16(bf16f(xs[1][m][lid - DIM]) * inv_ks[m]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#endif

  // -------------------------------------------------------------------------
  // 3. One token at a time: head scalars, l2norm, the recurrence.
  // -------------------------------------------------------------------------
#if defined(GDN_COLS) && defined(BATCH_ROWS)
  // A run a sequence, a work-item a column (header, GDN_COLS): a later run's state and replay, its rows' inputs to its
  // sequence's other parity at the run's row index, then its rows.
  for (uint m0 = 0; m0 < n_act;) {
    uint m1 = m0 + 1;
    while (m1 < n_act && !run_start(rows, m1)) ++m1;
    const uint pend_word = rows[m0 * BROW_WORDS + BROW_PEND];
    __global uchar* restrict sp = pend + (size_t)rows[m0 * BROW_WORDS + BROW_SLOT] * PEND_SEQ;
    const uint par = (pend_word >> 8) & 1u;
    if (own_col && m0 > 0)
      col_load_replay(S, state_at(state, state_pool, rows[m0 * BROW_WORDS + BROW_SRC]), pend_at(sp, par),
                      min(pend_word & 0xFFu, (uint)PR), h, kh, col, lane);
    __global ushort* restrict pw = pend_at(sp, par ^ 1u);
    if (c == 0)
      for (uint m = m0; m < m1; ++m) {
        const uint q = m - m0;
        if (lid < DIM) pw[PEND_V_OFF + (q * HEADS + h) * DIM + lid] = xs[2][m][lid];
        else if (h % V_PER_K == 0) pw[(q * KHEADS + kh) * DIM + lid - DIM] = (ushort)(as_uint(rk[m][lid - DIM]) >> 16);
        if (lid == 0) {
          __global float* restrict psw = (__global float*)pw + PEND_S_OFF + (q * HEADS + h) * 2;
          psw[0] = hs[0][m];
          psw[1] = hs[1][m];
        }
      }
    if (own_col) col_rows(S, m0, m1, rk, rq, xs[2], hs, gdn_o, h, col, lane);
    m0 = m1;
  }
#elif defined(DEFERRED) && defined(BATCH_ROWS)
  // A row step of several sequences, each run the one-sequence DEFERRED step on its own sequence (header, BATCH_ROWS
  // with DEFERRED): the head scalars of every row, then per run the replay of its committed rows, its rows' inputs
  // and the pipelined recurrence of the loop below. Runs are uniform across the work-group (the table), so are the
  // barriers; one more barrier at each run's start keeps rep_k / rep_red and the rows' SLM buffers apart between runs.
  float dec[M], bet[M];
  for (uint m = 0; m < n_act; ++m) {
#ifdef GDN_PREP
    dec[m] = prep[PREP_S + ((size_t)(row0 + m) * HEADS + h) * 2];
    bet[m] = prep[PREP_S + ((size_t)(row0 + m) * HEADS + h) * 2 + 1];
#else
    const ushort a_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + h]);
    const ushort b_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + B_OFF + h]);
    bet[m] = 1.0f / (1.0f + exp(-bf16f(b_b)));
    dec[m] = exp(negA * softplus_f32(bf16f(a_b) + dt_bias));
#endif
  }
  for (uint m0 = 0; m0 < n_act;) {
    uint m1 = m0 + 1;
    while (m1 < n_act && !run_start(rows, m1)) ++m1;
    __global float* restrict st = state_at(state, state_pool, rows[m0 * BROW_WORDS + BROW_SRC]);
    __global uchar* restrict sp = pend + (size_t)rows[m0 * BROW_WORDS + BROW_SLOT] * PEND_SEQ;
    const uint pend_word = rows[m0 * BROW_WORDS + BROW_PEND];
    const uint par = (pend_word >> 8) & 1u;
    const uint n_rep = min(pend_word & 0xFFu, (uint)PR);
    for (uint kk = 0; kk < BAND_K; ++kk) {
      S[kk][0] = st[sbase + (size_t)kk * DIM];
      S[kk][1] = st[sbase + (size_t)kk * DIM + SG];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const __global ushort* restrict pr = pend_at(sp, par);
    if (n_rep) {   // section 2a, on this run's sequence
      const __global float* restrict ps = (const __global float*)pr + PEND_S_OFF;
      for (uint i = lid; i < min(n_rep, (uint)REP_ROWS) * DIM; i += WG_GDN)
        rep_k[i / DIM][i % DIM] = bf16f(pr[((i / DIM) * KHEADS + kh) * DIM + i % DIM]);
      barrier(CLK_LOCAL_MEM_FENCE);
#ifdef LANE_BANDS
      for (uint r = 0; r < n_rep; ++r) {
        if (r > 0 && r % REP_ROWS == 0) {
          barrier(CLK_LOCAL_MEM_FENCE);
          for (uint i = lid; i < min(n_rep - r, (uint)REP_ROWS) * DIM; i += WG_GDN)
            rep_k[i / DIM][i % DIM] = bf16f(pr[((r + i / DIM) * KHEADS + kh) * DIM + i % DIM]);
          barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float decay = ps[(r * HEADS + h) * 2], beta = ps[(r * HEADS + h) * 2 + 1];
        for (uint kk = 0; kk < BAND_K; ++kk) {
          S[kk][0] *= decay;
          S[kk][1] *= decay;
        }
        float p0 = 0.0f, p1 = 0.0f;
        for (uint kk = 0; kk < BAND_K; ++kk) {
          const float kfv = rep_k[r % REP_ROWS][lane * BAND_K + kk];
          p0 = fma(S[kk][0], kfv, p0);
          p1 = fma(S[kk][1], kfv, p1);
        }
        const float kv0 = band_xor(p0), kv1 = band_xor(p1);
        const __global ushort* restrict pv = pr + PEND_V_OFF + (r * HEADS + h) * DIM + c * CHUNK_V;
        const float d0 = (bf16f(pv[sgid]) - kv0) * beta;
        const float d1 = (bf16f(pv[sgid + SG]) - kv1) * beta;
        for (uint kk = 0; kk < BAND_K; ++kk) {
          const float kfv = rep_k[r % REP_ROWS][lane * BAND_K + kk];
          S[kk][0] = fma(kfv, d0, S[kk][0]);
          S[kk][1] = fma(kfv, d1, S[kk][1]);
        }
      }
      for (uint kk = 0; kk < BAND_K; ++kk) {
        st[sbase + (size_t)kk * DIM] = S[kk][0];
        st[sbase + (size_t)kk * DIM + SG] = S[kk][1];
      }
    }
    __global ushort* restrict pw = pend_at(sp, par ^ 1u);
    if (c == 0)   // the run's rows' recurrence inputs, at the run's row index (header, DEFERRED)
      for (uint m = m0; m < m1; ++m) {
        const uint q = m - m0;
        if (lid < DIM) pw[PEND_V_OFF + (q * HEADS + h) * DIM + lid] = xs[2][m][lid];
        else if (h % V_PER_K == 0) pw[(q * KHEADS + kh) * DIM + lid - DIM] = (ushort)(as_uint(rk[m][lid - DIM]) >> 16);
        if (lid == 0) {
          __global float* restrict psw = (__global float*)pw + PEND_S_OFF + (q * HEADS + h) * 2;
          psw[0] = dec[m];
          psw[1] = bet[m];
        }
      }
    for (uint m = m0; m < m1; ++m) {   // the DEFERRED loop's operations on S, row by row, the trees in the sub-group
      for (uint kk = 0; kk < BAND_K; ++kk) {
        S[kk][0] *= dec[m];
        S[kk][1] *= dec[m];
      }
      float p0 = 0.0f, p1 = 0.0f;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rk[m][lane * BAND_K + kk];
        p0 = fma(S[kk][0], kfv, p0);
        p1 = fma(S[kk][1], kfv, p1);
      }
      const float kv0 = band_xor(p0), kv1 = band_xor(p1);
      const float d0 = (bf16f(xs[2][m][c * CHUNK_V + sgid]) - kv0) * bet[m];
      const float d1 = (bf16f(xs[2][m][c * CHUNK_V + sgid + SG]) - kv1) * bet[m];
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rk[m][lane * BAND_K + kk];
        S[kk][0] = fma(kfv, d0, S[kk][0]);
        S[kk][1] = fma(kfv, d1, S[kk][1]);
      }
      float r0 = 0.0f, r1 = 0.0f;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float qfv = rq[m][lane * BAND_K + kk];
        r0 = fma(qfv, S[kk][0], r0);
        r1 = fma(qfv, S[kk][1], r1);
      }
      const float o0 = band_xor(r0), o1 = band_xor(r1);
      if (lane == 0) {
        __global float* restrict op = gdn_o + ((size_t)m * HEADS + h) * DIM + c * CHUNK_V;
        op[sgid] = o0;
        op[sgid + SG] = o1;
      }
    }
#else
      for (uint r = 0; r < n_rep; ++r) {
        if (r > 0 && r % REP_ROWS == 0) {
          barrier(CLK_LOCAL_MEM_FENCE);
          for (uint i = lid; i < min(n_rep - r, (uint)REP_ROWS) * DIM; i += WG_GDN)
            rep_k[i / DIM][i % DIM] = bf16f(pr[((r + i / DIM) * KHEADS + kh) * DIM + i % DIM]);
          barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float decay = ps[(r * HEADS + h) * 2], beta = ps[(r * HEADS + h) * 2 + 1];
        for (uint kk = 0; kk < BAND_K; ++kk) {
          S[kk][0] *= decay;
          S[kk][1] *= decay;
        }
        float p0 = 0.0f, p1 = 0.0f;
        for (uint kk = 0; kk < BAND_K; ++kk) {
          const float kfv = rep_k[r % REP_ROWS][sgid * BAND_K + kk];
          p0 = fma(S[kk][0], kfv, p0);
          p1 = fma(S[kk][1], kfv, p1);
        }
        rep_red[r & 1][sgid][lane] = p0;
        rep_red[r & 1][sgid][lane + SG] = p1;
        barrier(CLK_LOCAL_MEM_FENCE);
        float kv0, kv1;
        band_sum(rep_red[r & 1], lane, &kv0, &kv1);
        const __global ushort* restrict pv = pr + PEND_V_OFF + (r * HEADS + h) * DIM + c * CHUNK_V;
        const float d0 = (bf16f(pv[lane]) - kv0) * beta;
        const float d1 = (bf16f(pv[lane + SG]) - kv1) * beta;
        for (uint kk = 0; kk < BAND_K; ++kk) {
          const float kfv = rep_k[r % REP_ROWS][sgid * BAND_K + kk];
          S[kk][0] = fma(kfv, d0, S[kk][0]);
          S[kk][1] = fma(kfv, d1, S[kk][1]);
        }
      }
      for (uint kk = 0; kk < BAND_K; ++kk) {
        st[sbase + (size_t)kk * DIM] = S[kk][0];
        st[sbase + (size_t)kk * DIM + SG] = S[kk][1];
      }
    }
    __global ushort* restrict pw = pend_at(sp, par ^ 1u);
    if (c == 0)   // the run's rows' recurrence inputs, at the run's row index (header, DEFERRED)
      for (uint m = m0; m < m1; ++m) {
        const uint q = m - m0;
        if (lid < DIM) pw[PEND_V_OFF + (q * HEADS + h) * DIM + lid] = xs[2][m][lid];
        else if (h % V_PER_K == 0) pw[(q * KHEADS + kh) * DIM + lid - DIM] = (ushort)(as_uint(rk[m][lid - DIM]) >> 16);
        if (lid == 0) {
          __global float* restrict psw = (__global float*)pw + PEND_S_OFF + (q * HEADS + h) * 2;
          psw[0] = dec[m];
          psw[1] = bet[m];
        }
      }
    for (uint kk = 0; kk < BAND_K; ++kk) {   // the run's first row: its decay and kv partials
      S[kk][0] *= dec[m0];
      S[kk][1] *= dec[m0];
    }
    {
      float p0 = 0.0f, p1 = 0.0f;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rk[m0][sgid * BAND_K + kk];
        p0 = fma(S[kk][0], kfv, p0);
        p1 = fma(S[kk][1], kfv, p1);
      }
      kv_red[m0 & 1][sgid][lane] = p0;
      kv_red[m0 & 1][sgid][lane + SG] = p1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint m = m0; m < m1; ++m) {   // the DEFERRED loop below, over the run's rows
      float kv0, kv1;
      band_sum(kv_red[m & 1], lane, &kv0, &kv1);
      const float d0 = (bf16f(xs[2][m][c * CHUNK_V + lane]) - kv0) * bet[m];
      const float d1 = (bf16f(xs[2][m][c * CHUNK_V + lane + SG]) - kv1) * bet[m];
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rk[m][sgid * BAND_K + kk];
        S[kk][0] = fma(kfv, d0, S[kk][0]);
        S[kk][1] = fma(kfv, d1, S[kk][1]);
      }
      float r0 = 0.0f, r1 = 0.0f;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float qfv = rq[m][sgid * BAND_K + kk];
        r0 = fma(qfv, S[kk][0], r0);
        r1 = fma(qfv, S[kk][1], r1);
      }
      o_red[m & 1][sgid][lane] = r0;
      o_red[m & 1][sgid][lane + SG] = r1;
      if (m + 1 < m1) {
        for (uint kk = 0; kk < BAND_K; ++kk) {
          S[kk][0] *= dec[m + 1];
          S[kk][1] *= dec[m + 1];
        }
        float p0 = 0.0f, p1 = 0.0f;
        for (uint kk = 0; kk < BAND_K; ++kk) {
          const float kfv = rk[m + 1][sgid * BAND_K + kk];
          p0 = fma(S[kk][0], kfv, p0);
          p1 = fma(S[kk][1], kfv, p1);
        }
        kv_red[(m + 1) & 1][sgid][lane] = p0;
        kv_red[(m + 1) & 1][sgid][lane + SG] = p1;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (sgid == 0) {
        float o0, o1;
        band_sum(o_red[m & 1], lane, &o0, &o1);
        __global float* restrict op = gdn_o + ((size_t)m * HEADS + h) * DIM + c * CHUNK_V;
        op[lane] = o0;
        op[lane + SG] = o1;
      }
    }
#endif
    m0 = m1;
  }
#elif defined(GDN_COLS)
  // A work-item a column (header, GDN_COLS): the pending rows, then the rows.
  if (c == 0)   // every row's recurrence inputs (header, DEFERRED): v by every head, kf by the k-head's first
    for (uint m = 0; m < n_act; ++m) {
      if (lid < DIM) pw[PEND_V_OFF + (m * HEADS + h) * DIM + lid] = xs[2][m][lid];
      else if (h % V_PER_K == 0) pw[(m * KHEADS + kh) * DIM + lid - DIM] = (ushort)(as_uint(rk[m][lid - DIM]) >> 16);
      if (lid == 0) {
        __global float* restrict psw = (__global float*)pw + PEND_S_OFF + (m * HEADS + h) * 2;
        psw[0] = hs[0][m];
        psw[1] = hs[1][m];
      }
    }
#ifdef TREE
  if (own_col && n_act) col_tree(S, tr, n_act, rk, rq, xs[2], hs, gdn_o, tree_x, h, col, lane);
#else
  if (own_col && n_act) col_rows(S, 0, n_act, rk, rq, xs[2], hs, gdn_o, h, col, lane);
#endif
#elif defined(DEFERRED)
  // The DEFERRED builds (M = 1 too): the same operations on S in the same order, one barrier a row instead of two. Row m's
  // o partials (from S after its update) and row m + 1's kv partials (from S after row m + 1's decay - the next
  // operation on S either way) go to SLM together, before one barrier; then every work-item takes row m + 1's kv tree
  // and subgroup 0 row m's o tree. kv_red / o_red are by row parity: a row writes the buffers row m - 2 read, and every
  // work-item has passed row m - 1's barrier, after its last read of them, before that write.
  float dec[M], bet[M];
  for (uint m = 0; m < n_act; ++m) {   // head scalars, as the per-row loop computes them
    const ushort a_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + h]);
    const ushort b_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + B_OFF + h]);
    bet[m] = 1.0f / (1.0f + exp(-bf16f(b_b)));
    dec[m] = exp(negA * softplus_f32(bf16f(a_b) + dt_bias));
  }
  if (c == 0)   // every row's recurrence inputs (header, DEFERRED): v by every head, kf by the k-head's first
    for (uint m = 0; m < n_act; ++m) {
      if (lid < DIM) pw[PEND_V_OFF + (PROW(m) * HEADS + h) * DIM + lid] = xs[2][m][lid];
      else if (h % V_PER_K == 0) pw[(PROW(m) * KHEADS + kh) * DIM + lid - DIM] = (ushort)(as_uint(rk[m][lid - DIM]) >> 16);
      if (lid == 0) {
        __global float* restrict psw = (__global float*)pw + PEND_S_OFF + (PROW(m) * HEADS + h) * 2;
        psw[0] = dec[m];
        psw[1] = bet[m];
      }
    }
  if (n_act) {   // row 0's decay and kv partials
    for (uint kk = 0; kk < BAND_K; ++kk) {
      S[kk][0] *= dec[0];
      S[kk][1] *= dec[0];
    }
    float p0 = 0.0f, p1 = 0.0f;
    for (uint kk = 0; kk < BAND_K; ++kk) {
      const float kfv = rk[0][sgid * BAND_K + kk];
      p0 = fma(S[kk][0], kfv, p0);
      p1 = fma(S[kk][1], kfv, p1);
    }
    kv_red[0][sgid][lane] = p0;
    kv_red[0][sgid][lane + SG] = p1;
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (uint m = 0; m < n_act; ++m) {
    float kv0, kv1;
    band_sum(kv_red[m & 1], lane, &kv0, &kv1);
    const float d0 = (bf16f(xs[2][m][c * CHUNK_V + lane]) - kv0) * bet[m];
    const float d1 = (bf16f(xs[2][m][c * CHUNK_V + lane + SG]) - kv1) * bet[m];
    for (uint kk = 0; kk < BAND_K; ++kk) {          // S[k][v] += kf[k]·Δ[v]
      const float kfv = rk[m][sgid * BAND_K + kk];
      S[kk][0] = fma(kfv, d0, S[kk][0]);
      S[kk][1] = fma(kfv, d1, S[kk][1]);
    }
    float r0 = 0.0f, r1 = 0.0f;                     // o[v] = Σ_k qf[k]·S[k][v]
    for (uint kk = 0; kk < BAND_K; ++kk) {
      const float qfv = rq[m][sgid * BAND_K + kk];
      r0 = fma(qfv, S[kk][0], r0);
      r1 = fma(qfv, S[kk][1], r1);
    }
    o_red[m & 1][sgid][lane] = r0;
    o_red[m & 1][sgid][lane + SG] = r1;
    if (m + 1 < n_act) {                            // row m + 1: S *= exp(g), its kv partials
      for (uint kk = 0; kk < BAND_K; ++kk) {
        S[kk][0] *= dec[m + 1];
        S[kk][1] *= dec[m + 1];
      }
      float p0 = 0.0f, p1 = 0.0f;
      for (uint kk = 0; kk < BAND_K; ++kk) {
        const float kfv = rk[m + 1][sgid * BAND_K + kk];
        p0 = fma(S[kk][0], kfv, p0);
        p1 = fma(S[kk][1], kfv, p1);
      }
      kv_red[(m + 1) & 1][sgid][lane] = p0;
      kv_red[(m + 1) & 1][sgid][lane + SG] = p1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid == 0) {
      float o0, o1;
      band_sum(o_red[m & 1], lane, &o0, &o1);
      __global float* restrict op = gdn_o + ((size_t)m * HEADS + h) * DIM + c * CHUNK_V;
      op[lane] = o0;
      op[lane + SG] = o1;
    }
  }
#else
  for (uint m = 0; m < n_act; ++m) {
#ifdef BATCH_ROWS
    if (run_start(rows, m)) {   // a slot's first row: its tile from GDN state index src
      const __global float* src = state_at(state, state_pool, rows[m * BROW_WORDS + BROW_SRC]);
      for (uint kk = 0; kk < BAND_K; ++kk) {
        S[kk][0] = src[sbase + (size_t)kk * DIM];
        S[kk][1] = src[sbase + (size_t)kk * DIM + SG];
      }
    }
#endif
    // Head scalars - fp32 from the a‖b linear's bf16 outputs. Every work-item
    // computes them from the same words, so they agree bit for bit.
    const ushort a_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + h]);        // ref: a_b
    const ushort b_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + B_OFF + h]);  // ref: b_b
    const float g = negA * softplus_f32(bf16f(a_b) + dt_bias);
    const float beta = 1.0f / (1.0f + exp(-bf16f(b_b)));
    const float decay = exp(g);

#ifndef NORMS_BATCHED
    // l2norm over the 128-wide q and k: one term per lane, then 128 -> 1.
    if (lid < DIM) {
      const float t = bf16f(xs[0][m][lid]);
      rq[lid] = t * t;                     // one term per lane: a plain multiply
    } else {
      const float t = bf16f(xs[1][m][lid - DIM]);
      rk[lid - DIM] = t * t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = DIM / 2; stride > 0; stride >>= 1) {
      if (lid < stride) rq[lid] += rq[lid + stride];
      else if (lid >= DIM && lid < DIM + stride) rk[lid - DIM] += rk[lid - DIM + stride];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv_q = 1.0f / sqrt(rq[0] + 1e-6f);   // never rsqrt
    const float inv_k = 1.0f / sqrt(rk[0] + 1e-6f);
    if (lid < DIM)
      qf_s[lid] = bf16f(rne_bf16(bf16f(xs[0][m][lid]) * inv_q)) * Q_SCALE;   // ref: qf, scaled after the round
    else
      kf_s[lid - DIM] = bf16f(rne_bf16(bf16f(xs[1][m][lid - DIM]) * inv_k)); // ref: kf, not scaled
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

#ifdef DEFERRED
    if (c == 0) {   // row m's recurrence inputs (header, DEFERRED): v by every head, kf by the k-head's first
      if (lid < DIM) pw[PEND_V_OFF + (m * HEADS + h) * DIM + lid] = xs[2][m][lid];
      else if (h % V_PER_K == 0) pw[(m * KHEADS + kh) * DIM + lid - DIM] = (ushort)(as_uint(KF(lid - DIM)) >> 16);
      if (lid == 0) {
        __global float* restrict psw = (__global float*)pw + PEND_S_OFF + (m * HEADS + h) * 2;
        psw[0] = decay;
        psw[1] = beta;
      }
    }
#endif
    // The recurrence (docs/03-models.md), pure fp32 - nothing below rounds.
    for (uint kk = 0; kk < BAND_K; ++kk) {          // S *= exp(g)
      S[kk][0] *= decay;
      S[kk][1] *= decay;
    }

    float p0 = 0.0f, p1 = 0.0f;                     // kv[v] = Σ_k S[k][v]·kf[k]
    for (uint kk = 0; kk < BAND_K; ++kk) {          // ascending kk within the band
      const float kfv = KF(sgid * BAND_K + kk);
      p0 = fma(S[kk][0], kfv, p0);
      p1 = fma(S[kk][1], kfv, p1);
    }
    KVR[sgid][lane] = p0;
    KVR[sgid][lane + SG] = p1;
    barrier(CLK_LOCAL_MEM_FENCE);
#ifdef NORMS_BATCHED
    float kv0, kv1;   // every work-item takes its columns' tree itself
    band_sum(KVR, lane, &kv0, &kv1);
#else
    for (uint stride = SG / 2; stride > 0; stride >>= 1) {
      if (sgid < stride) {
        KVR[sgid][lane] += KVR[sgid + stride][lane];
        KVR[sgid][lane + SG] += KVR[sgid + stride][lane + SG];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float kv0 = KVR[0][lane], kv1 = KVR[0][lane + SG];
#endif

    // Δ[v] = (v − kv)·β, then the rank-1 update, both entirely local to the
    // work-item's own columns.
    const float d0 = (bf16f(xs[2][m][c * CHUNK_V + lane]) - kv0) * beta;
    const float d1 = (bf16f(xs[2][m][c * CHUNK_V + lane + SG]) - kv1) * beta;
    for (uint kk = 0; kk < BAND_K; ++kk) {          // S[k][v] += kf[k]·Δ[v]
      const float kfv = KF(sgid * BAND_K + kk);
      S[kk][0] = fma(kfv, d0, S[kk][0]);
      S[kk][1] = fma(kfv, d1, S[kk][1]);
    }

    float r0 = 0.0f, r1 = 0.0f;                     // o[v] = Σ_k qf[k]·S[k][v]
    for (uint kk = 0; kk < BAND_K; ++kk) {
      const float qfv = QF(sgid * BAND_K + kk);
      r0 = fma(qfv, S[kk][0], r0);
      r1 = fma(qfv, S[kk][1], r1);
    }
    OR[sgid][lane] = r0;
    OR[sgid][lane + SG] = r1;
    barrier(CLK_LOCAL_MEM_FENCE);
#ifdef NORMS_BATCHED
    if (sgid == 0) {   // subgroup 0 takes the tree and writes the work-group's 32 columns, fp32
      float o0, o1;
      band_sum(OR, lane, &o0, &o1);
      __global float* restrict op = gdn_o + ((size_t)m * HEADS + h) * DIM + c * CHUNK_V;
      op[lane] = o0;
      op[lane + SG] = o1;
    }
#else
    for (uint stride = SG / 2; stride > 0; stride >>= 1) {
      if (sgid < stride) {
        OR[sgid][lane] += OR[sgid + stride][lane];
        OR[sgid][lane + SG] += OR[sgid + stride][lane + SG];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sgid == 0) {   // 16 lanes x 2 = the work-group's 32 columns, fp32
      __global float* restrict op = gdn_o + ((size_t)m * HEADS + h) * DIM + c * CHUNK_V;
      op[lane] = OR[0][lane];
      op[lane + SG] = OR[0][lane + SG];
    }
#endif
#ifdef SPEC_SLOTS
#ifdef PROBE_ONE_STORE
    if (m == 0)   // probe only: one slot write a step, the traffic a deferred commit would leave
#endif
    {   // the state after row m, into its slot (header, SPEC_SLOTS)
      __global float* restrict dst = slot_base(state, state_spec, (live + m) % N_SLOTS);
      for (uint kk = 0; kk < BAND_K; ++kk) {
        dst[sbase + (size_t)kk * DIM] = S[kk][0];
        dst[sbase + (size_t)kk * DIM + SG] = S[kk][1];
      }
    }
#endif
#ifdef BATCH_ROWS
    {   // the state after row m, into GDN state index dst (header, BATCH_ROWS)
      __global float* dst = state_at(state, state_pool, rows[m * BROW_WORDS + BROW_DST]);
      for (uint kk = 0; kk < BAND_K; ++kk) {
        dst[sbase + (size_t)kk * DIM] = S[kk][0];
        dst[sbase + (size_t)kk * DIM + SG] = S[kk][1];
      }
    }
#endif
#ifndef NORMS_BATCHED
    barrier(CLK_LOCAL_MEM_FENCE);   // the next token reuses rq/rk/kv_red/o_red
#endif
  }
#endif

  // -------------------------------------------------------------------------
  // 4. The tile goes back once, after every token of this step.
  // -------------------------------------------------------------------------
#if !defined(SPEC_SLOTS) && !defined(BATCH_ROWS) && !defined(DEFERRED)
  for (uint kk = 0; kk < BAND_K; ++kk) {
    state[sbase + (size_t)kk * DIM] = S[kk][0];
    state[sbase + (size_t)kk * DIM + SG] = S[kk][1];
  }
#endif
#ifdef ROW0
  // A link's state after its rows, for the next link (header, ROW0); each work-item its own cells, as `state`.
  for (uint kk = 0; kk < BAND_K; ++kk) {
    state_x[sbase + (size_t)kk * DIM] = S[kk][0];
    state_x[sbase + (size_t)kk * DIM + SG] = S[kk][1];
  }
#endif
}

#ifdef GDN_PREP
// The rows' conv, norms and head scalars (header, GDN_PREP): work-group (k-head kh, row m) of the list, grid
// (KHEADS, WIDE_ROWS); a row past n_active returns.
__attribute__((reqd_work_group_size(WG_GDN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void gdn_rows_prep(__global const uint* restrict ctrl, __global const float* restrict qkvz_partials,
                            __global const float* restrict ab_out, __global const float* restrict gdn_small,
                            __global ushort* restrict conv_ring, __global ushort* restrict ring_pool,
                            __global const uint* restrict rows, __global float* restrict prep) {
  const uint kh = get_group_id(0), m = get_group_id(1), lid = get_local_id(0);
  const uint n_tot = min(ctrl[CTRL_NACT], (uint)WIDE_ROWS);
  if (m >= n_tot) return;                  // uniform
  uint r0 = m;                             // the row's run's first row
  while (!run_start(rows, r0)) --r0;
  const uint pm = rows[m * BROW_WORDS + BROW_POS];
  __global ushort* ring = ring_at(conv_ring, ring_pool, rows[m * BROW_WORDS + BROW_SLOT]);
  __local ushort xq[DIM], xk[DIM];
  __local float sq[DIM], sk[DIM];
  for (uint cid = lid; cid < (2 + V_PER_K) * DIM; cid += WG_GDN) {
    const uint which = cid < DIM ? 0u : cid < 2 * DIM ? 1u : 2u, i = cid % DIM;
    const uint hv = kh * V_PER_K + (cid - 2 * DIM) / DIM;   // which 2: the v-head
    const uint ch = which == 0 ? (Q_OFF + kh * DIM + i) : which == 1 ? (K_OFF + kh * DIM + i) : (V_OFF + hv * DIM + i);
    const __global float* restrict w = gdn_small + (size_t)ch * CONV_TAPS;
    float win[3];                          // positions pm - 3, pm - 2, pm - 1
    for (uint t = 0; t < 3; ++t) {
      const uint back = 3 - t;
      if (m >= r0 + back)                  // the run's own earlier row: its raw bf16 from the partials
        win[t] = bf16f(rne_bf16(qkvz_partials[(size_t)(m - back) * QKVZ_N + ch]));
      else {
        const int p = (int)pm - (int)back;
        win[t] = p < 0 ? 0.0f : bf16f(ring[((size_t)((uint)p % RING)) * CONV_ROWS + ch]);
      }
    }
    const ushort raw_b = rne_bf16(qkvz_partials[(size_t)m * QKVZ_N + ch]);
    ring[((size_t)(pm % RING)) * CONV_ROWS + ch] = raw_b;
    float acc = 0.0f;
    acc = fma(w[0], win[0], acc);
    acc = fma(w[1], win[1], acc);
    acc = fma(w[2], win[2], acc);
    acc = fma(w[3], bf16f(raw_b), acc);
    const ushort x = rne_bf16(silu_f32(acc));
    if (which == 0) xq[i] = x;
    else if (which == 1) xk[i] = x;
    else ((__global ushort*)prep)[PREP_V + ((size_t)m * HEADS + hv) * DIM + i] = x;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < DIM) {
    const float t = bf16f(xq[lid]);
    sq[lid] = t * t;
  } else {
    const float t = bf16f(xk[lid - DIM]);
    sk[lid - DIM] = t * t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = DIM / 2; stride > 0; stride >>= 1) {
    if (lid < stride) sq[lid] += sq[lid + stride];
    else if (lid >= DIM && lid - DIM < stride) sk[lid - DIM] += sk[lid - DIM + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float inv_q = 1.0f / sqrt(sq[0] + 1e-6f);   // never rsqrt
  const float inv_k = 1.0f / sqrt(sk[0] + 1e-6f);
  if (lid < DIM)
    prep[((size_t)m * (HEADS / V_PER_K) + kh) * DIM + lid] = bf16f(rne_bf16(bf16f(xq[lid]) * inv_q)) * Q_SCALE;
  else
    prep[PREP_KF + ((size_t)m * (HEADS / V_PER_K) + kh) * DIM + lid - DIM] =
        bf16f(rne_bf16(bf16f(xk[lid - DIM]) * inv_k));
  if (lid < V_PER_K) {
    const uint hv = kh * V_PER_K + lid;
    const ushort a_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + hv]);
    const ushort b_b = rne_bf16(ab_out[(size_t)m * AB_STRIDE + B_OFF + hv]);
    const float negA = gdn_small[NEGA_OFF + hv], dt_bias = gdn_small[DTBIAS_OFF + hv];
    prep[PREP_S + ((size_t)m * HEADS + hv) * 2] = exp(negA * softplus_f32(bf16f(a_b) + dt_bias));
    prep[PREP_S + ((size_t)m * HEADS + hv) * 2 + 1] = 1.0f / (1.0f + exp(-bf16f(b_b)));
  }
}
#endif
