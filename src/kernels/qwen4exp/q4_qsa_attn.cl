// q4_qsa_attn.cl - Qwen3.8-Flash-Next's QSA decode attention over a SELECTED position list:
// one kernel at every depth - below 2052 visible positions the list is the identity;
// v2's structure (attn_v2.cl / kol_attn.cl: waves of 16 positions, sub-group block reads of K, a fixed-order
// online softmax in fp32, the slices merged ascending) carried to a gathered list. attn_v2.cl and kol_attn.cl are
// untouched.
//
//   q4_qsa_attn(ctrl, attn_q, kv_k, kv_v, list, part)          grid (KV_HEADS, TGT, M), WG 256
//   q4_qsa_reduce(ctrl, part, attn_gate, list, attn_out)       grid (Q_HEADS, M),       WG 256
//     attn_q     fp32 [M][24][256]       attn_prep's q (normed, partial RoPE at p; fp32)
//     attn_gate  fp32 [M][24][256]       attn_prep's gate columns (bf16 values)
//     kv_k/kv_v  bf16 [max_len][2][256]  this layer's cache, rows by position
//     list       u32 [M][LIST_ROW]       q4_qsa_select's row: positions ascending [0, count), count at COUNT_W
//     part       fp32 [24][TGT][M][258]  {mx, sm, acc[256]} per (q head, slice, row)
//     attn_out   bf16 [M][6144]          o_proj's input
//
// **The slices:** row m's list of c positions is cut into contiguous slices of ppw = max(16, roundup16(ceil(c /
// TGT))) list entries (whole 16-position waves), slice blk = entries [blk ppw, min(c, (blk + 1) ppw)); a slice past
// c exits whole. A work-group owns one (kv head j, slice, row): work-item d = dim d (16 sub-groups x 16 lanes), the
// 12 q heads of kv head j (GQA 12) in SLM. A wave: sub-group sg owns list entry w0 + sg - its position read from
// the list, its K row two sub-group block reads (dims lane + 16 t, t = 0..15) - and for each q head the 16-fma dot
// (t ascending) then the 16-lane shuffle tree; the 12 x 16 raw dots go through SLM; then sub-group qh runs q head
// qh's online softmax over the wave once for the work-group: scores x 1/16, nmx = max(mx, wave max), resc = exp(mx -
// nmx), weights exp(s - nmx) (lane s), sm = fma(sm, resc, sum ascending); the weights and resc go through SLM and every
// work-item takes acc = fma(acc, resc, sum_s w_s v_s ascending) - with the V value of dim d read per position (a
// gathered row: one coalesced 512 B row per position across the work-group). Positions are consumed in list order = ascending (the reference's masked-row order).
// **q4_qsa_reduce:** the row's live slices merged ascending (kol_attn_reduce's merge), o = acc / sm, then the
// reference's tail: out = rne(f32(rne(o)) x rne(sigmoid(gate))) (`attn_output * torch.sigmoid(gate)` in bf16,
// M:889-892; the sigmoid through exp_torch, Sleef's expf u10).
//
// Flash keeps the probabilities in fp32 (one rounding at the end). Card only: sub-group shuffles,
// reductions and block reads.
//
// **KV8** (`--kv-cache int8`; the `_KV8` binaries, unset in every other): the rotated int8 cache
// (kv8_scheme.h, src/common/kv8.h's scheme: kv8.cl's attn_prep_kv8 writes it at this family's heads). attn_q is the
// ROTATED q (fp32); kv_k / kv_v are int8 [max_len][KV_HEADS][256] with fp16 scales k_scale / v_scale
// [max_len][KV_HEADS] (two more arguments, last). A position's K row is one 16-byte block read a lane (the same dims a
// lane as the bf16 form's two reads); the 16-fma dot runs on the integer codes (exact in fp32) and the lane-reduced
// dot is multiplied by the key's scale, then by 1/16. V of dim d at a position is code x scale (exact in fp32): a
// wave's 16 positions and V scales one a lane, each position's codes one block read a sub-group. A wave's reads
// (K, V and their scales) are issued while the wave before it computes, none under a branch. The
// reduce un-rotates o = acc / sm per head (kv8_scheme.h's 256-point form: FWHT(s (.) o) / 16, fp32) before the gate.
// q4_qsa_attn_ref.h's twin is kv8.h's arithmetic in the same order.
//
// **KV_PAGED** (the KV page in positions, runtime::kKvPage; undefined on every other command line): kv_k / kv_v (and the
// int8 scales) are the layer's whole cache of the KV page pool and a last argument `pages` maps its pages - list
// position p is cache row pages[p / KV_PAGED] x KV_PAGED + p % KV_PAGED. The lists stay positions; every value read and
// every order is the contiguous kernel's.
//
// **RUNS** (with KV_PAGED; undefined on every other command line): the list over several requests' runs in one launch
// of the build at the list's rows (M). The segment table is two words after the other arguments: byte z of `run_r0`
// is request z's first row in the list and byte z of `run_n` its rows (the runs back to back, RUNS 4, 8 or 16 of them:
// src/kernels/runs_table.h); row m is the last run's whose first row is at or below it. Its Control (n_active) and page
// table are that request's - request 0's the plain arguments, 1.. the RUNS - 1 after them (q4_qsa_attn: ctrl1.. then
// pages1..; q4_qsa_reduce: ctrl1..) - and
// it runs while its row in the run is below the run's rows and its n_active; attn_q, the list, the partials, the gate and
// attn_out are the list's rows. A work-group's code is the one-request kernel's at that row, so every row is bitwise
// its request's own launch.
#if defined(RUNS) && !defined(KV_PAGED)
#error "q4_qsa_attn RUNS: the pool form (KV_PAGED)"
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef M
#define M 1
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "q4_qsa_attn: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#if !defined(TGT) || !defined(LIST_ROW) || !defined(COUNT_W)
#error "q4_qsa_attn: TGT, LIST_ROW and COUNT_W must be defined (kernels::qwen4exp)"
#endif
#if M < 1 || M > 64
#error "q4_qsa_attn: M is 1..64"
#endif
// a tensor-parallel card's heads (12 q / 1 kv) come in as -DQ4_Q_HEADS / -DQ4_KV_HEADS; unset, one card's.
#ifdef Q4_Q_HEADS
#define Q_HEADS Q4_Q_HEADS
#define KV_HEADS Q4_KV_HEADS
#else
#define Q_HEADS 24
#define KV_HEADS 2
#endif
#ifndef GQA
#define GQA 12
#endif
#ifndef HD
#define HD 256
#endif
#define OUT_N (Q_HEADS * HD)
#define WAVE_P 16
#define SG 16
#define NSG (HD / SG)          /* 16 sub-groups: one position of the wave each */
#define PER_LANE (HD / SG)     /* 16 elements of a 256-dim dot per lane */
#define PART (HD + 2)
#define WG HD
#ifndef SSCALE
#define SSCALE 0.0625f         /* 1 / sqrt(256) */
#endif
// KV8_SSCALE_KS (the int8 cache): the scores' SSCALE folded into each key's scale once a wave, (a x ks) x 1/16 ->
// a x (ks x 1/16): exact for a power-of-two SSCALE away from the denormals, so the scores' bits are unchanged.
#ifndef KV8_SSCALE_KS
#define KV8_SSCALE_KS 1
#endif
// a slice's most list entries (whole waves; a row's count is at most COUNT_W) and waves
#define MAXP (((COUNT_W + TGT - 1) / TGT + WAVE_P - 1) / WAVE_P * WAVE_P)
#define MAXW (MAXP / WAVE_P)
#if GQA > NSG
#error "q4_qsa_attn: one sub-group a q head of the kv head runs the wave's softmax (GQA <= 16)"
#endif
#if GQA * KV_HEADS != Q_HEADS || HD != 256
#error "q4_qsa_attn: GQA = Q_HEADS / KV_HEADS (a shape set passes it with Q4_Q_HEADS / Q4_KV_HEADS), HD 256 (the 16 x 16 lanes)"
#endif

#include "bf16.h"
#ifndef KV8
#define KV8 0
#endif
#if KV8
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define KV8_N HD
#include "kv8_scheme.h"
#include "kv4.h"
#define KV_T char
#define KV8_SCALE_ARGS , __global const ushort* restrict k_scale, __global const ushort* restrict v_scale
#else
#define KV_T ushort
#define KV8_SCALE_ARGS
#endif
// QSA_SYNC: the per-wave form (two barriers a wave, the int8 reads one wave ahead) - the int8 cache's several-row
// lists' at two kv heads and at 16 rows, and the test's reference; else every wave's reads at once, then the dots, the
// softmax and the values (two barriers a slice). Bitwise either way: the same dots, softmax and sums in the same order.
// QSA_KV8_REG (the int8 cache's 2..8-row lists at one kv head, a tp card's; unset at 1 and 16 rows, at two kv heads
// and over bf16 KV): the three phases with each wave's cache rows and scales kept in registers as the per-wave form
// keeps them - a sub-group's K scale, lane l's entry's V scale, the V reads' rows broadcast from the lanes - in place
// of the slice's rows and scales gathered into SLM behind a barrier and read back one broadcast load a position in the
// issue and value loops (34 SLM loads a wave a sub-group beside the q reads' 2 x GQA). The held reads take ~10
// registers a wave (5 waves at 2052 positions): ~50 held, within the 128-register mode Flash-Next's builds run in (no
// spill). Bitwise the per-wave form: the same scales, dots, softmax and sums in the same order. One card's
// 24 / 2 heads keep the per-wave form: twice the work-groups already hide its serial waves.
// QSA_DPAS (the `_DP` binaries: Qwen4-35B-A3B's lists over int8 KV, kernels::qwen4exp::qsa_kv8_dpas; unset in every
// other list's): the two dot products on the bf16 DPAS, the q heads of
// the kv head as its rows at every M (a work-group is one row's slice, so M changes nothing in it). QK: a sub-group a
// wave, lane = the wave's position, K's 256 dims the 16 k16 steps, q rounded to bf16 (rows past GQA zero); the dot
// comes out fp32 (KV8: the codes exact in bf16, the key's scale after the dot as the scalar form's). The softmax is the
// scalar form's, fp32. PV: a sub-group 16 dims (lane = dim), a wave's 16 positions the k16 step, the weights rounded to
// bf16 (KV8: weight x the position's V scale, rounded once - the scale runs along the sum, so it cannot stay outside
// it); acc = fma(acc, resc, dot) in fp32. LOSSY against the fp32 form - q and the weights lose their low
// bits, the DPAS sums in its own order: qwen4exp_kernels_test --bench-qsa-dpas prints the output's distance in bf16 ulp.
#ifndef QSA_DPAS
#define QSA_DPAS 0
#endif
#if QSA_DPAS && GQA > 16
#error "q4_qsa_attn QSA_DPAS: at most two blocks of 8 q heads"
#endif
#ifndef QSA_SYNC
#if QSA_DPAS
#define QSA_SYNC 0
#elif KV8 && M > 1 && (M > 8 || KV_HEADS > 1)
#define QSA_SYNC 1
#else
#define QSA_SYNC 0
#endif
#endif
#ifndef QSA_KV8_REG
#if KV8 && !QSA_DPAS && !QSA_SYNC && M > 1
#define QSA_KV8_REG 1
#else
#define QSA_KV8_REG 0
#endif
#endif
#if QSA_KV8_REG && (!KV8 || QSA_DPAS || QSA_SYNC)
#error "q4_qsa_attn: QSA_KV8_REG is the int8 cache's fp32 three-phase form"
#endif
inline float rf(float f) { return bf16f(rne_bf16(f)); }
#if KV8
#define KV_ELT(x) (x)
#else
#define KV_ELT(x) bf16f(x)
#endif
#ifdef KV_PAGED
inline uint kv_row(__global const uint* restrict pages, uint p) { return pages[p / KV_PAGED] * KV_PAGED + p % KV_PAGED; }
#endif
inline float exp_torch(float d) {
  const int q = convert_int_rte(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  const float qf = (float)q;
  float s = fma(qf, -0.693145751953125f, d);
  s = fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fma(u, s, 0.00139304355252534151077271f);
  u = fma(u, s, 0.00833336077630519866943359f);
  u = fma(u, s, 0.0416664853692054748535156f);
  u = fma(u, s, 0.166666671633720397949219f);
  u = fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  u = u * as_float((uint)((q >> 1) + 127) << 23);
  return u * as_float((uint)((q - (q >> 1)) + 127) << 23);
}
#if QSA_DPAS && KV8
// two int8 codes as the bf16 pair of a DPAS dword (low half the even k): a code is exact in bf16
inline uint kv8_pair(char lo, char hi) { return (as_uint((float)lo) >> 16) | (as_uint((float)hi) & 0xFFFF0000u); }
#endif
inline uint n_rows(__global const uint* restrict ctrl) {
  const uint n = ctrl[CTRL_NACT];
  return n > M ? M : n;
}
#ifdef RUNS
#include "runs_table.h"   // row m's request in the segment table (header, RUNS)
#endif
// List entries per slice: whole waves, at most TGT slices for any count <= LIST_ROW.
inline uint slice_len(uint c) {
  uint p = (c + TGT - 1) / TGT;
  p = (p + WAVE_P - 1) / WAVE_P * WAVE_P;
  return max((uint)WAVE_P, p);
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_qsa_attn(__global const uint* restrict ctrl, __global const float* restrict attn_q,
                          __global const KV_T* restrict kv_k, __global const KV_T* restrict kv_v,
                          __global const uint* restrict list, __global float* restrict part KV8_SCALE_ARGS
#ifdef KV_PAGED
                          , __global const uint* restrict pages
#endif
#ifdef RUNS
                          RUNS_PTRS(__global const uint* restrict, ctrl) RUNS_PTRS(__global const uint* restrict, pages)
                          RUNS_TABLE_ARGS
#endif
                          ) {
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint m = get_group_id(2);
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;
  const uint lane = lid % SG;
#ifdef RUNS
  const uint run_z = run_of(m, run_r0);   // the row's request, uniform (header, RUNS)
  RUN_PICK(ctrl, ctrl, run_z);
  RUN_PICK(pages, pages, run_z);
  if (m - RUN_BYTE(run_r0, run_z) >= min(n_rows(ctrl), RUN_BYTE(run_n, run_z))) return;
#else
  if (m >= n_rows(ctrl)) return;   // uniform
#endif
  __global const uint* restrict row = list + (size_t)m * LIST_ROW;
  const uint c = row[COUNT_W];
  const uint ppw = slice_len(c);
  const uint start = blk * ppw;
  if (start >= c) return;          // uniform: a slice past the row's list
  const uint end = min(start + ppw, c);
  const uint nwaves = (end - start + WAVE_P - 1) / WAVE_P;

  __local float qpack[GQA * HD];          // the 12 q heads of kv head j
  for (uint i = lid; i < GQA * HD; i += WG) qpack[i] = attn_q[((size_t)m * Q_HEADS + j * GQA) * HD + i];
#if QSA_SYNC && QSA_DPAS
#error "q4_qsa_attn: QSA_DPAS is the three-phase form's"
#endif
#if KV8
#ifdef KV_PAGED
#define KV8_ROW(e) kv_row(pages, row[e])
#else
#define KV8_ROW(e) row[e]
#endif
#endif
#if QSA_SYNC
  __local float sc[GQA][WAVE_P];          // the wave's raw dots
  __local float wsh[GQA][WAVE_P];         // the wave's weights a head (sub-group qh's lanes)
  __local float rsh[GQA];                 // the wave's rescale a head
  barrier(CLK_LOCAL_MEM_FENCE);

  // q head sgid's running max and sum (sub-groups below GQA, the same value in every lane); every lane its dim's acc
  float mx = -INFINITY, sm = 0.0f, acc[GQA];
  for (uint q = 0; q < GQA; ++q) acc[q] = 0.0f;

#if KV8
  // A wave's reads are issued one wave ahead of their use (two waves of int8 rows fit in registers): sub-group sgid's
  // entry's K codes (one 16-byte block read a lane) and scale, the V codes of the sub-group's 16 dims at the wave's 16
  // entries (a block read each), lane l's entry's V scale. An entry past the slice reads cache row 0 - no read sits
  // under a branch - and is dropped: its K scale and V value are 0, its score masked.
  uchar16 nk;
  uchar nv[WAVE_P];
  float nks, nvs;
#define KV8_LOAD(W0)                                                                                                  \
  do {                                                                                                                \
    const uint ek_ = (W0) + sgid, el_ = (W0) + lane;                                                                  \
    const uint pk_ = ek_ < end ? KV8_ROW(ek_) : 0u, pl_ = el_ < end ? KV8_ROW(el_) : 0u;                              \
    nk = intel_sub_group_block_read_uc16((__global const uchar*)(kv_k + ((size_t)pk_ * KV_HEADS + j) * HD));          \
    nks = ek_ < end ? vload_half((size_t)pk_ * KV_HEADS + j, (__global const half*)k_scale) : 0.0f;                   \
    nvs = el_ < end ? vload_half((size_t)pl_ * KV_HEADS + j, (__global const half*)v_scale) : 0.0f;                   \
    for (uint s_ = 0; s_ < WAVE_P; ++s_)                                                                              \
      nv[s_] = intel_sub_group_block_read_uc(                                                                         \
          (__global const uchar*)(kv_v + ((size_t)sub_group_broadcast(pl_, s_) * KV_HEADS + j) * HD) + SG * sgid);    \
  } while (0)
  KV8_LOAD(start);
#endif
  for (uint w = 0; w < nwaves; ++w) {
    const uint w0 = start + w * WAVE_P;
#if KV8
    const uchar16 a = nk;
#if KV8_SSCALE_KS
    const float ks = nks * SSCALE, vsl = nvs;
#else
    const float ks = nks, vsl = nvs;
#endif
    uchar cv[WAVE_P];
    for (uint s = 0; s < WAVE_P; ++s) cv[s] = nv[s];
    if (w + 1 < nwaves) KV8_LOAD(w0 + WAVE_P);   // uniform
    float kreg[PER_LANE];
    kreg[0] = (float)as_char(a.s0); kreg[1] = (float)as_char(a.s1); kreg[2] = (float)as_char(a.s2);
    kreg[3] = (float)as_char(a.s3); kreg[4] = (float)as_char(a.s4); kreg[5] = (float)as_char(a.s5);
    kreg[6] = (float)as_char(a.s6); kreg[7] = (float)as_char(a.s7); kreg[8] = (float)as_char(a.s8);
    kreg[9] = (float)as_char(a.s9); kreg[10] = (float)as_char(a.sa); kreg[11] = (float)as_char(a.sb);
    kreg[12] = (float)as_char(a.sc); kreg[13] = (float)as_char(a.sd); kreg[14] = (float)as_char(a.se);
    kreg[15] = (float)as_char(a.sf);
#else
    // sub-group sgid: list entry w0 + sgid (uniform within the sub-group)
    const uint e = w0 + sgid;
    const bool ok = e < end;
#ifdef KV_PAGED
    const uint pk = ok ? kv_row(pages, row[e]) : 0u;   // the entry's cache row
#else
    const uint pk = ok ? row[e] : 0u;
#endif
    ushort kreg[PER_LANE];
    if (ok) {
      __global const ushort* kr = kv_k + ((size_t)pk * KV_HEADS + j) * HD;
      const ushort8 a0 = intel_sub_group_block_read_us8(kr);
      const ushort8 a1 = intel_sub_group_block_read_us8(kr + 128);
      kreg[0] = a0.s0; kreg[1] = a0.s1; kreg[2] = a0.s2; kreg[3] = a0.s3;
      kreg[4] = a0.s4; kreg[5] = a0.s5; kreg[6] = a0.s6; kreg[7] = a0.s7;
      kreg[8] = a1.s0; kreg[9] = a1.s1; kreg[10] = a1.s2; kreg[11] = a1.s3;
      kreg[12] = a1.s4; kreg[13] = a1.s5; kreg[14] = a1.s6; kreg[15] = a1.s7;
    } else {
      for (uint t = 0; t < PER_LANE; ++t) kreg[t] = (ushort)0;
    }
#endif
    for (uint qh = 0; qh < GQA; ++qh) {
      const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD]);
      const uint8 qb = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD + 128]);
      float a = 0.0f;
      a = fma(as_float(qa.s0), KV_ELT(kreg[0]), a);  a = fma(as_float(qa.s1), KV_ELT(kreg[1]), a);
      a = fma(as_float(qa.s2), KV_ELT(kreg[2]), a);  a = fma(as_float(qa.s3), KV_ELT(kreg[3]), a);
      a = fma(as_float(qa.s4), KV_ELT(kreg[4]), a);  a = fma(as_float(qa.s5), KV_ELT(kreg[5]), a);
      a = fma(as_float(qa.s6), KV_ELT(kreg[6]), a);  a = fma(as_float(qa.s7), KV_ELT(kreg[7]), a);
      a = fma(as_float(qb.s0), KV_ELT(kreg[8]), a);  a = fma(as_float(qb.s1), KV_ELT(kreg[9]), a);
      a = fma(as_float(qb.s2), KV_ELT(kreg[10]), a); a = fma(as_float(qb.s3), KV_ELT(kreg[11]), a);
      a = fma(as_float(qb.s4), KV_ELT(kreg[12]), a); a = fma(as_float(qb.s5), KV_ELT(kreg[13]), a);
      a = fma(as_float(qb.s6), KV_ELT(kreg[14]), a); a = fma(as_float(qb.s7), KV_ELT(kreg[15]), a);
      for (uint stride = SG / 2; stride > 0; stride >>= 1) a += intel_sub_group_shuffle_down(a, a, stride);
#if KV8
      if (lane == 0) sc[qh][sgid] = a * ks;
#else
      if (lane == 0) sc[qh][sgid] = a;
#endif
    }
    // the wave's V values of dim lid at its 16 positions (zero past the slice)
    float vreg[WAVE_P];
    for (uint s = 0; s < WAVE_P; ++s) {
      const uint es = w0 + s;
#if KV8
      vreg[s] = es < end ? (float)as_char(cv[s]) * sub_group_broadcast(vsl, s) : 0.0f;
#else
#ifdef KV_PAGED
      vreg[s] = es < end ? bf16f(kv_v[((size_t)kv_row(pages, row[es]) * KV_HEADS + j) * HD + lid]) : 0.0f;
#else
      vreg[s] = es < end ? bf16f(kv_v[((size_t)row[es] * KV_HEADS + j) * HD + lid]) : 0.0f;
#endif
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgid < GQA) {   // uniform: the wave's softmax once a work-group, q head sgid in sub-group sgid
#if KV8 && KV8_SSCALE_KS
      const float mine = (w0 + lane < end) ? sc[sgid][lane] : -INFINITY;   // SSCALE is in ks
#else
      const float mine = (w0 + lane < end) ? sc[sgid][lane] * SSCALE : -INFINITY;
#endif
      const float nmx = fmax(mx, sub_group_reduce_max(mine));
      float resc, wl;
      if (nmx > -INFINITY) {
        resc = exp(mx - nmx);
        wl = exp(mine - nmx);
      } else {
        resc = 1.0f;
        wl = 0.0f;
      }
      float ssum = 0.0f;
      for (uint s = 0; s < WAVE_P; ++s) ssum += intel_sub_group_shuffle(wl, s);   // ascending s
      if (nmx > -INFINITY) {
        sm = fma(sm, resc, ssum);
        mx = nmx;
      }
      wsh[sgid][lane] = wl;
      if (lane == 0) rsh[sgid] = resc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // sc is rewritten by the next wave; wsh / rsh after the next wave's first barrier
    for (uint qh = 0; qh < GQA; ++qh) {
      const float wl = as_float(intel_sub_group_block_read((__local const uint*)&wsh[qh][0]));
      float tsum = 0.0f;
      for (uint s = 0; s < WAVE_P; ++s) tsum = fma(intel_sub_group_shuffle(wl, s), vreg[s], tsum);   // ascending s
      acc[qh] = fma(acc[qh], rsh[qh], tsum);
    }
  }
#else
  __local float sc[GQA][MAXP];            // the slice's raw dots (KV8: x the key's scale)
  __local float wsh[GQA][MAXP];           // the slice's weights a head
  __local float rsh[GQA][MAXW];           // each wave's rescale a head
#if !QSA_KV8_REG
  __local uint prow[MAXP];                // the slice's cache rows (row 0 past the slice)
#if KV8
  __local float pks[MAXP], pvs[MAXP];     // their K scales (x SSCALE under KV8_SSCALE_KS) and V scales, 0 past the slice
#endif
#endif
#if QSA_DPAS
#define QB ((GQA + 7) / 8)                /* DPAS row blocks of q heads */
  __local ushort qbf[QB * 8][HD];         // q of the kv head's heads as bf16, the rows past GQA zero (header, QSA_DPAS)
  for (uint i = lid; i < QB * 8 * HD; i += WG)
    qbf[i / HD][i % HD] = i / HD < GQA ? rne_bf16(attn_q[((size_t)m * Q_HEADS + j * GQA) * HD + i]) : (ushort)0;
#endif
#if !QSA_KV8_REG
  for (uint i = lid; i < MAXP; i += WG) {
    const uint e = start + i;
    const bool ok = e < end;
#ifdef KV_PAGED
    const uint pk = ok ? kv_row(pages, row[e]) : 0u;
#else
    const uint pk = ok ? row[e] : 0u;
#endif
    prow[i] = pk;
#if KV8
    const float kss = ok ? vload_half((size_t)pk * KV_HEADS + j, (__global const half*)k_scale) : 0.0f;
#if KV8_SSCALE_KS
    pks[i] = kss * SSCALE;
#else
    pks[i] = kss;
#endif
    pvs[i] = ok ? vload_half((size_t)pk * KV_HEADS + j, (__global const half*)v_scale) : 0.0f;
#endif
  }
#endif
  float mx = -INFINITY, sm = 0.0f, acc[GQA];
  for (uint q = 0; q < GQA; ++q) acc[q] = 0.0f;
  // every wave's K and V reads issued at once: sub-group sgid's K row at entry w P + sgid, the V of its 16 dims at all
  // the wave's entries (entries past the slice read cache row 0 and are dropped below)
#if KV8
  uchar16 kc[MAXW];
  uint vc[MAXW][WAVE_P / 4];   // four positions' codes a word, position s in byte s % 4
#else
  ushort8 kc0[MAXW], kc1[MAXW];
  uint vc[MAXW][WAVE_P / 2];   // two positions' values a word, position s in half s % 2
#endif
#if QSA_KV8_REG
  // the per-wave form's loads (KV8_LOAD) for every wave, issued before the q pack's barrier: sub-group sgid's entry's
  // row, K codes and K scale (x SSCALE under KV8_SSCALE_KS), lane l's entry's row and V scale; the V reads take their
  // rows from the lanes. An entry past the slice reads cache row 0 with scales 0.
  float ksw[MAXW], vsw[MAXW];
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const uint ek = start + w * WAVE_P + sgid, el = start + w * WAVE_P + lane;
      const uint pk = ek < end ? KV8_ROW(ek) : 0u, pl = el < end ? KV8_ROW(el) : 0u;
      kc[w] = intel_sub_group_block_read_uc16((__global const uchar*)(kv_k + ((size_t)pk * KV_HEADS + j) * HD));
      const float kss = ek < end ? vload_half((size_t)pk * KV_HEADS + j, (__global const half*)k_scale) : 0.0f;
#if KV8_SSCALE_KS
      ksw[w] = kss * SSCALE;
#else
      ksw[w] = kss;
#endif
      vsw[w] = el < end ? vload_half((size_t)pl * KV_HEADS + j, (__global const half*)v_scale) : 0.0f;
      for (uint s4 = 0; s4 < WAVE_P / 4; ++s4) {
        uint word = 0;
        for (uint b = 0; b < 4; ++b)
          word |= (uint)intel_sub_group_block_read_uc(
                      (__global const uchar*)(kv_v + ((size_t)sub_group_broadcast(pl, 4 * s4 + b) * KV_HEADS + j) * HD) +
                      SG * sgid) << (8 * b);
        vc[w][s4] = word;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#else
  barrier(CLK_LOCAL_MEM_FENCE);
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const uint pk = prow[w * WAVE_P + sgid];
#if KV8
#if !QSA_DPAS
      kc[w] = intel_sub_group_block_read_uc16((__global const uchar*)(kv_k + ((size_t)pk * KV_HEADS + j) * HD));
#endif
      for (uint s4 = 0; s4 < WAVE_P / 4; ++s4) {
        uint word = 0;
        for (uint b = 0; b < 4; ++b)
#if KV4
          word |= (uint)as_uchar(kv4_at(kv_v, ((size_t)prow[w * WAVE_P + 4 * s4 + b] * KV_HEADS + j) * HD +
                                              SG * sgid + lane)) << (8 * b);
#else
          word |= (uint)intel_sub_group_block_read_uc(
                      (__global const uchar*)(kv_v + ((size_t)prow[w * WAVE_P + 4 * s4 + b] * KV_HEADS + j) * HD) +
                      SG * sgid) << (8 * b);
#endif
        vc[w][s4] = word;
      }
#else
#if !QSA_DPAS
      kc0[w] = intel_sub_group_block_read_us8(kv_k + ((size_t)pk * KV_HEADS + j) * HD);
      kc1[w] = intel_sub_group_block_read_us8(kv_k + ((size_t)pk * KV_HEADS + j) * HD + 128);
#endif
      for (uint s2 = 0; s2 < WAVE_P / 2; ++s2)
        vc[w][s2] = (uint)intel_sub_group_block_read_us(kv_v + ((size_t)prow[w * WAVE_P + 2 * s2] * KV_HEADS + j) * HD +
                                                        SG * sgid) |
                    (uint)intel_sub_group_block_read_us(kv_v + ((size_t)prow[w * WAVE_P + 2 * s2 + 1] * KV_HEADS + j) * HD +
                                                        SG * sgid) << 16;
#endif
    }
  }
#endif
  // 1. every wave's dots, no barrier between waves
#if QSA_DPAS
  // a sub-group a wave, lane = the wave's position: its K row in 16 k16 steps against the q blocks (header, QSA_DPAS)
  for (uint w = sgid; w < nwaves; w += NSG) {   // uniform within the sub-group
    const uint pl = prow[w * WAVE_P + lane];
#if KV8
    const __global char* restrict kr = kv_k + ((size_t)pl * KV_HEADS + j) * KV_BYTES(HD);
#else
    const __global uint* restrict kr = (const __global uint*)(kv_k + ((size_t)pl * KV_HEADS + j) * HD);
#endif
    float8 c0 = (float8)(0.0f);
#if QB > 1
    float8 c1 = (float8)(0.0f);
#endif
    __attribute__((opencl_unroll_hint(4)))
    for (uint t = 0; t < HD / 16; ++t) {
#if KV8
#if KV4
      const char16 kc16 = as_char16(kv4_load16(kr + t * 8));
#else
      const char16 kc16 = vload16(t, kr);
#endif
      const int8 b = as_int8((uint8)(kv8_pair(kc16.s0, kc16.s1), kv8_pair(kc16.s2, kc16.s3), kv8_pair(kc16.s4, kc16.s5),
                                     kv8_pair(kc16.s6, kc16.s7), kv8_pair(kc16.s8, kc16.s9), kv8_pair(kc16.sa, kc16.sb),
                                     kv8_pair(kc16.sc, kc16.sd), kv8_pair(kc16.se, kc16.sf)));
#else
      const int8 b = as_int8(vload8(t, kr));   // k pairs (2i, 2i + 1) of dims 16 t .. 16 t + 15
#endif
      const uint k = 16 * t + lane;
      c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(
          as_short8((ushort8)(qbf[0][k], qbf[1][k], qbf[2][k], qbf[3][k], qbf[4][k], qbf[5][k], qbf[6][k], qbf[7][k])), b, c0);
#if QB > 1
      c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(
          as_short8((ushort8)(qbf[8][k], qbf[9][k], qbf[10][k], qbf[11][k], qbf[12][k], qbf[13][k], qbf[14][k],
                              qbf[15][k])), b, c1);
#endif
    }
    float cs[QB * 8];
    vstore8(c0, 0, cs);
#if QB > 1
    vstore8(c1, 1, cs);
#endif
#if KV8
    const float ks = pks[w * WAVE_P + lane];
    for (uint qh = 0; qh < GQA; ++qh) sc[qh][w * WAVE_P + lane] = cs[qh] * ks;
#else
    for (uint qh = 0; qh < GQA; ++qh) sc[qh][w * WAVE_P + lane] = cs[qh];
#endif
  }
#else
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const bool ok = start + w * WAVE_P + sgid < end;
#if KV8
      const uchar16 a = kc[w];
      float kreg[PER_LANE];
      kreg[0] = (float)as_char(a.s0); kreg[1] = (float)as_char(a.s1); kreg[2] = (float)as_char(a.s2);
      kreg[3] = (float)as_char(a.s3); kreg[4] = (float)as_char(a.s4); kreg[5] = (float)as_char(a.s5);
      kreg[6] = (float)as_char(a.s6); kreg[7] = (float)as_char(a.s7); kreg[8] = (float)as_char(a.s8);
      kreg[9] = (float)as_char(a.s9); kreg[10] = (float)as_char(a.sa); kreg[11] = (float)as_char(a.sb);
      kreg[12] = (float)as_char(a.sc); kreg[13] = (float)as_char(a.sd); kreg[14] = (float)as_char(a.se);
      kreg[15] = (float)as_char(a.sf);
#if QSA_KV8_REG
      const float ks = ksw[w];
#else
      const float ks = pks[w * WAVE_P + sgid];
#endif
#else
      const ushort8 a0 = ok ? kc0[w] : (ushort8)0, a1 = ok ? kc1[w] : (ushort8)0;
      ushort kreg[PER_LANE];
      kreg[0] = a0.s0; kreg[1] = a0.s1; kreg[2] = a0.s2; kreg[3] = a0.s3;
      kreg[4] = a0.s4; kreg[5] = a0.s5; kreg[6] = a0.s6; kreg[7] = a0.s7;
      kreg[8] = a1.s0; kreg[9] = a1.s1; kreg[10] = a1.s2; kreg[11] = a1.s3;
      kreg[12] = a1.s4; kreg[13] = a1.s5; kreg[14] = a1.s6; kreg[15] = a1.s7;
#endif
      for (uint qh = 0; qh < GQA; ++qh) {
        const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD]);
        const uint8 qb = intel_sub_group_block_read8((__local const uint*)&qpack[qh * HD + 128]);
        float a = 0.0f;
        a = fma(as_float(qa.s0), KV_ELT(kreg[0]), a);  a = fma(as_float(qa.s1), KV_ELT(kreg[1]), a);
        a = fma(as_float(qa.s2), KV_ELT(kreg[2]), a);  a = fma(as_float(qa.s3), KV_ELT(kreg[3]), a);
        a = fma(as_float(qa.s4), KV_ELT(kreg[4]), a);  a = fma(as_float(qa.s5), KV_ELT(kreg[5]), a);
        a = fma(as_float(qa.s6), KV_ELT(kreg[6]), a);  a = fma(as_float(qa.s7), KV_ELT(kreg[7]), a);
        a = fma(as_float(qb.s0), KV_ELT(kreg[8]), a);  a = fma(as_float(qb.s1), KV_ELT(kreg[9]), a);
        a = fma(as_float(qb.s2), KV_ELT(kreg[10]), a); a = fma(as_float(qb.s3), KV_ELT(kreg[11]), a);
        a = fma(as_float(qb.s4), KV_ELT(kreg[12]), a); a = fma(as_float(qb.s5), KV_ELT(kreg[13]), a);
        a = fma(as_float(qb.s6), KV_ELT(kreg[14]), a); a = fma(as_float(qb.s7), KV_ELT(kreg[15]), a);
        for (uint stride = SG / 2; stride > 0; stride >>= 1) a += intel_sub_group_shuffle_down(a, a, stride);
#if KV8
        if (lane == 0) sc[qh][w * WAVE_P + sgid] = a * ks;
#else
        if (lane == 0) sc[qh][w * WAVE_P + sgid] = a;
#endif
      }
      (void)ok;
    }
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  // 2. q head sgid's online softmax over the waves in order
  if (sgid < GQA) {   // uniform
    for (uint w = 0; w < nwaves; ++w) {
      const uint w0 = start + w * WAVE_P;
#if KV8 && KV8_SSCALE_KS
      const float mine = (w0 + lane < end) ? sc[sgid][w * WAVE_P + lane] : -INFINITY;   // SSCALE is in ks
#else
      const float mine = (w0 + lane < end) ? sc[sgid][w * WAVE_P + lane] * SSCALE : -INFINITY;
#endif
      const float nmx = fmax(mx, sub_group_reduce_max(mine));
      float resc, wl;
      if (nmx > -INFINITY) {
        resc = exp(mx - nmx);
        wl = exp(mine - nmx);
      } else {
        resc = 1.0f;
        wl = 0.0f;
      }
      float ssum = 0.0f;
      for (uint s = 0; s < WAVE_P; ++s) ssum += intel_sub_group_shuffle(wl, s);   // ascending s
      if (nmx > -INFINITY) {
        sm = fma(sm, resc, ssum);
        mx = nmx;
      }
      wsh[sgid][w * WAVE_P + lane] = wl;
      if (lane == 0) rsh[sgid][w] = resc;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // 3. the values: every work-item its dim's acc, the waves in order
#if QSA_DPAS
  // sub-group sgid its 16 dims (lane = dim lid), a wave's 16 positions the k16 step (header, QSA_DPAS)
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const uint e = w * WAVE_P + lane;   // lane = position for the weights
#if KV8
      const float vsc = pvs[e];
#define QSA_W(r) ((r) < GQA ? rne_bf16(wsh[(r) < GQA ? (r) : 0][e] * vsc) : (ushort)0)
      int8 b;
      b.s0 = kv8_pair(as_char((uchar)vc[w][0]), as_char((uchar)(vc[w][0] >> 8)));
      b.s1 = kv8_pair(as_char((uchar)(vc[w][0] >> 16)), as_char((uchar)(vc[w][0] >> 24)));
      b.s2 = kv8_pair(as_char((uchar)vc[w][1]), as_char((uchar)(vc[w][1] >> 8)));
      b.s3 = kv8_pair(as_char((uchar)(vc[w][1] >> 16)), as_char((uchar)(vc[w][1] >> 24)));
      b.s4 = kv8_pair(as_char((uchar)vc[w][2]), as_char((uchar)(vc[w][2] >> 8)));
      b.s5 = kv8_pair(as_char((uchar)(vc[w][2] >> 16)), as_char((uchar)(vc[w][2] >> 24)));
      b.s6 = kv8_pair(as_char((uchar)vc[w][3]), as_char((uchar)(vc[w][3] >> 8)));
      b.s7 = kv8_pair(as_char((uchar)(vc[w][3] >> 16)), as_char((uchar)(vc[w][3] >> 24)));
#else
#define QSA_W(r) ((r) < GQA ? rne_bf16(wsh[(r) < GQA ? (r) : 0][e]) : (ushort)0)
      const int8 b = as_int8((uint8)(vc[w][0], vc[w][1], vc[w][2], vc[w][3], vc[w][4], vc[w][5], vc[w][6], vc[w][7]));
#endif
      float cs[QB * 8];
      vstore8(intel_sub_group_bf16_bf16_matrix_mad_k16(
                  as_short8((ushort8)(QSA_W(0), QSA_W(1), QSA_W(2), QSA_W(3), QSA_W(4), QSA_W(5), QSA_W(6), QSA_W(7))),
                  b, (float8)(0.0f)),
              0, cs);
#if QB > 1
      vstore8(intel_sub_group_bf16_bf16_matrix_mad_k16(
                  as_short8((ushort8)(QSA_W(8), QSA_W(9), QSA_W(10), QSA_W(11), QSA_W(12), QSA_W(13), QSA_W(14),
                                      QSA_W(15))),
                  b, (float8)(0.0f)),
              1, cs);
#endif
#undef QSA_W
      for (uint qh = 0; qh < GQA; ++qh) acc[qh] = fma(acc[qh], rsh[qh][w], cs[qh]);
    }
  }
#else
  __attribute__((opencl_unroll_hint)) for (uint w = 0; w < MAXW; ++w) {
    if (w < nwaves) {   // uniform
      const uint w0 = start + w * WAVE_P;
      float vreg[WAVE_P];
      for (uint s = 0; s < WAVE_P; ++s)
#if KV8
#if QSA_KV8_REG
        vreg[s] = w0 + s < end ? (float)as_char((uchar)(vc[w][s / 4] >> (8 * (s % 4)))) * sub_group_broadcast(vsw[w], s)
                               : 0.0f;
#else
        vreg[s] = w0 + s < end ? (float)as_char((uchar)(vc[w][s / 4] >> (8 * (s % 4)))) * pvs[w * WAVE_P + s] : 0.0f;
#endif
#else
        vreg[s] = w0 + s < end ? bf16f((ushort)(vc[w][s / 2] >> (16 * (s % 2)))) : 0.0f;
#endif
      for (uint qh = 0; qh < GQA; ++qh) {
        const float wl = as_float(intel_sub_group_block_read((__local const uint*)&wsh[qh][w * WAVE_P]));
        float tsum = 0.0f;
        for (uint s = 0; s < WAVE_P; ++s) tsum = fma(intel_sub_group_shuffle(wl, s), vreg[s], tsum);   // ascending s
        acc[qh] = fma(acc[qh], rsh[qh][w], tsum);
      }
    }
  }
#endif
#endif
  for (uint qh = 0; qh < GQA; ++qh) {
    __global float* restrict out = part + (((size_t)(j * GQA + qh) * TGT + blk) * M + m) * PART;
    out[2 + lid] = acc[qh];
    if (sgid == qh && lane == 0) { out[0] = mx; out[1] = sm; }
  }
}

// q4_qsa_reduce - grid (Q_HEADS, M), work-group 256, work-item d = dim d: the row's live slices merged ascending,
// o = acc / sm, out = rne(f32(rne(o)) x rne(sigmoid(gate))).
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void q4_qsa_reduce(__global const uint* restrict ctrl, __global const float* restrict part,
                            __global const float* restrict attn_gate, __global const uint* restrict list,
                            __global ushort* restrict attn_out
#ifdef RUNS
                            RUNS_PTRS(__global const uint* restrict, ctrl) RUNS_TABLE_ARGS
#endif
                            ) {
  const uint h = get_group_id(0);
  const uint m = get_group_id(1);
  const uint d = get_local_id(0);
#ifdef RUNS
  const uint run_z = run_of(m, run_r0);   // the row's request, uniform (header, RUNS)
  RUN_PICK(ctrl, ctrl, run_z);
  if (m - RUN_BYTE(run_r0, run_z) >= min(n_rows(ctrl), RUN_BYTE(run_n, run_z))) return;
#else
  if (m >= n_rows(ctrl)) return;   // uniform
#endif
  __local float hmx[TGT], hsm[TGT];
  const uint c = list[(size_t)m * LIST_ROW + COUNT_W];
  const uint ppw = slice_len(c);
  uint nb = (c + ppw - 1) / ppw;
  if (nb > TGT) nb = TGT;
  for (uint b = d; b < nb; b += WG) {
    __global const float* restrict p = part + (((size_t)h * TGT + b) * M + m) * PART;
    hmx[b] = p[0];
    hsm[b] = p[1];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY, sm = 0.0f, acc = 0.0f;
  for (uint b = 0; b < nb; ++b) {
    const float bmx = hmx[b], bsm = hsm[b];
    if (!(bmx > -INFINITY)) continue;
    const float bacc = part[(((size_t)h * TGT + b) * M + m) * PART + 2 + d];
    const float nmx = fmax(mx, bmx);
    const float a = exp(mx - nmx);
    const float bs = exp(bmx - nmx);
    sm = fma(sm, a, bsm * bs);
    acc = fma(acc, a, bacc * bs);
    mx = nmx;
  }
  const float g = attn_gate[((size_t)m * Q_HEADS + h) * HD + d];
  const float sg = rf(1.0f / (1.0f + exp_torch(-g)));
#if KV8
  __local float xch[HD];
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(rf(kv8n_unrotate(acc / sm, d, xch)) * sg);
#else
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(rf(acc / sm) * sg);
#endif
}
