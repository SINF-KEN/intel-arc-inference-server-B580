// Qwen3.8-Flash-Next's decode kernels on the card, at the real
// shapes, against tests/kernels/qwen4exp_ref.h. Needs a B70, no checkpoint (synthetic weights); exits 77 (SKIP)
// without a GPU. Every binary of the CMake block's section (kernels::qwen4exp names) - BITWISE unless said:
//
//   1. q4_hc_combine_norm _E, _S8, _S1, _Y, _X, _Y_NN (H and xn; _NN leaves xn untouched); q4_hc_up_mix _I and
//      plain (x and the inject weights)
//   2. q4_ple_gather _BF16 and _F32 from REAL host-USM ranges (16 per table + 16 of scales, l0::MemKind::Host at
//      2 MiB, the device pointer table u64 [32] as loader/qwen4exp_ple_usm.cc builds it; the real multipliers,
//      head sizes q4_ple_primes(100000, 16, 0)): positions 0..20 one launch each, EOS 248044 and id 248319 in the
//      sequence - the ids against loader::q4_ple_ids through q4ref::ple_history, the rows against
//      q4ref::ple_row, the id ring; q4_ple_check: a tag per 2 MiB page then the data's first words, read back
//      through the pointer table; q4_ple_block over 12 positions through the 16-slot conv ring
//   3. q4_qsa_prep at 0..3, 2044..2051, 8996..8999 (blocks 0, 511, 512, 2249: q, the 8-slot tail, the compressed
//      keys; loader::q4_rope_table); q4_qsa_score at 600 blocks and at 65536 (max_len 262144: the grid spans
//      every block, the early-out past n); q4_qsa_select - rows: n 512 at tails 0..3 (p 2047 ..
//      2050: 2049, 2050 identity), n 513 at tails 0..3 (p 2051 the first cut with (p + 1) % 4 == 0 - p's own
//      block a candidate, losing and winning - up to 2054, tail 3), exact ties across the 512 / 513 cut (the
//      lower block), the cut inside zeros, the fixture's four crafted rows, n 600, n 65536 once: the list
//      ascending, the count 2048 + tail, the diagnostic
//   4. q4_route: random rows, the fixture's four (a tie for the 10th, all -1e30 but ten), a crafted tie - the
//      whole route row; q4_moe _SH4 and _SHB over 512 real expert blocks (1.34 GB of random int4): every slot,
//      each routed slot alone and the shared slot alone (the others' weights zero), a replay
//   5. prep_gated_head_M1_SIG: random and the fixture's (torch's) case
//   7. flash (q4_qsa_attn + q4_qsa_reduce) against q4ref::qsa_attn_fp64 x rne(sigmoid(gate)) at cosine >= 0.99999
//      (bar) at p 1, 2050, 2051, 9000, 131072 (caches [max_len][2][256] bf16); and at p 100, 1000,
//      2050 (identity lists) against attn_v2_M1_T32_Q24KV2's dense result within the same bar - the gate
//      +30 on both sides (sigmoid 1: attn_v2 multiplies by the fp32 sigmoid, q4_qsa_reduce by its bf16 rounding,
//      so with the gate saturated both outputs are rne(o))
//   8. the int8 hyper-connection form (judged against bf16, bitwise against its host twins):
//      loader::quantise_int8_g32_tiled against an independent host quantiser (bytes and fp16 scales bitwise; zero
//      groups and groups with subnormal scales included); q4_hc_down_i8 (N 336 / 320, M 1..4, its _A where built),
//      q4_hc_up_mix _I_Q8_B / _Q8_B and the prefill's _R4C64_Q8 (37 rows) against qwen4exp_ref.h's hc_down_i8 /
//      hc_up_mix_q8, q4_hc_slab_i8 against rne(q x s); then the int8 mixer against the bf16 one (gemv_bf16 +
//      q4_hc_up_mix) on the same random weights: max / mean relative error and cosine of down's output and of x;
//      decode up-mix (the lists' forms: _B, one work-group a row; bf16 and int8, both shapes) at M 1..4
//      against the twins per row, n_active M and M - 1
//   9. q4_qsa _I4H (the engine's indexer): the prep's packed query heads and compressed keys, the score (one row at
//      600 / 65536 blocks, the prefill form's 10 rows) bitwise against q4ref::qsa_*_i4; the selection agreement with
//      the bf16 form's on synthetic inputs (three regimes, 2.4k / 4k / 32k / 128k positions, 8 rows) printed
//
// --shapes q4d | q4m: a shape set's family kernels at its widths, the tests above where they apply - 1 and 8 (its
// combines, up-mixes, downs and the prefill's forms; the bf16 mixer comparisons are Flash-Next's), 2 (a set with PLE),
// 3 and 9 (an indexer off 4 x 128), 4 (a set with experts: route and q4_moe at its experts / top-k / widths), 5 (the
// sigmoid gate), 7 (against fp64) - and 10: q4_mtp_norm / q4_mtp_fuse at M 1 and 4 against q4ref::mtp_norm / mtp_fuse.
//
// Opt-in modes (each runs alone):
//   --bench-attn       the sparse kernel (q4_qsa_attn + q4_qsa_reduce over the identity
//                      list) against attn_v2 (attn_decode_v2 + attn_reduce_v2) at depths 512 / 1024 / 2048 -
//                      lists of 100 launch pairs, 3 warm-up replays each, then 3 rounds of 20 replays with A and B
//                      interleaved replay by replay; the median round, printed in us per launch pair
//   --bench-qsa-i4 [deep]  the indexer's timing: score + select, bf16 / _I4H, decode at 4k / 32k / 128k positions and
//                      the prefill form at 32k / 128k (bench_qsa_i4); deep: both at 16k / 32k / 128k / 512k / 1M, the key slots
//                      sized to the depth, and the int4h score and select timed apart
//   --bench-hc8        timing at M = 1..4 (those built), each pair A / B: the down||inject
//                      GEMV (gemv_bf16 vs the lists' q4_hc_down_i8, that vs its _A); then the int8 pair, the down and
//                      the up-mix _I after it (a list entry = both launches): the lists' (raw sums, _Q8_B a work-group
//                      a row) vs the activation form's (_A, at M >= 2 the up-mix _R<M>C16_Q8_B_A) - lists of 96
//                      launches
//                      over 48 distinct weight copies in turn (as decode's 96 gated residuals: the weights come from
//                      memory, not the cache), 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median
//                      round in us a launch. A tensor-parallel card replicates the mixers: its shapes are these
//   --bench-hc-norm    the prompt pass's combine + norm at 4096 rows (--shapes: that set's widths): the lists' binary
//                      against its 256-lane twin (_W256), bitwise and timed (bench_hc_norm)
//   --bench-hc-rows [flash-next]  the hyper-connection down GEMVs at the row lists' M (4, 5..8, 16; --shapes, default q4m): the lists'
//                      binary against its rows split over work-groups (_R<mr>); the pair down + up-mix at 5..8 and 16
//                      rows against the raw-sum forms of the lists' _A / _KR8_A; bitwise and timed (bench_hc_rows)
//   --bench-gdn-runs [flash-next]  the several-request verify's GDN step (--shapes, default q4m; one card's heads and the
//                      tp card's) at each run layout: before (a launch a run past 4 rows or 4 requests) against one
//                      _RUNS4 / _RUNS8 / _RUNS16 launch over the segment table and its 128-column twin, bitwise and timed
//                      (bench_gdn_runs)
//   --bench-attn-runs [flash-next]  the several-request verify's QSA K / V write and attention (--shapes, default q4m;
//                      one card's heads and the tp card's, bf16 and int8 KV) at each run layout: a run at a time
//                      against one _RUNS4 launch each over the segment table, bitwise and timed (bench_attn_runs)
//   --bench-ple-rows [flash-next]  the several-request verify's PLE key||value GEMV (--shapes, default q4m) at each run
//                      layout: a launch a run against one at the list's rows, bitwise and timed (bench_ple_rows)
//   --bench-head-rows [flash-next]  the several-request verify's MTP head pass, its bf16 GEMVs (--shapes, default q4m) at
//                      runs of 4 rows: each run's pass on its own against one over the list's 16 rows, bitwise and timed
//                      (bench_head_rows)
//   --bench-select-runs [flash-next]  the several-request verify's indexer and selection (default q4m) at runs of 4
//                      rows: a run at a time against one RUNS launch each, bitwise and timed (bench_select_runs)
//   --bench-gdn-cols [flash-next]  the verify lists' GDN step at 4 / 8 / 16 rows (--shapes, default q4m; one card's heads and
//                      the tp card's half): the band-tree build against its column builds, bitwise and timed (bench_gdn_cols)
//   --bench-gdn-row1 [flash-next]  the plain list's one-row GDN step (--shapes, default q4m; one card's heads and the tp
//                      card's half) against the form without GDN_ROW1 (_T0): bitwise and timed (bench_gdn_row1)
//   --bench-ab-rows [flash-next]  a||b at 1, 4, 6, 8 rows as one card's lists bind it (--shapes, default q4m: the a and
//                      b tiles alone, row groups of two) against the M-row build over the padded row: bitwise and timed
//                      (bench_ab_rows)
//   --bench-bf16-xreg  q4m's {16, 16} bf16 GEMVs (a||b, the router) at 1 and 8 rows against their scalar step loop
//                      (_X0), bitwise and timed (bench_bf16_xreg)
//   --bench-hc-dpas [flash-next]  q4m's (or Flash-Next's) HC down at 1 and 8 rows as the lists bind it (the DPAS)
//                      against its scalar _SC build: timed, the largest difference printed (bench_hc_dpas)
//   --bench-hc-norm-tree [flash-next]  the decode rows' combine + norm (_S8, _Y) at 1, 2, 4, 8 and 16 rows as the lists
//                      bind it (--shapes, default q4m) against the _T0 build: bitwise and timed (bench_hc_norm_tree)
//   --long-pos         q4m's indexer scores and selection past 64k positions at max_len 131072, every form the engine
//                      binds (the one-row step, the 4-, 8- and 16-row verify lists, prompt chunks of 37 and 64 rows on the
//                      deep select, 128 rows on q4_qsa_select): bitwise against the host twins (qsa_long_pos_tests)
//   --bench-qsa-tgt    q4m's one-row sparse attention at 64 / 128 slices against the lists' 32 (bench_qsa_tgt)
//   --bench-qsa-dpas [flash-next]  the sparse attention with its dots on the bf16 DPAS (the opt-in _DP builds, lossy) at
//                      1, 2, 4, 8, 16 rows, bf16 and int8 KV (--shapes, default q4m) against the fp32 form: the
//                      output's distance in bf16 ulp and the time (bench_qsa_dpas)
//   --bench-qsa-sync [flash-next]  q4m's sparse attention (bf16 at 1..4, 8 and 16 rows, int8 KV at 1 row; or
//                      Flash-Next's int8 KV at 2, 4, 8 rows, a tp card's heads) against its per-wave build
//                      (_SYNC): bitwise and timed (bench_qsa_sync)
//   --bench-hc-tail [flash-next]  the wide lists' MoE finish with the next combine and norm (_HCT) against finish +
//                      combine _Y at 5, 8 and 16 rows (--shapes, default q4m): bitwise and timed (hc_tail_test)
//   --bench-hc-rows32  q4m's 32-row list's down and up-mix: each half's rows bitwise the 16-row binaries', the loaded
//                      binaries bitwise the variants' own and timed against them (hc_rows_test)
//   --bench-hc-rows-at M [flash-next]  the same for q4m's (or Flash-Next's) M-row list (5..8, 16, 32 or 64): the
//                      loaded binaries bitwise the variants' own and timed against them (hc_rows_test)
//   --bench-moe [flash-next] [--moe-b-dir DIR]  q4m's (or Flash-Next's) one-row MoE block at the other in-work-group
//                      K splits built, timed against the lists', and the union-read binaries one card's one-row lists
//                      bind (q4m: _U, _TBL_U); with --moe-b-dir the lists' split and the union-read binaries also from
//                      DIR/<variant>.bin where it is there (a probe arm: timed, not checked) (bench_moe)
//   --bench-moe-rows DIR  q4m's union-read MoE block at 1..4 rows (_U, _TBL_U): the variant's own binary against
//                      DIR/<variant>.bin, every entry's h and y bitwise, gate||up and down timed in pairs (bench_moe_rows)
//   --ple-rate [GB]    16 + 16 host-USM ranges per rule (head sizes the real primes
//                      q4_ple_primes(20000000, 16, 0) scaled so int8 rows + bf16 scales total GB; default 16, 51.8
//                      the real table), refused by host-fit rule (exit 77); q4_ple_gather_M1_BF16 alone in
//                      a replayed regular list at M = 1, 10^4 replays with a random token written into Control's
//                      cur_token (and pos advanced) between replays, the readback of ids and e checked after
//                      every replay; device 0, then device 1 (l0::Context(c0, 1), the same host ranges), then both
//                      concurrently (each replay submits to both queues before waiting on either). Prints the
//                      median us per token, the implied bus rate (16 rows x 162 B a token) and whether every row read
//                      back equal. "wide": 16 launches per replay, each with its own Control block, id ring and e
//                      row (16 tokens = 256 distinct rows a replay; the in-order list runs them back to back), the
//                      readback of one launch a replay (launch i % 16)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <mdspan>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_fixture.h"
#include "kernels/qwen4exp_kernels.h"
#include "kernels/qwen4exp_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/lm_head_int8.h"
#include "loader/qwen4exp_ple.h"
#include "loader/qwen4exp_ple_hash.h"
#include "loader/qwen4exp_repack.h"
#include "model/qwen4exp.h"
#include "runtime/control.h"

namespace {

namespace qk = kernels::qwen4exp;
namespace qr = q4ref;
namespace fx = qwen4exp_fixture;
using qr::f32;
using qr::rf;
using qr::rne;

static_assert(qk::route::kWords == qr::kWords && qk::route::kIds == qr::kIds && qk::route::kWeights == qr::kWeights &&
                  qk::route::kSharedGate == qr::kSharedGate && qk::route::kP10 == qr::kP10 && qk::route::kP11 == qr::kP11,
              "the route row: q4_moe.cl R_*, kernels::qwen4exp::route and q4ref disagree");
static_assert(qk::kListMax == qr::kListMax && qk::kTailSlots == qr::kTailSlots && qk::kTopBlocks == qr::kTopBlocks &&
                  qk::kSlots == qr::kSlots && qk::kPleRing == qr::kPleRing,
              "kernels::qwen4exp and q4ref disagree on a device constant");

constexpr uint32_t D = qk::kHidden, HCN = qk::kHcN, HD = qk::kHd, QH = qk::kQHeads, KVH = qk::kKvHeads;
constexpr uint32_t QN = QH * HD, KVN = KVH * HD;

std::vector<uint16_t> random_bf16(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = rne(d(rng));
  return v;
}
std::vector<float> random_f32(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (float& e : v) e = d(rng);
  return v;
}
std::vector<float> bf16_vals(size_t n, float lo, float hi, uint32_t seed) {   // fp32 holding bf16 values
  const std::vector<uint16_t> b = random_bf16(n, lo, hi, seed);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = f32(b[i]);
  return v;
}
std::vector<uint32_t> random_blocks(size_t words, uint32_t seed) {
  std::vector<uint32_t> v(words);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> sd(0.01f, 0.05f);
  for (size_t t = 0; t < words / 136; ++t) {
    uint32_t* tile = v.data() + t * 136;
    for (int i = 0; i < 128; ++i) tile[i] = rng();
    for (int i = 0; i < 8; ++i)
      tile[128 + i] = uint32_t(common::f32_to_f16(sd(rng))) | (uint32_t(common::f32_to_f16(sd(rng))) << 16);
  }
  return v;
}

int failures = 0;
// Bitwise comparisons: "bitwise (n values)" or the first differing index and how many differ.
struct Diff {
  size_t n = 0, differ = 0, first = SIZE_MAX;
  uint64_t got_first = 0, want_first = 0;
  void add(size_t i, uint64_t got, uint64_t want) {
    ++n;
    if (got == want) return;
    if (differ++ == 0) {
      first = i;
      got_first = got;
      want_first = want;
    }
  }
  template <class T>
  void all(const std::vector<T>& got, const std::vector<T>& want, size_t base = 0) {
    if (got.size() != want.size()) {
      add(base, got.size(), want.size());
      return;
    }
    for (size_t i = 0; i < got.size(); ++i) add(base + i, uint64_t(got[i]), uint64_t(want[i]));
  }
  void all(const std::vector<float>& got, const std::vector<float>& want, size_t base = 0) {
    std::vector<uint32_t> g(got.size()), w(want.size());
    for (size_t i = 0; i < got.size(); ++i) g[i] = qr::as_u32(got[i]);
    for (size_t i = 0; i < want.size(); ++i) w[i] = qr::as_u32(want[i]);
    all(g, w, base);
  }
};
void report(const std::string& what, const Diff& d) {
  if (d.differ == 0) {
    std::printf("  %s: bitwise (%zu values)\n", what.c_str(), d.n);
    return;
  }
  std::printf("  FAIL %s: %zu of %zu differ, the first at index %zu (got 0x%llx, want 0x%llx)\n", what.c_str(), d.differ, d.n,
              d.first, (unsigned long long)d.got_first, (unsigned long long)d.want_first);
  ++failures;
}
void report_bool(const std::string& what, bool ok, const std::string& detail = "") {
  std::printf("  %s%s: %s%s\n", ok ? "" : "FAIL ", what.c_str(), ok ? "exact" : "differs", detail.c_str());
  if (!ok) ++failures;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  l0::Mem upload(const void* p, size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.copy(m.ptr(), p, bytes);
    return m;
  }
  template <class T>
  l0::Mem upload(const std::vector<T>& v) {
    return upload(v.data(), v.size() * sizeof(T));
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  l0::Mem filled(size_t bytes, uint32_t pattern) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), pattern, bytes);
    return m;
  }
  template <class T>
  void write(const l0::Mem& m, const std::vector<T>& v) {
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m, size_t n, size_t off = 0) {
    std::vector<T> v(n);
    imm.copy(v.data(), static_cast<const uint8_t*>(m.ptr()) + off, n * sizeof(T));
    return v;
  }
  void run(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(k, gx, gy, gz);
    list.close();
    q.execute(list, &f);
    f.wait();
  }
};

// A kernel argument: a device / host / shared allocation (its pointer) or a u32 by value.
struct A {
  bool ptr;
  const void* p;
  uint32_t u;
  A(const l0::Mem& m) : ptr(true), p(m.ptr()), u(0) {}   // NOLINT
  A(uint32_t v) : ptr(false), p(nullptr), u(v) {}        // NOLINT
};
l0::Kernel bind(l0::Module& m, const char* name, uint32_t wg, std::initializer_list<A> args) {
  l0::Kernel k = m.kernel(name);
  k.group_size(wg);
  if (std::strncmp(name, "q4_ple_", 7) == 0) k.indirect_host();   // the PLE ranges are host memory reached through a pointer table
  uint32_t i = 0;
  for (const A& a : args) {
    if (a.ptr) k.arg_ptr(i, a.p);
    else k.arg<uint32_t>(i, a.u);
    ++i;
  }
  return k;
}
void launch(Dev& d, l0::Module& m, const char* name, uint32_t wg, std::array<uint32_t, 3> grid, std::initializer_list<A> args) {
  l0::Kernel k = bind(m, name, wg, args);
  d.run(k, grid[0], grid[1], grid[2]);
}

// The shared Control block (runtime::Control: pos word 0, n_active 1, cur_token 2.. - the CTRL_* defines).
struct Ctl {
  l0::Mem m;
  runtime::Control* c;
  explicit Ctl(l0::Context& ctx) : m(ctx, l0::MemKind::Shared, sizeof(runtime::Control)), c(m.as<runtime::Control>()) {
    std::memset(c, 0, sizeof(*c));
    c->n_active = 1;
  }
  void at(uint32_t pos, uint32_t n_active = 1) {
    c->pos = pos;
    c->n_active = n_active;
  }
};

// The host twins' widths at a shape set (q4ref::Shape's defaults are Flash-Next's).
qr::Shape ref_shape(const qk::Q4Shapes& sh) {
  qr::Shape z;
  z.hidden = sh.hidden;
  z.low = sh.hc_low;
  z.q_heads = sh.q_heads;
  z.kv_heads = sh.kv_heads;
  z.top_k = sh.top_k;
  z.inter = sh.inter;
  z.ple_dim = sh.ple_dim;
  z.gdn_k = sh.gdn_k_heads;
  z.gdn_v = sh.gdn_v_heads;
  return z;
}
// The split-K slices a dense set's down writes (model::Qwen4ExpDesc's dense_dn_s at Qwen3.8-27B's cells).
constexpr uint32_t kDenseDnS = 4;

// ---- 1. hyper-connections ------------------------------------------------------------------------------------------
// (another shape set: its combines - the MLP's _Y or a dense set's down slices _S4 - and the bf16 up-mix at its hidden
// width and low rank)
void hc_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  const uint32_t D = sh.hidden, HCN = sh.hc_n(), LOW = sh.hc_low;
  const qr::Shape z = ref_shape(sh);
  Ctl ctl(d.ctx);
  ctl.at(7);
  const std::vector<uint16_t> H0 = random_bf16(HCN, -2.f, 2.f, 1);
  const std::vector<float> w = bf16_vals(HCN, 0.5f, 1.5f, 2);
  const std::vector<float> inj = {rf(0.75f), rf(1.25f), rf(0.5f), rf(1.875f)};
  const std::vector<float> slices = random_f32(size_t(qk::kHcSlicesInt4) * D, -0.5f, 0.5f, 3);
  const std::vector<uint16_t> ybf = random_bf16(D, -1.f, 1.f, 4), emb = random_bf16(D, -0.1f, 0.1f, 5);
  l0::Mem ib = d.upload(inj), wb = d.upload(w), sl = d.upload(slices), yb = d.upload(ybf), eb = d.upload(emb);
  struct V {
    qk::HcSrc src;
    uint32_t S;
    bool norm;
  };
  const std::vector<V> forms =
      sh.experts ? std::vector<V>{V{qk::HcSrc::Embed, 0, true}, V{qk::HcSrc::Slices, qk::kHcSlicesInt4, true},
                                  V{qk::HcSrc::Slices, qk::kHcSlicesBf16, true}, V{qk::HcSrc::Y, 0, true},
                                  V{qk::HcSrc::None, 0, true}, V{qk::HcSrc::Y, 0, false}}
                 : std::vector<V>{V{qk::HcSrc::Embed, 0, true}, V{qk::HcSrc::Slices, qk::kHcSlicesInt4, true},
                                  V{qk::HcSrc::Slices, qk::kHcSlicesBf16, true}, V{qk::HcSrc::None, 0, true},
                                  V{qk::HcSrc::Slices, kDenseDnS, true}, V{qk::HcSrc::Slices, kDenseDnS, false}};
  for (const V& v : forms) {
    const std::string name = qk::hc_combine_norm_variant(1, v.src, v.S, v.norm, sh);
    l0::Module m(d.ctx, kernels::path(name));
    l0::Mem hb = d.upload(H0), xb = d.zeros(size_t(HCN) * 2);
    const l0::Mem& src = v.src == qk::HcSrc::Embed ? eb : v.src == qk::HcSrc::Slices ? sl : yb;
    launch(d, m, "q4_hc_combine_norm", qk::kHcWg, {qk::kHc, 1, 1}, {ctl.m, hb, src, ib, wb, xb});
    std::vector<uint16_t> y(D), Hh = H0, xh(HCN, 0);
    if (v.src == qk::HcSrc::Embed) y = emb;
    else if (v.src == qk::HcSrc::Y) y = ybf;
    else if (v.src == qk::HcSrc::Slices)
      for (uint32_t k = 0; k < D; ++k) y[k] = qr::y_of_slices(slices.data(), v.S, 1, 0, D, k);
    const qr::HcSrc hs = v.src == qk::HcSrc::Embed ? qr::HcSrc::Embed : v.src == qk::HcSrc::None ? qr::HcSrc::None : qr::HcSrc::Y;
    qr::hc_combine_norm(Hh.data(), hs, y.data(), inj.data(), w.data(), v.norm ? xh.data() : nullptr, z);
    Diff dh, dx;
    dh.all(d.read<uint16_t>(hb, HCN), Hh);
    dx.all(d.read<uint16_t>(xb, HCN), xh);
    report(name + " H", dh);
    report(name + (v.norm ? " xn" : " xn untouched"), dx);
  }
  for (bool inject : {true, false}) {
    const uint32_t rows = inject ? qk::hc_down_rows(sh) : LOW;
    const std::string name = qk::hc_up_mix_variant(1, inject, false, sh);
    l0::Module m(d.ctx, kernels::path(name));
    const std::vector<float> down = random_f32(rows, -6.f, 6.f, 10 + inject);
    const std::vector<uint16_t> up = random_bf16(size_t(LOW) * HCN, -0.15f, 0.15f, 12);
    const std::vector<uint16_t> xn = random_bf16(HCN, -2.f, 2.f, 13);
    l0::Mem db = d.upload(down), ub = d.upload(up), xnb = d.upload(xn), xb = d.zeros(size_t(D) * 2), ijb = d.zeros(16);
    launch(d, m, "q4_hc_up_mix", qk::kUpMixWg, {D / 16, 1, 1}, {ctl.m, db, ub, xnb, xb, ijb});
    std::vector<uint16_t> xh(D);
    std::vector<float> ih(4, 0.0f);
    qr::hc_up_mix(down.data(), inject, up.data(), xn.data(), xh.data(), ih.data(), z);
    Diff dx, di;
    dx.all(d.read<uint16_t>(xb, D), xh);
    di.all(d.read<float>(ijb, 4), ih);
    report(name + " x", dx);
    report(name + (inject ? " inj" : " inj untouched"), di);
  }
}

// ---- 8. The int8 hyper-connection form --------------------------------------------------------------------
bool built(const std::string& v) { return std::ifstream(kernels::path(v)).good(); }

// An independent fp16 rounding for the host check: the nearest positive half by bisection over the bit patterns
// (monotonic for positive halves), ties to the even pattern.
uint16_t f16_nearest(float x) {
  uint16_t lo = 0, hi = 0x7BFF;
  while (hi - lo > 1) {
    const uint16_t mid = uint16_t((lo + hi) / 2);
    (common::f16_to_f32(mid) <= x ? lo : hi) = mid;
  }
  const double dl = double(x) - common::f16_to_f32(lo), dh = double(common::f16_to_f32(hi)) - x;
  if (dl < dh) return lo;
  if (dh < dl) return hi;
  return (lo & 1u) ? hi : lo;
}
// The int8 block of one {K, N} linear as the loader lays it: the tiles, then the fp16 scales.
struct I8Lin {
  std::vector<int8_t> q;
  std::vector<uint16_t> sc;
  std::vector<uint8_t> blob() const {
    std::vector<uint8_t> b(q.size() + sc.size() * 2);
    std::memcpy(b.data(), q.data(), q.size());
    std::memcpy(b.data() + q.size(), sc.data(), sc.size() * 2);
    return b;
  }
};
// rows: bf16 [N][K] row-major (the checkpoint's [out][in]).
I8Lin quantise(const std::vector<uint16_t>& rows, uint32_t K, uint32_t N) {
  I8Lin l{std::vector<int8_t>(size_t(K) * N), std::vector<uint16_t>(size_t(K / 32) * N)};
  loader::quantise_int8_g32_tiled(rows.data(), K, N, l.q.data(), l.sc.data());
  return l;
}
// The bf16 tiles of the same rows (gemv_bf16's layout) for the bf16 mixer.
std::vector<uint16_t> bf16_tiles(const std::vector<uint16_t>& rows, uint32_t K, uint32_t N) {
  std::vector<uint16_t> t(rows.size());
  const std::mdspan r(rows.data(), N, K);
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t k = 0; k < K; ++k) t[qr::tile_index(K, k, n)] = r[n, k];
  return t;
}
struct Err {
  double max_rel = 0, sum_rel = 0, dot = 0, na = 0, nb = 0;
  size_t n = 0;
  // rel = |a - b| / max(|b|, 1e-3 x rms(b)) after the pass; collected raw here
  std::vector<double> a, b;
  void add(double x, double ref) { a.push_back(x), b.push_back(ref); }
  void done() {
    double ss = 0;
    for (double v : b) ss += v * v;
    const double floor = 1e-3 * std::sqrt(ss / std::max<size_t>(1, b.size()));
    for (size_t i = 0; i < a.size(); ++i) {
      const double r = std::fabs(a[i] - b[i]) / std::max(std::fabs(b[i]), floor);
      max_rel = std::max(max_rel, r);
      sum_rel += r;
      dot += a[i] * b[i], na += a[i] * a[i], nb += b[i] * b[i];
    }
    n = a.size();
  }
  double cosine() const { return dot / std::sqrt(na * nb); }
};
void report_err(const std::string& what, Err& e, double min_cos) {
  e.done();
  const bool ok = e.cosine() >= min_cos;
  std::printf("  %s%s: int8 vs bf16 over %zu values: max rel %.3e, mean rel %.3e, cosine %.9f (bar %.4f)\n",
              ok ? "" : "FAIL ", what.c_str(), e.n, e.max_rel, e.sum_rel / std::max<size_t>(1, e.n), e.cosine(),
              min_cos);
  if (!ok) ++failures;
}

// (another shape set: (b) - (e) at its hidden width and low rank, each against the host twins; the bf16 mixer
// comparisons are Flash-Next's alone, their gemv_bf16 at K 10240)
void hc8_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  const bool fn = &sh == &qk::kFlashNext;
  const uint32_t D = sh.hidden, HCN = sh.hc_n(), LOW = sh.hc_low, DR = qk::hc_down_rows(sh);
  const qr::Shape z = ref_shape(sh);
  // (a) the host conversion: random rows with an all-zero group, a group of tiny values (a subnormal scale) and a
  // small group with zeros in it
  if (fn) {
    const uint32_t K = 320, N = 48;
    std::vector<uint16_t> rows = random_bf16(size_t(K) * N, -0.3f, 0.3f, 801);
    const std::mdspan rv(rows.data(), N, K);
    for (uint32_t k = 0; k < 32; ++k) rv[5, 64 + k] = 0;                                 // row 5, group 2: zero
    for (uint32_t k = 0; k < 32; ++k) rv[9, k] = rne(1e-6f * (k + 1));                   // row 9, group 0: subnormal
    for (uint32_t k = 0; k < 32; ++k) rv[17, 288 + k] = rne(-3e-4f * (k % 7));
    const I8Lin l = quantise(rows, K, N);
    std::vector<int8_t> wq(l.q.size());
    std::vector<uint16_t> ws(l.sc.size());
    const std::mdspan wsv(ws.data(), K / 32, N);
    for (uint32_t n = 0; n < N; ++n)
      for (uint32_t g = 0; g < K / 32; ++g) {
        float amax = 0.f;
        for (uint32_t k = 32 * g; k < 32 * g + 32; ++k) amax = std::max(amax, std::fabs(f32(rv[n, k])));
        const uint16_t h = f16_nearest(amax / 127.0f);
        const float sv = common::f16_to_f32(h);
        wsv[g, n] = h;
        for (uint32_t k = 32 * g; k < 32 * g + 32; ++k) {
          const float r = sv == 0.f ? 0.f : std::nearbyint(f32(rv[n, k]) / sv);
          wq[qr::i8_index(K, k, n)] = int8_t(std::min(127.f, std::max(-127.f, r)));
        }
      }
    Diff dq, ds;
    std::vector<uint8_t> gq(l.q.begin(), l.q.end()), rq(wq.begin(), wq.end());
    dq.all(gq, rq);
    ds.all(l.sc, ws);
    report("quantise_int8_g32_tiled bytes (K 320, N 48)", dq);
    report("quantise_int8_g32_tiled fp16 scales", ds);
    report_bool("the subnormal group keeps a nonzero scale", ws[9] != 0 && ws[9] < 0x0400);
  }
  Ctl ctl(d.ctx);
  ctl.at(7);
  const std::vector<uint16_t> xn = random_bf16(size_t(4) * HCN, -2.f, 2.f, 811);   // four rows
  l0::Mem xnb = d.upload(xn);
  // (b) the down GEMV, both shapes, the lists' raw sums and the _A (the up-mix's activations) where built: each row at
  // 2..4 rows bitwise the one-row launch's (the DPAS sums a row alike whatever rows share the launch), the one-row
  // launch against its host twin (the scalar chain's order: close, not bitwise - the matrix engine sums a k-group's 32
  // terms in its own order), and against gemv_bf16 (activated alike for _A)
  for (bool inject : {true, false}) {
    const uint32_t N = inject ? DR : LOW;
    std::vector<uint16_t> rows = random_bf16(size_t(N) * HCN, -0.05f, 0.05f, 820 + inject);
    if (inject)
      for (size_t i = size_t(LOW + 4) * HCN; i < rows.size(); ++i) rows[i] = 0;   // the padded rows (324..335)
    const I8Lin l = quantise(rows, HCN, N);
    l0::Mem wb = d.upload(l.blob()), tb = d.upload(bf16_tiles(rows, HCN, N));
    for (bool act : {false, true}) {
      std::vector<float> one;   // the one-row launch's rows, each launched alone
      for (uint32_t M = 1; M <= 4; ++M) {
        const std::string name = qk::hc_down_i8_variant(M, inject, act, sh);
        if (!built(name)) continue;
        l0::Module m(d.ctx, kernels::path(name));
        l0::Mem ob = d.zeros(size_t(M) * N * 4);
        launch(d, m, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, 1, 1}, {wb, xnb, ob});
        const std::vector<float> got = d.read<float>(ob, size_t(M) * N);
        if (M == 1) {
          for (uint32_t r = 0; r < 4; ++r) {
            l0::Mem xr = d.upload(std::vector<uint16_t>(xn.begin() + size_t(r) * HCN, xn.begin() + size_t(r + 1) * HCN)),
                    o1 = d.zeros(size_t(N) * 4);
            launch(d, m, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, 1, 1}, {wb, xr, o1});
            const std::vector<float> g = d.read<float>(o1, N);
            one.insert(one.end(), g.begin(), g.end());
          }
          Err e;
          const std::mdspan ones(one.data(), 4, N);
          for (uint32_t r = 0; r < 4; ++r) {
            std::vector<float> want(N);
            qr::hc_down_i8(l.q.data(), l.sc.data(), N, qk::kHcDownI8Ks, xn.data() + size_t(r) * HCN, want.data(), z);
            if (act) qr::hc_down_act(want.data(), N, z);
            for (uint32_t n = 0; n < N; ++n) e.add(ones[r, n], want[n]);
          }
          report_err(name + " against its host twin (4 rows, each alone)", e, 0.999999);
        } else if (!one.empty()) {
          Diff df;
          df.all(got, std::vector<float>(one.begin(), one.begin() + size_t(M) * N), 0);
          report(name + " rows bitwise the one-row launch's", df);
        }
        if (M != 1 || !fn) continue;
        const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(N);
        l0::Module mb(d.ctx, kernels::path(kernels::gemv_bf16_variant(1, HCN, N, t)));
        l0::Mem bb = d.zeros(size_t(N) * 4);
        launch(d, mb, "gemv_bf16", t.cols * t.ksplit, {N / t.cols, 1, 1}, {tb, xnb, bb});
        std::vector<float> ref = d.read<float>(bb, N);
        if (act) qr::hc_down_act(ref.data(), N);
        Err e;
        for (uint32_t n = 0; n < (inject ? 324u : N); ++n) e.add(got[n], ref[n]);
        report_err(name + (act ? " (down's activations)" : " (down's output)"), e, 0.9999);
      }
    }
  }
  // (c) the up-mix: _Q8 against its host twin, then the whole int8 mixer (down + up-mix) against the bf16 one
  for (bool inject : {true, false}) {
    const uint32_t N = inject ? DR : LOW;
    const std::vector<uint16_t> up_rows = random_bf16(size_t(HCN) * LOW, -0.15f, 0.15f, 830 + inject);
    const I8Lin lu = quantise(up_rows, LOW, HCN);
    l0::Mem ub8 = d.upload(lu.blob()), ub = d.upload(bf16_tiles(up_rows, LOW, HCN));
    const std::vector<float> down = random_f32(N, -6.f, 6.f, 840 + inject);
    l0::Mem db = d.upload(down);
    {
      const std::string name = qk::hc_up_mix_variant(1, inject, true, sh);
      l0::Module m(d.ctx, kernels::path(name));
      l0::Mem xb = d.zeros(size_t(D) * 2), ijb = d.zeros(16);
      launch(d, m, "q4_hc_up_mix", qk::up_mix_wg(1, sh), {D / 16, 1, 1}, {ctl.m, db, ub8, xnb, xb, ijb});
      std::vector<uint16_t> xh(D);
      std::vector<float> ih(4, 0.0f);
      qr::hc_up_mix_q8(down.data(), inject, lu.q.data(), lu.sc.data(), xn.data(), xh.data(), ih.data(), z);
      Diff dx, di;
      dx.all(d.read<uint16_t>(xb, D), xh);
      di.all(d.read<float>(ijb, 4), ih);
      report(name + " x", dx);
      report(name + (inject ? " inj" : " inj untouched"), di);
    }
    if (!fn) continue;
    // the whole mixer over one row: down (int8 / bf16) -> up-mix (_Q8 / bf16) -> x
    std::vector<uint16_t> drows = random_bf16(size_t(N) * HCN, -0.05f, 0.05f, 850 + inject);
    const I8Lin ld = quantise(drows, HCN, N);
    l0::Mem dw8 = d.upload(ld.blob()), dw = d.upload(bf16_tiles(drows, HCN, N));
    l0::Mem d8 = d.zeros(size_t(N) * 4), d16 = d.zeros(size_t(N) * 4);
    l0::Mem x8 = d.zeros(size_t(D) * 2), x16 = d.zeros(size_t(D) * 2), i8 = d.zeros(16), i16 = d.zeros(16);
    {
      l0::Module m(d.ctx, kernels::path(qk::hc_down_i8_variant(1, inject)));
      launch(d, m, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, 1, 1}, {dw8, xnb, d8});
      const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(N);
      l0::Module mb(d.ctx, kernels::path(kernels::gemv_bf16_variant(1, HCN, N, t)));
      launch(d, mb, "gemv_bf16", t.cols * t.ksplit, {N / t.cols, 1, 1}, {dw, xnb, d16});
      l0::Module u8(d.ctx, kernels::path(qk::hc_up_mix_variant(1, inject, true)));
      launch(d, u8, "q4_hc_up_mix", qk::up_mix_wg(1), {D / 16, 1, 1}, {ctl.m, d8, ub8, xnb, x8, i8});
      l0::Module u16(d.ctx, kernels::path(qk::hc_up_mix_variant(1, inject, false)));
      launch(d, u16, "q4_hc_up_mix", qk::kUpMixWg, {D / 16, 1, 1}, {ctl.m, d16, ub, xnb, x16, i16});
    }
    const std::vector<uint16_t> g8 = d.read<uint16_t>(x8, D), g16 = d.read<uint16_t>(x16, D);
    Err ex;
    for (uint32_t c = 0; c < D; ++c) ex.add(f32(g8[c]), f32(g16[c]));
    report_err(std::string("the mixer's x (") + (inject ? "gated residual" : "final mixer") + ")", ex, 0.999);
    if (inject) {
      const std::vector<float> a = d.read<float>(i8, 4), b = d.read<float>(i16, 4);
      Err ei;
      for (uint32_t s2 = 0; s2 < 4; ++s2) ei.add(a[s2], b[s2]);
      report_err("the mixer's inject weights", ei, 0.999);
    }
  }
  // (d) the prefill's forms: _R4C64_Q8 over 37 rows (down at the GEMM's pitch, the set's pf_hc_down_ld: 512, 768 at
  // q4d) and the int8 slab, as wide as that pitch
  {
    const uint32_t C = 37, LD = qk::pf_hc_down_ld(sh);
    const std::string name = qk::pf_hc_up_mix_variant(qk::kPfC, true, sh);
    if (built(name)) {
      const std::vector<uint16_t> up_rows = random_bf16(size_t(HCN) * LOW, -0.15f, 0.15f, 860);
      const I8Lin lu = quantise(up_rows, LOW, HCN);
      const std::vector<float> down = random_f32(size_t(C) * LD, -6.f, 6.f, 861);
      const std::vector<uint16_t> xr = random_bf16(size_t(C) * HCN, -2.f, 2.f, 862);
      Ctl cc(d.ctx);
      cc.at(0, C);
      l0::Mem ub8 = d.upload(lu.blob()), db = d.upload(down), xrb = d.upload(xr);
      l0::Mem xb = d.zeros(size_t(C) * D * 2), ijb = d.zeros(size_t(C) * 16);
      l0::Module m(d.ctx, kernels::path(name));
      launch(d, m, "q4_hc_up_mix", qk::kHc * qk::kPfHcUpCols,
             {D / qk::kPfHcUpCols, (C + qk::kPfHcUpRows - 1) / qk::kPfHcUpRows, 1}, {cc.m, db, ub8, xrb, xb, ijb});
      const std::vector<uint16_t> gx = d.read<uint16_t>(xb, size_t(C) * D);
      const std::vector<float> gi = d.read<float>(ijb, size_t(C) * 4);
      Diff dx, di;
      for (uint32_t r = 0; r < C; ++r) {
        std::vector<uint16_t> xh(D);
        std::vector<float> ih(4, 0.0f);
        qr::hc_up_mix_q8(down.data() + size_t(r) * LD, true, lu.q.data(), lu.sc.data(), xr.data() + size_t(r) * HCN,
                         xh.data(), ih.data(), z);
        dx.all(std::vector<uint16_t>(gx.begin() + size_t(r) * D, gx.begin() + size_t(r + 1) * D), xh, size_t(r) * D);
        di.all(std::vector<float>(gi.begin() + size_t(r) * 4, gi.begin() + size_t(r + 1) * 4), ih, size_t(r) * 4);
      }
      report(name + " x (37 rows)", dx);
      report(name + " inj", di);
    }
    const std::string sname = qk::pf_hc_slab_variant(sh);
    if (built(sname)) {
      const uint32_t N = DR, NS = qk::pf_hc_down_ld(sh);
      const std::vector<uint16_t> rows = random_bf16(size_t(N) * HCN, -0.05f, 0.05f, 870);
      const I8Lin l = quantise(rows, HCN, N);
      l0::Mem wb = d.upload(l.blob()), ob = d.filled(size_t(HCN) * NS * 2, 0xFFFFFFFFu);
      l0::Module m(d.ctx, kernels::path(sname));
      launch(d, m, "q4_hc_slab_i8", 16, {NS / 16, HCN / 8, 1}, {wb, ob, 0u, NS});
      std::vector<uint16_t> want(size_t(HCN) * NS, 0);
      const std::mdspan wv(want.data(), HCN, NS);
      const std::mdspan sc(l.sc.data(), HCN / 32, N);
      for (uint32_t k = 0; k < HCN; ++k)
        for (uint32_t n = 0; n < N; ++n)
          wv[k, n] = rne(float(l.q[qr::i8_index(HCN, k, n)]) * common::f16_to_f32(sc[k / 32, n]));
      Diff ds;
      ds.all(d.read<uint16_t>(ob, size_t(HCN) * NS), want);
      report(sname + " (n0 0, ns " + std::to_string(NS) + ": " + std::to_string(NS - N) + " zero columns)", ds);
    }
  }
  // (e) the decode up-mix the lists bind (qk::hc_up_mix_variant: a work-group a row, grid (160, M)) at
  // M = 1..4, bf16 and int8, both shapes: each active row bitwise its host twin; with n_active = M - 1 the last row's
  // x and inject weights left untouched
  {
    const std::vector<uint16_t> up_rows = random_bf16(size_t(HCN) * LOW, -0.15f, 0.15f, 880);
    const I8Lin lu = quantise(up_rows, LOW, HCN);
    const std::vector<uint16_t> ubt = bf16_tiles(up_rows, LOW, HCN);
    l0::Mem ub8 = d.upload(lu.blob()), ub = d.upload(ubt);
    for (uint32_t M = 1; M <= 4; ++M)
      for (bool inject : {true, false})
        for (bool hc8 : {false, true}) {
          const std::string name = qk::hc_up_mix_variant(M, inject, hc8, sh);
          if (!built(name)) continue;
          const uint32_t N = inject ? DR : LOW;
          const std::vector<float> down = random_f32(size_t(M) * N, -6.f, 6.f, 881 + M);
          l0::Module m(d.ctx, kernels::path(name));
          for (uint32_t na = M; na + 1 >= M && na > 0; --na) {
            Ctl cm(d.ctx);
            cm.at(7, na);
            l0::Mem db = d.upload(down), xb = d.zeros(size_t(M) * D * 2), ijb = d.zeros(size_t(M) * 16);
            launch(d, m, "q4_hc_up_mix", hc8 ? qk::up_mix_wg(M, sh) : qk::kUpMixWg, {D / 16, M, 1},
                   {cm.m, db, hc8 ? ub8 : ub, xnb, xb, ijb});
            const std::vector<uint16_t> gx = d.read<uint16_t>(xb, size_t(M) * D);
            const std::vector<float> gi = d.read<float>(ijb, size_t(M) * 4);
            Diff dx, di;
            for (uint32_t r = 0; r < M; ++r) {
              std::vector<uint16_t> xh(D, 0);
              std::vector<float> ih(4, 0.0f);
              if (r < na && hc8)
                qr::hc_up_mix_q8(down.data() + size_t(r) * N, inject, lu.q.data(), lu.sc.data(),
                                 xn.data() + size_t(r) * HCN, xh.data(), ih.data(), z);
              else if (r < na)
                qr::hc_up_mix(down.data() + size_t(r) * N, inject, ubt.data(), xn.data() + size_t(r) * HCN, xh.data(),
                              ih.data(), z);
              dx.all(std::vector<uint16_t>(gx.begin() + size_t(r) * D, gx.begin() + size_t(r + 1) * D), xh,
                     size_t(r) * D);
              di.all(std::vector<float>(gi.begin() + size_t(r) * 4, gi.begin() + size_t(r + 1) * 4), ih, size_t(r) * 4);
            }
            report(name + " x (n_active " + std::to_string(na) + ")", dx);
            report(name + " inj (n_active " + std::to_string(na) + ")", di);
          }
        }
  }
}

// ---- 2. PLE --------------------------------------------------------------------------------------------------------
// The pages q4_ple_check reads in a range of `bytes` (the loader's rule: a page whose first u64 fits).
uint32_t pages_of(size_t bytes) { return bytes < 8 ? 0u : uint32_t((bytes - 8) / loader::kQ4PlePage + 1); }

// (another shape set: its hidden width and head dim - q4m's 16 x 128 at 2048)
void ple_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  const uint32_t D = sh.hidden, HCN = sh.hc_n(), DIM = sh.ple_dim, KVN = sh.ple_kv_n();
  const qr::Shape z = ref_shape(sh);
  const model::Qwen4ExpDesc& md = model::qwen4exp();
  const std::array<uint64_t, 3> mult = loader::q4_ple_multipliers(md.vocab, md.ngram, 0, md.ple_seed);
  const std::vector<uint64_t> sizes = loader::q4_ple_primes(100000, 16, 0), offs = loader::q4_ple_offsets(sizes);
  std::vector<uint64_t> kc(qk::kPleConsts);
  for (uint32_t i = 0; i < 3; ++i) kc[i] = mult[i];
  for (uint32_t h = 0; h < 16; ++h) {
    kc[3 + h] = sizes[h];
    kc[3 + 16 + h] = offs[h];
  }
  l0::Mem kcb = d.upload(kc);
  std::vector<uint32_t> seq(21);
  {
    std::mt19937 rng(51);
    for (uint32_t& t : seq) t = rng() % qk::kVocab;
    seq[0] = seq[13] = 248319;
    seq[4] = seq[9] = seq[10] = qk::kPleEos;
  }
  // the q ranges (shared by both scale forms), random int8 rows
  std::vector<std::unique_ptr<l0::Mem>> q(16);
  for (uint32_t h = 0; h < 16; ++h) {
    q[h] = std::make_unique<l0::Mem>(d.ctx, l0::MemKind::Host, size_t(sizes[h]) * DIM, loader::kQ4PlePage);
    std::mt19937 rng(60 + h);
    int8_t* p = q[h]->as<int8_t>();
    for (size_t i = 0; i < q[h]->size(); ++i) p[i] = int8_t(int(rng() % 255) - 127);
  }
  for (bool bf16_scale : {true, false}) {
    const size_t sb = bf16_scale ? 2 : 4;
    std::vector<std::unique_ptr<l0::Mem>> s(16);
    for (uint32_t h = 0; h < 16; ++h) {
      s[h] = std::make_unique<l0::Mem>(d.ctx, l0::MemKind::Host, size_t(sizes[h]) * sb, loader::kQ4PlePage);
      const std::vector<float> sc = random_f32(sizes[h], 0.001f, 0.05f, 70 + h);
      for (uint64_t r = 0; r < sizes[h]; ++r) {
        if (bf16_scale) s[h]->as<uint16_t>()[r] = rne(sc[r]);
        else s[h]->as<float>()[r] = sc[r];
      }
    }
    const auto scale_of = [&](uint32_t h, uint64_t r) {
      return bf16_scale ? f32(s[h]->as<uint16_t>()[r]) : s[h]->as<float>()[r];
    };
    const auto range = [&](uint32_t r) -> l0::Mem& { return r < 16 ? *q[r] : *s[r - 16]; };
    std::vector<uint64_t> ptrs(32);
    for (uint32_t r = 0; r < 32; ++r) ptrs[r] = reinterpret_cast<uint64_t>(range(r).ptr());
    l0::Mem pb = d.upload(ptrs);
    const std::string name = qk::ple_gather_variant(1, bf16_scale, false, sh);
    l0::Module m(d.ctx, kernels::path(name));
    // the gather: positions 0..20, one launch each
    {
      Ctl ctl(d.ctx);
      l0::Mem ring = d.filled(16 * 4, 0xDEADBEEFu), e = d.zeros(size_t(D) * 2), ids = d.zeros(16 * 8);
      Diff di, de, dr;
      for (uint32_t pos = 0; pos <= 20; ++pos) {
        ctl.at(pos);
        ctl.c->cur_token[0] = seq[pos];
        launch(d, m, "q4_ple_gather", DIM, {qk::kPleHeads, 1, 1}, {ctl.m, ring, pb, kcb, e, ids});
        const loader::Q4PleHistory hh = qr::ple_history(pos, [&](uint32_t t) { return seq[t]; });
        const std::array<uint64_t, 16> want = loader::q4_ple_ids(hh.t0, hh.t1, hh.t2, mult, sizes, offs);
        const std::vector<uint64_t> got = d.read<uint64_t>(ids, 16);
        const std::vector<uint16_t> eg = d.read<uint16_t>(e, D);
        std::vector<uint16_t> ew(D);
        for (uint32_t h = 0; h < 16; ++h) {
          di.add(pos * 16 + h, got[h], want[h]);
          const uint64_t r = want[h] - offs[h];
          qr::ple_row(q[h]->as<int8_t>() + r * DIM, scale_of(h, r), ew.data() + h * DIM, DIM);
        }
        de.all(eg, ew, size_t(pos) * D);
        dr.add(pos, d.read<uint32_t>(ring, 1, (pos % 16) * 4)[0], seq[pos]);
      }
      report(name + " ids (positions 0..20 x 16 heads, host USM)", di);
      report(name + " rows", de);
      report(name + " the id ring", dr);
    }
    // --n-gram-location ssd's staged form: the same ids, the q rows staged by the host at [m][16][160] (the reader's
    // layout), the scales through the same table - e, ids_out and the ring bitwise the table form's, M = 1 and 4
    for (uint32_t M : {1u, 4u}) {
      if (!bf16_scale) break;   // the staged binaries are bf16-scale only (the shipped table's)
      const std::string tn = qk::ple_gather_variant(M, true, false, sh), sn = qk::ple_gather_variant(M, true, true, sh);
      l0::Module tm(d.ctx, kernels::path(tn)), sm(d.ctx, kernels::path(sn));
      Ctl ct(d.ctx), cs(d.ctx);
      l0::Mem rt = d.filled(16 * 4, 0xDEADBEEFu), rs = d.filled(16 * 4, 0xDEADBEEFu);
      l0::Mem et = d.zeros(size_t(M) * D * 2), es = d.zeros(size_t(M) * D * 2);
      l0::Mem it = d.zeros(size_t(M) * 16 * 8), is = d.zeros(size_t(M) * 16 * 8);
      l0::Mem staged(d.ctx, l0::MemKind::Host, size_t(M) * 16 * DIM);
      Diff de2, di2, dr2;
      for (uint32_t pos = 0; pos + M <= 21; pos += M) {
        ct.at(pos, M);
        cs.at(pos, M);
        for (uint32_t m = 0; m < M; ++m) ct.c->cur_token[m] = cs.c->cur_token[m] = seq[pos + m];
        for (uint32_t m = 0; m < M; ++m) {   // the host's ids of row m (the kernel's history rule) and its rows
          const loader::Q4PleHistory hh = qr::ple_history(pos + m, [&](uint32_t t) { return seq[t]; });
          const std::array<uint64_t, 16> id = loader::q4_ple_ids(hh.t0, hh.t1, hh.t2, mult, sizes, offs);
          for (uint32_t h = 0; h < 16; ++h)
            std::memcpy(staged.as<int8_t>() + (size_t(m) * 16 + h) * DIM, q[h]->as<int8_t>() + (id[h] - offs[h]) * DIM,
                        DIM);
        }
        launch(d, tm, "q4_ple_gather", DIM, {qk::kPleHeads, M, 1}, {ct.m, rt, pb, kcb, et, it});
        launch(d, sm, "q4_ple_gather", DIM, {qk::kPleHeads, M, 1}, {cs.m, rs, pb, kcb, es, is, staged});
        de2.all(d.read<uint16_t>(es, size_t(M) * D), d.read<uint16_t>(et, size_t(M) * D), size_t(pos) * D);
        di2.all(d.read<uint64_t>(is, size_t(M) * 16), d.read<uint64_t>(it, size_t(M) * 16), size_t(pos) * 16);
        dr2.all(d.read<uint32_t>(rs, 16), d.read<uint32_t>(rt, 16));
      }
      report(sn + " rows against " + tn + "'s (positions 0..20, staged q rows)", de2);
      report(sn + " ids", di2);
      report(sn + " the id ring", dr2);
    }
    // q4_ple_check: the tags, then the data's first words, through the pointer table
    {
      std::vector<uint32_t> first(33, 0);
      for (uint32_t r = 0; r < 32; ++r) first[r + 1] = first[r] + pages_of(range(r).size());
      const uint32_t pages = first[32];
      l0::Mem fb = d.upload(first), ob = d.zeros(size_t(pages) * 8);
      for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::vector<uint8_t>> saved;
        if (pass == 0)   // tags over the data's first words (restored after)
          for (uint32_t r = 0; r < 32; ++r)
            for (uint32_t p = 0; p < pages_of(range(r).size()); ++p) {
              uint8_t* at = static_cast<uint8_t*>(range(r).ptr()) + size_t(p) * loader::kQ4PlePage;
              saved.emplace_back(at, at + 8);
              const uint64_t tag = loader::q4_ple_tag(r, p);
              std::memcpy(at, &tag, 8);
            }
        launch(d, m, "q4_ple_check", qk::kPleCheckWg, {(pages + qk::kPleCheckWg - 1) / qk::kPleCheckWg, 1, 1},
               {pb, fb, ob, pages});
        std::vector<uint64_t> want;
        for (uint32_t r = 0; r < 32; ++r)
          for (uint32_t p = 0; p < pages_of(range(r).size()); ++p) {
            uint64_t w = 0;
            std::memcpy(&w, static_cast<const uint8_t*>(range(r).ptr()) + size_t(p) * loader::kQ4PlePage, 8);
            want.push_back(w);
          }
        Diff dc;
        dc.all(d.read<uint64_t>(ob, pages), want);
        report(qk::ple_check_variant(bf16_scale, sh) + std::string(pass == 0 ? " q4_ple_check tags (" : " q4_ple_check data words (") +
                   std::to_string(pages) + " pages)",
               dc);
        if (pass == 0) {
          size_t i = 0;
          for (uint32_t r = 0; r < 32; ++r)
            for (uint32_t p = 0; p < pages_of(range(r).size()); ++p)
              std::memcpy(static_cast<uint8_t*>(range(r).ptr()) + size_t(p) * loader::kQ4PlePage, saved[i++].data(), 8);
        }
      }
    }
  }
  // q4_ple_block: 12 positions through the conv ring
  {
    const std::string name = qk::ple_block_variant(1, sh);
    l0::Module m(d.ctx, kernels::path(name));
    std::vector<float> pw = bf16_vals(size_t(3) * HCN, 0.5f, 1.5f, 80);
    const std::vector<float> taps = random_f32(size_t(HCN) * 4, -0.5f, 0.5f, 81);
    pw.insert(pw.end(), taps.begin(), taps.end());
    l0::Mem pwb = d.upload(pw), ring = d.zeros(size_t(qk::kPleRing) * HCN * 2), hb = d.zeros(size_t(HCN) * 2),
            kvb = d.zeros(size_t(KVN) * 4);
    std::vector<std::vector<uint16_t>> hring(16, std::vector<uint16_t>(HCN, 0));
    Ctl ctl(d.ctx);
    Diff dh, dr;
    for (uint32_t pos = 0; pos < 12; ++pos) {
      const std::vector<float> kv = random_f32(KVN, -2.f, 2.f, 90 + pos);
      const std::vector<uint16_t> H = random_bf16(HCN, -2.f, 2.f, 110 + pos);
      ctl.at(pos);
      d.write(hb, H);
      d.write(kvb, kv);
      launch(d, m, "q4_ple_block", qk::kPleBlockWg, {qk::kHc, 1, 1}, {ctl.m, hb, kvb, pwb, ring});
      std::vector<uint16_t> Hh = H, out(HCN);
      const uint16_t* hist[3] = {pos >= 9 ? hring[(pos - 9) % 16].data() : nullptr, pos >= 6 ? hring[(pos - 6) % 16].data() : nullptr,
                                 pos >= 3 ? hring[(pos - 3) % 16].data() : nullptr};
      qr::ple_block(Hh.data(), kv.data(), pw.data(), pw.data() + HCN, pw.data() + 2 * HCN, taps.data(), hist, out.data(), z);
      hring[pos % 16] = out;
      dh.all(d.read<uint16_t>(hb, HCN), Hh, size_t(pos) * HCN);
      dr.all(d.read<uint16_t>(ring, HCN, size_t(pos % 16) * HCN * 2), out, size_t(pos) * HCN);
    }
    report(name + " H (positions 0..11)", dh);
    report(name + " conv ring rows", dr);
  }
}

// ---- 3. the indexer and the selection ------------------------------------------------------------------------------
// Distinct scores 0.01 x (a permutation of 1..n); the blocks of descending ranks [lo, hi) then all set to the score of
// rank lo: an exact tie group straddling the 512 / 513 cut when lo < 512 < hi.
std::vector<float> tied_scores(uint32_t n, uint32_t lo, uint32_t hi, uint32_t seed) {
  std::vector<uint32_t> perm(n);
  for (uint32_t b = 0; b < n; ++b) perm[b] = b + 1;
  std::mt19937 rng(seed);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<float> s(n);
  for (uint32_t b = 0; b < n; ++b) s[b] = 0.01f * float(perm[b]);
  std::vector<uint32_t> idx(n);
  for (uint32_t b = 0; b < n; ++b) idx[b] = b;
  std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return s[a] > s[b]; });
  if (lo < n) {
    const float v = s[idx[lo]];
    for (uint32_t r = lo; r < hi && r < n; ++r) s[idx[r]] = v;
  }
  return s;
}

// One q4_qsa_select launch for row p over `scores` against q4ref::qsa_select: the list, the count word, the words
// past the count untouched, the diagnostic - all exact.
// `cand`: the two-launch deep form instead (q4_qsa_cand over kSelG slices, then q4_qsa_select_cand) - the same words.
bool select_case(Dev& d, l0::Module& m, const std::vector<float>& scores, uint32_t p, std::string* why,
                 bool cand = false) {
  Ctl ctl(d.ctx);
  ctl.at(p);
  l0::Mem sb = d.upload(scores), lb = d.filled(size_t(qk::kListRow) * 4, 0xFFFFFFFFu), db = d.zeros(8);
  if (cand) {
    l0::Mem cb = d.filled(size_t(qk::kSelCandRow) * 4, 0xFFFFFFFFu);
    launch(d, m, "q4_qsa_cand", qk::kSelectWg, {qk::kSelG, 1, 1}, {ctl.m, sb, uint32_t(scores.size()), cb});
    launch(d, m, "q4_qsa_select_cand", qk::kSelectWg, {1, 1, 1}, {ctl.m, sb, uint32_t(scores.size()), cb, lb, db});
  } else {
    launch(d, m, "q4_qsa_select", qk::kSelectWg, {1, 1, 1}, {ctl.m, sb, uint32_t(scores.size()), lb, db});
  }
  const qr::Selection sel = qr::qsa_select(scores.data(), p);
  const std::vector<uint32_t> l = d.read<uint32_t>(lb, qk::kListRow);
  const std::vector<float> dg = d.read<float>(db, 2);
  const uint32_t c = sel.count();
  if (l[qk::kCountWord] != c || c != qr::qsa_count(p)) {
    *why = "count " + std::to_string(l[qk::kCountWord]) + ", want " + std::to_string(c);
    return false;
  }
  for (uint32_t i = 0; i < c; ++i)
    if (l[i] != sel.list[i]) {
      *why = "list[" + std::to_string(i) + "] " + std::to_string(l[i]) + ", want " + std::to_string(sel.list[i]);
      return false;
    }
  for (uint32_t i = c; i < qk::kListRow; ++i)
    if (i != qk::kCountWord && l[i] != 0xFFFFFFFFu) {
      *why = "word " + std::to_string(i) + " past the count written";
      return false;
    }
  if (qr::as_u32(dg[0]) != qr::as_u32(sel.s512) || qr::as_u32(dg[1]) != qr::as_u32(sel.s513)) {
    *why = "diag {" + std::to_string(dg[0]) + ", " + std::to_string(dg[1]) + "}, want {" + std::to_string(sel.s512) + ", " +
           std::to_string(sel.s513) + "}";
    return false;
  }
  return true;
}

// `sh`: the shape set's indexer (Flash-Next's 4 heads, or another set's) - the bf16 form (the reference's).
void qsa_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  const std::string name = qk::qsa_variant(1, true, sh);
  const uint32_t H = sh.idx_heads, D = sh.idx_dim, QN = H * D;
  const uint32_t QO = 512, KO = QO + D;   // the QSA small block's indexer norms (floats, loader::q4_qsa_small)
  l0::Module m(d.ctx, kernels::path(name));
  const model::Qwen4ExpDesc& md = model::qwen4exp();
  // -- prep
  {
    const uint32_t ML = 9004;
    const std::vector<float> rope = loader::q4_rope_table(md, ML);
    const std::vector<float> small = bf16_vals(KO + D, 0.5f, 1.5f, 200);
    l0::Mem rb = d.upload(rope), smb = d.upload(small), qb = d.zeros(QN * 4), tb = d.zeros(size_t(qk::kTailSlots) * D * 2),
            kb = d.zeros(size_t(ML / 4) * D * 2), ib = d.zeros(sh.idx_n() * 4);
    Ctl ctl(d.ctx);
    std::vector<std::vector<uint16_t>> raw(ML);
    Diff dq, dt, dk;
    std::string blocks;
    for (uint32_t pos : {0u, 1u, 2u, 3u, 2044u, 2045u, 2046u, 2047u, 2048u, 2049u, 2050u, 2051u, 8996u, 8997u, 8998u, 8999u}) {
      const std::vector<float> idx = random_f32(sh.idx_n(), -3.f, 3.f, 300 + pos);
      ctl.at(pos);
      d.write(ib, idx);
      launch(d, m, "q4_qsa_prep", D, {H + 1, 1, 1}, {ctl.m, ib, smb, rb, qb, tb, kb});
      std::vector<float> qh(QN);
      qr::qsa_q(idx.data(), small.data() + QO, rope.data() + size_t(pos) * 64, qh.data(), H, D);
      dq.all(d.read<float>(qb, QN), qh, size_t(pos) * QN);
      raw[pos].resize(D);
      qr::qsa_raw_key(idx.data(), raw[pos].data(), H, D);
      dt.all(d.read<uint16_t>(tb, D, size_t(pos % qk::kTailSlots) * D * 2), raw[pos], size_t(pos) * D);
      if ((pos + 1) % qk::kBlock == 0) {
        const uint32_t b = (pos + 1) / 4 - 1;
        const uint16_t* r4[4] = {raw[4 * b].data(), raw[4 * b + 1].data(), raw[4 * b + 2].data(), raw[4 * b + 3].data()};
        std::vector<uint16_t> key(D);
        qr::qsa_block_key(r4, small.data() + KO, rope.data() + size_t(4 * b) * 64, key.data(), D);
        dk.all(d.read<uint16_t>(kb, D, size_t(b) * D * 2), key, size_t(b) * D);
        blocks += (blocks.empty() ? "" : ", ") + std::to_string(b);
      }
    }
    report(name + " q4_qsa_prep q (positions 0..3, 2044..2051, 8996..8999)", dq);
    report(name + " q4_qsa_prep raw keys in the 8-slot tail", dt);
    report(name + " q4_qsa_prep compressed keys (blocks " + blocks + ")", dk);
  }
  // -- scores, then the select over them
  std::vector<float> dev600, dev65536;
  for (uint32_t n : {600u, 65536u}) {
    const uint32_t stride = 65536, p = 4 * n - 1;   // the grid spans max_len / 4 = 65536 blocks (max_len 262144)
    const std::vector<float> q = bf16_vals(QN, -1.f, 1.f, 400 + n);
    const std::vector<uint16_t> keys = random_bf16(size_t(stride) * D, -1.f, 1.f, 401 + n);
    Ctl ctl(d.ctx);
    ctl.at(p);
    l0::Mem qb = d.upload(q), kb = d.upload(keys), sb = d.filled(size_t(stride) * 4, qr::as_u32(-1.0f));
    launch(d, m, "q4_qsa_score", qk::kScoreWg, {stride / qk::kScoreWg, 1, 1}, {ctl.m, qb, kb, sb, stride});
    std::vector<float> got = d.read<float>(sb, stride), want(stride, -1.0f);
    for (uint32_t b = 0; b < n; ++b) want[b] = qr::qsa_score(q.data(), keys.data() + size_t(b) * D, H, D);
    Diff ds;
    ds.all(got, want);
    report(name + " q4_qsa_score at " + std::to_string(n) + " blocks (grid over 65536, nothing past n)", ds);
    got.resize(n);
    (n == 600 ? dev600 : dev65536) = got;
    if (n == 600) {   // n 0 (p 2): nothing written
      ctl.at(2);
      l0::Mem s0 = d.filled(size_t(stride) * 4, qr::as_u32(-1.0f));
      launch(d, m, "q4_qsa_score", qk::kScoreWg, {stride / qk::kScoreWg, 1, 1}, {ctl.m, qb, kb, s0, stride});
      Diff d0;
      d0.all(d.read<float>(s0, stride), std::vector<float>(stride, -1.0f));
      report(name + " q4_qsa_score at p 2 (no complete block): nothing written", d0);
    }
  }
  {
    struct Case {
      std::string name;
      std::vector<float> s;
    };
    std::vector<Case> cases;
    cases.push_back({"n 512 (identity: p 2047..2050)", tied_scores(512, 0, 0, 500)});
    cases.push_back({"n 513 (p 2051..2054), 6 tied across the cut", tied_scores(513, 509, 515, 501)});
    cases.push_back({"n 513, 2 tied at 512 / 513", tied_scores(513, 511, 513, 502)});
    cases.push_back({"n 600, 9 tied across the cut", tied_scores(600, 506, 515, 503)});
    cases.push_back({"n 600, the device's own scores", dev600});
    {
      std::vector<float> z = tied_scores(600, 0, 0, 504);
      std::vector<uint32_t> idx(600);
      for (uint32_t b = 0; b < 600; ++b) idx[b] = b;
      std::shuffle(idx.begin(), idx.end(), std::mt19937(505));
      for (uint32_t i = 0; i < 100; ++i) z[idx[i]] = 0.0f;
      cases.push_back({"n 600, the cut inside 100 zeros", z});
    }
    {
      const std::vector<uint32_t> rows = qr::hex32(fx::kSelRows);
      for (uint32_t r = 0; r < 4; ++r) {
        std::vector<float> s(fx::kSelRowsN[r]);
        for (uint32_t b = 0; b < s.size(); ++b) s[b] = qr::as_f32(rows[size_t(r) * fx::kSelN + b]);
        cases.push_back({"the fixture's row " + std::to_string(r) + " (n " + std::to_string(s.size()) + ")", s});
      }
    }
    {
      std::vector<float> dec(513);
      for (uint32_t b = 0; b < dec.size(); ++b) dec[b] = 1000.0f - float(b);
      cases.push_back({"n 513 decreasing: p's own block (512) a candidate, losing", dec});
      dec[512] = 2000.0f;
      cases.push_back({"n 513: p's own block winning", dec});
    }
    for (const Case& c : cases) {
      bool ok = true;
      std::string why;
      for (const bool cand : {false, true})
        for (uint32_t tail = 0; tail < 4 && ok; ++tail) {
          ok = select_case(d, m, c.s, 4 * uint32_t(c.s.size()) - 1 + tail, &why, cand);
          if (!ok) why = std::string(cand ? " (q4_qsa_select_cand" : " (q4_qsa_select") + ", tail " + std::to_string(tail) + ": " + why + ")";
        }
      report_bool(name + " q4_qsa_select and q4_qsa_select_cand " + c.name + ", tails 0..3: list, count, diag", ok, why);
    }
    for (int k = 0; k < 2; ++k) {   // n 65536 (max_len 262144): the device's scores; coarse scores, ties everywhere
      std::vector<float> s = dev65536;
      if (k == 1) {
        std::mt19937 rng(506);
        for (float& v : s) v = 0.25f * float(rng() % 4096);
      }
      std::string why;
      bool ok = true;
      for (const bool cand : {false, true})
        for (uint32_t tail : {0u, 3u})
          if (ok && !select_case(d, m, s, 4 * 65536 - 1 + tail, &why, cand)) {
            ok = false;
            why = std::string(cand ? " (cand" : " (") + " tail " + std::to_string(tail) + ": " + why + ")";
          }
      report_bool(name + " q4_qsa_select and the deep form n 65536 " + (k ? "coarse ties" : "the device's scores") +
                      ", tails 0 and 3", ok, why);
    }
    // the deep form at its threshold (n 4 x 513, two slices), at 32k positions (n 8235, eight), from 16 slices (n 2 x
    // kSelG x 513) and at the trained 1M (n 262144): random scores, coarse ties,
    // and a tie group straddling the 512 / 513 cut; a slice's own cut tied too (ranks 500..530 equal)
    for (const uint32_t n : {4u * (qk::kTopBlocks + 1), 4u * (qk::kTopBlocks + 1) + 1000, 8235u, 2u * qk::kSelG * (qk::kTopBlocks + 1), 262144u}) {
      std::mt19937 rng(507 + n);
      std::vector<std::pair<std::string, std::vector<float>>> deep;
      std::vector<float> r(n), c(n);
      for (float& v : r) v = float(rng() % 1000000) * 1e-3f;
      for (float& v : c) v = 0.25f * float(rng() % 4096);
      deep.push_back({"random", r});
      deep.push_back({"coarse ties", c});
      deep.push_back({"a tie group across 512 / 513", tied_scores(n, 500, 530, 508 + n)});
      deep.push_back({"a tie group of 2000 across the cut", tied_scores(n, 100, 2100, 509 + n)});
      for (const auto& [what, s] : deep) {
        std::string why;
        bool ok = true;
        for (uint32_t tail : {0u, 3u})
          if (ok && !select_case(d, m, s, 4 * n - 1 + tail, &why, true)) {
            ok = false;
            why = " (tail " + std::to_string(tail) + ": " + why + ")";
          }
        report_bool(name + " q4_qsa_select_cand n " + std::to_string(n) + " " + what + ", tails 0 and 3", ok, why);
      }
    }
  }
}

// ---- 9. the int4 x int4 indexer (QSA_I4H) -----------------------------------------------------------------
// Synthetic indexer inputs at real shapes: `rows` query rows [rows][4][128] and n compressed keys [n][128], bf16 values,
// each vector rescaled to the RMS of the channel weights the (1 + w) norms leave. Regime 0: weights 1 + 0.3 N(0, 1);
// 1: four of them x6 (outlier channels); 2: as 1, plus 400 keys pulled toward row 0's heads (relevant blocks).
struct IdxSet {
  std::vector<float> q;
  std::vector<uint16_t> keys;
};
IdxSet idx_set(uint32_t n, uint32_t rows, int regime, uint32_t seed, uint32_t heads = qk::kIdxHeads,
               uint32_t D = qk::kIdxDim) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_real_distribution<float> ud(0.f, 1.f);
  std::vector<float> w(D);
  float wm = 0;
  for (float& x : w) x = 1.f + 0.3f * nd(rng);
  if (regime >= 1)
    for (int c = 0; c < 4; ++c) w[rng() % D] *= 6.f;
  for (float x : w) wm += x / float(D);
  const auto unit = [&](float* v) {   // RMS -> wm
    double ss = 0;
    for (uint32_t i = 0; i < D; ++i) ss += double(v[i]) * v[i];
    const float k = wm / float(std::sqrt(ss / double(D)) + 1e-30);
    for (uint32_t i = 0; i < D; ++i) v[i] *= k;
  };
  IdxSet s;
  s.q.resize(size_t(rows) * heads * D);
  const std::mdspan qv(s.q.data(), rows * heads, D);
  for (uint32_t v = 0; v < rows * heads; ++v) {
    float* x = &qv[v, 0];
    for (uint32_t i = 0; i < D; ++i) x[i] = nd(rng) * w[i];
    unit(x);
    for (uint32_t i = 0; i < D; ++i) x[i] = rf(x[i]);
  }
  std::vector<float> k(size_t(n) * D);
  const std::mdspan kv(k.data(), n, D);
  for (size_t i = 0; i < k.size(); ++i) k[i] = nd(rng) * w[i % D];
  if (regime == 2)
    for (int r = 0; r < 400; ++r) {
      const uint32_t b = rng() % n, h = rng() % heads;
      const float a = 1.5f * std::sqrt(float(D)) / wm * ud(rng);
      for (uint32_t i = 0; i < D; ++i) kv[b, i] += a * qv[h, i] / std::sqrt(float(D));
    }
  s.keys.resize(k.size());
  const std::mdspan keys(s.keys.data(), n, D);
  for (uint32_t b = 0; b < n; ++b) {
    unit(&kv[b, 0]);
    for (uint32_t i = 0; i < D; ++i) keys[b, i] = rne(kv[b, i]);
  }
  return s;
}
// idx_keys in the QSA_I4H layout: slot b (kI4KeySlot B) = its packed key.
std::vector<uint8_t> i4_slots(const std::vector<uint16_t>& keys, size_t slots, uint32_t D = qk::kIdxDim) {
  const size_t slot = qr::qsa_key_slot(D);
  std::vector<uint8_t> out(slots * slot, 0);
  const std::mdspan in(keys.data(), keys.size() / D, D);
  const std::mdspan ov(out.data(), slots, slot);
  for (size_t b = 0; b < keys.size() / D; ++b) qr::qsa_key_i4(&in[b, 0], &ov[b, 0], D);
  return out;
}
// idx_q rows in the QSA_I4H layout: row m's heads x 4D-byte footprint (2048 at 4 x 128) = its packed heads.
std::vector<uint8_t> i4_rows(const std::vector<float>& q, uint32_t heads = qk::kIdxHeads, uint32_t D = qk::kIdxDim) {
  std::vector<uint8_t> out(q.size() * 4, 0);
  const size_t qn = size_t(heads) * D, rb = qn * 4;
  const std::mdspan in(q.data(), q.size() / qn, qn);
  const std::mdspan ov(out.data(), q.size() / qn, rb);
  for (size_t m = 0; m < q.size() / qn; ++m) qr::qsa_q_i4(&in[m, 0], &ov[m, 0], heads, D);
  return out;
}
// The selected blocks of one row (n > 512) as a set test: how many of `want`'s blocks `got` has.
uint32_t common_blocks(const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
  uint32_t c = 0;
  for (uint32_t b : want) c += std::binary_search(got.begin(), got.end(), b);
  return c;
}

// `sh`: the shape set's indexer (Flash-Next's 4 x 128, or another set's heads x dim) - the prep, the scores, the prefill
// form's and the selection agreement with the bf16 form.
void qsa_i4_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  const model::Qwen4ExpDesc& md = model::qwen4exp();
  const uint32_t H = sh.idx_heads, D = sh.idx_dim, RB = H * D * 4;   // a query row's footprint (2048 B at 4 x 128)
  const size_t slot = qr::qsa_key_slot(D);                               // the packed keys' slot stride (72 B at 128)
  const uint32_t QO = 512, KO = QO + D, PQ = H * qr::qsa_key_slot(D);   // the norms; a row's packed bytes
  const std::string name = qk::qsa_variant(1, false, sh);
  l0::Module m(d.ctx, kernels::path(name));
  // -- prep: the packed query heads, the packed compressed keys, the raw tail (bf16, as the bf16 form's)
  {
    const uint32_t ML = 9004;
    const std::vector<float> rope = loader::q4_rope_table(md, ML);
    const std::vector<float> small = bf16_vals(KO + D, 0.5f, 1.5f, 200);
    l0::Mem rb = d.upload(rope), smb = d.upload(small), qb = d.zeros(RB), tb = d.zeros(size_t(qk::kTailSlots) * D * 2),
            kb = d.zeros(size_t(ML / 4) * slot), ib = d.zeros(sh.idx_n() * 4);
    Ctl ctl(d.ctx);
    std::vector<std::vector<uint16_t>> raw(ML);
    Diff dq, dt, dk;
    for (uint32_t pos : {0u, 1u, 2u, 3u, 2044u, 2045u, 2046u, 2047u, 2048u, 2049u, 2050u, 2051u, 8996u, 8997u, 8998u, 8999u}) {
      const std::vector<float> idx = random_f32(sh.idx_n(), -3.f, 3.f, 300 + pos);
      ctl.at(pos);
      d.write(ib, idx);
      launch(d, m, "q4_qsa_prep", D, {H + 1, 1, 1}, {ctl.m, ib, smb, rb, qb, tb, kb});
      std::vector<float> qh(H * D);
      qr::qsa_q(idx.data(), small.data() + QO, rope.data() + size_t(pos) * 64, qh.data(), H, D);
      std::vector<uint8_t> want(RB, 0);
      qr::qsa_q_i4(qh.data(), want.data(), H, D);
      want.resize(PQ);
      dq.all(d.read<uint8_t>(qb, PQ), want, size_t(pos) * PQ);
      raw[pos].resize(D);
      qr::qsa_raw_key(idx.data(), raw[pos].data(), H, D);
      dt.all(d.read<uint16_t>(tb, D, size_t(pos % qk::kTailSlots) * D * 2), raw[pos], size_t(pos) * D);
      if ((pos + 1) % qk::kBlock == 0) {
        const uint32_t b = (pos + 1) / 4 - 1;
        const uint16_t* r4[4] = {raw[4 * b].data(), raw[4 * b + 1].data(), raw[4 * b + 2].data(), raw[4 * b + 3].data()};
        std::vector<uint16_t> key(D);
        qr::qsa_block_key(r4, small.data() + KO, rope.data() + size_t(4 * b) * 64, key.data(), D);
        std::vector<uint8_t> packed(slot, 0);
        qr::qsa_key_i4(key.data(), packed.data(), D);
        dk.all(d.read<uint8_t>(kb, slot, size_t(b) * slot), packed, size_t(b) * slot);
      }
    }
    report(name + " q4_qsa_prep packed query heads (positions 0..3, 2044..2051, 8996..8999)", dq);
    report(name + " q4_qsa_prep raw keys in the 8-slot tail", dt);
    report(name + " q4_qsa_prep packed compressed keys (blocks 0, 511, 512, 2249)", dk);
  }
  // -- score, one row: bitwise the host twin, nothing past n
  for (uint32_t n : {600u, 65536u}) {
    const uint32_t stride = 65536, p = 4 * n - 1;
    const IdxSet s = idx_set(n, 1, 1, 400 + n, H, D);
    const std::vector<uint8_t> rows = i4_rows(s.q, H, D), slots = i4_slots(s.keys, stride, D);
    Ctl ctl(d.ctx);
    ctl.at(p);
    l0::Mem qb = d.upload(rows), kb = d.upload(slots), sb = d.filled(size_t(stride) * 4, qr::as_u32(-1.0f));
    launch(d, m, "q4_qsa_score", qk::kScoreWg, {stride / qk::kScoreWg, 1, 1}, {ctl.m, qb, kb, sb, stride});
    std::vector<float> want(stride, -1.0f);
    for (uint32_t b = 0; b < n; ++b) want[b] = qr::qsa_score_i4(rows.data(), slots.data() + size_t(b) * slot, H, D);
    Diff ds;
    ds.all(d.read<float>(sb, stride), want);
    report(name + " q4_qsa_score at " + std::to_string(n) + " blocks (grid over 65536, nothing past n)", ds);
  }
  // -- the prefill form: SCORE_R rows a work-group, 10 rows straddling block ends (rows past C untouched)
  {
    const std::string pf = qk::pf_qsa_variant(qk::kPfC, false, sh);
    l0::Module mp(d.ctx, kernels::path(pf));
    const uint32_t C = 10, p0 = 4 * 700 - 3, stride = 1024, nl = (p0 + C) / 4;
    const IdxSet s = idx_set(nl, C, 2, 450, H, D);
    const std::vector<uint8_t> rows = i4_rows(s.q, H, D), slots = i4_slots(s.keys, stride, D);
    Ctl ctl(d.ctx);
    ctl.at(p0, C);
    l0::Mem qb = d.upload(rows), kb = d.upload(slots), sb = d.filled(size_t(C + 2) * stride * 4, qr::as_u32(-1.0f));
    launch(d, mp, "q4_qsa_score", qk::kScoreWg, {(nl + qk::kScoreWg - 1) / qk::kScoreWg, qk::pf_score_groups(C), 1},
           {ctl.m, qb, kb, sb, stride});
    std::vector<float> want(size_t(C + 2) * stride, -1.0f);
    const std::mdspan wv(want.data(), C + 2, stride);
    const std::mdspan rv(rows.data(), rows.size() / RB, RB), sv(slots.data(), stride, slot);
    for (uint32_t j = 0; j < C; ++j)
      for (uint32_t b = 0; b < (p0 + j + 1) / 4; ++b) wv[j, b] = qr::qsa_score_i4(&rv[j, 0], &sv[b, 0], H, D);
    Diff ds;
    ds.all(d.read<float>(sb, size_t(C + 2) * stride), want);
    report(pf + " q4_qsa_score, 10 rows from p " + std::to_string(p0) + " (4 a work-group; each row its own blocks)", ds);
  }
  // -- selection against the bf16 form's (the device's int4 scores, 8 rows a set): per row the fraction of the bf16
  //    top 512 kept
  const char* regimes[] = {"plain", "outlier channels", "outliers + relevant blocks"};
  for (int regime = 0; regime < 3; ++regime)
    for (uint32_t n : {600u, 1024u, 8192u, 32768u}) {
      const uint32_t stride = 32768, R = 8, p = 4 * n - 1;
      const IdxSet s = idx_set(n, R, regime, 600 + 10 * regime + n, H, D);
      const std::vector<uint8_t> rows = i4_rows(s.q, H, D), slots = i4_slots(s.keys, stride, D);
      l0::Mem kb = d.upload(slots), sb = d.zeros(size_t(stride) * 4);
      Ctl ctl(d.ctx);
      ctl.at(p);
      double sum = 0, worst = 1;
      Diff ds;
      for (uint32_t r = 0; r < R; ++r) {
        l0::Mem qb = d.upload(rows.data() + size_t(r) * RB, RB);
        launch(d, m, "q4_qsa_score", qk::kScoreWg, {stride / qk::kScoreWg, 1, 1}, {ctl.m, qb, kb, sb, stride});
        const std::vector<float> got = d.read<float>(sb, n);
        std::vector<float> ref(n), twin(n);
        for (uint32_t b = 0; b < n; ++b) {
          ref[b] = qr::qsa_score(s.q.data() + size_t(r) * H * D, s.keys.data() + size_t(b) * D, H, D);
          twin[b] = qr::qsa_score_i4(rows.data() + size_t(r) * RB, slots.data() + size_t(b) * slot, H, D);
        }
        ds.all(got, twin, size_t(r) * n);
        const qr::Selection a = qr::qsa_select(ref.data(), p), g = qr::qsa_select(got.data(), p);
        const double frac = double(common_blocks(g.blocks, a.blocks)) / qk::kTopBlocks;
        sum += frac;
        worst = std::min(worst, frac);
      }
      report(name + " agreement scores (" + regimes[regime] + ", " + std::to_string(n) + " blocks) vs the host twin", ds);
      std::printf("  %s selection agreement with the bf16 form's, %s, %u blocks (%u positions), %u rows: mean %.4f, "
                  "worst row %.4f\n",
                  name.c_str(), regimes[regime], n, n * 4, R, sum / R, worst);
    }
}

// ---- 9b. the selection deep in the cache (--long-pos) ---------------------------------------------------------------
// Qwen4-35B-A3B on one card past 64k positions: the rows of a 2..16-row verify list and of a prompt chunk of at most
// kPfSelDeepRows rows switch to the deep select (q4_qsa_cand + q4_qsa_select_cand) once a row sees kSelDeep blocks
// (position 65,663); a wider chunk keeps q4_qsa_select, the one-row step goes deep from 4 x 513 blocks. Each form at the
// binary and work-group the engine binds, max_len 131072 (stride 32768 blocks), rows straddling 65,663, from 70,000 and
// ending at 131,071: the int4 scores bitwise the host twin (nothing written past a row's blocks), then every row's list,
// count and diagnostic exactly q4ref::qsa_select's (score desc, block asc: ties to the lower block) - on those scores,
// on coarse scores (ties everywhere), and on tie groups straddling the 512 / 513 cut.
struct LongForm {
  std::string bin;
  uint32_t wg, rows;
  bool pf, deep;   // pf: SCORE_R rows a score work-group; deep: q4_qsa_cand + q4_qsa_select_cand, else q4_qsa_select
};
// The R rows' lists from p0 against q4ref::qsa_select over row j's scores at s + j x stride: list, count, the words
// past the count untouched, diag.
bool long_lists_ok(Dev& d, const l0::Mem& lb, const l0::Mem& db, const std::vector<float>& s, uint32_t stride, uint32_t p0,
                   uint32_t R, std::string* why) {
  const std::vector<uint32_t> l = d.read<uint32_t>(lb, size_t(R) * qk::kListRow);
  const std::vector<float> dg = d.read<float>(db, size_t(R) * 2);
  for (uint32_t j = 0; j < R; ++j) {
    const uint32_t p = p0 + j;
    const qr::Selection sel = qr::qsa_select(s.data() + size_t(j) * stride, p);
    const uint32_t* row = l.data() + size_t(j) * qk::kListRow;
    const std::string at = "row " + std::to_string(j) + " (p " + std::to_string(p) + ", " +
                           std::to_string((p + 1) / qk::kBlock) + " blocks): ";
    if (row[qk::kCountWord] != sel.count()) {
      *why = at + "count " + std::to_string(row[qk::kCountWord]) + ", want " + std::to_string(sel.count());
      return false;
    }
    for (uint32_t i = 0; i < sel.count(); ++i)
      if (row[i] != sel.list[i]) {
        *why = at + "list[" + std::to_string(i) + "] " + std::to_string(row[i]) + ", want " + std::to_string(sel.list[i]);
        return false;
      }
    for (uint32_t i = sel.count(); i < qk::kListRow; ++i)
      if (i != qk::kCountWord && row[i] != 0xFFFFFFFFu) {
        *why = at + "word " + std::to_string(i) + " past the count written";
        return false;
      }
    if (qr::as_u32(dg[2 * j]) != qr::as_u32(sel.s512) || qr::as_u32(dg[2 * j + 1]) != qr::as_u32(sel.s513)) {
      *why = at + "diag {" + std::to_string(dg[2 * j]) + ", " + std::to_string(dg[2 * j + 1]) + "}, want {" +
             std::to_string(sel.s512) + ", " + std::to_string(sel.s513) + "}";
      return false;
    }
  }
  return true;
}

int qsa_long_pos_tests(Dev& d) {
  const qk::Q4Shapes& sh = qk::kQwen4Moe;
  const uint32_t H = sh.idx_heads, D = sh.idx_dim, RB = H * D * 4, stride = 131072 / qk::kBlock, QR = 128;
  const size_t slot = qr::qsa_key_slot(D);
  std::vector<LongForm> forms = {
      {qk::qsa_variant(1, false, sh), qk::kSelectWg, 1, false, true},              // the plain step
      {qk::qsa_variant(4, false, sh), qk::kSelectWg, 4, false, true},              // the MTP head's verify
      {qk::wide_qsa_variant(qk::kDfRows, sh), qk::kSelectWg, qk::kDfRows, true, true},       // the drafter's verify
      {qk::wide_qsa_variant(qk::kWideRows, sh), qk::kSelectWg, qk::kWideRows, true, true},   // the 16-row list
      {qk::pf_qsa_variant(qk::kPfC, false, sh), qk::kPfSelectWg, qk::kPfSelDeepRows, true, true},   // a short chunk
      {qk::pf_qsa_variant(qk::kPfC, false, sh), qk::kPfSelectWg, 37, true, true},
      {qk::pf_qsa_variant(qk::kPfCWide, false, sh), qk::kPfSelectWg, qk::kPfSelDeepRows, true, true},
      {qk::pf_qsa_variant(qk::kPfC, false, sh), qk::kPfSelectWg, QR, true, false},   // a wider chunk: q4_qsa_select
  };
  // one key set over the whole cache and QR query rows; the host twin's score of query j against block b, once
  const IdxSet s = idx_set(stride, QR, 2, 1910, H, D);
  const std::vector<uint8_t> rows = i4_rows(s.q, H, D), slots = i4_slots(s.keys, stride, D);
  std::vector<float> host(size_t(QR) * stride);
  const std::mdspan hv(host.data(), QR, stride);
  const std::mdspan rv(rows.data(), rows.size() / RB, RB), sv(slots.data(), stride, slot);
  for (uint32_t j = 0; j < QR; ++j)
    for (uint32_t b = 0; b < stride; ++b) hv[j, b] = qr::qsa_score_i4(&rv[j, 0], &sv[b, 0], H, D);
  l0::Mem qb = d.upload(rows), kb = d.upload(slots);
  const uint32_t thr = qk::kBlock * qk::kSelDeep - 1;   // the first position whose row sees kSelDeep blocks
  for (const LongForm& f : forms) {
    if (!built(f.bin)) {
      report_bool(f.bin + " (" + std::to_string(f.rows) + " rows): built", false, " - its binary is missing");
      continue;
    }
    l0::Module m(d.ctx, kernels::path(f.bin));
    const uint32_t R = f.rows;
    for (const uint32_t p0 : {thr - R / 2, 70000u, 131072u - R}) {
      Ctl ctl(d.ctx);
      ctl.at(p0, R);
      l0::Mem sb = d.filled(size_t(R) * stride * 4, qr::as_u32(-1.0f)), cb = d.filled(size_t(R) * qk::kSelCandRow * 4, 0xFFFFFFFFu);
      launch(d, m, "q4_qsa_score", qk::kScoreWg, {stride / qk::kScoreWg, f.pf ? qk::pf_score_groups(R) : R, 1},
             {ctl.m, qb, kb, sb, stride});
      std::vector<float> want(size_t(R) * stride, -1.0f);
      for (uint32_t j = 0; j < R; ++j)
        std::copy_n(host.begin() + size_t(j) * stride, (p0 + j + 1) / qk::kBlock, want.begin() + size_t(j) * stride);
      const std::vector<float> got = d.read<float>(sb, size_t(R) * stride);
      Diff ds;
      ds.all(got, want);
      const std::string at = f.bin + " " + std::to_string(R) + " rows from p " + std::to_string(p0);
      report(at + ": q4_qsa_score (nothing past a row's blocks)", ds);
      // the selection over the device's scores, then over coarse and tied scores written in their place
      std::vector<std::pair<std::string, std::vector<float>>> sets;
      sets.push_back({"the device's scores", got});
      std::vector<float> coarse = want, tied = want, wide = want;
      std::mt19937 rng(p0 + R);
      for (uint32_t j = 0; j < R; ++j) {
        const uint32_t n = (p0 + j + 1) / qk::kBlock;
        float* c = coarse.data() + size_t(j) * stride;
        for (uint32_t b = 0; b < n; ++b) c[b] = 0.25f * float(rng() % 4096);
        const std::vector<float> t = tied_scores(n, 500, 530, p0 + j), w = tied_scores(n, 100, 2100, p0 + 7 * j);
        std::copy(t.begin(), t.end(), tied.begin() + size_t(j) * stride);
        std::copy(w.begin(), w.end(), wide.begin() + size_t(j) * stride);
      }
      sets.push_back({"coarse ties", coarse});
      sets.push_back({"a tie group across 512 / 513", tied});
      sets.push_back({"a tie group of 2000 across the cut", wide});
      for (const auto& [what, sc] : sets) {
        d.write(sb, sc);
        l0::Mem lb = d.filled(size_t(R) * qk::kListRow * 4, 0xFFFFFFFFu), db = d.zeros(size_t(R) * 8);
        if (f.deep) {
          launch(d, m, "q4_qsa_cand", f.wg, {qk::kSelG, R, 1}, {ctl.m, sb, stride, cb});
          launch(d, m, "q4_qsa_select_cand", f.wg, {1, R, 1}, {ctl.m, sb, stride, cb, lb, db});
        } else {
          launch(d, m, "q4_qsa_select", f.wg, {1, R, 1}, {ctl.m, sb, stride, lb, db});
        }
        std::string why;
        const bool ok = long_lists_ok(d, lb, db, sc, stride, p0, R, &why);
        report_bool(at + (f.deep ? ": q4_qsa_cand + q4_qsa_select_cand, " : ": q4_qsa_select, ") + what +
                        ": list, count, diag", ok, ok ? "" : " (" + why + ")");
      }
    }
  }
  std::printf("qwen4exp_kernels_test --long-pos %s\n", failures ? "FAILED" : "OK");
  return failures ? 1 : 0;
}

// ---- 4. the route and the MoE --------------------------------------------------------------------------------------
// q4_route at a shape set (Flash-Next's: the fixture's rows and its crafted tie as well; another set - the
// q4m at 256 experts top 8, one expert a lane - random rows and a crafted tie for its K-th slot).
void route_tests(Dev& d, const qk::Q4Shapes& sh) {
  const std::string name = qk::route_variant(1, sh);
  const uint32_t E = sh.experts, K = sh.top_k, RN = qk::router_n(sh);
  const bool fn = &sh == &qk::kFlashNext;
  l0::Module m(d.ctx, kernels::path(name));
  const auto one = [&](const std::vector<float>& lg) {
    l0::Mem lb = d.upload(lg), rb = d.filled(qk::route::kWords * 4, 0xFFFFFFFFu);
    launch(d, m, "q4_route", qk::route_lanes(sh), {1, 1, 1}, {lb, rb});
    return d.read<uint32_t>(rb, qk::route::kWords);
  };
  Diff dr;
  size_t tag = 0;
  const auto check = [&](const std::vector<float>& lg) {
    const std::vector<uint32_t> got = one(lg);
    dr.all(got, qr::route_row(qr::route(lg.data(), E, K)), tag++ * qk::route::kWords);
    return got;
  };
  for (uint32_t s = 0; s < (fn ? 8u : 64u); ++s) {
    std::vector<float> lg = random_f32(RN, -3.f, 3.f, 600 + s);
    for (uint32_t e = E + 1; e < RN; ++e) lg[e] = 0.0f;
    check(lg);
  }
  bool fix = true;
  if (fn) {
    const std::vector<uint32_t> L = qr::hex32(fx::kRouteLogits);
    const std::mdspan lv(L.data(), L.size() / RN, RN);
    for (uint32_t r = 0; r < 4; ++r) {
      std::vector<float> lg(RN);
      for (uint32_t e = 0; e < RN; ++e) lg[e] = qr::as_f32(lv[r, e]);
      const std::vector<uint32_t> got = check(lg);
      for (uint32_t k = 0; k < K; ++k) fix = fix && got[k] == fx::kRouteRuledIds[r * 10 + k];
    }
  }
  bool tie = true;
  {
    // K - 1 clear winners, then two tied for the K-th: the lower id takes it (Flash-Next's: 300 / 7 for the 10th)
    std::vector<float> lg(RN, -4.0f);
    std::vector<uint32_t> win = {500, 3, 250, 128, 77, 400, 9, 311, 64};
    if (!fn) {
      win.clear();
      for (uint32_t j = 0; j + 1 < K; ++j) win.push_back((j * 97 + 3) % E);
    }
    const uint32_t hi = fn ? 300 : E - 9, lo = 7;
    for (uint32_t j = 0; j + 1 < K; ++j) lg[win[j]] = 2.0f + 0.125f * float(j);
    lg[hi] = lg[lo] = 1.0f;
    lg[E] = 0.5f;
    const std::vector<uint32_t> got = check(lg);
    tie = got[K - 1] == lo;
    for (uint32_t j = 0; j + 1 < K; ++j) tie = tie && got[j] == win[K - 2 - j];
  }
  report(name + " route rows (" + std::to_string(fn ? 8 : 64) + " random" + (fn ? ", the fixture's 4" : "") +
             ", a crafted tie)", dr);
  if (fn) report_bool(name + " ids = the fixture's ruled ids (its tie (99, 431), the -1e30 row)", fix);
  report_bool(name + " a tie for the K-th: the lower id", tie);
}

// (another shape set: its experts, top-k, widths and slots - q4m's 256 x 512 top 8 at 2048)
void moe_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  route_tests(d, sh);
  const bool fn = &sh == &qk::kFlashNext;
  const uint32_t D = sh.hidden, I = sh.inter, K = sh.top_k, SL = sh.slots();
  const qr::Shape z = ref_shape(sh);
  const size_t gub = qr::gate_up_block_words(z), dnb = qr::down_block_words(z);
  const std::vector<uint32_t> gu = random_blocks(gub * sh.experts, 700), dn = random_blocks(dnb * sh.experts, 701);
  const std::vector<uint32_t> sh_gu4 = random_blocks(gub, 702), sh_dn4 = random_blocks(dnb, 703);
  const std::vector<uint16_t> sh_gub = random_bf16(size_t(D) * 2 * I, -0.03f, 0.03f, 704);
  const std::vector<uint16_t> sh_dnb = random_bf16(size_t(I) * D, -0.05f, 0.05f, 705);
  const std::vector<uint16_t> x = random_bf16(D, -0.5f, 0.5f, 706);
  l0::Mem gb = d.upload(gu), db = d.upload(dn), xb = d.upload(x);
  // Flash-Next's ids and weights; another set's top-k of the weights over distinct ids within its experts
  uint32_t ids[10] = {511, 0, 17, 128, 255, 256, 300, 383, 400, 480};
  const float w_all[10] = {rf(0.21875f), rf(0.15625f), rf(0.125f), rf(0.109375f), rf(0.09375f),
                           rf(0.0859375f), rf(0.078125f), rf(0.0625f), rf(0.046875f), rf(0.0390625f)};
  if (!fn)
    for (uint32_t k = 0; k < K; ++k) ids[k] = (sh.experts - 1 + 37 * k) % sh.experts;
  const float sg_all = rf(0.40625f);
  for (bool shb : {false, true}) {
    const std::string name = qk::moe_variant(1, shb, false, false, false, sh);
    l0::Module m(d.ctx, kernels::path(name));
    l0::Mem sgu = shb ? d.upload(sh_gub) : d.upload(sh_gu4), sdn = shb ? d.upload(sh_dnb) : d.upload(sh_dn4);
    const std::vector<uint16_t> h_ref =
        qr::gate_up(ids, x.data(), gu.data(), shb ? nullptr : sh_gu4.data(), shb ? sh_gub.data() : nullptr, sh.moe_up_ks, z);
    std::vector<uint16_t> y_all;
    for (int c = -1; c <= int(SL); ++c) {   // -1 every slot; 0..K-1 routed slot c alone; K the shared slot alone; K + 1 a replay of -1
      const bool every = c < 0 || c == int(SL);
      float w[10];
      for (uint32_t k = 0; k < K; ++k) w[k] = (every || c == int(k)) ? w_all[k] : 0.0f;
      const float sg = (every || c == int(K)) ? sg_all : 0.0f;
      std::vector<uint32_t> row(qk::route::kWords, 0);
      for (uint32_t k = 0; k < K; ++k) {
        row[qk::route::kIds + k] = ids[k];
        row[qk::route::kWeights + k] = qr::as_u32(w[k]);
      }
      row[qk::route::kSharedGate] = qr::as_u32(sg);
      l0::Mem rb = d.upload(row), hb = d.zeros(size_t(SL) * I * 2), yb = d.zeros(size_t(D) * 2);
      launch(d, m, "q4_moe_gate_up", qk::moe_gate_up_wg(sh), {qk::moe_gate_up_groups(sh), 1, 1}, {rb, xb, gb, sgu, hb});
      launch(d, m, "q4_moe_down", qk::moe_down_wg(sh), {D / 16, 1, 1}, {rb, hb, db, sdn, yb});
      const std::vector<uint16_t> h = d.read<uint16_t>(hb, size_t(SL) * I), y = d.read<uint16_t>(yb, D);
      const std::vector<uint16_t> y_ref =
          qr::down(ids, w, sg, h_ref, dn.data(), shb ? nullptr : sh_dn4.data(), shb ? sh_dnb.data() : nullptr, sh.moe_dn_ks, z);
      if (c == -1) {
        Diff dh;
        dh.all(h, h_ref);
        report(name + " gate_up h [" + std::to_string(SL) + "][" + std::to_string(I) + "] (ids " + std::to_string(ids[0]) +
                   ", " + std::to_string(ids[1]) + ", " + std::to_string(ids[2]) + ", ... over " + std::to_string(sh.experts) + " blocks)",
               dh);
        y_all = y;
      }
      if (c == int(SL)) {
        report_bool(name + " a replay of every slot", y == y_all);
        continue;
      }
      Diff dy;
      dy.all(y, y_ref);
      const std::string what = c < 0 ? "every slot" : c == int(K) ? "the shared slot alone" : "routed slot " + std::to_string(c) + " alone (id " + std::to_string(ids[c]) + ")";
      report(name + " down + combine, " + what, dy);
    }
  }
}

// ---- the int3 routed experts (q4_moe.cl EXP_BITS 3) and their input rotations (q4_exp_rot.cl) ---------------------
// int4 blocks whose nibbles are all code + 4 (code 0 .. 7: 4 + (n & 7)), and the same tiles as int3 (the 2-bit and
// 1-bit planes q4_exp3.h reads, the scales unchanged): the _X3 binary over the int3 tiles must be the int4 reference
// over the int4 blocks, its routed slots over the rotated x, bitwise.
void int3_codes(uint32_t* tiles, size_t n) {
  for (size_t t = 0; t < n; ++t)
    for (int i = 0; i < 128; ++i) tiles[t * 136 + i] = (tiles[t * 136 + i] & 0x77777777u) + 0x44444444u;
}
void int3_tiles(const uint32_t* b4, size_t n, uint32_t* b3) {   // b3 zeroed, n tiles
  for (size_t t = 0; t < n; ++t) {
    const uint32_t* s = b4 + t * 136;
    uint32_t* o = b3 + t * 104;
    for (uint32_t lane = 0; lane < 16; ++lane)
      for (uint32_t j = 0; j < 8; ++j)
        for (uint32_t p = 0; p < 8; ++p) {
          const uint32_t code = ((s[j * 16 + lane] >> (4 * p)) & 15u) - 4u;
          o[(j / 2) * 16 + lane] |= (code & 3u) << (4 * p + 2 * (j % 2));
          o[64 + (j / 4) * 16 + lane] |= (code >> 2) << (4 * p + j % 4);
        }
    std::copy(s + 128, s + 136, o + 96);
  }
}
void int3_moe_tests(Dev& d) {
  const qk::Q4Shapes& sh = qk::kFlashNext;
  const uint32_t D = sh.hidden, I = sh.inter, K = sh.top_k, SL = sh.slots();
  const qr::Shape z = ref_shape(sh);
  const size_t gub = qr::gate_up_block_words(z), dnb = qr::down_block_words(z);
  const size_t gu3 = gub / 136 * 104, dn3 = dnb / 136 * 104;
  const uint32_t ids[10] = {511, 0, 17, 128, 255, 256, 300, 383, 400, 480};
  float w[10] = {rf(0.21875f), rf(0.15625f), rf(0.125f), rf(0.109375f), rf(0.09375f),
                 rf(0.0859375f), rf(0.078125f), rf(0.0625f), rf(0.046875f), rf(0.0390625f)};
  const float sg = rf(0.40625f);
  // the routed ids' blocks only (the others are never read)
  std::vector<uint32_t> gu4(gub * sh.experts, 0), dn4(dnb * sh.experts, 0), gu(gu3 * sh.experts, 0),
      dn(dn3 * sh.experts, 0);
  for (uint32_t k = 0; k < K; ++k) {
    const std::vector<uint32_t> g = random_blocks(gub, 720 + k), e = random_blocks(dnb, 740 + k);
    std::copy(g.begin(), g.end(), gu4.begin() + size_t(ids[k]) * gub);
    std::copy(e.begin(), e.end(), dn4.begin() + size_t(ids[k]) * dnb);
    int3_codes(gu4.data() + size_t(ids[k]) * gub, gub / 136);
    int3_codes(dn4.data() + size_t(ids[k]) * dnb, dnb / 136);
    int3_tiles(gu4.data() + size_t(ids[k]) * gub, gub / 136, gu.data() + size_t(ids[k]) * gu3);
    int3_tiles(dn4.data() + size_t(ids[k]) * dnb, dnb / 136, dn.data() + size_t(ids[k]) * dn3);
  }
  const std::vector<uint32_t> sh_gu4 = random_blocks(gub, 702), sh_dn4 = random_blocks(dnb, 703);
  const std::vector<uint16_t> x = random_bf16(D, -0.5f, 0.5f, 706);
  std::vector<uint16_t> xr(D);
  for (uint32_t b = 0; b < D / 128; ++b) qr::hadamard128(x.data() + b * 128, xr.data() + b * 128);
  std::vector<uint32_t> row(qk::route::kWords, 0);
  for (uint32_t k = 0; k < K; ++k) {
    row[qk::route::kIds + k] = ids[k];
    row[qk::route::kWeights + k] = qr::as_u32(w[k]);
  }
  row[qk::route::kSharedGate] = qr::as_u32(sg);
  const std::string name = qk::moe_variant(1, false, false, false, false, sh) + "_X3";
  l0::Module m(d.ctx, kernels::path(name)), mx(d.ctx, kernels::path(qk::rot_x_variant(sh))),
      mh(d.ctx, kernels::path(qk::rot_h_variant(1, false, sh)));
  l0::Mem gb = d.upload(gu), db = d.upload(dn), xb = d.upload(x), sgu = d.upload(sh_gu4), sdn = d.upload(sh_dn4);
  l0::Mem rb = d.upload(row), xrb = d.zeros(size_t(D) * 2), hb = d.zeros(size_t(SL) * I * 2), yb = d.zeros(size_t(D) * 2);
  launch(d, mx, "q4_rot_x", 16, {D / qk::kRotBlock, 1, 1}, {xb, xrb});
  report_bool(qk::rot_x_variant(sh) + " against q4ref::hadamard128", d.read<uint16_t>(xrb, D) == xr);
  launch(d, m, "q4_moe_gate_up", qk::moe_gate_up_wg(sh), {qk::moe_gate_up_groups(sh), 1, 1}, {rb, xb, gb, sgu, hb, xrb});
  // the routed slots over the rotated x, the shared slot over x
  std::vector<uint16_t> h_ref = qr::gate_up(ids, xr.data(), gu4.data(), sh_gu4.data(), nullptr, sh.moe_up_ks, z);
  const std::vector<uint16_t> h_x = qr::gate_up(ids, x.data(), gu4.data(), sh_gu4.data(), nullptr, sh.moe_up_ks, z);
  std::copy(h_x.begin() + size_t(K) * I, h_x.begin() + size_t(SL) * I, h_ref.begin() + size_t(K) * I);
  std::vector<uint16_t> h = d.read<uint16_t>(hb, size_t(SL) * I);
  Diff dh;
  dh.all(h, h_ref);
  report(name + " gate_up h (int3 routed slots over the rotated x)", dh);
  // the rotation against the host's of the device's own rows
  launch(d, mh, "q4_rot_h", 16, {I / qk::kRotBlock, K, 1}, {hb});
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t b = 0; b < I / 128; ++b) {
      uint16_t* p = h.data() + size_t(k) * I + b * 128;
      qr::hadamard128(p, p);
    }
  report_bool(qk::rot_h_variant(1, false, sh) + " the routed slots against q4ref::hadamard128, the shared slot kept",
              d.read<uint16_t>(hb, size_t(SL) * I) == h);
  launch(d, m, "q4_moe_down", qk::moe_down_wg(sh), {D / 16, 1, 1}, {rb, hb, db, sdn, yb});
  Diff dy;
  dy.all(d.read<uint16_t>(yb, D), qr::down(ids, w, sg, h, dn4.data(), sh_dn4.data(), nullptr, sh.moe_dn_ks, z));
  report(name + " down + combine (int3 routed slots)", dy);
}

// ---- the W8A16 export's int8 g64 forms (EXP_BITS 8, layout 4) on q4m's widths ---------------------------------------
// int4 blocks and the same values as int8 tiles (code = nibble + 120, so (q - 128) = (nibble - 8); the scales copied):
// the MTP head's one-card MoE _SHB_X8 over the int8 tiles against q4ref's sums over the int4 blocks - each bf16 h and y
// within one bf16 ulp (the int8 tile_dot adds a word of 4 products where the int4 one adds 8: the same exact products
// in another fp32 association), the down over the device's own h; and the tp card's q||k||v||z gemv at layout 4 (M 1
// and 4) against the fp64 dequant (q - 128) x scale, |err| <= 2^-16 x sum |w x| a column. Built with B70_TP only.
void int4_to_int8_tiles(const uint32_t* b4, size_t n, uint32_t* b8) {   // b8 zeroed, n tiles
  for (size_t t = 0; t < n; ++t) {
    const uint32_t* s = b4 + t * 136;
    uint32_t* o = b8 + t * 264;
    for (uint32_t lane = 0; lane < 16; ++lane)
      for (uint32_t j = 0; j < 8; ++j)
        for (uint32_t p = 0; p < 8; ++p) {
          const uint32_t k = 8 * j + p, nib = (s[j * 16 + lane] >> (4 * p)) & 15u;
          o[(k / 4) * 16 + lane] |= (nib + 120u) << (8 * (k % 4));
        }
    std::copy(s + 128, s + 136, o + 256);
  }
}
uint32_t bf16_ulps(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t* differ) {
  const auto ord = [](uint16_t v) { return (v & 0x8000u) ? int32_t(0x8000u) - int32_t(v & 0x7FFFu) : int32_t(0x8000u) + v; };
  uint32_t worst = 0;
  *differ = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const uint32_t u = uint32_t(std::abs(ord(a[i]) - ord(b[i])));
    worst = std::max(worst, u);
    *differ += u != 0;
  }
  return worst;
}
void int8_tests(Dev& d) {
  const qk::Q4Shapes& sh = qk::kQwen4Moe;
  const std::string name = qk::x8_variant(qk::moe_variant(1, true, false, false, false, sh));
  if (!built(name)) {
    std::printf("  int8 forms: %s not built (B70_TP off), skipped\n", name.c_str());
    return;
  }
  const uint32_t D = sh.hidden, I = sh.inter, K = sh.top_k, SL = sh.slots();
  const qr::Shape z = ref_shape(sh);
  const size_t gub = qr::gate_up_block_words(z), dnb = qr::down_block_words(z), gu8 = gub / 136 * 264, dn8 = dnb / 136 * 264;
  uint32_t ids[10];
  for (uint32_t k = 0; k < K; ++k) ids[k] = (sh.experts - 1 + 37 * k) % sh.experts;
  float w[10] = {rf(0.21875f), rf(0.15625f), rf(0.125f), rf(0.109375f), rf(0.09375f),
                 rf(0.0859375f), rf(0.078125f), rf(0.0625f), rf(0.046875f), rf(0.0390625f)};
  const float sg = rf(0.40625f);
  std::vector<uint32_t> gu4(gub * sh.experts, 0), dn4(dnb * sh.experts, 0), gu(gu8 * sh.experts, 0), dn(dn8 * sh.experts, 0);
  for (uint32_t k = 0; k < K; ++k) {   // the routed ids' blocks only (the others are never read)
    const std::vector<uint32_t> g = random_blocks(gub, 820 + k), e = random_blocks(dnb, 840 + k);
    std::copy(g.begin(), g.end(), gu4.begin() + size_t(ids[k]) * gub);
    std::copy(e.begin(), e.end(), dn4.begin() + size_t(ids[k]) * dnb);
    int4_to_int8_tiles(g.data(), gub / 136, gu.data() + size_t(ids[k]) * gu8);
    int4_to_int8_tiles(e.data(), dnb / 136, dn.data() + size_t(ids[k]) * dn8);
  }
  const std::vector<uint16_t> sh_gub = random_bf16(size_t(D) * 2 * I, -0.03f, 0.03f, 804);
  const std::vector<uint16_t> sh_dnb = random_bf16(size_t(I) * D, -0.05f, 0.05f, 805);
  const std::vector<uint16_t> x = random_bf16(D, -0.5f, 0.5f, 806);
  std::vector<uint32_t> row(qk::route::kWords, 0);
  for (uint32_t k = 0; k < K; ++k) {
    row[qk::route::kIds + k] = ids[k];
    row[qk::route::kWeights + k] = qr::as_u32(w[k]);
  }
  row[qk::route::kSharedGate] = qr::as_u32(sg);
  {
    l0::Module m(d.ctx, kernels::path(name));
    l0::Mem gb = d.upload(gu), db = d.upload(dn), xb = d.upload(x), sgu = d.upload(sh_gub), sdn = d.upload(sh_dnb);
    l0::Mem rb = d.upload(row), hb = d.zeros(size_t(SL) * I * 2), yb = d.zeros(size_t(D) * 2);
    launch(d, m, "q4_moe_gate_up", qk::moe_gate_up_wg(sh), {qk::moe_gate_up_groups(sh), 1, 1}, {rb, xb, gb, sgu, hb});
    launch(d, m, "q4_moe_down", qk::moe_down_wg(sh), {D / 16, 1, 1}, {rb, hb, db, sdn, yb});
    const std::vector<uint16_t> h = d.read<uint16_t>(hb, size_t(SL) * I), y = d.read<uint16_t>(yb, D);
    const std::vector<uint16_t> h_ref = qr::gate_up(ids, x.data(), gu4.data(), nullptr, sh_gub.data(), sh.moe_up_ks, z);
    const std::vector<uint16_t> y_ref = qr::down(ids, w, sg, h, dn4.data(), nullptr, sh_dnb.data(), sh.moe_dn_ks, z);
    size_t dh = 0, dy = 0;
    const uint32_t uh = bf16_ulps(h, h_ref, &dh), uy = bf16_ulps(y, y_ref, &dy);
    report_bool(name + " gate_up h against q4ref over the int4 blocks (within 1 bf16 ulp)", uh <= 1,
                " (" + std::to_string(dh) + " of " + std::to_string(h.size()) + " differ, worst " + std::to_string(uh) + " ulp)");
    report_bool(name + " down + combine against q4ref over the device's h (within 1 bf16 ulp)", uy <= 1,
                " (" + std::to_string(dy) + " of " + std::to_string(y.size()) + " differ, worst " + std::to_string(uy) + " ulp)");
  }
  // the tp card's q||k||v||z at layout 4: random codes and the int4 blocks' scale range
  const uint32_t GK = D, GN = sh.qkvz_n() / 2;
  std::mt19937 rng(811);
  std::uniform_real_distribution<float> sd(0.0005f, 0.003f);
  std::vector<uint32_t> qw(size_t(GK / 4) * GN);
  std::vector<uint16_t> sc(size_t(GK / 64) * GN);
  for (uint32_t& v : qw) v = uint32_t(rng());
  for (uint16_t& v : sc) v = common::f32_to_f16(sd(rng));
  l0::Mem qb = d.upload(qw), scb = d.upload(sc);
  for (const uint32_t M : {1u, 4u}) {
    const std::string gv = kernels::gemv_variant(M, GK, GN, 1, 4);
    if (!built(gv)) {   // M 4: the verify lists' (B70_MTP)
      std::printf("  %s not built, skipped\n", gv.c_str());
      continue;
    }
    const std::vector<uint16_t> xs = random_bf16(size_t(M) * GK, -1.f, 1.f, 812 + M);
    l0::Module m(d.ctx, kernels::path(gv));
    l0::Mem xb = d.upload(xs), ob = d.zeros(size_t(M) * GN * 4);
    launch(d, m, "gemv", kernels::gemv_wg_size(GK, GN, 1, 4, M), {GN / 64, 1, 1}, {qb, scb, xb, ob});
    const std::vector<float> o = d.read<float>(ob, size_t(M) * GN);
    size_t over = 0;
    double worst = 0;
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t n = 0; n < GN; ++n) {
        double ref = 0, bound = 0;
        for (uint32_t k = 0; k < GK; ++k) {
          const int q = int((qw[size_t(k / 4) * GN + n] >> (8 * (k % 4))) & 0xFFu) - 128;
          const double t = double(q) * common::f16_to_f32(sc[size_t(k / 64) * GN + n]) * f32(xs[size_t(r) * GK + k]);
          ref += t;
          bound += std::fabs(t);
        }
        const double ratio = std::fabs(o[size_t(r) * GN + n] - ref) / (std::ldexp(bound, -16) + 1e-30);
        worst = std::max(worst, ratio);
        over += ratio > 1.0;
      }
    report_bool(gv + " against the fp64 int8 g64 dequant (|err| <= 2^-16 sum |w x|)", over == 0,
                " (worst " + std::to_string(worst) + " of the bound)");
  }
}

// ---- 5. eager attention, 6. the gated head ------------------------------------------------------------------------
struct Caches {
  uint32_t rows;
  std::vector<uint16_t> k, v;
  Caches(uint32_t r, uint32_t seed, uint32_t kvn = KVN)
      : rows(r), k(random_bf16(size_t(r) * kvn, -1.f, 1.f, seed)), v(random_bf16(size_t(r) * kvn, -1.f, 1.f, seed + 1)) {}
};
std::vector<uint32_t> list_row(const qr::Selection& sel) {
  std::vector<uint32_t> row(qk::kListRow, 0);
  std::copy(sel.list.begin(), sel.list.end(), row.begin());
  row[qk::kCountWord] = sel.count();
  return row;
}

// (another shape set with the sigmoid gate: its GDN heads - q4m's 16 / 32 - on random inputs)
void gated_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  const std::string name = qk::gated_head_q4_variant(1, sh);
  l0::Module m(d.ctx, kernels::path(name));
  const uint32_t ON = sh.gdn_v_heads * qk::kGdnHd;
  const auto run = [&](const std::vector<float>& qkvz, const std::vector<float>& o, const std::vector<uint16_t>& gw) {
    l0::Mem zb = d.upload(qkvz), obuf = d.upload(o), wb = d.upload(gw), xb = d.zeros(size_t(ON) * 2);
    launch(d, m, "prep_gated_head", 128, {sh.gdn_v_heads, 1, 1}, {zb, obuf, wb, xb});
    return d.read<uint16_t>(xb, ON);
  };
  {
    const std::vector<float> qkvz = random_f32(sh.qkvz_n(), -6.f, 6.f, 900), o = random_f32(ON, -2.f, 2.f, 901);
    const std::vector<uint16_t> gw = random_bf16(128, 0.5f, 1.5f, 902);
    std::vector<uint16_t> want(ON);
    qr::gated_head_sig(qkvz.data(), o.data(), gw.data(), want.data(), ref_shape(sh));
    Diff dd;
    dd.all(run(qkvz, o, gw), want);
    report(name + " random", dd);
  }
  if (&sh == &qk::kFlashNext) {
    const std::vector<uint16_t> xo = qr::fixture_bf16(true, 60, ON, 7, 0.25f), z = qr::fixture_bf16(false, 61, ON, 7, 0.125f, 6.0f),
                                gw = qr::fixture_bf16(false, 62, 128, 7, 0.125f, 1.5f), want = qr::hex16(fx::kGated);
    std::vector<float> o(ON), qkvz(qk::kQkvzN, 0.0f);
    for (uint32_t i = 0; i < ON; ++i) {
      o[i] = f32(xo[i]);
      qkvz[qr::kZOff + i] = f32(z[i]);
    }
    Diff dd;
    dd.all(run(qkvz, o, gw), want);
    report(name + " the fixture's case (torch's output)", dd);
  }
}

// ---- 10. the MTP head's fusion (q4_mtp_norm, q4_mtp_fuse) at a shape set ------------------------------------------
// M = 1 and 4 (n_active 4 and 3: the last row untouched), each row against q4ref::mtp_norm / mtp_fuse.
void mtp_tests(Dev& d, const qk::Q4Shapes& sh) {
  const uint32_t D = sh.hidden, HCN = sh.hc_n(), V = 8;   // the embedding table's first 8 rows
  const qr::Shape z = ref_shape(sh);
  const std::vector<uint16_t> emb = random_bf16(size_t(V) * D, -0.1f, 0.1f, 1100);
  const std::vector<float> we = bf16_vals(D, 0.5f, 1.5f, 1101), wh = bf16_vals(HCN, 0.5f, 1.5f, 1102);
  l0::Mem eb = d.upload(emb), web = d.upload(we), whb = d.upload(wh);
  for (uint32_t M : {1u, 4u}) {
    const std::string name = qk::mtp_variant(M, false, sh);
    l0::Module m(d.ctx, kernels::path(name));
    const std::vector<uint16_t> R = random_bf16(size_t(M) * HCN, -2.f, 2.f, 1110 + M);
    const std::vector<float> fe = random_f32(size_t(M) * D, -1.f, 1.f, 1120 + M), fh = random_f32(size_t(M) * HCN, -1.f, 1.f, 1130 + M);
    l0::Mem rb = d.upload(R), feb = d.upload(fe), fhb = d.upload(fh);
    for (uint32_t na = M; na + 1 >= M && na > 0; --na) {
      Ctl ctl(d.ctx);
      ctl.at(9, na);
      for (uint32_t r = 0; r < M; ++r) ctl.c->cur_token[r] = (3 + 5 * r) % V;
      l0::Mem xe = d.zeros(size_t(M) * D * 2), xh = d.zeros(size_t(M) * HCN * 2), hb = d.zeros(size_t(M) * HCN * 2);
      launch(d, m, "q4_mtp_norm", qk::kMtpWg, {1 + qk::kHc, M, 1}, {ctl.m, rb, eb, web, whb, xe, xh});
      launch(d, m, "q4_mtp_fuse", qk::kMtpWg, {HCN / qk::kMtpWg, M, 1}, {ctl.m, feb, fhb, hb});
      std::vector<uint16_t> we_(size_t(M) * D, 0), wh_(size_t(M) * HCN, 0), wH(size_t(M) * HCN, 0);
      for (uint32_t r = 0; r < na; ++r) {
        qr::mtp_norm(R.data() + size_t(r) * HCN, emb.data() + size_t(ctl.c->cur_token[r]) * D, we.data(), wh.data(),
                     we_.data() + size_t(r) * D, wh_.data() + size_t(r) * HCN, z);
        qr::mtp_fuse(fe.data() + size_t(r) * D, fh.data() + size_t(r) * HCN, wH.data() + size_t(r) * HCN, z);
      }
      Diff de, dh, dH;
      de.all(d.read<uint16_t>(xe, size_t(M) * D), we_);
      dh.all(d.read<uint16_t>(xh, size_t(M) * HCN), wh_);
      dH.all(d.read<uint16_t>(hb, size_t(M) * HCN), wH);
      const std::string at = " (n_active " + std::to_string(na) + ")";
      report(name + " q4_mtp_norm xe" + at, de);
      report(name + " q4_mtp_norm xh" + at, dh);
      report(name + " q4_mtp_fuse H" + at, dH);
    }
  }
}

// ---- 7. flash -----------------------------------------------------------------------------------------------------
double cosine(const std::vector<double>& a, const std::vector<double>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na == 0 && nb == 0 ? 1.0 : dot / std::sqrt(na * nb);
}

// q4_qsa_attn at a shape set's heads (attention v2, the dense comparison: Flash-Next's 24 / 2 alone).
struct Flash {
  uint32_t qh, kvh, qn;
  l0::Module m;
  std::unique_ptr<l0::Module> v2;
  l0::Mem part, part2, ob;
  Flash(Dev& d, const qk::Q4Shapes& sh)
      : qh(sh.q_heads),
        kvh(sh.kv_heads),
        qn(sh.q_heads * HD),
        m(d.ctx, kernels::path(qk::qsa_attn_variant(1, sh))),
        v2(&sh == &qk::kFlashNext ? std::make_unique<l0::Module>(d.ctx, kernels::path(qk::attn_v2_q4_variant(1))) : nullptr),
        part(d.zeros(size_t(qh) * qk::kAttnTgt * qk::kAttnPart * 4)),
        part2(d.zeros(size_t(qh) * qk::kAttnTgt * qk::kAttnPart * 4)),
        ob(d.zeros(size_t(qn) * 2)) {}
  std::vector<uint16_t> sparse(Dev& d, const Ctl& ctl, const l0::Mem& q, const l0::Mem& gate, const l0::Mem& k, const l0::Mem& v,
                               const l0::Mem& list) {
    launch(d, m, "q4_qsa_attn", qk::kAttnWg, {kvh, qk::kAttnTgt, 1}, {ctl.m, q, k, v, list, part});
    launch(d, m, "q4_qsa_reduce", qk::kAttnWg, {qh, 1, 1}, {ctl.m, part, gate, list, ob});
    return d.read<uint16_t>(ob, qn);
  }
  std::vector<uint16_t> dense(Dev& d, const Ctl& ctl, const l0::Mem& q, const l0::Mem& gate, const l0::Mem& k, const l0::Mem& v) {
    launch(d, *v2, "attn_decode_v2", qk::kAttnWg, {kvh, qk::kAttnTgt, 1}, {ctl.m, q, k, v, part2});
    launch(d, *v2, "attn_reduce_v2", qk::kAttnWg, {qh, 1, 1}, {ctl.m, part2, gate, ob});
    return d.read<uint16_t>(ob, qn);
  }
};

// (another shape set: its q / kv heads - q4d's 24 / 4, q4m's 16 / 2 - against fp64 alone)
void flash_tests(Dev& d, const qk::Q4Shapes& sh = qk::kFlashNext) {
  Flash fl(d, sh);
  const uint32_t QH = sh.q_heads, QN = fl.qn;
  const qr::Shape z = ref_shape(sh);
  const std::string name = qk::qsa_attn_variant(1, sh);
  const Caches c(131073, 1000, sh.kv_heads * HD);   // max_len 131073: [max_len][kv heads][256] bf16 K and V
  const std::vector<float> q = random_f32(QN, -2.f, 2.f, 1002), gate = random_f32(QN, -4.f, 4.f, 1003);
  const std::vector<float> sat(QN, 30.0f);   // sigmoid(30) = 1 in fp32 and in bf16
  l0::Mem kb = d.upload(c.k), vb = d.upload(c.v), qb = d.upload(q), gb = d.upload(gate), satb = d.upload(sat);
  const std::vector<float> scores = random_f32(32768, 0.f, 4.f, 1004);
  Ctl ctl(d.ctx);
  for (uint32_t p : {1u, 2050u, 2051u, 9000u, 131072u}) {
    const qr::Selection sel = qr::qsa_select(scores.data(), p);
    l0::Mem lb = d.upload(list_row(sel));
    ctl.at(p);
    const std::vector<uint16_t> o = fl.sparse(d, ctl, qb, gb, kb, vb, lb);
    double worst = 1.0;
    const std::mdspan ov(o.data(), QH, HD);
    const std::mdspan gv(gate.data(), QH, HD);
    for (uint32_t h = 0; h < QH; ++h) {
      const std::vector<double> want = qr::qsa_attn_fp64(q.data(), c.k.data(), c.v.data(), sel.list.data(), sel.count(), h, z);
      std::vector<double> a(HD), b(HD);
      for (uint32_t dd = 0; dd < HD; ++dd) {
        a[dd] = f32(ov[h, dd]);
        b[dd] = want[dd] * double(rf(qr::sigmoid_t(gv[h, dd])));
      }
      worst = std::min(worst, cosine(a, b));
    }
    const bool ok = worst >= 0.99999;
    std::printf("  %s%s at p %u (%u listed): worst cosine %.7f against fp64 x rne(sigmoid(gate))\n", ok ? "" : "FAIL ", name.c_str(), p,
                sel.count(), worst);
    if (!ok) ++failures;
  }
  // at depth < 2052 (identity lists): against attention v2's dense result, the gate saturated on both sides
  if (!fl.v2) return;
  for (uint32_t p : {100u, 1000u, 2050u}) {
    const qr::Selection sel = qr::qsa_select(scores.data(), p);
    l0::Mem lb = d.upload(list_row(sel));
    ctl.at(p);
    const std::vector<uint16_t> a = fl.sparse(d, ctl, qb, satb, kb, vb, lb), b = fl.dense(d, ctl, qb, satb, kb, vb);
    double worst = 1.0;
    int wu = 0;
    const std::mdspan av(a.data(), QH, HD), bv(b.data(), QH, HD);
    for (uint32_t h = 0; h < QH; ++h) {
      std::vector<double> x(HD), y(HD);
      for (uint32_t dd = 0; dd < HD; ++dd) {
        x[dd] = f32(av[h, dd]);
        y[dd] = f32(bv[h, dd]);
        wu = std::max(wu, ulps16(av[h, dd], bv[h, dd]));
      }
      worst = std::min(worst, cosine(x, y));
    }
    const bool ok = worst >= 0.99999;
    std::printf("  %s%s at p %u (identity, %u listed) against %s: worst cosine %.7f, worst %d bf16 ulp\n", ok ? "" : "FAIL ",
                name.c_str(), p, sel.count(), qk::attn_v2_q4_variant(1).c_str(), worst, wu);
    if (!ok) ++failures;
  }
}

// ---- --bench-attn ------------------------------------------------------------------------------------------------
double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

int bench_attn(Dev& d) {
  const uint32_t R = 100, N = 20, ROUNDS = 3;
  Flash fl(d, qk::kFlashNext);
  const Caches c(2049, 1100);
  const std::vector<float> q = random_f32(QN, -2.f, 2.f, 1102), gate = random_f32(QN, -4.f, 4.f, 1103);
  l0::Mem kb = d.upload(c.k), vb = d.upload(c.v), qb = d.upload(q), gb = d.upload(gate);
  Ctl ctl(d.ctx);
  std::printf("bench-attn: %u launch pairs a list, %u warm-up replays, %u rounds of %u replays interleaved A / B; the median round\n",
              R, 3u, ROUNDS, N);
  for (uint32_t p : {512u, 1024u, 2048u}) {
    std::vector<float> none(1, 0.0f);
    const qr::Selection sel = qr::qsa_select(none.data(), p);   // n <= 512: the identity list 0..p
    l0::Mem lb = d.upload(list_row(sel));
    ctl.at(p);
    l0::Kernel ka = bind(fl.m, "q4_qsa_attn", qk::kAttnWg, {ctl.m, qb, kb, vb, lb, fl.part});
    l0::Kernel kr = bind(fl.m, "q4_qsa_reduce", qk::kAttnWg, {ctl.m, fl.part, gb, lb, fl.ob});
    l0::Kernel va = bind(*fl.v2, "attn_decode_v2", qk::kAttnWg, {ctl.m, qb, kb, vb, fl.part2});
    l0::Kernel vr = bind(*fl.v2, "attn_reduce_v2", qk::kAttnWg, {ctl.m, fl.part2, gb, fl.ob});
    l0::CmdList la = l0::CmdList::regular(d.ctx), lv = l0::CmdList::regular(d.ctx);
    for (uint32_t r = 0; r < R; ++r) {
      la.launch(ka, KVH, qk::kAttnTgt, 1);
      la.launch(kr, QH, 1, 1);
      lv.launch(va, KVH, qk::kAttnTgt, 1);
      lv.launch(vr, QH, 1, 1);
    }
    la.close();
    lv.close();
    const auto replay = [&](l0::CmdList& l) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(l, &d.f);
      d.f.wait();
      return seconds_since(t0);
    };
    for (int w = 0; w < 3; ++w) {
      replay(la);
      replay(lv);
    }
    std::vector<double> ta, tv;
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sa = 0, sv = 0;
      for (uint32_t i = 0; i < N; ++i) {
        sa += replay(la);
        sv += replay(lv);
      }
      ta.push_back(sa / (N * R) * 1e6);
      tv.push_back(sv / (N * R) * 1e6);
    }
    std::printf("bench-attn: depth %u (%u keys): %s %.2f us, %s %.2f us per launch pair (rounds %.2f / %.2f / %.2f vs "
                "%.2f / %.2f / %.2f)\n",
                p, p + 1, qk::qsa_attn_variant(1).c_str(), median(ta), qk::attn_v2_q4_variant(1).c_str(), median(tv),
                ta[0], ta[1], ta[2], tv[0], tv[1], tv[2]);
  }
  return 0;
}

// ---- --bench-qsa-i4 ----------------------------------------------------------------------------------------------
// The indexer's scoring + selection (q4_qsa_score then q4_qsa_select, what a QSA layer launches) as bf16 vs _I4H: decode
// (one row, the score grid over max_len / 4 = 32768 blocks as replay launches it) at 1k / 8k / 32k complete blocks and the
// prefill form (2048 rows, SCORE_R 4) at 8k / 32k blocks (32k / 128k positions). Lists of R pairs, 3 warm-up replays
// each, then A B A B: 2 rounds of N replays each, the forms interleaved; us a pair per round.
int bench_qsa_i4(Dev& d, bool deep) {
  const uint32_t N = 10;
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.f);
    d.f.wait();
    return seconds_since(t0);
  };
  for (bool pf : {false, true})
    for (uint32_t n : deep ? std::vector<uint32_t>{4096u, 8192u, 32768u, 131072u, 262144u}
                      : pf ? std::vector<uint32_t>{8192u, 32768u} : std::vector<uint32_t>{1024u, 8192u, 32768u}) {
      // deep: 128k / 512k / 1M positions, the key slots sized to the depth
      const uint32_t stride = deep ? n : 32768u;
      const uint32_t C = pf ? qk::kPfC : 1, R = pf ? 2 : 100, p0 = 4 * n - C;   // the last row sees n blocks
      const IdxSet s = idx_set(n, C, 2, 700 + n);
      Ctl ctl(d.ctx);
      ctl.at(p0, C);
      std::vector<uint16_t> keys = s.keys;
      keys.resize(size_t(stride) * 128, 0);
      std::vector<std::unique_ptr<l0::Module>> mods;
      std::vector<l0::Mem> bufs;
      std::vector<l0::CmdList> lists;
      std::vector<l0::Kernel> ks;
      bufs.reserve(6);
      lists.reserve(2);
      ks.reserve(4);
      bufs.push_back(d.zeros(size_t(C) * stride * 4));              // 0 scores
      bufs.push_back(d.upload(s.q));                                 // 1 fp32 rows
      bufs.push_back(d.upload(keys));                                // 2 bf16 keys
      bufs.push_back(d.upload(i4_rows(s.q)));                        // 3 packed rows
      bufs.push_back(d.upload(i4_slots(s.keys, stride)));            // 4 packed keys
      bufs.push_back(d.zeros(size_t(C) * qk::kListRow * 4));        // 5 lists
      bufs.push_back(d.zeros(size_t(C) * 8));                       // 6 diag
      for (const bool bf16 : {true, false}) {
        const std::string v = pf ? qk::pf_qsa_variant(qk::kPfC, bf16) : qk::qsa_variant(1, bf16);
        if (!built(v)) {
          std::printf("bench-qsa-i4: %s not built\n", v.c_str());
          return 1;
        }
        mods.push_back(std::make_unique<l0::Module>(d.ctx, kernels::path(v)));
        ks.push_back(bind(*mods.back(), "q4_qsa_score", qk::kScoreWg,
                          {ctl.m, bf16 ? bufs[1] : bufs[3], bf16 ? bufs[2] : bufs[4], bufs[0], stride}));
        ks.push_back(bind(*mods.back(), "q4_qsa_select", pf ? qk::kPfSelectWg : qk::kSelectWg,
                          {ctl.m, bufs[0], stride, bufs[5], bufs[6]}));
        lists.push_back(l0::CmdList::regular(d.ctx));
        const uint32_t gx = pf ? (n + qk::kScoreWg - 1) / qk::kScoreWg : stride / qk::kScoreWg;
        for (uint32_t r = 0; r < R; ++r) {
          lists.back().launch(ks[ks.size() - 2], gx, pf ? qk::pf_score_groups(C) : 1, 1);
          lists.back().launch(ks.back(), 1, C, 1);
        }
        lists.back().close();
      }
      for (int w = 0; w < 3; ++w)
        for (l0::CmdList& l : lists) replay(l);
      double t[2][2];
      for (int round = 0; round < 2; ++round)
        for (int k = 0; k < 2; ++k) {
          double sum = 0;
          for (uint32_t i = 0; i < N; ++i) sum += replay(lists[k]);
          t[round][k] = sum / (N * R) * 1e6;
        }
      std::printf("bench-qsa-i4: %s, %u blocks (%u positions), score + select: bf16 %.2f / %.2f us, int4h %.2f / %.2f us "
                  "(%.2fx) a pair, rounds A B A B\n",
                  pf ? "prefill 2048 rows" : "decode 1 row", n, n * 4, t[0][0], t[1][0], t[0][1], t[1][1],
                  (t[0][0] + t[1][0]) / (t[0][1] + t[1][1]));
      if (deep) {   // the int4h pair's two kernels apart: score alone, then select alone over the scores it left
        const uint32_t gx = pf ? (n + qk::kScoreWg - 1) / qk::kScoreWg : stride / qk::kScoreWg;
        l0::CmdList ls = l0::CmdList::regular(d.ctx), lt = l0::CmdList::regular(d.ctx);
        for (uint32_t r = 0; r < R; ++r) {
          ls.launch(ks[2], gx, pf ? qk::pf_score_groups(C) : 1, 1);
          lt.launch(ks[3], 1, C, 1);
        }
        ls.close();
        lt.close();
        for (int w = 0; w < 3; ++w) replay(ls), replay(lt);
        double ts = 0, tt = 0;
        for (uint32_t i = 0; i < N; ++i) ts += replay(ls), tt += replay(lt);
        std::printf("bench-qsa-i4: %s, %u positions, int4h apart: score %.2f us, select %.2f us\n",
                    pf ? "prefill 2048 rows" : "decode 1 row", n * 4, ts / (N * R) * 1e6, tt / (N * R) * 1e6);
        if (!pf) {   // the deep select: q4_qsa_cand + q4_qsa_select_cand over the same scores
          l0::Mem cb = d.zeros(size_t(qk::kSelCandRow) * 4);
          l0::Kernel kc = bind(*mods[1], "q4_qsa_cand", qk::kSelectWg, {ctl.m, bufs[0], stride, cb});
          l0::Kernel kx = bind(*mods[1], "q4_qsa_select_cand", qk::kSelectWg, {ctl.m, bufs[0], stride, cb, bufs[5], bufs[6]});
          l0::CmdList lc = l0::CmdList::regular(d.ctx);
          for (uint32_t r = 0; r < R; ++r) {
            lc.launch(kc, qk::kSelG, 1, 1);
            lc.launch(kx, 1, 1, 1);
          }
          lc.close();
          for (int w = 0; w < 3; ++w) replay(lc);
          double tc = 0;
          for (uint32_t i = 0; i < N; ++i) tc += replay(lc);
          std::printf("bench-qsa-i4: decode 1 row, %u positions, the deep select (q4_qsa_cand + q4_qsa_select_cand) "
                      "%.2f us against q4_qsa_select %.2f us\n", n * 4, tc / (N * R) * 1e6, tt / (N * R) * 1e6);
        }
        if (pf)   // a short turn deep in the cache: the first `rows` rows of the chunk alone, score + select, then
                  // score + the deep select (its pair at the prompt pass's 256 lanes)
          for (const uint32_t rows : {16u, 64u, 256u}) {
            Ctl cr(d.ctx);
            cr.at(4 * n - rows, rows);
            l0::Mem cb = d.zeros(size_t(rows) * qk::kSelCandRow * 4);
            l0::Kernel s1 = bind(*mods[1], "q4_qsa_score", qk::kScoreWg, {cr.m, bufs[3], bufs[4], bufs[0], stride});
            l0::Kernel s2 = bind(*mods[1], "q4_qsa_select", qk::kPfSelectWg, {cr.m, bufs[0], stride, bufs[5], bufs[6]});
            l0::Kernel s3 = bind(*mods[1], "q4_qsa_cand", qk::kPfSelectWg, {cr.m, bufs[0], stride, cb});
            l0::Kernel s4 = bind(*mods[1], "q4_qsa_select_cand", qk::kPfSelectWg, {cr.m, bufs[0], stride, cb, bufs[5], bufs[6]});
            l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
            for (uint32_t r = 0; r < 4; ++r) {
              la.launch(s1, (n + qk::kScoreWg - 1) / qk::kScoreWg, qk::pf_score_groups(rows), 1);
              la.launch(s2, 1, rows, 1);
              lb.launch(s1, (n + qk::kScoreWg - 1) / qk::kScoreWg, qk::pf_score_groups(rows), 1);
              lb.launch(s3, qk::kSelG, rows, 1);
              lb.launch(s4, 1, rows, 1);
            }
            la.close();
            lb.close();
            for (int w = 0; w < 3; ++w) replay(la), replay(lb);
            double ta = 0, tb = 0;
            for (uint32_t i = 0; i < N; ++i) ta += replay(la), tb += replay(lb);
            std::printf("bench-qsa-i4: a %u-row turn at %u positions, score + select %.2f us, score + the deep select "
                        "%.2f us a layer\n", rows, n * 4, ta / (N * 4) * 1e6, tb / (N * 4) * 1e6);
          }
      }
    }
  return 0;
}

// ---- --bench-hc8 -------------------------------------------------------------------------------------------------
int bench_hc8(Dev& d) {
  const uint32_t R = 96, NC = 48, NR = 20, ROUNDS = 3, N = qk::kHcDownN;
  const std::vector<uint16_t> rows = random_bf16(size_t(N) * HCN, -0.05f, 0.05f, 900);
  const std::vector<uint16_t> up_rows = random_bf16(size_t(HCN) * qk::kHcLow, -0.15f, 0.15f, 901);
  const I8Lin ld = quantise(rows, HCN, N), lu = quantise(up_rows, qk::kHcLow, HCN);
  const std::vector<uint8_t> db8 = ld.blob(), ub8 = lu.blob();
  const std::vector<uint16_t> dbt = bf16_tiles(rows, HCN, N);
  std::vector<l0::Mem> dw8, dw, uw8;   // NC copies each: a launch reads its weights from memory
  for (uint32_t i = 0; i < NC; ++i) {
    dw8.push_back(d.upload(db8));
    dw.push_back(d.upload(dbt));
    uw8.push_back(d.upload(ub8));
  }
  const std::vector<uint16_t> xn = random_bf16(size_t(4) * HCN, -2.f, 2.f, 902);
  l0::Mem xnb = d.upload(xn), ob = d.zeros(size_t(4) * N * 4), xb = d.zeros(size_t(4) * D * 2), ijb = d.zeros(64);
  Ctl ctl(d.ctx);
  std::printf("bench-hc8: %u launches a list over %u weight copies, 3 warm-up replays, %u rounds of %u replays "
              "interleaved A / B; the median round. One card; a tensor-parallel card runs the same shapes (the "
              "mixers are replicated)\n",
              R, NC, ROUNDS, NR);
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.f);
    d.f.wait();
    return seconds_since(t0);
  };
  // A binary's NC kernels, one a weight copy (its module kept alive with the bench)
  std::vector<std::unique_ptr<l0::Module>> mods;
  struct Form {
    std::string name;
    std::vector<l0::Kernel> k;
    uint32_t gx, gy;
    std::vector<l0::Kernel> k2;   // a second launch after each (the up-mix after the down: the pair)
    uint32_t gx2 = 0, gy2 = 0;
  };
  const auto pair = [&](const char* what, uint32_t M, Form& a, Form& b) {
    l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
    for (uint32_t r = 0; r < R; ++r) {
      la.launch(a.k[r % NC], a.gx, a.gy, 1);
      if (!a.k2.empty()) la.launch(a.k2[r % NC], a.gx2, a.gy2, 1);
      lb.launch(b.k[r % NC], b.gx, b.gy, 1);
      if (!b.k2.empty()) lb.launch(b.k2[r % NC], b.gx2, b.gy2, 1);
    }
    la.close();
    lb.close();
    for (int w = 0; w < 3; ++w) {
      replay(la);
      replay(lb);
    }
    std::vector<double> ta, tb;
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sa = 0, sb = 0;
      for (uint32_t i = 0; i < NR; ++i) {
        sa += replay(la);
        sb += replay(lb);
      }
      ta.push_back(sa / (NR * R) * 1e6);
      tb.push_back(sb / (NR * R) * 1e6);
    }
    std::printf("bench-hc8: %s M %u: %s %.2f us, %s %.2f us a launch (%.2fx; rounds %.2f / %.2f / %.2f vs %.2f / "
                "%.2f / %.2f)\n",
                what, M, a.name.c_str(), median(ta), b.name.c_str(), median(tb), median(ta) / median(tb), ta[0], ta[1],
                ta[2], tb[0], tb[1], tb[2]);
  };
  const auto down_form = [&](const std::string& v) {
    mods.push_back(std::make_unique<l0::Module>(d.ctx, kernels::path(v)));
    Form f{v, {}, N / 16, 1, {}, 0, 0};
    for (uint32_t i = 0; i < NC; ++i)
      f.k.push_back(bind(*mods.back(), "q4_hc_down_i8", qk::hc_down_i8_wg(), {dw8[i], xnb, ob}));
    return f;
  };
  // the pair: `down` then the int8 up-mix _I `up` over its output, grid (160, gy)
  const auto pair_form = [&](const std::string& down, const std::string& up, uint32_t gy) {
    Form f = down_form(down);
    mods.push_back(std::make_unique<l0::Module>(d.ctx, kernels::path(up)));
    f.name += " + " + up;
    f.gx2 = D / 16;
    f.gy2 = gy;
    for (uint32_t i = 0; i < NC; ++i)
      f.k2.push_back(bind(*mods.back(), "q4_hc_up_mix",
                          up.find("_R") != std::string::npos ? qk::kUpMixWg : qk::up_mix_wg(gy),
                          {ctl.m, ob, uw8[i], xnb, xb, ijb}));
    return f;
  };
  for (uint32_t M = 1; M <= 4; ++M) {
    // the activation form: the down writes the activations (_A), the up-mix reads them - at M >= 2 in the _R<M>C16
    // form (the M rows in one work-group, grid (160, 1))
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(N);
    const std::string vb = kernels::gemv_bf16_variant(M, HCN, N, t), vk = qk::hc_down_i8_variant(M, true),
                      va = qk::hc_down_i8_variant(M, true, true), uk = qk::hc_up_mix_variant(M, true, true),
                      ua = "q4_hc_up_mix_M" + std::to_string(M) + "_I" +
                           (M > 1 ? "_R" + std::to_string(M) + "C16" : "") + "_Q8_B_A";
    if (!built(vb) || !built(vk) || !built(va) || !built(uk) || !built(ua)) continue;
    ctl.at(7, M);
    mods.push_back(std::make_unique<l0::Module>(d.ctx, kernels::path(vb)));
    Form fb{vb, {}, N / t.cols, 1, {}, 0, 0};
    for (uint32_t i = 0; i < NC; ++i)
      fb.k.push_back(bind(*mods.back(), "gemv_bf16", t.cols * t.ksplit, {dw[i], xnb, ob}));
    Form fk = down_form(vk), fa = down_form(va);
    pair("down||inject {10240, 336}", M, fb, fk);
    pair("down||inject {10240, 336}, lead 4 (the activations written)", M, fk, fa);
    Form pk = pair_form(vk, uk, M), pa = pair_form(va, ua, 1);
    // the pair's outputs (x and the inject values) from the first weight copy, bitwise the lists' pair
    const auto outputs = [&](Form& f) {
      d.imm.fill(xb.ptr(), 0u, size_t(4) * D * 2);
      d.imm.fill(ijb.ptr(), 0u, 64);
      l0::CmdList l = l0::CmdList::regular(d.ctx);
      l.launch(f.k[0], f.gx, f.gy, 1);
      l.launch(f.k2[0], f.gx2, f.gy2, 1);
      l.close();
      replay(l);
      std::vector<uint8_t> o = d.read<uint8_t>(xb, size_t(M) * D * 2), j = d.read<uint8_t>(ijb, size_t(M) * 16);
      o.insert(o.end(), j.begin(), j.end());
      return o;
    };
    std::printf("bench-hc8: M %u: lead 4's pair %s the lists'\n", M, outputs(pk) == outputs(pa) ? "bitwise" : "DIFFERS from");
    pair("down||inject + up-mix _I (the pair), lead 4", M, pk, pa);
  }
  return 0;
}

// ---- --bench-hc-rows ----------------------------------------------------------------------------------------------
// The down||inject and final mixer's down GEMVs (q4_hc_down_i8) at the row lists' M (4, 5..8, 16; --shapes: that set's
// widths): the lists' binary (every row in each of the N / 16 work-groups) against its _R<mr> builds (mr rows a
// work-group, grid (N / 16, M / mr)) - every output bitwise the lists' from the same inputs, then lists of 96
// launches over 48 weight copies, 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median round in us
// a launch.
// ---- --bench-hc-dpas ------------------------------------------------------------------------------------------------
// q4m's (or Flash-Next's) hyper-connection down (down||inject, the final mixer's) at 1 and 8 rows as the lists bind it
// (the DPAS, q4_hc.cl DN_DPAS) against its scalar chain's _SC build: the largest difference relative to the column's
// largest value, then lists of 96 launches over 48 weight copies (the weights come cold), 3 warm-up replays, 3 rounds
// of 20 replays A / B interleaved; the median in us a launch and the weights' GB/s.
int bench_hc_dpas(Dev& d, const qk::Q4Shapes& sh) {
  const uint32_t R = 96, NC = 48, NR = 20, ROUNDS = 3, HCN = sh.hc_n();
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.f);
    d.f.wait();
    return seconds_since(t0);
  };
  int ran = 0;
  for (uint32_t M : {1u, 8u})
  for (bool inject : {true, false}) {
    const uint32_t N = inject ? qk::hc_down_rows(sh) : sh.hc_low, mr = qk::hc_down_i8_mr(M), gy = mr ? M / mr : 1;
    const bool act = qk::up_mix_kr(M) != 0;
    const I8Lin l = quantise(random_bf16(size_t(N) * HCN, -0.05f, 0.05f, 960 + inject), HCN, N);
    std::vector<l0::Mem> w;
    for (uint32_t i = 0; i < NC; ++i) w.push_back(d.upload(l.blob()));
    const double gb = double(l.blob().size()) * 1e-9;
    const std::string base = qk::hc_down_i8_variant(M, inject, act, sh, mr, true),
                      v = qk::hc_down_i8_variant(M, inject, act, sh, mr);
    if (!built(base) || !built(v)) continue;
    ++ran;
    l0::Mem xb = d.upload(random_bf16(size_t(M) * HCN, -2.f, 2.f, 970 + M)), oa = d.zeros(size_t(M) * N * 4),
            ob = d.zeros(size_t(M) * N * 4);
    l0::Module ma(d.ctx, kernels::path(base)), mb(d.ctx, kernels::path(v));
    launch(d, ma, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, gy, 1}, {w[0], xb, oa});
    launch(d, mb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, gy, 1}, {w[0], xb, ob});
    const std::vector<float> want = d.read<float>(oa, size_t(M) * N), got = d.read<float>(ob, size_t(M) * N);
    float worst = 0.f;   // the largest |difference| relative to the column's largest |value|
    const std::mdspan wv(want.data(), M, N), gv(got.data(), M, N);
    for (uint32_t c = 0; c < N; ++c) {
      float mx = 0.f, dd = 0.f;
      for (uint32_t m = 0; m < M; ++m) {
        mx = std::max(mx, std::fabs(wv[m, c]));
        dd = std::max(dd, std::fabs(gv[m, c] - wv[m, c]));
      }
      if (mx > 0.f) worst = std::max(worst, dd / mx);
    }
    l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
    std::vector<l0::Kernel> ka, kb;
    for (uint32_t i = 0; i < NC; ++i) {
      ka.push_back(bind(ma, "q4_hc_down_i8", qk::hc_down_i8_wg(), {w[i], xb, oa}));
      kb.push_back(bind(mb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {w[i], xb, ob}));
    }
    for (uint32_t r = 0; r < R; ++r) {
      la.launch(ka[r % NC], N / 16, gy, 1);
      lb.launch(kb[r % NC], N / 16, gy, 1);
    }
    la.close();
    lb.close();
    for (int i = 0; i < 3; ++i) replay(la), replay(lb);
    std::vector<double> ta, tb;
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sa = 0, sb = 0;
      for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
      ta.push_back(sa / (NR * R) * 1e6);
      tb.push_back(sb / (NR * R) * 1e6);
    }
    std::printf("bench-hc-dpas: down N %u M %u: %s %.2f us (%.0f GB/s), the lists' DPAS %.2f us (%.0f GB/s) a launch "
                "(%.3fx), worst |d| / column max %.3g\n",
                N, M, base.c_str(), median(ta), gb / median(ta) * 1e6, median(tb), gb / median(tb) * 1e6,
                median(ta) / median(tb), worst);
  }
  if (!ran) std::puts("bench-hc-dpas: no _SC build");
  return ran ? 0 : 1;
}

// Two closed lists of R launches each timed as the HC benches above time them: 3 warm-up replays, 3 rounds of 20
// replays A / B interleaved; the median round, in us a launch.
std::pair<double, double> ab_us(Dev& d, l0::CmdList& la, l0::CmdList& lb, uint32_t R) {
  const uint32_t NR = 20, ROUNDS = 3;
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.f);
    d.f.wait();
    return seconds_since(t0);
  };
  for (int i = 0; i < 3; ++i) replay(la), replay(lb);
  std::vector<double> ta, tb;
  for (uint32_t round = 0; round < ROUNDS; ++round) {
    double sa = 0, sb = 0;
    for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
    ta.push_back(sa / (NR * R) * 1e6);
    tb.push_back(sb / (NR * R) * 1e6);
  }
  return {median(ta), median(tb)};
}

// ---- --bench-hc-norm-tree -----------------------------------------------------------------------------------------
// The decode rows' combine + norm (the mixer's _S8 and the MoE's _Y) at 1, 2, 4, 8 and 16 rows as the lists bind it
// (the two-barrier sum, the norm's weights read first: q4_hc.cl HC_TREE; --shapes, default q4m) against the form
// before (_T0): H and xn bitwise the lists' from the same inputs, then lists of 96 launches over 48 norm weight copies
// (H and the source shared, as a list's layers share them), A / B as ab_us.
int bench_hc_norm_tree(Dev& d, const qk::Q4Shapes& sh) {
  const uint32_t R = 96, NC = 48, HC = sh.hc, HD = sh.hidden, HN = sh.hc_n();
  std::printf("bench-hc-norm-tree (%s): %u launches a list over %u norm weight copies\n", sh.name, R, NC);
  std::vector<l0::Mem> nw;
  for (uint32_t i = 0; i < NC; ++i) nw.push_back(d.upload(random_f32(size_t(HN), -0.5f, 0.5f, 1040 + i)));
  int bad = 0, ran = 0;
  for (qk::HcSrc src : {qk::HcSrc::Slices, qk::HcSrc::Y})
    for (uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
      const std::string v = qk::hc_combine_norm_variant(M, src, 8, true, sh),
                        base = qk::hc_combine_norm_variant(M, src, 8, true, sh, true);
      if (!built(v) || !built(base)) continue;
      ++ran;
      Ctl ctl(d.ctx);
      ctl.at(100, M);
      const std::vector<uint16_t> h0 = random_bf16(size_t(M) * HN, -2.f, 2.f, 1050 + M);
      l0::Mem srcb = src == qk::HcSrc::Y ? d.upload(random_bf16(size_t(M) * HD, -2.f, 2.f, 1060 + M))
                                         : d.upload(random_f32(size_t(8) * M * HD, -0.3f, 0.3f, 1060 + M)),
              inj = d.upload(bf16_vals(size_t(M) * HC, 0.f, 2.f, 1070 + M)), ha = d.upload(h0), hb = d.upload(h0),
              xa = d.zeros(size_t(M) * HN * 2), xb = d.zeros(size_t(M) * HN * 2);
      l0::Module ma(d.ctx, kernels::path(base)), mb(d.ctx, kernels::path(v));
      launch(d, ma, "q4_hc_combine_norm", qk::kHcWg, {HC, M, 1}, {ctl.m, ha, srcb, inj, nw[0], xa});
      launch(d, mb, "q4_hc_combine_norm", qk::kHcWg, {HC, M, 1}, {ctl.m, hb, srcb, inj, nw[0], xb});
      const bool same = d.read<uint16_t>(ha, size_t(M) * HN) == d.read<uint16_t>(hb, size_t(M) * HN) &&
                        d.read<uint16_t>(xa, size_t(M) * HN) == d.read<uint16_t>(xb, size_t(M) * HN);
      bad += !same;
      l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
      std::vector<l0::Kernel> ka, kb;
      for (uint32_t i = 0; i < NC; ++i) {
        ka.push_back(bind(ma, "q4_hc_combine_norm", qk::kHcWg, {ctl.m, ha, srcb, inj, nw[i], xa}));
        kb.push_back(bind(mb, "q4_hc_combine_norm", qk::kHcWg, {ctl.m, hb, srcb, inj, nw[i], xb}));
      }
      for (uint32_t r = 0; r < R; ++r) {
        la.launch(ka[r % NC], HC, M, 1);
        lb.launch(kb[r % NC], HC, M, 1);
      }
      la.close();
      lb.close();
      const auto [ta, tb] = ab_us(d, la, lb, R);
      std::printf("bench-hc-norm-tree: M %2u: %s %.2f us, %s %.2f us a launch (%.3fx), %s\n", M, base.c_str(), ta,
                  v.c_str(), tb, ta / tb, same ? "bitwise" : "DIFFERS");
    }
  if (!ran) std::puts("bench-hc-norm-tree: no _T0 build");
  return bad || !ran ? 1 : 0;
}

int bench_hc_rows(Dev& d, const qk::Q4Shapes& sh) {
  const uint32_t R = 96, NC = 48, NR = 20, ROUNDS = 3, HCN = sh.hc_n();
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.f);
    d.f.wait();
    return seconds_since(t0);
  };
  std::printf("bench-hc-rows (%s): %u launches a list over %u weight copies, 3 warm-up replays, %u rounds of %u "
              "replays interleaved A / B; the median round\n", sh.name, R, NC, ROUNDS, NR);
  int bad = 0;
  for (bool inject : {true, false}) {
    const uint32_t N = inject ? qk::hc_down_rows(sh) : sh.hc_low;
    const I8Lin l = quantise(random_bf16(size_t(N) * HCN, -0.05f, 0.05f, 960 + inject), HCN, N);
    std::vector<l0::Mem> w;
    for (uint32_t i = 0; i < NC; ++i) w.push_back(d.upload(l.blob()));
    for (uint32_t M : {4u, 5u, 6u, 7u, 8u, 16u}) {
      const std::string base = qk::hc_down_i8_variant(M, inject, false, sh);
      if (!built(base)) continue;
      l0::Mem xb = d.upload(random_bf16(size_t(M) * HCN, -2.f, 2.f, 970 + M)), oa = d.zeros(size_t(M) * N * 4),
              ob = d.zeros(size_t(M) * N * 4);
      l0::Module ma(d.ctx, kernels::path(base));
      launch(d, ma, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, 1, 1}, {w[0], xb, oa});
      const std::vector<float> want = d.read<float>(oa, size_t(M) * N);
      for (uint32_t mr : {1u, 2u, 4u, 8u}) {
        const std::string v = qk::hc_down_i8_variant(M, inject, false, sh, mr);
        if (mr >= M || M % mr != 0 || !built(v)) continue;
        l0::Module mb(d.ctx, kernels::path(v));
        launch(d, mb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {N / 16, M / mr, 1}, {w[0], xb, ob});
        const bool same = d.read<float>(ob, size_t(M) * N) == want;
        bad += !same;
        l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
        std::vector<l0::Kernel> ka, kb;
        for (uint32_t i = 0; i < NC; ++i) {
          ka.push_back(bind(ma, "q4_hc_down_i8", qk::hc_down_i8_wg(), {w[i], xb, oa}));
          kb.push_back(bind(mb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {w[i], xb, ob}));
        }
        for (uint32_t r = 0; r < R; ++r) {
          la.launch(ka[r % NC], N / 16, 1, 1);
          lb.launch(kb[r % NC], N / 16, M / mr, 1);
        }
        la.close();
        lb.close();
        for (int i = 0; i < 3; ++i) replay(la), replay(lb);
        std::vector<double> ta, tb;
        for (uint32_t round = 0; round < ROUNDS; ++round) {
          double sa = 0, sb = 0;
          for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
          ta.push_back(sa / (NR * R) * 1e6);
          tb.push_back(sb / (NR * R) * 1e6);
        }
        std::printf("bench-hc-rows: N %u M %2u: %s %.2f us, %s %.2f us a launch (%.2fx), %s\n", N, M, base.c_str(),
                    median(ta), v.c_str(), median(tb), median(ta) / median(tb), same ? "bitwise" : "DIFFERS");
      }
    }
  }
  // the pair down + up-mix at the M the lists bind the up-mix's _KR8_A (kernels::qwen4exp::up_mix_kr): the raw-sum
  // forms (the down's raw sums, the up-mix's work-group of 64 a row computing the activations) against the lists'
  // (the down's _A, the up-mix's _KR8_A) - x and inj bitwise, then lists of 96 pairs, the same replays
  const uint32_t D = sh.hidden, LOW = sh.hc_low;
  for (bool inject : {true, false}) {
    const uint32_t DN = inject ? qk::hc_down_rows(sh) : LOW;
    const I8Lin ld = quantise(random_bf16(size_t(DN) * HCN, -0.05f, 0.05f, 1000 + inject), HCN, DN);
    const I8Lin lu = quantise(random_bf16(size_t(HCN) * LOW, -0.15f, 0.15f, 1010 + inject), LOW, HCN);
    std::vector<l0::Mem> wd, wu;
    for (uint32_t i = 0; i < NC; ++i) wd.push_back(d.upload(ld.blob())), wu.push_back(d.upload(lu.blob()));
    for (uint32_t M : {5u, 6u, 7u, 8u, 16u}) {
      const uint32_t mr = qk::hc_down_i8_mr(M), gd = mr ? M / mr : 1, gu = qk::up_mix_groups(M),
                     wg = qk::up_mix_wg(M, sh);
      const std::string dbase = qk::hc_down_i8_variant(M, inject, false, sh, mr),
                        ubase = "q4_hc_up_mix_M" + std::to_string(M) + (inject ? "_I" : "") + "_Q8_B" + qk::hc_tag(sh),
                        dnew = qk::hc_down_i8_variant(M, inject, true, sh, mr),
                        unew = qk::hc_up_mix_variant(M, inject, true, sh);
      if (!built(dbase) || !built(ubase) || !built(dnew) || !built(unew)) continue;
      Ctl ctl(d.ctx);
      ctl.at(100, M);
      l0::Mem xnb = d.upload(random_bf16(size_t(M) * HCN, -2.f, 2.f, 1020 + M)), oa = d.zeros(size_t(M) * DN * 4),
              ob = d.zeros(size_t(M) * DN * 4), xa = d.zeros(size_t(M) * D * 2), xb = d.zeros(size_t(M) * D * 2),
              ia = d.zeros(size_t(M) * 16), ib = d.zeros(size_t(M) * 16);
      l0::Module mda(d.ctx, kernels::path(dbase)), mdb(d.ctx, kernels::path(dnew)), mua(d.ctx, kernels::path(ubase)),
          mub(d.ctx, kernels::path(unew));
      launch(d, mda, "q4_hc_down_i8", qk::hc_down_i8_wg(), {DN / 16, gd, 1}, {wd[0], xnb, oa});
      launch(d, mua, "q4_hc_up_mix", qk::kUpMixWg, {D / 16, M, 1}, {ctl.m, oa, wu[0], xnb, xa, ia});
      launch(d, mdb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {DN / 16, gd, 1}, {wd[0], xnb, ob});
      launch(d, mub, "q4_hc_up_mix", wg, {D / 16, gu, 1}, {ctl.m, ob, wu[0], xnb, xb, ib});
      const bool same = d.read<uint16_t>(xb, size_t(M) * D) == d.read<uint16_t>(xa, size_t(M) * D) &&
                        d.read<float>(ib, size_t(M) * 4) == d.read<float>(ia, size_t(M) * 4);
      bad += !same;
      l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
      std::vector<l0::Kernel> kda, kua, kdb, kub;
      for (uint32_t i = 0; i < NC; ++i) {
        kda.push_back(bind(mda, "q4_hc_down_i8", qk::hc_down_i8_wg(), {wd[i], xnb, oa}));
        kua.push_back(bind(mua, "q4_hc_up_mix", qk::kUpMixWg, {ctl.m, oa, wu[i], xnb, xa, ia}));
        kdb.push_back(bind(mdb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {wd[i], xnb, ob}));
        kub.push_back(bind(mub, "q4_hc_up_mix", wg, {ctl.m, ob, wu[i], xnb, xb, ib}));
      }
      for (uint32_t r = 0; r < R; ++r) {
        la.launch(kda[r % NC], DN / 16, gd, 1);
        la.launch(kua[r % NC], D / 16, M, 1);
        lb.launch(kdb[r % NC], DN / 16, gd, 1);
        lb.launch(kub[r % NC], D / 16, gu, 1);
      }
      la.close();
      lb.close();
      for (int i = 0; i < 3; ++i) replay(la), replay(lb);
      std::vector<double> ta, tb;
      for (uint32_t round = 0; round < ROUNDS; ++round) {
        double sa = 0, sb = 0;
        for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
        ta.push_back(sa / (NR * R) * 1e6);
        tb.push_back(sb / (NR * R) * 1e6);
      }
      std::printf("bench-hc-rows: pair M %2u: %s + %s %.2f us, %s + %s %.2f us a pair (%.2fx), %s\n", M, dbase.c_str(),
                  ubase.c_str(), median(ta), dnew.c_str(), unew.c_str(), median(tb), median(ta) / median(tb),
                  same ? "bitwise" : "DIFFERS");
    }
  }
  // the 16-row lists' pair (the down's _A_R8 + the up-mix's _KR16_A) against the _A_R2 + _KR8_A pair:
  // x and inj bitwise, then the same replays
  for (bool inject : {true, false}) {
    const uint32_t M = 16, DN = inject ? qk::hc_down_rows(sh) : LOW;
    const I8Lin ld = quantise(random_bf16(size_t(DN) * HCN, -0.05f, 0.05f, 1000 + inject), HCN, DN);
    const I8Lin lu = quantise(random_bf16(size_t(HCN) * LOW, -0.15f, 0.15f, 1010 + inject), LOW, HCN);
    std::vector<l0::Mem> wd, wu;
    for (uint32_t i = 0; i < NC; ++i) wd.push_back(d.upload(ld.blob())), wu.push_back(d.upload(lu.blob()));
    Ctl ctl(d.ctx);
    ctl.at(100, M);
    l0::Mem xnb = d.upload(random_bf16(size_t(M) * HCN, -2.f, 2.f, 1020 + M));
    struct Arm {
      std::string dn, up;
      uint32_t gd, gu;
      std::vector<l0::Mem> b;   // the down's output, x, inj
      std::unique_ptr<l0::Module> md, mu;
      std::vector<l0::Kernel> kd, ku;
    };
    const std::string I = inject ? "_I" : "";
    const auto arm = [&](uint32_t mr, uint32_t kr) {
      auto a = std::make_unique<Arm>();
      a->dn = "q4_hc_down_i8_M16_N" + std::to_string(DN) + "_KS32_A_R" + std::to_string(mr) + qk::hc_tag(sh);
      a->up = "q4_hc_up_mix_M16" + I + "_Q8_B_KR" + std::to_string(kr) + "_A" + qk::hc_tag(sh);
      a->gd = M / mr;
      a->gu = M / kr;
      if (!built(a->dn) || !built(a->up)) return std::unique_ptr<Arm>();
      a->b.push_back(d.zeros(size_t(M) * DN * 4));
      a->b.push_back(d.zeros(size_t(M) * D * 2));
      a->b.push_back(d.zeros(size_t(M) * 16));
      a->md = std::make_unique<l0::Module>(d.ctx, kernels::path(a->dn));
      a->mu = std::make_unique<l0::Module>(d.ctx, kernels::path(a->up));
      for (uint32_t i = 0; i < NC; ++i) {
        a->kd.push_back(bind(*a->md, "q4_hc_down_i8", qk::hc_down_i8_wg(), {wd[i], xnb, a->b[0]}));
        a->ku.push_back(bind(*a->mu, "q4_hc_up_mix", qk::up_mix_wg(M, sh), {ctl.m, a->b[0], wu[i], xnb, a->b[1], a->b[2]}));
      }
      return a;
    };
    const auto base = arm(2, 8);
    if (!base) continue;
    {
      const uint32_t mr = qk::hc_down_i8_mr(M), kr = qk::up_mix_kr(M);
      const auto b = arm(mr, kr);
      if (!b) continue;
      l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
      for (uint32_t r = 0; r < R; ++r) {
        la.launch(base->kd[r % NC], DN / 16, base->gd, 1);
        la.launch(base->ku[r % NC], D / 16, base->gu, 1);
        lb.launch(b->kd[r % NC], DN / 16, b->gd, 1);
        lb.launch(b->ku[r % NC], D / 16, b->gu, 1);
      }
      la.close();
      lb.close();
      replay(la), replay(lb);
      const bool same = d.read<uint16_t>(b->b[1], size_t(M) * D) == d.read<uint16_t>(base->b[1], size_t(M) * D) &&
                        d.read<float>(b->b[2], size_t(M) * 4) == d.read<float>(base->b[2], size_t(M) * 4);
      bad += !same;
      for (int i = 0; i < 3; ++i) replay(la), replay(lb);
      std::vector<double> ta, tb;
      for (uint32_t round = 0; round < ROUNDS; ++round) {
        double sa = 0, sb = 0;
        for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
        ta.push_back(sa / (NR * R) * 1e6);
        tb.push_back(sb / (NR * R) * 1e6);
      }
      std::printf("bench-hc-rows: 16-row pair N %u: R2 + KR8 %.2f us, R%u + KR%u %.2f us a pair (%.2fx), %s\n", DN,
                  median(ta), mr, kr, median(tb), median(ta) / median(tb), same ? "bitwise" : "DIFFERS");
    }
  }
  return bad ? 1 : 0;
}

// ---- --bench-gdn-runs ----------------------------------------------------------------------------------------------
// The several-request verify's GDN step (the set's heads, and the tp card's half) at each run layout a list takes: 2, 3
// or 4 requests at 4 rows, beside the drafter two at 8 or one at 8 and two at 4, and the 32-row list's 5..8 at 4 (one
// card's and the tp card's _RUNS8: pointers for requests 1..7, the table's words 64-bit) and the 64-row list's 9 and 16
// at 4 (the tp card's _RUNS16, two 64-bit words a table entry; bytes at 0 to 4 active rows and 0 to 4 pending too, the
// parts of 16 timed). Arm A is the form without
// the segment table - one _RUNS4 launch at 4 rows each up to 4 requests, else a launch of the one-request build
// a run (each at its rows of the shared partials, a||b and gdn_o); arm B one launch of the _RUNS4 / _RUNS8 build at the
// widest run's rows over the segment table; arm C the same at 128 columns a work-group (_C128, grid (heads, 1)), where
// it is built, and the variant's own binary where another one is loaded for it. Each request has its own
// Control (pos 100 + 37 z, its run's rows, as many pending rows to replay), conv ring, state and pending rows; every arm
// starts from the same values, primed by one step that left the pending rows. Every output (gdn_o, state, ring, pending
// rows) bitwise across the arms, then lists of 30 layers' worth of launches (one state a layer), 3 warm-up replays, 3
// rounds of 20 replays A / B / C interleaved; the median round in us a layer.
int bench_gdn_runs(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 30, NR = 20, ROUNDS = 3;
  const std::vector<std::vector<uint32_t>> layouts = {{4, 4},          {4, 4, 4},          {4, 4, 4, 4},
                                                      {8, 8},          {8, 4, 4},          {4, 4, 4, 4, 4},
                                                      {4, 4, 4, 4, 4, 4}, {4, 4, 4, 4, 4, 4, 4}, {4, 4, 4, 4, 4, 4, 4, 4},
                                                      std::vector<uint32_t>(9, 4), std::vector<uint32_t>(16, 4)};
  int bad = 0, ran = 0;
  for (const uint32_t div : {1u, 2u})
    for (const std::vector<uint32_t>& lay : layouts) {
      const uint32_t Z = uint32_t(lay.size()), MR = *std::max_element(lay.begin(), lay.end());
      const uint32_t KH = sh.gdn_k_heads / div, VH = sh.gdn_v_heads / div, CONV = (2 * KH + VH) * qk::kGdnHd,
                     QN = CONV + VH * qk::kGdnHd, ON = VH * qk::kGdnHd;
      const auto one_v = [&](uint32_t m) {
        return "gdn_step_defer_M" + std::to_string(m) + kernels::gdn_suffix(KH, VH) + "_G1";
      };
      const uint32_t R = qk::runs_build(Z);
      const std::string vr = one_v(MR) + "_RUNS" + std::to_string(R), vc = vr + "_C128";
      // arm A: _RUNS4 at 4 rows up to 4 requests, else a launch a run
      const bool narrow = MR == qk::kMtpVerifyRows && Z <= 4;
      if (!built(vr) || (R == 4 && !built(vc)) || !built(one_v(4)) || !built(one_v(MR))) continue;
      std::vector<std::string> arms{vr};   // arms 1..: the build the list binds, then the others that are built
      if (built(vc)) arms.push_back(vc);
      const std::string own = kernels::kernel_dir() + "/" + vr + ".bin";
      if (kernels::path(vr) != own) arms.push_back(own);   // the variant's own binary beside the loaded one
      const uint32_t NARM = 1 + uint32_t(arms.size());
      ++ran;
      std::vector<uint32_t> r0(Z, 0);
      for (uint32_t z = 1; z < Z; ++z) r0[z] = r0[z - 1] + lay[z - 1];
      const uint32_t rows = r0[Z - 1] + lay[Z - 1];
      std::array<uint64_t, 2> run_r0{}, run_n{};
      for (uint32_t z = 0; z < Z; ++z)
        run_r0[z / 8] |= uint64_t(r0[z]) << (8 * (z % 8)), run_n[z / 8] |= uint64_t(lay[z]) << (8 * (z % 8));
      const size_t ring_b = size_t(32) * CONV * 2, state_b = size_t(VH) * qk::kGdnHd * qk::kGdnHd * 4,
                   pend_b = 2 * kernels::gdn_pend_layer_bytes(KH, VH), small_b = size_t(1) << 22;
      // the partials hold the build's rows past the last run's first (the lists' scratch does)
      const std::vector<float> part = random_f32(size_t(r0[Z - 1] + MR) * QN, -1.f, 1.f, 990),
                               ab = random_f32(size_t(rows) * qk::kAbN, -1.f, 1.f, 991),
                               small = random_f32(small_b / 4, -0.3f, -0.01f, 992);
      const std::vector<uint16_t> ring0 = random_bf16(ring_b / 2, -1.f, 1.f, 993);
      const std::vector<float> state0 = random_f32(state_b / 4, -0.05f, 0.05f, 994);
      l0::Mem pb = d.upload(part), abb = d.upload(ab), smb = d.upload(small);
      struct Req {   // one request's own buffers, for each arm
        std::unique_ptr<Ctl> ctl;
        l0::Mem ring, pend;
        std::vector<l0::Mem> state;   // one a layer of the timed lists
      };
      const auto make = [&](uint32_t z) {
        Req r{std::make_unique<Ctl>(d.ctx), d.upload(ring0), d.zeros(pend_b), {}};
        r.ctl->at(100 + 37 * z, lay[z]);
        for (uint32_t l = 0; l < L; ++l) r.state.push_back(d.upload(state0));
        return r;
      };
      std::vector<std::vector<Req>> rq(NARM);
      std::vector<l0::Mem> out;
      for (uint32_t a = 0; a < NARM; ++a) {
        for (uint32_t z = 0; z < Z; ++z) rq[a].push_back(make(z));
        out.push_back(d.zeros(size_t(rows) * ON * 4));
      }
      std::map<std::string, std::unique_ptr<l0::Module>> mods;
      const auto mod = [&](const std::string& v) -> l0::Module& {
        auto& m = mods[v];
        if (!m) m = std::make_unique<l0::Module>(d.ctx, v.ends_with(".bin") ? v : kernels::path(v));
        return *m;
      };
      const auto one = [&](Req& r, uint32_t z, uint32_t l, const l0::Mem& o) {
        l0::Kernel k = mod(one_v(lay[z])).kernel("gdn_step");
        k.group_size(256);
        k.arg_ptr(0, r.ctl->m.ptr());
        k.arg_ptr(1, static_cast<const float*>(pb.ptr()) + size_t(r0[z]) * QN);
        k.arg_ptr(2, static_cast<const float*>(abb.ptr()) + size_t(r0[z]) * qk::kAbN);
        k.arg_ptr(3, smb.ptr());
        k.arg_ptr(4, r.ring.ptr());
        k.arg_ptr(5, r.state[l].ptr());
        k.arg_ptr(6, static_cast<float*>(o.ptr()) + size_t(r0[z]) * ON);
        k.arg_ptr(7, r.pend.ptr());
        return k;
      };
      const auto runs = [&](const std::string& v, std::vector<Req>& rr, uint32_t l, const l0::Mem& o) {
        l0::Kernel k = mod(v).kernel("gdn_step");
        k.group_size(256);
        k.arg_ptr(0, rr[0].ctl->m.ptr());
        k.arg_ptr(1, pb.ptr());
        k.arg_ptr(2, abb.ptr());
        k.arg_ptr(3, smb.ptr());
        k.arg_ptr(4, rr[0].ring.ptr());
        k.arg_ptr(5, rr[0].state[l].ptr());
        k.arg_ptr(6, o.ptr());
        k.arg_ptr(7, rr[0].pend.ptr());
        for (uint32_t z = 1; z < R; ++z) {
          const Req& q = rr[z < Z ? z : 0];
          k.arg_ptr(4 + 4 * z, q.ctl->m.ptr());
          k.arg_ptr(5 + 4 * z, q.ring.ptr());
          k.arg_ptr(6 + 4 * z, q.state[l].ptr());
          k.arg_ptr(7 + 4 * z, q.pend.ptr());
        }
        if (R == 16) {
          k.arg(4 + 4 * R, run_r0);
          k.arg(5 + 4 * R, run_n);
        } else if (R == 8) {
          k.arg<uint64_t>(4 + 4 * R, run_r0[0]);
          k.arg<uint64_t>(5 + 4 * R, run_n[0]);
        } else {
          k.arg(4 + 4 * R, uint32_t(run_r0[0]));
          k.arg(5 + 4 * R, uint32_t(run_n[0]));
        }
        return k;
      };
      // arm a's launches for layer l, each with its grid's chunk count
      const auto arm = [&](uint32_t a, uint32_t l, std::vector<std::pair<l0::Kernel, uint32_t>>& ks) {
        if (a == 0 && !narrow)
          for (uint32_t z = 0; z < Z; ++z) ks.push_back({one(rq[a][z], z, l, out[a]), 0});
        else if (a == 0)
          ks.push_back({runs(vr, rq[a], l, out[a]), Z});   // (4-row runs: _RUNS4 at M 4)
        else
          ks.push_back({runs(arms[a - 1], rq[a], l, out[a]), Z});
      };
      const auto chunks = [&](uint32_t a) { return a && arms[a - 1] == vc ? 1u : qk::kGdnDeferChunks; };
      const auto run_arm = [&](uint32_t a, uint32_t l) {
        std::vector<std::pair<l0::Kernel, uint32_t>> ks;
        arm(a, l, ks);
        for (auto& [k, z] : ks) d.run(k, VH, chunks(a), z ? z : 1);
      };
      // prime: one step each (no replay) leaves its rows at parity 1, then every launch replays them
      for (uint32_t a = 0; a < NARM; ++a) {
        run_arm(a, 0);
        for (uint32_t z = 0; z < Z; ++z) rq[a][z].ctl->c->gdn_pend = lay[z] | (1u << 8);
        run_arm(a, 0);
      }
      bool same = true;
      const auto compare = [&] {
        for (uint32_t a = 1; a < NARM; ++a) {
          same = same && d.read<uint8_t>(out[0], size_t(rows) * ON * 4) == d.read<uint8_t>(out[a], size_t(rows) * ON * 4);
          for (uint32_t z = 0; z < Z; ++z)
            same = same && d.read<uint8_t>(rq[0][z].state[0], state_b) == d.read<uint8_t>(rq[a][z].state[0], state_b) &&
                   d.read<uint8_t>(rq[0][z].ring, ring_b) == d.read<uint8_t>(rq[a][z].ring, ring_b) &&
                   d.read<uint8_t>(rq[0][z].pend, pend_b) == d.read<uint8_t>(rq[a][z].pend, pend_b);
        }
      };
      compare();
      if (R == 16) {   // requests at 0 to 4 active rows with 0, 1, 2 or 4 pending, every pair once over the five shifts
        const auto set = [&](const auto& rows_of, const auto& pend_of) {
          for (uint32_t a = 0; a < NARM; ++a)
            for (uint32_t z = 0; z < Z; ++z) {
              rq[a][z].ctl->at(100 + 37 * z, rows_of(z));
              rq[a][z].ctl->c->gdn_pend = pend_of(z) | (1u << 8);
            }
        };
        constexpr uint32_t P[4] = {0, 1, 2, 4};
        for (uint32_t s = 0; s < 5; ++s) {
          set([&](uint32_t z) { return (z + s) % 5; }, [&](uint32_t z) { return P[z % 4]; });
          for (uint32_t a = 0; a < NARM; ++a) run_arm(a, 0);
          compare();
        }
        set([](uint32_t) { return 4u; }, [](uint32_t) { return 4u; });
      }
      std::vector<l0::CmdList> lists;
      std::vector<std::vector<std::pair<l0::Kernel, uint32_t>>> ks(NARM);
      for (uint32_t a = 0; a < NARM; ++a) {
        for (uint32_t l = 0; l < L; ++l) arm(a, l, ks[a]);
        lists.push_back(l0::CmdList::regular(d.ctx));
        for (auto& [k, z] : ks[a]) lists[a].launch(k, VH, chunks(a), z ? z : 1);
        lists[a].close();
      }
      const auto replay = [&](l0::CmdList& l) {
        const auto t0 = std::chrono::steady_clock::now();
        d.q.execute(l, &d.f);
        d.f.wait();
        return seconds_since(t0);
      };
      for (int i = 0; i < 3; ++i)
        for (l0::CmdList& l : lists) replay(l);
      std::vector<std::vector<double>> t(NARM);
      for (uint32_t round = 0; round < ROUNDS; ++round) {
        std::vector<double> sum(NARM, 0.0);
        for (uint32_t i = 0; i < NR; ++i)
          for (uint32_t a = 0; a < NARM; ++a) sum[a] += replay(lists[a]);
        for (uint32_t a = 0; a < NARM; ++a) t[a].push_back(sum[a] / (NR * L) * 1e6);
      }
      std::string tag;
      for (uint32_t z = 0; z < Z; ++z) tag += (z ? "+" : "") + std::to_string(lay[z]);
      std::printf("bench-gdn-runs (%s): %u / %u heads, runs %s: A %s %.1f us", sh.name, KH, VH, tag.c_str(),
                  narrow ? vr.c_str() : "a launch a run", median(t[0]));
      for (uint32_t a = 1; a < NARM; ++a)
        std::printf(", %s %.1f us (%.2fx)", arms[a - 1] == own ? "the variant's own" : arms[a - 1].c_str(), median(t[a]),
                    median(t[0]) / median(t[a]));
      std::printf(" a layer, %s\n", same ? "bitwise" : "DIFFERS");
      if (Z == 16) {   // the parts, in the arms' order: a served round's two pending rows, none (no replay, no store), no rows
        const auto part_of = [&](uint32_t n, uint32_t pend) {
          for (uint32_t a = 1; a < NARM; ++a)
            for (uint32_t z = 0; z < Z; ++z) {
              rq[a][z].ctl->at(100 + 37 * z, n);
              rq[a][z].ctl->c->gdn_pend = pend | (1u << 8);
            }
          std::printf("  %u rows, %u pending:", n, pend);
          for (uint32_t a = 1; a < NARM; ++a) {
            replay(lists[a]);
            double s1 = 0.0;
            for (uint32_t i = 0; i < NR; ++i) s1 += replay(lists[a]);
            std::printf("%s %.1f us", a > 1 ? "," : "", s1 / (NR * L) * 1e6);
          }
          std::printf("\n");
        };
        part_of(4, 2), part_of(4, 0), part_of(0, 2);
      }
      bad += !same;
    }
  if (!ran) std::printf("bench-gdn-runs (%s): no _RUNS4 / _C128 build\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-attn-runs ---------------------------------------------------------------------------------------------
// The several-request verify's QSA K / V write and attention (attn_prep + q4_qsa_attn + q4_qsa_reduce, the pool form)
// at each run layout a list takes: 2, 3 or 4 requests at 4 rows and beside the drafter two at 8 or one at 8 and two at
// 4 (a 16-row list), two at 4 in the 8-row one (q4m); one card's heads and the tp card's half; bf16 and int8 KV. Arm A is
// what the lists ran before - each run its own launches at its rows, its q||gate||k||v slices copied into its scratch
// and its output rows back; arm B one launch each of the _RUNS4 builds at the list's rows over the segment table. Each
// request has its own Control (pos 4100 + 37 z, its run's rows) and page table into one pool (its three 2048-position
// pages interleaved with the others'), each row a 2052-position list of its request's positions up to its own. The
// outputs (attn_out, every K / V row and scale of the pool) bitwise across the arms, then lists of 10 layers' worth
// (a pool a layer), 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median round in us a layer.
int bench_attn_runs(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 10, NR = 20, ROUNDS = 3, HD = 256, PG = 2048, PAGES = 3, LIST = 2052;
  std::vector<std::pair<uint32_t, std::vector<uint32_t>>> layouts = {
      {16, {4, 4}}, {16, {4, 4, 4}}, {16, {4, 4, 4, 4}}, {16, {8, 8}}, {16, {8, 4, 4}}};
  if (&sh == &qk::kQwen4Moe) layouts.push_back({8, {4, 4}});
  int bad = 0, ran = 0;
  for (const uint32_t div : {1u, 2u})
    for (const bool kv8 : {false, true})
      for (const auto& [MA, lay] : layouts) {
        const uint32_t Z = uint32_t(lay.size()), QH = sh.q_heads / div, KVH = sh.kv_heads / div;
        const uint32_t QN = 2 * QH * HD + 2 * KVH * HD, kvn = KVH * HD;
        const auto prep_v = [&](uint32_t M) {
          const std::string v = div == 1 ? qk::attn_prep_q4_variant(M, 2, sh) : qk::tp_attn_prep_variant(M, sh);
          return kv8 ? qk::kv8_variant(v) : v;
        };
        const auto attn_v = [&](uint32_t M) {
          const std::string v = div == 1 ? qk::qsa_attn_variant(M, sh) : qk::tp_qsa_attn_variant(M, sh);
          return kv8 ? qk::list_kv8_variant(v) : v;
        };
        const std::string pb = kernels::kv_paged(qk::runs_variant(prep_v(MA))),
                          ab = kernels::kv_paged(qk::runs_variant(attn_v(MA)));
        bool have = built(pb) && built(ab);
        for (const uint32_t n : lay) have = have && built(kernels::kv_paged(prep_v(n))) && built(kernels::kv_paged(attn_v(n)));
        if (!have) continue;
        ++ran;
        std::vector<uint32_t> r0(Z, 0);
        for (uint32_t z = 1; z < Z; ++z) r0[z] = r0[z - 1] + lay[z - 1];
        const uint32_t rows = r0[Z - 1] + lay[Z - 1];
        uint32_t run_r0 = 0, run_n = 0;
        for (uint32_t z = 0; z < Z; ++z) run_r0 |= r0[z] << (8 * z), run_n |= lay[z] << (8 * z);
        std::mt19937 rng(2600 + Z);
        // one pool a layer: Z requests' three pages each, request z's page i at pool page i Z + z
        const uint32_t prow = Z * PAGES * PG;
        const size_t kv_b = size_t(prow) * kvn * (kv8 ? 1 : 2), sc_b = size_t(prow) * KVH * 2;
        struct Pool {
          l0::Mem k, v, ks, vs;
        };
        const auto make_pool = [&](uint32_t seed) {
          std::vector<uint8_t> k(kv_b), v(kv_b);
          std::vector<uint16_t> ks(sc_b / 2), vs(sc_b / 2);
          std::mt19937 g(seed);
          std::uniform_real_distribution<float> sd(0.002f, 0.02f), u(-1.f, 1.f);
          if (kv8) {
            for (uint8_t& e : k) e = uint8_t(g());
            for (uint8_t& e : v) e = uint8_t(g());
          } else {
            for (size_t i = 0; i < kv_b / 2; ++i) {
              const uint16_t a = common::f32_to_bf16(u(g)), b = common::f32_to_bf16(u(g));
              std::memcpy(&k[2 * i], &a, 2);
              std::memcpy(&v[2 * i], &b, 2);
            }
          }
          for (uint16_t& e : ks) e = common::f32_to_f16(sd(g));
          for (uint16_t& e : vs) e = common::f32_to_f16(sd(g));
          return Pool{d.upload(k), d.upload(v), d.upload(ks), d.upload(vs)};
        };
        std::vector<std::array<Pool, 2>> pools;   // [layer][arm]
        for (uint32_t l = 0; l < L; ++l) pools.push_back({make_pool(2700 + l), make_pool(2700 + l)});
        std::vector<l0::Mem> tables;
        std::vector<std::unique_ptr<Ctl>> ctl;
        std::vector<uint32_t> lists(size_t(MA) * qk::kListRow, 0);
        for (uint32_t z = 0; z < Z; ++z) {
          std::vector<uint32_t> t(8, 0);
          for (uint32_t i = 0; i < PAGES; ++i) t[i] = i * Z + z;
          tables.push_back(d.upload(t));
          ctl.push_back(std::make_unique<Ctl>(d.ctx));
          const uint32_t pos = 4100 + 37 * z;
          ctl.back()->at(pos, lay[z]);
          for (uint32_t m = 0; m < lay[z]; ++m) {   // row m: LIST distinct positions of [0, pos + m], ascending
            std::vector<uint32_t> all(pos + m + 1);
            for (uint32_t i = 0; i < all.size(); ++i) all[i] = i;
            std::shuffle(all.begin(), all.end(), rng);
            std::sort(all.begin(), all.begin() + LIST);
            uint32_t* row = &lists[size_t(r0[z] + m) * qk::kListRow];
            std::copy(all.begin(), all.begin() + LIST, row);
            row[qk::kCountWord] = LIST;
          }
        }
        const std::vector<float> part_h = random_f32(size_t(2) * MA * QN, -2.f, 2.f, 2801),
                                 small = random_f32(1024, -0.5f, 0.5f, 2802),
                                 rope = random_f32(size_t(8192) * 64, -1.f, 1.f, 2803);
        l0::Mem partb = d.upload(part_h), smb = d.upload(small), ropeb = d.upload(rope);
        // arm A's scratch a run (its rows' slices, q, gate, partials, output, list rows); arm B's the list's
        struct Scr {
          l0::Mem part, q, gate, ap, out, list;
        };
        const auto scr = [&](uint32_t M) {
          return Scr{d.zeros(size_t(2) * M * QN * 4), d.zeros(size_t(M) * QH * HD * 4), d.zeros(size_t(M) * QH * HD * 4),
                     d.zeros(size_t(QH) * qk::kAttnTgt * M * qk::kAttnPart * 4), d.zeros(size_t(M) * QH * HD * 2),
                     d.zeros(size_t(M) * qk::kListRow * 4)};
        };
        std::vector<Scr> sa;
        for (uint32_t z = 0; z < Z; ++z) {
          sa.push_back(scr(lay[z]));
          d.imm.copy(sa[z].list.ptr(), &lists[size_t(r0[z]) * qk::kListRow], size_t(lay[z]) * qk::kListRow * 4);
        }
        Scr sb = scr(MA);
        d.write(sb.list, lists);
        std::map<std::string, std::unique_ptr<l0::Module>> mods;
        const auto mod = [&](const std::string& v) -> l0::Module& {
          auto& m = mods[v];
          if (!m) m = std::make_unique<l0::Module>(d.ctx, kernels::path(v));
          return *m;
        };
        std::vector<std::unique_ptr<l0::Kernel>> keep;
        const auto kern = [&](const std::string& v, const char* e, uint32_t wg) -> l0::Kernel& {
          keep.push_back(std::make_unique<l0::Kernel>(mod(v).kernel(e)));
          keep.back()->group_size(wg);
          return *keep.back();
        };
        const auto runs_args = [&](l0::Kernel& k, uint32_t i, bool pages) {
          for (uint32_t z = 1; z < 4; ++z) k.arg_ptr(i++, ctl[z < Z ? z : 0]->m.ptr());
          if (pages)
            for (uint32_t z = 1; z < 4; ++z) k.arg_ptr(i++, tables[z < Z ? z : 0].ptr());
          k.arg<uint32_t>(i++, run_r0);
          k.arg<uint32_t>(i, run_n);
        };
        // layer l's commands of arm a on `cl`: prep, attention, reduce (A: a run at a time, with its copies)
        const auto record = [&](uint32_t a, uint32_t l, l0::CmdList& cl) {
          const Pool& P = pools[l][a];
          const auto three = [&](const std::string& pv, const std::string& av, const Scr& s, const void* part,
                                 const void* ctl0, const void* tab, uint32_t n, bool runs) {
            l0::Kernel& kp = kern(pv, kv8 ? "attn_prep_kv8" : "attn_prep", 256);
            const std::vector<const void*> pa = {ctl0, part, smb.ptr(), ropeb.ptr(), s.q.ptr(), s.gate.ptr(), P.k.ptr(),
                                                 P.v.ptr()};
            uint32_t i = 0;
            for (const void* p : pa) kp.arg_ptr(i++, p);
            if (kv8) kp.arg_ptr(i++, P.ks.ptr()), kp.arg_ptr(i++, P.vs.ptr());
            kp.arg_ptr(i++, tab);
            if (runs) runs_args(kp, i, true);
            cl.launch(kp, QH + KVH, n, 1);
            l0::Kernel& ka = kern(av, "q4_qsa_attn", qk::kAttnWg);
            i = 0;
            for (const void* p : std::initializer_list<const void*>{ctl0, s.q.ptr(), P.k.ptr(), P.v.ptr(), s.list.ptr(), s.ap.ptr()}) ka.arg_ptr(i++, p);
            if (kv8) ka.arg_ptr(i++, P.ks.ptr()), ka.arg_ptr(i++, P.vs.ptr());
            ka.arg_ptr(i++, tab);
            if (runs) runs_args(ka, i, true);
            cl.launch(ka, KVH, qk::kAttnTgt, n);
            l0::Kernel& kr = kern(av, "q4_qsa_reduce", qk::kAttnWg);
            i = 0;
            for (const void* p : std::initializer_list<const void*>{ctl0, s.ap.ptr(), s.gate.ptr(), s.list.ptr(), s.out.ptr()}) kr.arg_ptr(i++, p);
            if (runs) runs_args(kr, i, false);
            cl.launch(kr, QH, n, 1);
          };
          if (a == 1) {
            three(pb, ab, sb, partb.ptr(), ctl[0]->m.ptr(), tables[0].ptr(), rows, true);
            return;
          }
          for (uint32_t z = 0; z < Z; ++z) {
            for (uint32_t sl = 0; sl < 2; ++sl)
              cl.copy(static_cast<float*>(sa[z].part.ptr()) + size_t(sl) * lay[z] * QN,
                      static_cast<const float*>(partb.ptr()) + (size_t(sl) * MA + r0[z]) * QN, size_t(lay[z]) * QN * 4);
            three(kernels::kv_paged(prep_v(lay[z])), kernels::kv_paged(attn_v(lay[z])), sa[z], sa[z].part.ptr(),
                  ctl[z]->m.ptr(), tables[z].ptr(), lay[z], false);
            cl.copy(static_cast<uint16_t*>(sb.out.ptr()) + size_t(r0[z]) * QH * HD, sa[z].out.ptr(),
                    size_t(lay[z]) * QH * HD * 2);
          }
        };
        // once each at layer 0 (B writes its own output rows; A's land in the same rows by the copies - so A first,
        // its output read, then B)
        std::vector<uint16_t> outs[2];
        for (uint32_t a = 0; a < 2; ++a) {
          l0::CmdList cl = l0::CmdList::regular(d.ctx);
          record(a, 0, cl);
          cl.close();
          d.q.execute(cl, &d.f);
          d.f.wait();
          outs[a] = d.read<uint16_t>(sb.out, size_t(rows) * QH * HD);
        }
        bool same = outs[0] == outs[1];
        for (const auto m : {&Pool::k, &Pool::v, &Pool::ks, &Pool::vs})
          same = same && d.read<uint8_t>(pools[0][0].*m, m == &Pool::k || m == &Pool::v ? kv_b : sc_b) ==
                             d.read<uint8_t>(pools[0][1].*m, m == &Pool::k || m == &Pool::v ? kv_b : sc_b);
        std::vector<l0::CmdList> cls;
        for (uint32_t a = 0; a < 2; ++a) {
          cls.push_back(l0::CmdList::regular(d.ctx));
          for (uint32_t l = 0; l < L; ++l) record(a, l, cls[a]);
          cls[a].close();
        }
        const auto replay = [&](l0::CmdList& cl) {
          const auto t0 = std::chrono::steady_clock::now();
          d.q.execute(cl, &d.f);
          d.f.wait();
          return seconds_since(t0);
        };
        for (int i = 0; i < 3; ++i)
          for (l0::CmdList& cl : cls) replay(cl);
        std::vector<double> t[2];
        for (uint32_t round = 0; round < ROUNDS; ++round) {
          double sum[2] = {0, 0};
          for (uint32_t i = 0; i < NR; ++i)
            for (uint32_t a = 0; a < 2; ++a) sum[a] += replay(cls[a]);
          for (uint32_t a = 0; a < 2; ++a) t[a].push_back(sum[a] / (NR * L) * 1e6);
        }
        std::string tag;
        for (uint32_t z = 0; z < Z; ++z) tag += (z ? "+" : "") + std::to_string(lay[z]);
        std::printf("bench-attn-runs (%s): %u / %u heads, %s KV, runs %s in %u: A a run at a time %.1f us, B %s %.1f us "
                    "(%.2fx) a layer, %s\n",
                    sh.name, QH, KVH, kv8 ? "int8" : "bf16", tag.c_str(), MA, median(t[0]), ab.c_str(), median(t[1]),
                    median(t[0]) / median(t[1]), same ? "bitwise" : "DIFFERS");
        bad += !same;
      }
  if (!ran) std::printf("bench-attn-runs (%s): no _RUNS4 build\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-select-runs -------------------------------------------------------------------------------------------
// The several-request verify's indexer and selection (q4_qsa_prep, q4_qsa_score, q4_qsa_cand, q4_qsa_select_cand, the
// pool's int4 forms) at runs of 4 rows, 4k and 70k deep: arm A a run at a time (the 4-row builds, its scratch rows),
// arm B the RUNS build at the list's rows over the segment table. The lists, diagnostics, the pool's index keys and
// every run's tail ring bitwise across the arms (one replay of layer 0 each from equal state), then lists of 10
// layers, 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median round in us a layer.
int bench_select_runs(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 10, NR = 20, ROUNDS = 3, PG = 2048, PAGES = 36, KEYB = 72, TAILN = 8;
  const uint32_t ID = sh.idx_dim, IH = sh.idx_heads, IN = (IH + 1) * ID;
  const uint32_t stride = PAGES * PG / 4, blk_pg = PG / 4;
  std::vector<std::pair<uint32_t, std::vector<uint32_t>>> layouts = {{16, {4, 4}}, {16, {4, 4, 4}}, {16, {4, 4, 4, 4}}};
  if (&sh == &qk::kQwen4Moe) layouts.push_back({8, {4, 4}});
  std::map<std::string, std::unique_ptr<l0::Module>> mods;
  const auto mod = [&](const std::string& v) -> l0::Module& {
    auto& m = mods[v];
    if (!m) m = std::make_unique<l0::Module>(d.ctx, kernels::path(v));
    return *m;
  };
  const std::vector<float> small = random_f32(4096, -0.5f, 0.5f, 3201),
                           rope = random_f32(size_t(PAGES * PG) * 64, -1.f, 1.f, 3202);
  l0::Mem smb = d.upload(small), ropeb = d.upload(rope);
  int bad = 0, ran = 0;
  for (const uint32_t base : {4100u, 70000u})
    for (const auto& [MA, lay] : layouts) {
      const std::string va = kernels::kv_paged(qk::qsa_variant(4, false, sh)),
                        vb = kernels::kv_paged(qk::runs_variant(qk::qsa_variant(MA, false, sh)));
      if (!built(va) || !built(vb)) continue;
      ++ran;
      const uint32_t Z = uint32_t(lay.size());
      std::vector<uint32_t> r0(Z, 0);
      for (uint32_t z = 1; z < Z; ++z) r0[z] = r0[z - 1] + lay[z - 1];
      const uint32_t rows = r0[Z - 1] + lay[Z - 1];
      uint32_t run_r0 = 0, run_n = 0;
      for (uint32_t z = 0; z < Z; ++z) run_r0 |= r0[z] << (8 * z), run_n |= lay[z] << (8 * z);
      // one index-key pool a layer and arm: request z's page i at pool page i Z + z; int4 key slots (64 nibble bytes,
      // two fp32 scales)
      const size_t pool_b = size_t(Z) * PAGES * blk_pg * KEYB;
      const auto make_keys = [&](uint32_t seed) {
        std::vector<uint8_t> k(pool_b);
        std::mt19937 g(seed);
        std::uniform_real_distribution<float> sc(0.01f, 0.1f);
        for (size_t b = 0; b < pool_b / KEYB; ++b) {
          for (uint32_t i = 0; i < 64; ++i) k[b * KEYB + i] = uint8_t(g());
          for (uint32_t i = 0; i < 2; ++i) {
            const float f = sc(g);
            std::memcpy(&k[b * KEYB + 64 + 4 * i], &f, 4);
          }
        }
        return d.upload(k);
      };
      std::vector<std::array<l0::Mem, 2>> keys;   // [layer][arm]
      for (uint32_t l = 0; l < L; ++l) keys.push_back({make_keys(3300 + l), make_keys(3300 + l)});
      std::vector<std::array<l0::Mem, 2>> tails;   // [run][arm]
      std::vector<l0::Mem> tables;
      std::vector<std::unique_ptr<Ctl>> ctl;
      for (uint32_t z = 0; z < Z; ++z) {
        std::vector<uint16_t> t(size_t(TAILN) * ID);
        std::mt19937 g(3400 + z);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for (uint16_t& e : t) e = common::f32_to_bf16(u(g));
        tails.push_back({d.upload(t), d.upload(t)});
        std::vector<uint32_t> tab(PAGES);
        for (uint32_t i = 0; i < PAGES; ++i) tab[i] = i * Z + z;
        tables.push_back(d.upload(tab));
        ctl.push_back(std::make_unique<Ctl>(d.ctx));
        ctl.back()->at(base + 37 * z, lay[z]);
      }
      l0::Mem idx = d.upload(random_f32(size_t(MA) * IN, -2.f, 2.f, 3203));
      // arm A's scratch a run (idx_q, scores + candidates); arm B's the list's; the lists and diagnostics the list's rows
      const auto scores_b = [&](uint32_t M) { return size_t(M) * (stride + qk::kSelCandRow) * 4; };
      std::vector<std::array<l0::Mem, 2>> sa;   // [run] {idx_q, scores}
      for (uint32_t z = 0; z < Z; ++z)
        sa.push_back({d.zeros(size_t(lay[z]) * IH * ID * 4), d.zeros(scores_b(lay[z]))});
      l0::Mem qb = d.zeros(size_t(MA) * IH * ID * 4), scb = d.zeros(scores_b(MA));
      l0::Mem list[2] = {d.zeros(size_t(MA) * qk::kListRow * 4), d.zeros(size_t(MA) * qk::kListRow * 4)},
              diag[2] = {d.zeros(size_t(MA) * 2 * 4), d.zeros(size_t(MA) * 2 * 4)};
      std::vector<std::unique_ptr<l0::Kernel>> keep;
      const auto kern = [&](const std::string& v, const char* e, uint32_t wg) -> l0::Kernel& {
        keep.push_back(std::make_unique<l0::Kernel>(mod(v).kernel(e)));
        keep.back()->group_size(wg);
        return *keep.back();
      };
      const auto args = [](l0::Kernel& k, uint32_t& i, std::initializer_list<const void*> ps) {
        for (const void* p : ps) k.arg_ptr(i++, p);
      };
      // ctrl1..3, (tails) tail1..3, (pages) pages1..3, r0, n
      const auto runs_args = [&](l0::Kernel& k, uint32_t i, bool tl, bool pages) {
        for (uint32_t z = 1; z < 4; ++z) k.arg_ptr(i++, ctl[z < Z ? z : 0]->m.ptr());
        if (tl)
          for (uint32_t z = 1; z < 4; ++z) k.arg_ptr(i++, tails[z < Z ? z : 0][1].ptr());
        if (pages)
          for (uint32_t z = 1; z < 4; ++z) k.arg_ptr(i++, tables[z < Z ? z : 0].ptr());
        k.arg<uint32_t>(i++, run_r0);
        k.arg<uint32_t>(i, run_n);
      };
      // layer l's four launches of arm a on `cl`
      const auto record = [&](uint32_t a, uint32_t l, l0::CmdList& cl) {
        const auto four = [&](const std::string& v, const void* c0, const void* x, const void* q, const void* tail,
                              const void* tab, void* sc, uint32_t M, void* lp, void* dp, uint32_t n, bool runs) {
          const void* ky = keys[l][a].ptr();
          void* const cand = static_cast<uint8_t*>(sc) + size_t(M) * stride * 4;
          uint32_t i = 0;
          l0::Kernel& kp = kern(v, "q4_qsa_prep", ID);
          args(kp, i, {c0, x, smb.ptr(), ropeb.ptr(), q, tail, ky, tab});
          if (runs) runs_args(kp, i, true, true);
          cl.launch(kp, IH + 1, n, 1);
          l0::Kernel& ks = kern(v, "q4_qsa_score", qk::kScoreWg);
          i = 0;
          args(ks, i, {c0, q, ky, sc});
          ks.arg<uint32_t>(i++, stride);
          ks.arg_ptr(i++, tab);
          if (runs) runs_args(ks, i, false, true);
          cl.launch(ks, (stride + qk::kScoreWg - 1) / qk::kScoreWg, n, 1);
          l0::Kernel& kc = kern(v, "q4_qsa_cand", qk::kSelectWg);
          i = 0;
          args(kc, i, {c0, sc});
          kc.arg<uint32_t>(i++, stride);
          kc.arg_ptr(i++, cand);
          if (runs) runs_args(kc, i, false, false);
          cl.launch(kc, qk::kSelG, n, 1);
          l0::Kernel& kl = kern(v, "q4_qsa_select_cand", qk::kSelectWg);
          i = 0;
          args(kl, i, {c0, sc});
          kl.arg<uint32_t>(i++, stride);
          args(kl, i, {cand, lp, dp});
          if (runs) runs_args(kl, i, false, false);
          cl.launch(kl, 1, n, 1);
        };
        if (a == 1)
          return four(vb, ctl[0]->m.ptr(), idx.ptr(), qb.ptr(), tails[0][1].ptr(), tables[0].ptr(), scb.ptr(), MA,
                      list[1].ptr(), diag[1].ptr(), rows, true);
        for (uint32_t z = 0; z < Z; ++z)
          four(va, ctl[z]->m.ptr(), static_cast<const float*>(idx.ptr()) + size_t(r0[z]) * IN, sa[z][0].ptr(),
               tails[z][0].ptr(), tables[z].ptr(), sa[z][1].ptr(), lay[z],
               static_cast<uint32_t*>(list[0].ptr()) + size_t(r0[z]) * qk::kListRow,
               static_cast<float*>(diag[0].ptr()) + size_t(r0[z]) * 2, lay[z], false);
      };
      for (uint32_t a = 0; a < 2; ++a) {
        l0::CmdList cl = l0::CmdList::regular(d.ctx);
        record(a, 0, cl);
        cl.close();
        d.q.execute(cl, &d.f);
        d.f.wait();
      }
      bool same = d.read<uint32_t>(list[0], size_t(rows) * qk::kListRow) ==
                      d.read<uint32_t>(list[1], size_t(rows) * qk::kListRow) &&
                  d.read<uint32_t>(diag[0], size_t(rows) * 2) == d.read<uint32_t>(diag[1], size_t(rows) * 2) &&
                  d.read<uint8_t>(keys[0][0], pool_b) == d.read<uint8_t>(keys[0][1], pool_b);
      for (uint32_t z = 0; z < Z; ++z)
        same = same && d.read<uint16_t>(tails[z][0], size_t(TAILN) * ID) == d.read<uint16_t>(tails[z][1], size_t(TAILN) * ID);
      const uint32_t count0 = d.read<uint32_t>(list[1], qk::kListRow)[qk::kCountWord];
      std::vector<l0::CmdList> cls;
      for (uint32_t a = 0; a < 2; ++a) {
        cls.push_back(l0::CmdList::regular(d.ctx));
        for (uint32_t l = 0; l < L; ++l) record(a, l, cls[a]);
        cls[a].close();
      }
      const auto replay = [&](l0::CmdList& cl) {
        const auto t0 = std::chrono::steady_clock::now();
        d.q.execute(cl, &d.f);
        d.f.wait();
        return seconds_since(t0);
      };
      for (int i = 0; i < 3; ++i)
        for (l0::CmdList& cl : cls) replay(cl);
      std::vector<double> t[2];
      for (uint32_t round = 0; round < ROUNDS; ++round) {
        double sum[2] = {0, 0};
        for (uint32_t i = 0; i < NR; ++i)
          for (uint32_t a = 0; a < 2; ++a) sum[a] += replay(cls[a]);
        for (uint32_t a = 0; a < 2; ++a) t[a].push_back(sum[a] / (NR * L) * 1e6);
      }
      std::string tag;
      for (uint32_t z = 0; z < Z; ++z) tag += (z ? "+" : "") + std::to_string(lay[z]);
      std::printf("bench-select-runs (%s): pos %u, runs %s in %u (row 0 list %u): A a run at a time %.1f us, B %s "
                  "%.1f us (%.2fx) a layer, %s\n",
                  sh.name, base, tag.c_str(), MA, count0, median(t[0]), vb.c_str(), median(t[1]),
                  median(t[0]) / median(t[1]), same ? "bitwise" : "DIFFERS");
      bad += !same;
    }
  if (!ran) std::printf("bench-select-runs (%s): no build\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-ple-rows ----------------------------------------------------------------------------------------------
// The several-request verify's PLE key||value projection (gemv_bf16 at the set's PLE widths) at each run layout: arm A
// a launch a run at its rows (what the lists ran), arm B one launch at the list's rows (16, or 8 for two at 4) over the
// same rows. Every run's output rows bitwise across the arms, then lists of 10 launches' worth over two weight
// copies, 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median round in us a step.
int bench_ple_rows(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 10, NR = 20, ROUNDS = 3, COPIES = 2;
  const uint32_t K = sh.ple_e(), N = sh.ple_kv_n();
  const kernels::GemvBf16Tiling tl = kernels::gemv_bf16_tiling(N);
  std::vector<std::pair<uint32_t, std::vector<uint32_t>>> layouts = {
      {16, {4, 4}}, {16, {4, 4, 4}}, {16, {4, 4, 4, 4}}, {16, {8, 8}}, {16, {8, 4, 4}}, {8, {4, 4}}};
  std::vector<l0::Mem> w;
  for (uint32_t i = 0; i < COPIES; ++i) w.push_back(d.upload(random_bf16(size_t(K) * N, -0.05f, 0.05f, 3100 + i)));
  l0::Mem x = d.upload(random_bf16(size_t(16) * K, -1.f, 1.f, 3099));
  std::map<std::string, std::unique_ptr<l0::Module>> mods;
  const auto mod = [&](const std::string& v) -> l0::Module& {
    auto& m = mods[v];
    if (!m) m = std::make_unique<l0::Module>(d.ctx, kernels::path(v));
    return *m;
  };
  int bad = 0, ran = 0;
  for (const auto& [MA, lay] : layouts) {
    bool have = built(qk::bf16_m_variant(MA, K, N));
    for (const uint32_t n : lay) have = have && built(qk::bf16_m_variant(n, K, N));
    if (!have) continue;
    ++ran;
    const uint32_t Z = uint32_t(lay.size());
    std::vector<uint32_t> r0(Z, 0);
    for (uint32_t z = 1; z < Z; ++z) r0[z] = r0[z - 1] + lay[z - 1];
    const uint32_t rows = r0[Z - 1] + lay[Z - 1];
    l0::Mem out[2] = {d.zeros(size_t(16) * N * 4), d.zeros(size_t(16) * N * 4)};
    std::vector<std::unique_ptr<l0::Kernel>> keep;
    // arm a's launches of copy c on `cl`
    const auto record = [&](uint32_t a, uint32_t c, l0::CmdList& cl) {
      const auto one = [&](uint32_t M, const void* xp, void* op) {
        keep.push_back(std::make_unique<l0::Kernel>(mod(qk::bf16_m_variant(M, K, N)).kernel("gemv_bf16")));
        l0::Kernel& k = *keep.back();
        k.group_size(tl.cols * tl.ksplit);
        k.arg_ptr(0, w[c].ptr());
        k.arg_ptr(1, xp);
        k.arg_ptr(2, op);
        if (M == 16)
          cl.launch(k, M / qk::bf16_rowg_rows(N), N / tl.cols, 1);
        else
          cl.launch(k, N / tl.cols, 1, 1);
      };
      if (a == 1) return one(MA, x.ptr(), out[1].ptr());
      for (uint32_t z = 0; z < Z; ++z)
        one(lay[z], static_cast<const uint16_t*>(x.ptr()) + size_t(r0[z]) * K,
            static_cast<float*>(out[0].ptr()) + size_t(r0[z]) * N);
    };
    std::vector<l0::CmdList> cls;
    for (uint32_t a = 0; a < 2; ++a) {
      l0::CmdList once = l0::CmdList::regular(d.ctx);
      record(a, 0, once);
      once.close();
      d.q.execute(once, &d.f);
      d.f.wait();
      cls.push_back(l0::CmdList::regular(d.ctx));
      for (uint32_t l = 0; l < L; ++l) record(a, l % COPIES, cls[a]);
      cls[a].close();
    }
    const bool same = d.read<uint8_t>(out[0], size_t(rows) * N * 4) == d.read<uint8_t>(out[1], size_t(rows) * N * 4);
    const auto replay = [&](l0::CmdList& cl) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(cl, &d.f);
      d.f.wait();
      return seconds_since(t0);
    };
    for (int i = 0; i < 3; ++i)
      for (l0::CmdList& cl : cls) replay(cl);
    std::vector<double> t[2];
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sum[2] = {0, 0};
      for (uint32_t i = 0; i < NR; ++i)
        for (uint32_t a = 0; a < 2; ++a) sum[a] += replay(cls[a]);
      for (uint32_t a = 0; a < 2; ++a) t[a].push_back(sum[a] / (NR * L) * 1e6);
    }
    std::string tag;
    for (uint32_t z = 0; z < Z; ++z) tag += (z ? "+" : "") + std::to_string(lay[z]);
    std::printf("bench-ple-rows (%s): K %u N %u, runs %s in %u: A a launch a run %.1f us, B %s %.1f us (%.2fx), %s\n",
                sh.name, K, N, tag.c_str(), MA, median(t[0]), qk::bf16_m_variant(MA, K, N).c_str(), median(t[1]),
                median(t[0]) / median(t[1]), same ? "bitwise" : "DIFFERS");
    bad += !same;
  }
  if (!ran) std::printf("bench-ple-rows (%s): no build\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-head-rows ---------------------------------------------------------------------------------------------
// The several-request verify's MTP head pass, its bf16 GEMVs at runs of 4 rows (2, 3, 4 runs in the 16-row list): arm A
// each run's pass on its own as the lists ran it (fc_embedding, the head's q||gate||k||v and the indexer at 4 rows,
// fc_hidden a launch a row over its 4 streams), arm B one pass over the list's 16 rows (the ROWG builds; fc_hidden a
// launch over 4 rows' streams). Every run's output rows bitwise across the arms, then lists of 4 passes' worth over two
// weight copies, 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median round in us a pass.
int bench_head_rows(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 4, NR = 20, ROUNDS = 3, COPIES = 2, RUN = 4, ROWS = 16;
  const uint32_t K = sh.hidden, S = sh.hc;
  // the four GEMVs: fc_embedding, fc_hidden (its rows a row's streams), q||gate||k||v, the indexer
  const uint32_t Ns[4] = {sh.hidden, sh.hidden, sh.qkvg_n(), sh.idx_n()};
  for (const uint32_t N : Ns)
    if (!built(qk::bf16_m_variant(RUN, K, N)) || !built(qk::bf16_m_variant(ROWS, K, N))) {
      std::printf("bench-head-rows (%s): no build\n", sh.name);
      return 1;
    }
  std::vector<l0::Mem> w[4];
  for (uint32_t g = 0; g < 4; ++g)
    for (uint32_t i = 0; i < COPIES; ++i)
      w[g].push_back(d.upload(random_bf16(size_t(K) * Ns[g], -0.05f, 0.05f, 3200 + 10 * g + i)));
  l0::Mem x = d.upload(random_bf16(size_t(ROWS) * S * K, -1.f, 1.f, 3199));   // fc_hidden's 64 stream rows
  std::map<std::string, std::unique_ptr<l0::Module>> mods;
  const auto mod = [&](const std::string& v) -> l0::Module& {
    auto& m = mods[v];
    if (!m) m = std::make_unique<l0::Module>(d.ctx, kernels::path(v));
    return *m;
  };
  int bad = 0;
  for (const uint32_t Z : {2u, 3u, 4u}) {
    const uint32_t rows = Z * RUN;
    std::vector<l0::Mem> out[2];   // per arm and GEMV: [rows (fc_hidden: rows x streams)][N] fp32
    for (uint32_t a = 0; a < 2; ++a)
      for (uint32_t g = 0; g < 4; ++g) out[a].push_back(d.zeros(size_t(ROWS) * (g == 1 ? S : 1) * Ns[g] * 4));
    std::vector<std::unique_ptr<l0::Kernel>> keep;
    const auto one = [&](l0::CmdList& cl, uint32_t g, uint32_t c, uint32_t M, size_t row, l0::Mem& o) {
      const uint32_t N = Ns[g];
      const kernels::GemvBf16Tiling tl = kernels::gemv_bf16_tiling(N);
      keep.push_back(std::make_unique<l0::Kernel>(mod(qk::bf16_m_variant(M, K, N)).kernel("gemv_bf16")));
      l0::Kernel& k = *keep.back();
      k.group_size(tl.cols * tl.ksplit);
      k.arg_ptr(0, w[g][c].ptr());
      k.arg_ptr(1, static_cast<const uint16_t*>(x.ptr()) + row * K);
      k.arg_ptr(2, static_cast<float*>(o.ptr()) + row * N);
      if (M == ROWS)
        cl.launch(k, M / qk::bf16_rowg_rows(N), N / tl.cols, 1);
      else
        cl.launch(k, N / tl.cols, 1, 1);
    };
    // arm a's pass over weight copy c on `cl`
    const auto record = [&](uint32_t a, uint32_t c, l0::CmdList& cl) {
      if (a == 1) {
        for (const uint32_t g : {0u, 2u, 3u}) one(cl, g, c, ROWS, 0, out[1][g]);
        for (uint32_t r = 0; r < rows; r += RUN) one(cl, 1, c, ROWS, size_t(r) * S, out[1][1]);   // 4 rows' streams
        return;
      }
      for (uint32_t z = 0; z < Z; ++z) {
        for (const uint32_t g : {0u, 2u, 3u}) one(cl, g, c, RUN, size_t(z) * RUN, out[0][g]);
        for (uint32_t r = z * RUN; r < (z + 1) * RUN; ++r) one(cl, 1, c, S, size_t(r) * S, out[0][1]);   // a row's
      }
    };
    std::vector<l0::CmdList> cls;
    for (uint32_t a = 0; a < 2; ++a) {
      l0::CmdList once = l0::CmdList::regular(d.ctx);
      record(a, 0, once);
      once.close();
      d.q.execute(once, &d.f);
      d.f.wait();
      cls.push_back(l0::CmdList::regular(d.ctx));
      for (uint32_t l = 0; l < L; ++l) record(a, l % COPIES, cls[a]);
      cls[a].close();
    }
    bool same = true;
    for (uint32_t g = 0; g < 4; ++g) {
      const size_t n = size_t(rows) * (g == 1 ? S : 1) * Ns[g] * 4;
      same = same && d.read<uint8_t>(out[0][g], n) == d.read<uint8_t>(out[1][g], n);
    }
    const auto replay = [&](l0::CmdList& cl) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(cl, &d.f);
      d.f.wait();
      return seconds_since(t0);
    };
    for (int i = 0; i < 3; ++i)
      for (l0::CmdList& cl : cls) replay(cl);
    std::vector<double> t[2];
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sum[2] = {0, 0};
      for (uint32_t i = 0; i < NR; ++i)
        for (uint32_t a = 0; a < 2; ++a) sum[a] += replay(cls[a]);
      for (uint32_t a = 0; a < 2; ++a) t[a].push_back(sum[a] / (NR * L) * 1e6);
    }
    std::printf("bench-head-rows (%s): K %u, N %u / %u / %u, %u runs of 4 in 16: A a pass a run %.1f us, B one pass "
                "over the 16 rows %.1f us (%.2fx), %s\n",
                sh.name, K, sh.hidden, sh.qkvg_n(), sh.idx_n(), Z, median(t[0]), median(t[1]),
                median(t[0]) / median(t[1]), same ? "bitwise" : "DIFFERS");
    bad += !same;
  }
  return bad ? 1 : 0;
}

// ---- --bench-gdn-cols ----------------------------------------------------------------------------------------------
// The verify lists' DEFERRED GDN step at 4 / 8 / 16 rows (the set's heads, and the tp card's half): the band-tree build
// (_BAND, grid (heads, 4)) against the lists' (a work-item a state column, grid (heads,
// kGdnDeferChunks)). Both arms start from the same Control (pos 200, M rows), conv ring, state and pending rows, primed
// by one step that left M rows, then replay 4 (every launch replays them from parity 1): gdn_o, state, ring and pending
// rows bitwise after the priming step and after one replaying launch, then lists of 30 layers' launches (one state a
// layer), 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the median round in us a layer.
int bench_gdn_cols(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 30, NR = 20, ROUNDS = 3, REP = 4;
  int bad = 0, ran = 0;
  for (const uint32_t div : {1u, 2u})
    for (const uint32_t M : {4u, 8u, 16u}) {
      const uint32_t KH = sh.gdn_k_heads / div, VH = sh.gdn_v_heads / div, CONV = (2 * KH + VH) * qk::kGdnHd,
                     QN = CONV + VH * qk::kGdnHd, ON = VH * qk::kGdnHd;
      const std::string vb = "gdn_step_defer_M" + std::to_string(M) + kernels::gdn_suffix(KH, VH) + "_G1",
                        va = vb + "_BAND";
      if (!built(va) || !built(vb)) continue;
      ++ran;
      const size_t ring_b = size_t(32) * CONV * 2, state_b = size_t(VH) * qk::kGdnHd * qk::kGdnHd * 4,
                   pend_b = 2 * kernels::gdn_pend_layer_bytes(KH, VH), small_b = size_t(1) << 22;
      const std::vector<float> part = random_f32(size_t(M) * QN, -1.f, 1.f, 980 + M),
                               ab = random_f32(size_t(M) * qk::kAbN, -1.f, 1.f, 981 + M),
                               small = random_f32(small_b / 4, -0.3f, -0.01f, 982);
      const std::vector<uint16_t> ring0 = random_bf16(ring_b / 2, -1.f, 1.f, 983);
      const std::vector<float> state0 = random_f32(state_b / 4, -0.05f, 0.05f, 984);
      l0::Mem pb = d.upload(part), abb = d.upload(ab), smb = d.upload(small);
      struct Arm {
        std::unique_ptr<Ctl> ctl;
        l0::Mem ring, pend, o;
        std::vector<l0::Mem> state;
      };
      const auto make = [&]() {
        Arm a{std::make_unique<Ctl>(d.ctx), d.upload(ring0), d.zeros(pend_b), d.zeros(size_t(M) * ON * 4), {}};
        a.ctl->at(200, M);
        for (uint32_t l = 0; l < L; ++l) a.state.push_back(d.upload(state0));
        return a;
      };
      const auto kern = [&](l0::Module& mod, Arm& a, uint32_t l) {
        l0::Kernel k = mod.kernel("gdn_step");
        k.group_size(256);
        k.arg_ptr(0, a.ctl->m.ptr());
        k.arg_ptr(1, pb.ptr());
        k.arg_ptr(2, abb.ptr());
        k.arg_ptr(3, smb.ptr());
        k.arg_ptr(4, a.ring.ptr());
        k.arg_ptr(5, a.state[l].ptr());
        k.arg_ptr(6, a.o.ptr());
        k.arg_ptr(7, a.pend.ptr());
        return k;
      };
      l0::Module ma(d.ctx, kernels::path(va)), mb(d.ctx, kernels::path(vb));
      constexpr uint32_t CA = 4, CB = qk::kGdnDeferChunks;
      Arm A = make(), B = make();
      const auto same_all = [&]() {
        return d.read<uint8_t>(A.o, size_t(M) * ON * 4) == d.read<uint8_t>(B.o, size_t(M) * ON * 4) &&
               d.read<uint8_t>(A.state[0], state_b) == d.read<uint8_t>(B.state[0], state_b) &&
               d.read<uint8_t>(A.ring, ring_b) == d.read<uint8_t>(B.ring, ring_b) &&
               d.read<uint8_t>(A.pend, pend_b) == d.read<uint8_t>(B.pend, pend_b);
      };
      {   // prime: no replay, M rows to parity 1
        l0::Kernel ka = kern(ma, A, 0), kb = kern(mb, B, 0);
        d.run(ka, VH, CA), d.run(kb, VH, CB);
      }
      bool same = same_all();
      A.ctl->c->gdn_pend = B.ctl->c->gdn_pend = REP | (1u << 8);
      {
        l0::Kernel ka = kern(ma, A, 0), kb = kern(mb, B, 0);
        d.run(ka, VH, CA), d.run(kb, VH, CB);
      }
      same = same && same_all();
      l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
      std::vector<l0::Kernel> ka, kb;
      for (uint32_t l = 0; l < L; ++l) ka.push_back(kern(ma, A, l)), kb.push_back(kern(mb, B, l));
      for (l0::Kernel& k : ka) la.launch(k, VH, CA, 1);
      for (l0::Kernel& k : kb) lb.launch(k, VH, CB, 1);
      la.close();
      lb.close();
      const auto replay = [&](l0::CmdList& l) {
        const auto t0 = std::chrono::steady_clock::now();
        d.q.execute(l, &d.f);
        d.f.wait();
        return seconds_since(t0);
      };
      for (int i = 0; i < 3; ++i) replay(la), replay(lb);
      std::vector<double> ta, tb;
      for (uint32_t round = 0; round < ROUNDS; ++round) {
        double sa = 0, sb = 0;
        for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
        ta.push_back(sa / (NR * L) * 1e6);
        tb.push_back(sb / (NR * L) * 1e6);
      }
      std::printf("bench-gdn-cols (%s): %u rows (%u replayed), %u / %u heads: _BAND %.1f us, %s %.1f us a layer (%.2fx), %s\n",
                  sh.name, M, REP, KH, VH, median(ta), vb.c_str(), median(tb), median(ta) / median(tb),
                  same ? "bitwise" : "DIFFERS");
      bad += same ? 0 : 1;
    }
  if (!ran) std::printf("bench-gdn-cols (%s): no _BAND twin built\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-gdn-row1 ----------------------------------------------------------------------------------------------
// The plain list's one-row GDN step (gdn_step_M1, the set's heads and the tp card's half) as the lists bind it (the
// state read ahead, sub-group norms, register trees: gdn_step.cl GDN_ROW1) against the _T0 build ( grid (heads,
// 4) both): gdn_o, state and ring bitwise after one launch from the same Control (pos 200), ring and state, then lists
// of 30 layers' launches (a state a layer), A / B as ab_us.
int bench_gdn_row1(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 30;
  int bad = 0, ran = 0;
  for (const uint32_t div : {1u, 2u}) {
    const uint32_t KH = sh.gdn_k_heads / div, VH = sh.gdn_v_heads / div, CONV = (2 * KH + VH) * qk::kGdnHd,
                   QN = CONV + VH * qk::kGdnHd, ON = VH * qk::kGdnHd;
    const std::string vb = kernels::gdn_step_variant(1, KH, VH), va = vb + "_T0";
    if (!built(va) || !built(vb)) continue;
    ++ran;
    const size_t ring_b = size_t(32) * CONV * 2, state_b = size_t(VH) * qk::kGdnHd * qk::kGdnHd * 4;
    l0::Mem pb = d.upload(random_f32(QN, -1.f, 1.f, 1301)), abb = d.upload(random_f32(qk::kAbN, -1.f, 1.f, 1302)),
            smb = d.upload(random_f32(size_t(1) << 20, -0.3f, -0.01f, 1303));
    const std::vector<uint16_t> ring0 = random_bf16(ring_b / 2, -1.f, 1.f, 1304);
    const std::vector<float> state0 = random_f32(state_b / 4, -0.05f, 0.05f, 1305);
    struct Arm {
      std::unique_ptr<Ctl> ctl;
      l0::Mem ring, o;
      std::vector<l0::Mem> state;
    };
    const auto make = [&]() {
      Arm a{std::make_unique<Ctl>(d.ctx), d.upload(ring0), d.zeros(size_t(ON) * 4), {}};
      a.ctl->at(200, 1);
      for (uint32_t l = 0; l < L; ++l) a.state.push_back(d.upload(state0));
      return a;
    };
    const auto kern = [&](l0::Module& mod, Arm& a, uint32_t l) {
      return bind(mod, "gdn_step", 256, {a.ctl->m, pb, abb, smb, a.ring, a.state[l], a.o});
    };
    l0::Module ma(d.ctx, kernels::path(va)), mb(d.ctx, kernels::path(vb));
    Arm A = make(), B = make();
    {
      l0::Kernel ka = kern(ma, A, 0), kb = kern(mb, B, 0);
      d.run(ka, VH, 4), d.run(kb, VH, 4);
    }
    const bool same = d.read<uint8_t>(A.o, size_t(ON) * 4) == d.read<uint8_t>(B.o, size_t(ON) * 4) &&
                      d.read<uint8_t>(A.state[0], state_b) == d.read<uint8_t>(B.state[0], state_b) &&
                      d.read<uint8_t>(A.ring, ring_b) == d.read<uint8_t>(B.ring, ring_b);
    bad += !same;
    l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
    std::vector<l0::Kernel> ka, kb;
    for (uint32_t l = 0; l < L; ++l) ka.push_back(kern(ma, A, l)), kb.push_back(kern(mb, B, l));
    for (l0::Kernel& k : ka) la.launch(k, VH, 4, 1);
    for (l0::Kernel& k : kb) lb.launch(k, VH, 4, 1);
    la.close();
    lb.close();
    const auto [ta, tb] = ab_us(d, la, lb, L);
    std::printf("bench-gdn-row1 (%s): %u / %u heads: %s %.2f us, %s %.2f us a layer (%.2fx), %s\n", sh.name, KH, VH,
                va.c_str(), ta, vb.c_str(), tb, ta / tb, same ? "bitwise" : "DIFFERS");
  }
  if (!ran) std::printf("bench-gdn-row1 (%s): no _T0 twin built\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-ab-rows -----------------------------------------------------------------------------------------------
// a||b (gemv_bf16 K hidden, N kAbN) at 1, 4, 6, 8 rows as the one-card lists bind it (kernels::qwen4exp::ab_m_variant:
// the a and b columns' tiles alone, the even rows from 4 as row groups) against the M-row build over the whole padded
// row: the 2 x v-heads columns gdn_step reads bitwise for every row, then lists of 30 launches over
// 64 weight copies, A / B as ab_us.
int bench_ab_rows(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 30, COPIES = 64, N = qk::kAbN;
  const uint32_t K = sh.hidden, AB = 2 * sh.gdn_v_heads, TILES = (AB + 15) / 16;
  std::vector<l0::Mem> w;
  for (uint32_t i = 0; i < COPIES; ++i) w.push_back(d.upload(random_bf16(size_t(K) * N, -0.05f, 0.05f, 1400 + i)));
  int bad = 0, ran = 0;
  for (const uint32_t M : {1u, 4u, 6u, 8u}) {
    const std::string va = qk::bf16_m_variant(M, K, N), vb = qk::ab_m_variant(M, sh);
    const bool rg = qk::ab_rowg(M);
    if (!built(va) || !built(vb)) continue;
    ++ran;
    const uint32_t G = rg ? qk::bf16_rowg_rows(N) : M;
    l0::Mem x = d.upload(random_bf16(size_t(M) * K, -1.f, 1.f, 1399 + M)), oa = d.zeros(size_t(M) * N * 4),
            ob = d.zeros(size_t(M) * N * 4);
    l0::Module ma(d.ctx, kernels::path(va)), mb(d.ctx, kernels::path(vb));
    std::vector<l0::Kernel> ka, kb;
    for (uint32_t l = 0; l < L; ++l) {
      ka.push_back(bind(ma, "gemv_bf16", 256, {w[l % COPIES], x, oa}));
      kb.push_back(bind(mb, "gemv_bf16", 256, {w[l % COPIES], x, ob}));
    }
    d.run(ka[0], N / 16);
    if (rg) d.run(kb[0], M / G, TILES);
    else d.run(kb[0], TILES);
    const std::vector<float> ra = d.read<float>(oa, size_t(M) * N), rb = d.read<float>(ob, size_t(M) * N);
    bool same = true;
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < AB; ++n) same = same && std::memcmp(&ra[m * N + n], &rb[m * N + n], 4) == 0;
    bad += !same;
    l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
    for (l0::Kernel& k : ka) la.launch(k, N / 16, 1, 1);
    for (l0::Kernel& k : kb) lb.launch(k, rg ? M / G : TILES, rg ? TILES : 1, 1);
    la.close();
    lb.close();
    const auto [ta, tb] = ab_us(d, la, lb, L);
    std::printf("bench-ab-rows (%s): M %u: %s %u work-groups %.2f us, %s %u work-groups %.2f us a launch (%.2fx), %s\n",
                sh.name, M, va.c_str(), N / 16, ta, vb.c_str(), rg ? M / G * TILES : TILES, tb, ta / tb,
                same ? "bitwise" : "DIFFERS");
  }
  if (!ran) std::printf("bench-ab-rows (%s): no build\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-bf16-xreg ---------------------------------------------------------------------------------------------
// The {16, 16} bf16 GEMV (a||b at 128 columns, the router + shared gate at experts + 16) at 1 and 8 rows (q4m's
// hidden 2048) against its scalar step loop (_X0: BF16_XREG 0, gemv_bf16.cl): outputs bitwise, then lists of 30 launches
// over 64 weight copies (cold, as a step's layers), 3 warm-up replays, 3 rounds of 20 replays A / B interleaved; the
// median round in us a launch.
int bench_bf16_xreg(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t L = 30, NR = 20, ROUNDS = 3, COPIES = 64;
  const uint32_t K = sh.hidden;
  int bad = 0, ran = 0;
  for (const uint32_t N : {128u, sh.experts + 16})
    for (const uint32_t M : {1u, 8u}) {
      const std::string vb = "gemv_bf16_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
                             "_C16_S16",
                        va = vb + "_X0";
      if (!built(va) || !built(vb)) continue;
      ++ran;
      std::vector<l0::Mem> w;
      for (uint32_t i = 0; i < COPIES; ++i) w.push_back(d.upload(random_bf16(size_t(K) * N, -0.05f, 0.05f, 700 + i)));
      l0::Mem x = d.upload(random_bf16(size_t(M) * K, -1.f, 1.f, 699));
      l0::Mem ob = d.zeros(size_t(M) * N * 4), oa = d.zeros(size_t(M) * N * 4);
      l0::Module ma(d.ctx, kernels::path(va)), mb(d.ctx, kernels::path(vb));
      std::vector<l0::Kernel> ka, kb;
      for (uint32_t l = 0; l < L; ++l) {
        ka.push_back(bind(ma, "gemv_bf16", 256, {w[l % COPIES], x, oa}));
        kb.push_back(bind(mb, "gemv_bf16", 256, {w[l % COPIES], x, ob}));
      }
      d.run(ka[0], N / 16), d.run(kb[0], N / 16);
      const bool same = d.read<uint8_t>(oa, size_t(M) * N * 4) == d.read<uint8_t>(ob, size_t(M) * N * 4);
      l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
      for (l0::Kernel& k : ka) la.launch(k, N / 16, 1, 1);
      for (l0::Kernel& k : kb) lb.launch(k, N / 16, 1, 1);
      la.close();
      lb.close();
      const auto replay = [&](l0::CmdList& l) {
        const auto t0 = std::chrono::steady_clock::now();
        d.q.execute(l, &d.f);
        d.f.wait();
        return seconds_since(t0);
      };
      for (int i = 0; i < 3; ++i) replay(la), replay(lb);
      std::vector<double> ta, tb;
      for (uint32_t round = 0; round < ROUNDS; ++round) {
        double sa = 0, sb = 0;
        for (uint32_t i = 0; i < NR; ++i) sa += replay(la), sb += replay(lb);
        ta.push_back(sa / (NR * L) * 1e6);
        tb.push_back(sb / (NR * L) * 1e6);
      }
      std::printf("bench-bf16-xreg (%s): %s %.2f us, %s %.2f us a launch (%.2fx), %s\n", sh.name, va.c_str(),
                  median(ta), vb.c_str(), median(tb), median(ta) / median(tb), same ? "bitwise" : "DIFFERS");
      bad += same ? 0 : 1;
    }
  if (!ran) std::printf("bench-bf16-xreg (%s): no _X0 twin built\n", sh.name);
  return bad || !ran ? 1 : 0;
}

// ---- --bench-hc-norm -----------------------------------------------------------------------------------------------
// The prompt pass's q4_hc_combine_norm at 4096 rows (the set's widths): the lists' binary (HC_SG, two sub-groups a row)
// against its 256-lane twin (_W256, HC_SG 0) - H and xn bitwise over the whole chunk from the same inputs, then lists
// of R launches each, 3 warm-up replays, 3 rounds of NR replays A / B interleaved; the median round in us a launch and
// the traffic it moves (H read and written, the source, xn) in GB/s.
int bench_hc_norm(Dev& d, const qk::Q4Shapes& sh) {
  const uint32_t C = 4096, R = 20, NR = 5, ROUNDS = 3, HCN = sh.hc_n(), D = sh.hidden;
  Ctl ctl(d.ctx);
  ctl.at(7, C);
  const std::vector<uint16_t> H0 = random_bf16(size_t(C) * HCN, -2.f, 2.f, 950);
  const std::vector<float> w = bf16_vals(HCN, 0.5f, 1.5f, 951);
  std::vector<float> inj(size_t(C) * 4);
  for (size_t i = 0; i < inj.size(); ++i) inj[i] = rf(0.5f + 0.125f * float(i % 13));
  const std::vector<float> slices = random_f32(size_t(2) * C * D, -0.5f, 0.5f, 952);
  const std::vector<uint16_t> ybf = random_bf16(size_t(2) * C * D, -1.f, 1.f, 953);
  l0::Mem ib = d.upload(inj), wb = d.upload(w), sl = d.upload(slices), yb = d.upload(ybf);
  std::printf("bench-hc-norm (%s): M %u, %u launches a list, 3 warm-up replays, %u rounds of %u replays interleaved A / B; "
              "the median round\n", sh.name, C, R, ROUNDS, NR);
  struct V {
    qk::HcSrc src;
    uint32_t S;
    bool norm;
  };
  for (const V v : {V{qk::HcSrc::Slices, 1, true}, V{qk::HcSrc::Y, 0, true}, V{qk::HcSrc::Embed, 0, true},
                    V{qk::HcSrc::None, 0, true}, V{qk::HcSrc::Y, 0, false}, V{qk::HcSrc::Slices, 2, true},
                    V{qk::HcSrc::Halves, 2, true}}) {
    const std::string vb = qk::hc_combine_norm_variant(C, v.src, v.S, v.norm, sh), va = vb + "_W256";
    if (!built(va) || !built(vb)) continue;
    l0::Module ma(d.ctx, kernels::path(va)), mb(d.ctx, kernels::path(vb));
    const l0::Mem& src = v.src == qk::HcSrc::Slices ? sl : yb;
    l0::Mem ha = d.upload(H0), hb = d.upload(H0), xa = d.zeros(size_t(C) * HCN * 2), xb = d.zeros(size_t(C) * HCN * 2);
    l0::Kernel ka = bind(ma, "q4_hc_combine_norm", qk::kHcWg, {ctl.m, ha, src, ib, wb, xa});
    l0::Kernel kb = bind(mb, "q4_hc_combine_norm", qk::kPfHcWg, {ctl.m, hb, src, ib, wb, xb});
    d.run(ka, sh.hc, C);
    d.run(kb, sh.hc, C);
    Diff dh, dx;
    dh.all(d.read<uint16_t>(hb, size_t(C) * HCN), d.read<uint16_t>(ha, size_t(C) * HCN));
    dx.all(d.read<uint16_t>(xb, size_t(C) * HCN), d.read<uint16_t>(xa, size_t(C) * HCN));
    report(vb + " H against " + va, dh);
    report(vb + " xn against " + va, dx);
    l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
    for (uint32_t r = 0; r < R; ++r) {
      la.launch(ka, sh.hc, C, 1);
      lb.launch(kb, sh.hc, C, 1);
    }
    la.close();
    lb.close();
    const auto replay = [&](l0::CmdList& l) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(l, &d.f);
      d.f.wait();
      return seconds_since(t0);
    };
    for (int i = 0; i < 3; ++i) {
      replay(la);
      replay(lb);
    }
    std::vector<double> ta, tb;
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sa = 0, sb = 0;
      for (uint32_t i = 0; i < NR; ++i) {
        sa += replay(la);
        sb += replay(lb);
      }
      ta.push_back(sa / (NR * R) * 1e6);
      tb.push_back(sb / (NR * R) * 1e6);
    }
    const size_t src_b = v.src == qk::HcSrc::None ? 0
                         : v.src == qk::HcSrc::Slices ? size_t(v.S) * D * 4
                         : v.src == qk::HcSrc::Halves ? size_t(v.S) * D * 2 : size_t(D) * 2;
    const double bytes = double(C) * (size_t(HCN) * 2 * ((v.src != qk::HcSrc::Embed) + (v.src != qk::HcSrc::None) + v.norm) + src_b);
    std::printf("bench-hc-norm: %s %.1f us (%.0f GB/s), %s %.1f us (%.0f GB/s) a launch (%.3fx; rounds %.1f / %.1f / %.1f vs "
                "%.1f / %.1f / %.1f)\n",
                va.c_str(), median(ta), bytes / median(ta) * 1e-3, vb.c_str(), median(tb), bytes / median(tb) * 1e-3,
                median(ta) / median(tb), ta[0], ta[1], ta[2], tb[0], tb[1], tb[2]);
  }
  return failures ? 1 : 0;
}

void hc_moe_fold_test(Dev& d, const qk::Q4Shapes& sh) {
  constexpr uint32_t C = 29;
  const uint32_t D = sh.hidden, K = sh.top_k;
  Ctl ctl(d.ctx);
  ctl.at(7, C);
  std::vector<uint32_t> route(size_t(C) * 32), rows(size_t(C) * K);
  const auto weights = random_f32(size_t(C) * (K + 1), 0.02f, 0.30f, 958);
  for (uint32_t t = 0; t < C; ++t) {
    for (uint32_t k = 0; k < K; ++k) {
      rows[t * K + k] = ((t + 7 * k) % C) * K + k;
      route[t * 32 + 16 + k] = qr::as_u32(weights[t * (K + 1) + k]);
    }
    route[t * 32 + 26] = qr::as_u32(weights[t * (K + 1) + K]);
  }
  l0::Mem rt = d.upload(route), hdr = d.upload(std::vector<uint32_t>{0, C * K}), pr = d.upload(rows);
  l0::Mem down = d.upload(random_bf16(size_t(C) * (K + 1) * D, -1.f, 1.f, 959));
  const auto H = random_bf16(size_t(C) * sh.hc_n(), -2.f, 2.f, 950);
  l0::Mem y = d.zeros(size_t(C) * D * 2);
  l0::Mem w = d.upload(bf16_vals(sh.hc_n(), 0.5f, 1.5f, 952)), inj = d.upload(bf16_vals(C * 4, 0.1f, 1.2f, 953));
  l0::Module mm(d.ctx, kernels::path(qk::pf_moe_variant(sh)));
  launch(d, mm, "q4_pf_moe_combine", 64, {D / 512, C, 1}, {rt, hdr, pr, down, y, C});
  const uint32_t widest = D == qk::kFlashNext.hidden ? qk::kPfCMax : qk::kPfCWide;
  for (uint32_t width = qk::kPfC; width <= widest; width *= 2) {
    const std::string base = qk::pf_hc_combine_norm_variant(qk::HcSrc::Y, true, width, sh);
    l0::Module ma(d.ctx, kernels::path(base)), mb(d.ctx, kernels::path(base + "_MOE"));
    l0::Mem ha = d.upload(H), hb = d.upload(H), xa = d.zeros(H.size() * 2), xb = d.zeros(H.size() * 2);
    launch(d, ma, "q4_hc_combine_norm", 32, {4, C, 1}, {ctl.m, ha, y, inj, w, xa});
    launch(d, mb, "q4_hc_combine_norm", 128, {1, C, 1}, {ctl.m, hb, down, inj, w, xb, rt, hdr, pr});
    Diff h, x;
    h.all(d.read<uint16_t>(ha, H.size()), d.read<uint16_t>(hb, H.size()));
    x.all(d.read<uint16_t>(xa, H.size()), d.read<uint16_t>(xb, H.size()));
    report(base + " fused MoE H", h);
    report(base + " fused MoE xn", x);
  }
}

// ---- --ple-rate ----------------------------------------------------------------------------------------------------
struct PleTable {   // 16 + 16 host-USM ranges in the primary context: every device of it reads them
  std::vector<uint64_t> sizes, offs;
  std::array<uint64_t, 3> mult{};
  std::vector<std::unique_ptr<l0::Mem>> q, s;
  std::vector<uint64_t> ptrs, consts;
  size_t bytes = 0;
};
// One device's gather list: `n` launches of q4_ple_gather_M1_BF16, each with its own Control block, id ring, e and
// ids_out (n 1: the narrow mode; 16: the wide one).
struct PleRig {
  l0::Context& ctx;
  l0::Queue q;
  l0::Fence f;
  l0::CmdList imm;
  l0::Module mod;
  l0::Mem ptrs, consts;
  std::vector<std::unique_ptr<l0::Mem>> ctl, ring, e, ids;
  std::vector<l0::Kernel> ks;
  l0::CmdList list;
  std::vector<std::vector<uint32_t>> seq;   // per launch: the tokens it has been given, by position
  PleRig(l0::Context& c, const PleTable& t, uint32_t n)
      : ctx(c), q(c), f(q), imm(l0::CmdList::immediate(c)), mod(c, kernels::path(qk::ple_gather_variant(1, true))),
        ptrs(c, l0::MemKind::Device, 32 * 8), consts(c, l0::MemKind::Device, t.consts.size() * 8), list(l0::CmdList::regular(c)),
        seq(n) {
    imm.copy(ptrs.ptr(), t.ptrs.data(), 32 * 8);
    imm.copy(consts.ptr(), t.consts.data(), t.consts.size() * 8);
    ks.reserve(n);
    for (uint32_t j = 0; j < n; ++j) {
      ctl.push_back(std::make_unique<l0::Mem>(c, l0::MemKind::Shared, sizeof(runtime::Control)));
      std::memset(ctl[j]->ptr(), 0, sizeof(runtime::Control));
      ring.push_back(std::make_unique<l0::Mem>(c, l0::MemKind::Device, 16 * 4));
      e.push_back(std::make_unique<l0::Mem>(c, l0::MemKind::Device, size_t(D) * 2));
      ids.push_back(std::make_unique<l0::Mem>(c, l0::MemKind::Device, 16 * 8));
      ks.push_back(bind(mod, "q4_ple_gather", qk::kPleWg, {*ctl[j], *ring[j], ptrs, consts, *e[j], *ids[j]}));
      list.launch(ks[j], qk::kPleHeads, 1, 1);
    }
    list.close();
  }
  // Launch j's next token at position `pos`.
  void set(uint32_t j, uint32_t pos, uint32_t token) {
    runtime::Control* c = ctl[j]->as<runtime::Control>();
    c->pos = pos;
    c->n_active = 1;
    c->cur_token[0] = token;
    if (seq[j].size() <= pos) seq[j].resize(pos + 1);
    seq[j][pos] = token;
  }
  // Launch j's readback (ids and e) against the host twin over the host ranges: the mismatching values.
  size_t check(uint32_t j, uint32_t pos, const PleTable& t) {
    std::vector<uint64_t> got(16);
    std::vector<uint16_t> eg(D);
    imm.copy(got.data(), ids[j]->ptr(), 16 * 8);
    imm.copy(eg.data(), e[j]->ptr(), size_t(D) * 2);
    const loader::Q4PleHistory hh = qr::ple_history(pos, [&](uint32_t p) { return seq[j][p]; });
    const std::array<uint64_t, 16> want = loader::q4_ple_ids(hh.t0, hh.t1, hh.t2, t.mult, t.sizes, t.offs);
    size_t bad = 0;
    for (uint32_t h = 0; h < 16; ++h) {
      bad += got[h] != want[h];
      const uint64_t r = want[h] - t.offs[h];
      uint16_t row[qk::kPleDim];
      qr::ple_row(t.q[h]->as<int8_t>() + r * qk::kPleDim, f32(t.s[h]->as<uint16_t>()[r]), row);
      for (uint32_t i = 0; i < qk::kPleDim; ++i) bad += eg[h * qk::kPleDim + i] != row[i];
    }
    return bad;
  }
};

// --bench-moe (--shapes q4m): the one-row MoE block (gate||up then down, the shared expert int4) at the in-work-group K
// splits built (_UK<up>_DK<down>) against the lists' (Q4Shapes::moe_up_ks / moe_dn_ks): each against q4ref's sums at its own split,
// then lists of 40 launch pairs over 40 route rows of distinct experts (the weights come from memory, as decode's 40
// layers), 3 warm-up replays, 3 rounds of 5 replays A / B interleaved; the median round in us a pair, gate||up and down
// timed apart in lists of their own. Flash-Next's also times the int3 row (_X3 over the same codes as int3 tiles, the x
// rotation outside the timed lists; int3_moe_tests checks it). The union-read one-row binaries (_U and the expert
// tier's _TBL_U over a table of the same blocks' addresses: what q4m's one-card plain step binds) are timed, not checked
// here (their gate||up is the DPAS's sum order; qwen4exp_moe_union_test checks them); b_dir: the lists' split and the
// union-read binaries also from b_dir where a file of the variant's name is there - a probe arm on the same buffers,
// grids and routes, timed after its A, not checked.
int bench_moe(Dev& d, const qk::Q4Shapes& sh, const std::string& b_dir) {
  const uint32_t D = sh.hidden, I = sh.inter, K = sh.top_k, SL = sh.slots(), L = 40, NR = 5, ROUNDS = 3;
  const qr::Shape z = ref_shape(sh);
  const size_t gub = qr::gate_up_block_words(z), dnb = qr::down_block_words(z);
  const std::vector<uint32_t> gu = random_blocks(gub * sh.experts, 700), dn = random_blocks(dnb * sh.experts, 701);
  const std::vector<uint32_t> sgu4 = random_blocks(gub, 702), sdn4 = random_blocks(dnb, 703);
  const std::vector<uint16_t> x = random_bf16(D, -0.5f, 0.5f, 706);
  l0::Mem gb = d.upload(gu), db = d.upload(dn), xb = d.upload(x), sgu = d.upload(sgu4), sdn = d.upload(sdn4);
  // the _TBL binaries' table rows: each expert's gate||up block address, and its down block's (the down binds row + 512)
  std::vector<uint64_t> tgu(sh.experts), tdn(sh.experts);
  for (uint32_t e = 0; e < sh.experts; ++e) {
    tgu[e] = uint64_t(reinterpret_cast<uintptr_t>(gb.ptr())) + uint64_t(e) * gub * 4;
    tdn[e] = uint64_t(reinterpret_cast<uintptr_t>(db.ptr())) + uint64_t(e) * dnb * 4;
  }
  l0::Mem tgb = d.upload(tgu), tdb = d.upload(tdn);
  const bool x3 = built(qk::moe_variant(1, false, false, false, false, sh) + "_X3");
  std::vector<uint32_t> gu3, dn3;
  if (x3) {   // every expert's tiles as int3 (the int4 words' codes cut to 0 .. 7: the timing reads only the bytes)
    std::vector<uint32_t> g4 = gu, d4 = dn;
    int3_codes(g4.data(), g4.size() / 136);
    int3_codes(d4.data(), d4.size() / 136);
    gu3.assign(g4.size() / 136 * 104, 0);
    dn3.assign(d4.size() / 136 * 104, 0);
    int3_tiles(g4.data(), g4.size() / 136, gu3.data());
    int3_tiles(d4.data(), d4.size() / 136, dn3.data());
  }
  l0::Mem gb3 = d.upload(x3 ? gu3 : std::vector<uint32_t>(1)), db3 = d.upload(x3 ? dn3 : std::vector<uint32_t>(1));
  l0::Mem xrb = d.upload(x);   // the rotated x's stand-in: the same reads
  std::vector<l0::Mem> rows;
  std::vector<std::array<uint32_t, 10>> ids(L);
  for (uint32_t l = 0; l < L; ++l) {
    std::vector<uint32_t> row(qk::route::kWords, 0);
    for (uint32_t k = 0; k < K; ++k) {
      ids[l][k] = (l * 61 + k * 29) % sh.experts;
      row[qk::route::kIds + k] = ids[l][k];
      row[qk::route::kWeights + k] = qr::as_u32(rf(0.25f - 0.015625f * float(k)));
    }
    row[qk::route::kSharedGate] = qr::as_u32(rf(0.40625f));
    rows.push_back(d.upload(row));
  }
  const std::string base = qk::moe_variant(1, false, false, false, false, sh);
  std::printf("bench-moe (%s): %u launch pairs a list over %u route rows of distinct experts, the median of %u rounds of "
              "%u replays\n", sh.name, L, L, ROUNDS, NR);
  struct Ks { uint32_t up, dn; };
  // file: the binary (default the variant's own); check: against q4ref at this split; tbl: w through the table rows
  const auto time_variant = [&](const std::string& name, Ks ks, bool i3 = false, const std::string& file = "",
                                bool check = true, bool tbl = false) -> std::array<double, 2> {
    l0::Module m(d.ctx, file.empty() ? kernels::path(name) : file);
    l0::Mem hb = d.zeros(size_t(SL) * I * 2), yb = d.zeros(size_t(D) * 2);
    const uint32_t uwg = 64 * ks.up, dwg = 16 * SL * ks.dn;
    std::vector<l0::Kernel> ku, kd;
    for (uint32_t l = 0; l < L; ++l) {
      if (i3) {
        ku.push_back(bind(m, "q4_moe_gate_up", uwg, {rows[l], xb, gb3, sgu, hb, xrb}));
        kd.push_back(bind(m, "q4_moe_down", dwg, {rows[l], hb, db3, sdn, yb}));
      } else {
        ku.push_back(bind(m, "q4_moe_gate_up", uwg, {rows[l], xb, tbl ? tgb : gb, sgu, hb}));
        kd.push_back(bind(m, "q4_moe_down", dwg, {rows[l], hb, tbl ? tdb : db, sdn, yb}));
      }
    }
    if (!i3 && check) {
    // correctness on route row 0 against q4ref at this split
    launch(d, m, "q4_moe_gate_up", uwg, {qk::moe_gate_up_groups(sh), 1, 1}, {rows[0], xb, gb, sgu, hb});
    launch(d, m, "q4_moe_down", dwg, {D / 16, 1, 1}, {rows[0], hb, db, sdn, yb});
    float w[10];
    for (uint32_t k = 0; k < K; ++k) w[k] = rf(0.25f - 0.015625f * float(k));
    const std::vector<uint16_t> h_ref = qr::gate_up(ids[0].data(), x.data(), gu.data(), sgu4.data(), nullptr, ks.up, z);
    const std::vector<uint16_t> y_ref =
        qr::down(ids[0].data(), w, rf(0.40625f), h_ref, dn.data(), sdn4.data(), nullptr, ks.dn, z);
    Diff dh, dy;
    dh.all(d.read<uint16_t>(hb, size_t(SL) * I), h_ref);
    dy.all(d.read<uint16_t>(yb, D), y_ref);
    report(name + " gate_up h against q4ref at UP_KS " + std::to_string(ks.up), dh);
    report(name + " down y against q4ref at DN_KS " + std::to_string(ks.dn), dy);
    }
    l0::CmdList lu = l0::CmdList::regular(d.ctx), ld = l0::CmdList::regular(d.ctx);
    for (uint32_t l = 0; l < L; ++l) {
      lu.launch(ku[l], qk::moe_gate_up_groups(sh), 1, 1);
      ld.launch(kd[l], D / 16, 1, 1);
    }
    lu.close();
    ld.close();
    const auto replay = [&](l0::CmdList& c) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(c, &d.f);
      d.f.wait();
      return seconds_since(t0);
    };
    for (int i = 0; i < 3; ++i) replay(lu), replay(ld);
    std::vector<double> tu, td;
    for (uint32_t r = 0; r < ROUNDS; ++r) {
      double su = 0, sd = 0;
      for (uint32_t i = 0; i < NR; ++i) su += replay(lu), sd += replay(ld);
      tu.push_back(su / (NR * L) * 1e6);
      td.push_back(sd / (NR * L) * 1e6);
    }
    return {median(tu), median(td)};
  };
  const double gu_b = double(SL) * gub * 4, dn_b = double(SL) * dnb * 4;
  const auto line = [&](const std::string& name, std::array<double, 2> t) {
    std::printf("bench-moe: %-40s gate||up %6.2f us (%4.0f GB/s)  down %6.2f us (%4.0f GB/s)  pair %6.2f us\n", name.c_str(),
                t[0], gu_b / t[0] * 1e-3, t[1], dn_b / t[1] * 1e-3, t[0] + t[1]);
  };
  // variant v's binary from b_dir, timed after the A just timed, and B / A
  const auto arm_b = [&](const std::string& v, std::array<double, 2> ta, bool tbl) {
    const std::string bf = b_dir + "/" + v + ".bin";
    if (b_dir.empty() || !std::ifstream(bf).good()) return;
    const std::array<double, 2> tb = time_variant(v, {sh.moe_up_ks, sh.moe_dn_ks}, false, bf, false, tbl);
    line(v + " (B)", tb);
    std::printf("bench-moe: %-40s B / A gate||up %.3f  down %.3f  pair %.3f\n", v.c_str(), tb[0] / ta[0], tb[1] / ta[1],
                (tb[0] + tb[1]) / (ta[0] + ta[1]));
  };
  const std::array<double, 2> t0 = time_variant(base, {sh.moe_up_ks, sh.moe_dn_ks});
  line(base, t0);
  arm_b(base, t0, false);
  for (const Ks ks : {Ks{4, 2}, Ks{2, 1}, Ks{2, 2}, Ks{8, 2}, Ks{16, 2}, Ks{4, 1}, Ks{4, 4}, Ks{8, 4}, Ks{8, 1}, Ks{1, 1}, Ks{1, 2}}) {
    const std::string v = base + "_UK" + std::to_string(ks.up) + "_DK" + std::to_string(ks.dn);
    if (!built(v)) continue;
    line(v, time_variant(v, ks));
  }
  line(base + " (again)", time_variant(base, {sh.moe_up_ks, sh.moe_dn_ks}));
  // the union read's down work-group is 16 x slots at any DN_KS (moe_down_union_wg): the per-row binary's only at DN_KS 1
  for (const bool tbl : {false, true}) {
    const std::string u = qk::moe_variant(1, false, tbl, true, false, sh);
    if (!built(u) || sh.moe_dn_ks != 1) continue;
    const std::array<double, 2> ta = time_variant(u, {sh.moe_up_ks, sh.moe_dn_ks}, false, "", false, tbl);
    line(u, ta);
    arm_b(u, ta, tbl);
  }
  if (x3) {   // the int3 row: its bytes a pair (the routed slots' int3 tiles, the shared slot's int4 block)
    const std::array<double, 2> t = time_variant(base + "_X3", {sh.moe_up_ks, sh.moe_dn_ks}, true);
    const double g3 = double(K) * (gub / 136 * 104) * 4 + double(gub) * 4, d3 = double(K) * (dnb / 136 * 104) * 4 + double(dnb) * 4;
    std::printf("bench-moe: %-40s gate||up %6.2f us (%4.0f GB/s)  down %6.2f us (%4.0f GB/s)  pair %6.2f us\n",
                (base + "_X3").c_str(), t[0], g3 / t[0] * 1e-3, t[1], d3 / t[1] * 1e-3, t[0] + t[1]);
  }
  return failures ? 1 : 0;
}

// --bench-moe-rows DIR (--shapes q4m): the union-read MoE block of one card's 1..4-row lists (_U and the expert tier's
// _TBL_U over a table of the same blocks' addresses), the variant's own binary (A) against DIR/<variant>.bin (B, where
// it is there): on 40 list entries of M route rows each (distinct experts a row, every row the same experts in half of
// them), each entry's h and y bitwise A's; then a list of the 40 downs alone (each over its own A gate||up's h) and one
// of the 40 gate||ups, 3 warm-up replays each, 15 pairs A B / B A, the median us a launch. The first line times A
// against A (the identical-binary row).
int bench_moe_rows(Dev& d, const qk::Q4Shapes& sh, const std::string& b_dir) {
  const uint32_t D = sh.hidden, I = sh.inter, K = sh.top_k, SL = sh.slots(), L = 40, PAIRS = 15;
  const qr::Shape z = ref_shape(sh);
  const size_t gub = qr::gate_up_block_words(z), dnb = qr::down_block_words(z);
  const std::vector<uint32_t> gu = random_blocks(gub * sh.experts, 700), dn = random_blocks(dnb * sh.experts, 701);
  const std::vector<uint32_t> sgu4 = random_blocks(gub, 702), sdn4 = random_blocks(dnb, 703);
  l0::Mem gb = d.upload(gu), db = d.upload(dn), sgu = d.upload(sgu4), sdn = d.upload(sdn4);
  std::vector<uint64_t> tgu(sh.experts), tdn(sh.experts);
  for (uint32_t e = 0; e < sh.experts; ++e) {
    tgu[e] = uint64_t(reinterpret_cast<uintptr_t>(gb.ptr())) + uint64_t(e) * gub * 4;
    tdn[e] = uint64_t(reinterpret_cast<uintptr_t>(db.ptr())) + uint64_t(e) * dnb * 4;
  }
  l0::Mem tgb = d.upload(tgu), tdb = d.upload(tdn);
  std::printf("bench-moe-rows (%s): A the variant's own binary, B %s/<variant>.bin; %u list entries, %u pairs\n", sh.name,
              b_dir.c_str(), L, PAIRS);
  const auto ab = [&](l0::CmdList& la, l0::CmdList& lb) -> std::array<double, 2> {
    const auto replay = [&](l0::CmdList& c) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(c, &d.f);
      d.f.wait();
      return seconds_since(t0) / L * 1e6;
    };
    for (int i = 0; i < 3; ++i) replay(la), replay(lb);
    std::vector<double> ta, tb;
    for (uint32_t p = 0; p < PAIRS; ++p) {
      if (p % 2 == 0) ta.push_back(replay(la)), tb.push_back(replay(lb));
      else tb.push_back(replay(lb)), ta.push_back(replay(la));
    }
    return {median(ta), median(tb)};
  };
  for (uint32_t M = 1; M <= 4; ++M) {
    std::vector<l0::Mem> rows, xs;
    for (uint32_t l = 0; l < L; ++l) {
      std::vector<uint32_t> r(size_t(M) * qk::route::kWords, 0);
      for (uint32_t m = 0; m < M; ++m)
        for (uint32_t k = 0; k < K; ++k) {
          uint32_t* row = r.data() + size_t(m) * qk::route::kWords;
          row[qk::route::kIds + k] = (l * 61 + (l % 2 ? 0 : m * 7) + k * 29) % sh.experts;
          row[qk::route::kWeights + k] = qr::as_u32(rf(0.25f - 0.015625f * float(k + m)));
          row[qk::route::kSharedGate] = qr::as_u32(rf(0.40625f - 0.03125f * float(m)));
        }
      rows.push_back(d.upload(r));
      xs.push_back(d.upload(random_bf16(size_t(M) * D, -0.5f, 0.5f, 800 + l)));
    }
    for (const bool tbl : {false, true}) {
      const std::string v = qk::moe_variant(M, false, tbl, true, false, sh);
      const std::string fa = kernels::kernel_dir() + "/" + v + ".bin", fb = b_dir + "/" + v + ".bin";
      if (!std::ifstream(fa).good()) continue;
      const bool same = M == 1 && !tbl;   // the identical-binary row first
      for (int pass = same ? 0 : 1; pass < 2; ++pass) {
        const std::string fbb = pass == 0 ? fa : fb;
        if (!std::ifstream(fbb).good()) continue;
        l0::Module ma(d.ctx, fa), mb(d.ctx, fbb);
        const uint32_t uwg = qk::moe_gate_up_wg(sh), dwg = qk::moe_down_union_wg(sh);
        std::vector<l0::Mem> ha, hb, ya, yb;
        std::vector<l0::Kernel> ua, ub, da, dbk;
        for (uint32_t l = 0; l < L; ++l) {
          ha.push_back(d.zeros(size_t(M) * SL * I * 2));
          hb.push_back(d.zeros(size_t(M) * SL * I * 2));
          ya.push_back(d.zeros(size_t(M) * D * 2));
          yb.push_back(d.zeros(size_t(M) * D * 2));
          ua.push_back(bind(ma, "q4_moe_gate_up", uwg, {rows[l], xs[l], tbl ? tgb : gb, sgu, ha[l]}));
          ub.push_back(bind(mb, "q4_moe_gate_up", uwg, {rows[l], xs[l], tbl ? tgb : gb, sgu, hb[l]}));
          da.push_back(bind(ma, "q4_moe_down", dwg, {rows[l], ha[l], tbl ? tdb : db, sdn, ya[l]}));
          dbk.push_back(bind(mb, "q4_moe_down", dwg, {rows[l], hb[l], tbl ? tdb : db, sdn, yb[l]}));
        }
        l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
        l0::CmdList pa = l0::CmdList::regular(d.ctx), pb = l0::CmdList::regular(d.ctx);
        for (uint32_t l = 0; l < L; ++l) {
          la.launch(da[l], D / 16, M, 1);
          lb.launch(dbk[l], D / 16, M, 1);
          pa.launch(ua[l], qk::moe_gate_up_groups(sh), M, 1);
          pb.launch(ub[l], qk::moe_gate_up_groups(sh), M, 1);
        }
        for (l0::CmdList* c : {&la, &lb, &pa, &pb}) c->close();
        // the bytes: every entry's gate||up then down, A's and B's
        for (l0::CmdList* c : {&pa, &pb, &la, &lb}) {
          d.q.execute(*c, &d.f);
          d.f.wait();
        }
        std::string bad;
        for (uint32_t l = 0; l < L; ++l)
          if (d.read<uint16_t>(ha[l], size_t(M) * SL * I) != d.read<uint16_t>(hb[l], size_t(M) * SL * I) ||
              d.read<uint16_t>(ya[l], size_t(M) * D) != d.read<uint16_t>(yb[l], size_t(M) * D))
            bad += " " + std::to_string(l);
        report_bool(v + (pass == 0 ? " (A against A)" : " B") + ": every entry's h and y bitwise A's", bad.empty(),
                    bad.empty() ? "" : " - differ at entries" + bad);
        const std::array<double, 2> tg = ab(pa, pb), td = ab(la, lb);
        std::printf("bench-moe-rows: %-40s %s M %u  gate||up A %6.2f B %6.2f us (B / A %.3f)  down A %6.2f B %6.2f us "
                    "(B / A %.3f)\n",
                    v.c_str(), pass == 0 ? "A/A" : "B/A", M, tg[0], tg[1], tg[1] / tg[0], td[0], td[1], td[1] / td[0]);
      }
    }
  }
  return failures ? 1 : 0;
}

// --bench-qsa-tgt: q4m's one-row sparse attention (q4_qsa_attn + q4_qsa_reduce) at TGT 32 (the lists') against 64 /
// 128 slices, over identity lists of 512 / 1024 / 2048 positions: 40 launch pairs a list (40 layers' caches in turn),
// 3 warm-up replays, 3 rounds of 5 replays; each against T32's output (another merge order: max abs difference printed).
int bench_qsa_tgt(Dev& d) {
  const qk::Q4Shapes& sh = qk::kQwen4Moe;
  const uint32_t L = 40, NR = 5, ROUNDS = 3, QHN = sh.q_heads, KVHN = sh.kv_heads, HDN = sh.head_dim;
  const uint32_t kvn = KVHN * HDN, qn = QHN * HDN, P = 2049;
  std::vector<l0::Mem> ks, vs;
  for (uint32_t l = 0; l < L; ++l) {
    const Caches c(P, 1200 + 2 * l, kvn);
    ks.push_back(d.upload(c.k));
    vs.push_back(d.upload(c.v));
  }
  const std::vector<float> q = random_f32(qn, -2.f, 2.f, 1102), gate = random_f32(qn, -4.f, 4.f, 1103);
  l0::Mem qb = d.upload(q), gb = d.upload(gate), ob = d.zeros(size_t(qn) * 2);
  Ctl ctl(d.ctx);
  std::printf("bench-qsa-tgt (q4m): %u launch pairs a list over %u caches, the median of %u rounds of %u replays\n", L, L,
              ROUNDS, NR);
  for (uint32_t p : {512u, 1024u, 2048u}) {
    std::vector<float> none(1, 0.0f);
    const qr::Selection sel = qr::qsa_select(none.data(), p);
    l0::Mem lb = d.upload(list_row(sel));
    ctl.at(p);
    std::vector<uint16_t> o32;
    for (uint32_t T : {32u, 64u, 128u}) {
      const std::string name = "q4_qsa_attn_M1_T" + std::to_string(T) + "_Q" + std::to_string(QHN) + "KV" + std::to_string(KVHN);
      if (!built(name)) continue;
      l0::Module m(d.ctx, kernels::path(name));
      l0::Mem part = d.zeros(size_t(QHN) * T * qk::kAttnPart * 4);
      std::vector<l0::Kernel> ka;
      for (uint32_t l = 0; l < L; ++l) ka.push_back(bind(m, "q4_qsa_attn", qk::kAttnWg, {ctl.m, qb, ks[l], vs[l], lb, part}));
      l0::Kernel kr = bind(m, "q4_qsa_reduce", qk::kAttnWg, {ctl.m, part, gb, lb, ob});
      l0::CmdList cl = l0::CmdList::regular(d.ctx);
      for (uint32_t l = 0; l < L; ++l) {
        cl.launch(ka[l], KVHN, T, 1);
        cl.launch(kr, QHN, 1, 1);
      }
      cl.close();
      const auto replay = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        d.q.execute(cl, &d.f);
        d.f.wait();
        return seconds_since(t0);
      };
      for (int w = 0; w < 3; ++w) replay();
      std::vector<double> t;
      for (uint32_t r = 0; r < ROUNDS; ++r) {
        double sum = 0;
        for (uint32_t i = 0; i < NR; ++i) sum += replay();
        t.push_back(sum / (NR * L) * 1e6);
      }
      const std::vector<uint16_t> o = d.read<uint16_t>(ob, qn);
      if (T == 32) o32 = o;
      float dmax = 0;
      for (uint32_t i = 0; i < qn && !o32.empty(); ++i) dmax = std::max(dmax, std::fabs(common::bf16_to_f32(o[i]) - common::bf16_to_f32(o32[i])));
      std::printf("bench-qsa-tgt: %4u positions %-28s %6.2f us a pair (%4.0f GB/s of K / V)  max |o - T32's| %.3g\n", p,
                  name.c_str(), median(t), double(p) * kvn * 4 / median(t) * 1e-3, dmax);
    }
  }
  return failures ? 1 : 0;
}

// --bench-qsa-sync [flash-next]: the sparse attention (q4_qsa_attn + q4_qsa_reduce) as the lists bind it - every wave's
// reads at once, then the dots, the waves' softmax and the values, two barriers a slice (the int8 cache's 2..8 rows at
// one kv head: QSA_KV8_REG) - against its per-wave build (_SYNC, two barriers a wave): q4m's bf16 at 1..4, 8 and 16
// rows and int8 KV at 1 row (q4m's int8 builds are 256-register test arms: its lists bind the DPAS form), or
// Flash-Next's int8 KV at 2, 4, 8 rows at a tp card's heads (the lists' builds; one card's bind the per-wave form): the
// slices' partials and the output bitwise over random lists of 17..2052 positions out of 8192, then 20 launch pairs a list (20 layers' caches in turn), 3 warm-up
// replays, 3 rounds of 5 replays interleaved A / B, the median round in us a launch pair.
int bench_qsa_sync(Dev& d, const qk::Q4Shapes& sh) {
  const bool fn = &sh == &qk::kFlashNext;
  for (const uint32_t div : {1u, 2u}) {
    if (div == 2 && !fn) break;   // q4m's tp card binds the DPAS form over int8 KV and has no per-wave twins
    if (div == 1 && fn) continue;   // Flash-Next's one card binds the per-wave form at 2..8 int8 rows
    const uint32_t L = 20, NR = 5, ROUNDS = 3, QHN = sh.q_heads / div, KVHN = sh.kv_heads / div, HDN = sh.head_dim,
                   P = 8192;
    const uint32_t kvn = KVHN * HDN, qn = QHN * HDN;
    std::mt19937 rng(1301);
    const auto list_of = [&](uint32_t c) {   // c distinct positions of [0, P), ascending
      std::vector<uint32_t> all(P);
      for (uint32_t i = 0; i < P; ++i) all[i] = i;
      std::shuffle(all.begin(), all.end(), rng);
      std::vector<uint32_t> row(qk::kListRow, 0);
      std::sort(all.begin(), all.begin() + c);
      std::copy(all.begin(), all.begin() + c, row.begin());
      row[qk::kCountWord] = c;
      return row;
    };
    for (const bool kv8 : {false, true}) {
      if (fn && !kv8) continue;   // Flash-Next's bf16 lists have no per-wave twins
      std::vector<l0::Mem> ks, vs, kss, vss;
      for (uint32_t l = 0; l < L; ++l) {
        if (kv8) {
          std::vector<uint8_t> k(size_t(P) * kvn), v(size_t(P) * kvn);
          for (uint8_t& e : k) e = uint8_t(rng());
          for (uint8_t& e : v) e = uint8_t(rng());
          std::uniform_real_distribution<float> sd(0.002f, 0.02f);
          std::vector<uint16_t> ksc(size_t(P) * KVHN), vsc(size_t(P) * KVHN);
          for (uint16_t& e : ksc) e = common::f32_to_f16(sd(rng));
          for (uint16_t& e : vsc) e = common::f32_to_f16(sd(rng));
          ks.push_back(d.upload(k));
          vs.push_back(d.upload(v));
          kss.push_back(d.upload(ksc));
          vss.push_back(d.upload(vsc));
        } else {
          const Caches c(P, 1300 + 2 * l, kvn);
          ks.push_back(d.upload(c.k));
          vs.push_back(d.upload(c.v));
        }
      }
      for (const uint32_t M : {1u, 2u, 3u, 4u, 8u, 16u}) {
        if (kv8 && M > (fn ? 8u : 1u)) continue;   // q4m's several int8 rows and the 16-row list: the per-wave form
        if (fn && (M == 1 || M == 3)) continue;   // Flash-Next's per-wave twins: 2, 4, 8 rows
        const std::string v0 = div == 2 ? qk::tp_qsa_attn_variant(M, sh) : qk::qsa_attn_variant(M, sh);
        const std::string a = kv8 ? qk::kv8_variant(v0) : v0;
        const std::string b = a + "_SYNC";
        if (!built(a) || !built(b)) {
          std::printf("bench-qsa-sync: %s or %s not built\n", a.c_str(), b.c_str());
          ++failures;
          continue;
        }
        l0::Module ma(d.ctx, kernels::path(a)), mb(d.ctx, kernels::path(b));
        const std::vector<float> q = random_f32(size_t(M) * qn, -2.f, 2.f, 1310 + M), gate = random_f32(size_t(M) * qn, -4.f, 4.f, 1311 + M);
        l0::Mem qb = d.upload(q), gb = d.upload(gate);
        Ctl ctl(d.ctx);
        ctl.at(P, M);
        const size_t part_n = size_t(QHN) * qk::kAttnTgt * M * qk::kAttnPart;
        const auto bind_arm = [&](l0::Module& m, uint32_t l, const l0::Mem& lb, const l0::Mem& part) {
          return kv8 ? bind(m, "q4_qsa_attn", qk::kAttnWg, {ctl.m, qb, ks[l], vs[l], lb, part, kss[l], vss[l]})
                     : bind(m, "q4_qsa_attn", qk::kAttnWg, {ctl.m, qb, ks[l], vs[l], lb, part});
        };
        // the bytes: rows of 2052, 17, 512, 1000, 80, 2051, 1, 1500 positions in turn (M of them)
        {
          const uint32_t counts[8] = {2052, 17, 512, 1000, 80, 2051, 1, 1500};
          std::vector<uint32_t> lists;
          for (uint32_t r = 0; r < M; ++r) {
            const std::vector<uint32_t> row = list_of(M == 1 ? 1000 : counts[r % 8]);
            lists.insert(lists.end(), row.begin(), row.end());
          }
          for (const uint32_t c1 : {17u, 2052u}) {
            if (M == 1) {
              const std::vector<uint32_t> row = list_of(c1);
              std::copy(row.begin(), row.end(), lists.begin());
            }
            const l0::Mem lb = d.upload(lists);
            std::vector<float> pa, pb;
            std::vector<uint16_t> oa, ob;
            for (int arm = 0; arm < 2; ++arm) {
              l0::Module& m = arm ? mb : ma;
              l0::Mem part = d.zeros(part_n * 4), out = d.zeros(size_t(M) * qn * 2);
              l0::Kernel k = bind_arm(m, 3, lb, part);
              d.run(k, KVHN, qk::kAttnTgt, M);
              l0::Kernel kr = bind(m, "q4_qsa_reduce", qk::kAttnWg, {ctl.m, part, gb, lb, out});
              d.run(kr, QHN, M, 1);
              (arm ? pb : pa) = d.read<float>(part, part_n);
              (arm ? ob : oa) = d.read<uint16_t>(out, size_t(M) * qn);
            }
            const bool same = std::memcmp(pa.data(), pb.data(), pa.size() * 4) == 0 && oa == ob;
            std::printf("bench-qsa-sync: %-34s M %u%s partials and output %s the per-wave build's\n", a.c_str(), M,
                        M == 1 ? (c1 == 17 ? " (17 positions)" : " (2052 positions)") : " (17..2052 positions)",
                        same ? "bitwise" : "DIFFER from");
            if (!same) ++failures;
            if (M > 1) break;
          }
        }
        // the timing: every row at the deepest list
        std::vector<uint32_t> lists;
        for (uint32_t r = 0; r < M; ++r) {
          const std::vector<uint32_t> row = list_of(2052);
          lists.insert(lists.end(), row.begin(), row.end());
        }
        l0::Mem lb = d.upload(lists), out = d.zeros(size_t(M) * qn * 2);
        std::vector<l0::Mem> parts;
        std::vector<l0::Kernel> keep;
        l0::CmdList ca = l0::CmdList::regular(d.ctx), cb = l0::CmdList::regular(d.ctx);
        for (int arm = 0; arm < 2; ++arm) {
          l0::Module& m = arm ? mb : ma;
          l0::CmdList& cl = arm ? cb : ca;
          parts.push_back(d.zeros(part_n * 4));
          for (uint32_t l = 0; l < L; ++l) {
            keep.push_back(bind_arm(m, l, lb, parts.back()));
            cl.launch(keep.back(), KVHN, qk::kAttnTgt, M);
            keep.push_back(bind(m, "q4_qsa_reduce", qk::kAttnWg, {ctl.m, parts.back(), gb, lb, out}));
            cl.launch(keep.back(), QHN, M, 1);
          }
          cl.close();
        }
        const auto replay = [&](l0::CmdList& cl) {
          const auto t0 = std::chrono::steady_clock::now();
          d.q.execute(cl, &d.f);
          d.f.wait();
          return seconds_since(t0);
        };
        for (int w = 0; w < 3; ++w) replay(ca), replay(cb);
        std::vector<double> ta, tb;
        for (uint32_t r = 0; r < ROUNDS; ++r) {
          double sa = 0, sb = 0;
          for (uint32_t i = 0; i < NR; ++i) sa += replay(ca), sb += replay(cb);
          ta.push_back(sa / (NR * L) * 1e6);
          tb.push_back(sb / (NR * L) * 1e6);
        }
        std::printf("bench-qsa-sync: %-34s M %u, 2052 positions a row: per-wave %6.2f us, three phases %6.2f us a pair (%.2fx)\n",
                    a.c_str(), M, median(tb), median(ta), median(tb) / median(ta));
      }
    }
  }
  return failures ? 1 : 0;
}

// --bench-qsa-dpas [flash-next]: the sparse attention (q4_qsa_attn + q4_qsa_reduce) with its two dots on the bf16 DPAS
// (q4_qsa_attn.cl QSA_DPAS, the opt-in _DP builds; lossy) against the fp32 form, bf16 and int8 KV at 1, 2, 4, 8, 16
// rows (--shapes, default q4m): attn_out over rows of 2052, 17, 512, 1000, 80, 2051, 1, 1500 positions in turn out of
// 8192 (one row: 2052) - the largest and the mean distance in bf16 ulp (ordered bits) and the largest |difference| -
// then 20 launch pairs a list (20 layers' caches in turn, every row at 2052 positions), 3 warm-up replays, 3 rounds of
// 5 replays interleaved A / B, the median round in us a launch pair. Fails only on a missing build or a non-finite
// output.
int bench_qsa_dpas(Dev& d, const qk::Q4Shapes& sh) {
  const uint32_t L = 20, NR = 5, ROUNDS = 3, QHN = sh.q_heads, KVHN = sh.kv_heads, HDN = sh.head_dim, P = 8192;
  const uint32_t kvn = KVHN * HDN, qn = QHN * HDN;
  std::mt19937 rng(1501);
  const auto list_of = [&](uint32_t c) {   // c distinct positions of [0, P), ascending
    std::vector<uint32_t> all(P);
    for (uint32_t i = 0; i < P; ++i) all[i] = i;
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<uint32_t> row(qk::kListRow, 0);
    std::sort(all.begin(), all.begin() + c);
    std::copy(all.begin(), all.begin() + c, row.begin());
    row[qk::kCountWord] = c;
    return row;
  };
  const auto ordered = [](uint16_t b) { return (b & 0x8000) ? -int32_t(b & 0x7FFF) : int32_t(b & 0x7FFF); };
  int bad = 0;
  for (const bool kv8 : {false, true}) {
    std::vector<l0::Mem> ks, vs, kss, vss;
    for (uint32_t l = 0; l < L; ++l) {
      if (kv8) {
        std::vector<uint8_t> k(size_t(P) * kvn), v(size_t(P) * kvn);
        for (uint8_t& e : k) e = uint8_t(rng());
        for (uint8_t& e : v) e = uint8_t(rng());
        std::uniform_real_distribution<float> sd(0.002f, 0.02f);
        std::vector<uint16_t> ksc(size_t(P) * KVHN), vsc(size_t(P) * KVHN);
        for (uint16_t& e : ksc) e = common::f32_to_f16(sd(rng));
        for (uint16_t& e : vsc) e = common::f32_to_f16(sd(rng));
        ks.push_back(d.upload(k));
        vs.push_back(d.upload(v));
        kss.push_back(d.upload(ksc));
        vss.push_back(d.upload(vsc));
      } else {
        const Caches c(P, 1500 + 2 * l, kvn);
        ks.push_back(d.upload(c.k));
        vs.push_back(d.upload(c.v));
      }
    }
    for (const uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
      const std::string a = kv8 ? qk::kv8_variant(qk::qsa_attn_variant(M, sh)) : qk::qsa_attn_variant(M, sh);
      const std::string b = a + "_DP";
      if (!built(a) || !built(b)) {
        std::printf("bench-qsa-dpas (%s): %s or %s not built\n", sh.name, a.c_str(), b.c_str());
        continue;
      }
      l0::Module ma(d.ctx, kernels::path(a)), mb(d.ctx, kernels::path(b));
      l0::Mem qb = d.upload(random_f32(size_t(M) * qn, -2.f, 2.f, 1510 + M)),
              gb = d.upload(random_f32(size_t(M) * qn, -4.f, 4.f, 1511 + M));
      Ctl ctl(d.ctx);
      ctl.at(P, M);
      const size_t part_n = size_t(QHN) * qk::kAttnTgt * M * qk::kAttnPart;
      const auto bind_arm = [&](l0::Module& m, uint32_t l, const l0::Mem& lb, const l0::Mem& part) {
        return kv8 ? bind(m, "q4_qsa_attn", qk::kAttnWg, {ctl.m, qb, ks[l], vs[l], lb, part, kss[l], vss[l]})
                   : bind(m, "q4_qsa_attn", qk::kAttnWg, {ctl.m, qb, ks[l], vs[l], lb, part});
      };
      {   // the distance
        const uint32_t counts[8] = {2052, 17, 512, 1000, 80, 2051, 1, 1500};
        std::vector<uint32_t> lists;
        for (uint32_t r = 0; r < M; ++r) {
          const std::vector<uint32_t> row = list_of(counts[r % 8]);
          lists.insert(lists.end(), row.begin(), row.end());
        }
        const l0::Mem lb = d.upload(lists);
        std::vector<uint16_t> oa, ob;
        for (int arm = 0; arm < 2; ++arm) {
          l0::Module& m = arm ? mb : ma;
          l0::Mem part = d.zeros(part_n * 4), out = d.zeros(size_t(M) * qn * 2);
          l0::Kernel k = bind_arm(m, 3, lb, part);
          d.run(k, KVHN, qk::kAttnTgt, M);
          l0::Kernel kr = bind(m, "q4_qsa_reduce", qk::kAttnWg, {ctl.m, part, gb, lb, out});
          d.run(kr, QHN, M, 1);
          (arm ? ob : oa) = d.read<uint16_t>(out, size_t(M) * qn);
        }
        int32_t ulp_max = 0;
        double ulp_sum = 0, dmax = 0;
        bool finite = true;
        for (size_t i = 0; i < oa.size(); ++i) {
          const float fa = common::bf16_to_f32(oa[i]), fb = common::bf16_to_f32(ob[i]);
          finite = finite && std::isfinite(fb);
          const int32_t u = std::abs(ordered(oa[i]) - ordered(ob[i]));
          ulp_max = std::max(ulp_max, u);
          ulp_sum += u;
          dmax = std::max(dmax, double(std::fabs(fa - fb)));
        }
        bad += !finite;
        std::printf("bench-qsa-dpas (%s): %-30s M %2u: against the fp32 form max %d bf16 ulp, mean %.3f ulp, max |diff| %.3g%s\n",
                    sh.name, b.c_str(), M, ulp_max, ulp_sum / double(oa.size()), dmax, finite ? "" : ", NOT FINITE");
      }
      // the timing: every row at the deepest list
      std::vector<uint32_t> lists;
      for (uint32_t r = 0; r < M; ++r) {
        const std::vector<uint32_t> row = list_of(2052);
        lists.insert(lists.end(), row.begin(), row.end());
      }
      l0::Mem lb = d.upload(lists), out = d.zeros(size_t(M) * qn * 2);
      std::vector<l0::Mem> parts;
      std::vector<l0::Kernel> keep;
      l0::CmdList ca = l0::CmdList::regular(d.ctx), cb = l0::CmdList::regular(d.ctx);
      for (int arm = 0; arm < 2; ++arm) {
        l0::Module& m = arm ? mb : ma;
        l0::CmdList& cl = arm ? cb : ca;
        parts.push_back(d.zeros(part_n * 4));
        for (uint32_t l = 0; l < L; ++l) {
          keep.push_back(bind_arm(m, l, lb, parts.back()));
          cl.launch(keep.back(), KVHN, qk::kAttnTgt, M);
          keep.push_back(bind(m, "q4_qsa_reduce", qk::kAttnWg, {ctl.m, parts.back(), gb, lb, out}));
          cl.launch(keep.back(), QHN, M, 1);
        }
        cl.close();
      }
      const auto replay = [&](l0::CmdList& cl) {
        const auto t0 = std::chrono::steady_clock::now();
        d.q.execute(cl, &d.f);
        d.f.wait();
        return seconds_since(t0);
      };
      for (int w = 0; w < 3; ++w) replay(ca), replay(cb);
      std::vector<double> ta, tb;
      for (uint32_t r = 0; r < ROUNDS; ++r) {
        double sa = 0, sb = 0;
        for (uint32_t i = 0; i < NR; ++i) sa += replay(ca), sb += replay(cb);
        ta.push_back(sa / (NR * L) * 1e6);
        tb.push_back(sb / (NR * L) * 1e6);
      }
      std::printf("bench-qsa-dpas (%s): %-30s M %2u, 2052 positions a row: fp32 %6.2f us, DPAS %6.2f us a pair (%.2fx)\n",
                  sh.name, a.c_str(), M, median(ta), median(tb), median(ta) / median(tb));
    }
  }
  return bad ? 1 : 0;
}

int ple_rate(double gb) {
  const model::Qwen4ExpDesc& md = model::qwen4exp();
  const uint32_t REPLAYS = 10000;
  const size_t row_b = qk::kPleDim + 2;   // int8 row + bf16 scale (default form)
  PleTable t;
  {
    const std::vector<uint64_t> primes = loader::q4_ple_primes(md.ple_base, qk::kPleHeads, 0);
    const double real = double(loader::q4_ple_total_rows(primes)) * double(row_b);
    const double f = gb * 1e9 / real;
    for (uint64_t p : primes) t.sizes.push_back(std::max<uint64_t>(1, uint64_t(double(p) * f)));
    t.offs = loader::q4_ple_offsets(t.sizes);
    t.mult = loader::q4_ple_multipliers(md.vocab, md.ngram, 0, md.ple_seed);
    t.bytes = size_t(loader::q4_ple_total_rows(t.sizes)) * row_b;
    std::printf("ple-rate: %.1f GB requested (the real table %.2f GB): 16 heads of %llu..%llu rows, %.2f GB of host USM\n", gb,
                real / 1e9, (unsigned long long)*std::min_element(t.sizes.begin(), t.sizes.end()),
                (unsigned long long)*std::max_element(t.sizes.begin(), t.sizes.end()), double(t.bytes) / 1e9);
  }
  try {
    loader::check_q4_ple_host_fit(t.bytes, loader::q4_mem_available());
  } catch (const std::exception& e) {
    std::printf("SKIP ple-rate: %s\n", e.what());
    return 77;
  }
  l0::Context c0(0);
  const uint32_t ndev = l0::Context::gpu_count();
  const auto t_alloc = std::chrono::steady_clock::now();
  for (uint32_t h = 0; h < 16; ++h) {
    t.q.push_back(std::make_unique<l0::Mem>(c0, l0::MemKind::Host, size_t(t.sizes[h]) * qk::kPleDim, loader::kQ4PlePage));
    t.s.push_back(std::make_unique<l0::Mem>(c0, l0::MemKind::Host, size_t(t.sizes[h]) * 2, loader::kQ4PlePage));
    uint64_t x = 0x9E3779B97F4A7C15ull * (h + 1);
    uint64_t* qw = t.q[h]->as<uint64_t>();
    for (size_t i = 0; i < t.q[h]->size() / 8; ++i) qw[i] = loader::q4_splitmix64(x + i);
    uint16_t* sw = t.s[h]->as<uint16_t>();
    for (uint64_t r = 0; r < t.sizes[h]; ++r) sw[r] = uint16_t(0x3C00u | (r % 251));   // ~0.0078 .. 0.0156, finite
  }
  for (uint32_t r = 0; r < 32; ++r) t.ptrs.push_back(reinterpret_cast<uint64_t>((r < 16 ? t.q[r] : t.s[r - 16])->ptr()));
  t.consts.assign(t.mult.begin(), t.mult.end());
  t.consts.insert(t.consts.end(), t.sizes.begin(), t.sizes.end());
  t.consts.insert(t.consts.end(), t.offs.begin(), t.offs.end());
  std::printf("ple-rate: pinned and filled in %.1f s; %u GPU(s)\n", seconds_since(t_alloc), ndev);
  std::unique_ptr<l0::Context> c1;
  if (ndev > 1) c1 = std::make_unique<l0::Context>(c0, 1);

  int bad_runs = 0;
  std::mt19937 rng(1234);
  for (uint32_t n : {1u, 16u}) {
    const char* mode = n == 1 ? "narrow" : "wide";
    std::vector<std::unique_ptr<PleRig>> rigs;
    rigs.push_back(std::make_unique<PleRig>(c0, t, n));
    if (c1) rigs.push_back(std::make_unique<PleRig>(*c1, t, n));
    // configurations: {0}, {1}, {0, 1}
    std::vector<std::vector<uint32_t>> cfgs = {{0}};
    if (c1) {
      cfgs.push_back({1});
      cfgs.push_back({0, 1});
    }
    for (const std::vector<uint32_t>& cfg : cfgs) {
      std::vector<double> ts;
      ts.reserve(REPLAYS);
      size_t bad = 0, checked = 0;
      for (uint32_t i = 0; i < REPLAYS; ++i) {
        for (uint32_t r : cfg)
          for (uint32_t j = 0; j < n; ++j) rigs[r]->set(j, i, rng() % md.vocab);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t r : cfg) rigs[r]->q.execute(rigs[r]->list, &rigs[r]->f);
        for (uint32_t r : cfg) rigs[r]->f.wait();
        ts.push_back(seconds_since(t0));
        for (uint32_t r : cfg) {   // every replay: every launch (narrow) or launch i % 16 (wide)
          bad += rigs[r]->check(i % n, i, t);
          ++checked;
        }
      }
      const double med = median(ts);
      const double tokens = double(n) * double(cfg.size());   // per replay
      const double rows = tokens * qk::kPleHeads;
      std::string devs;
      for (uint32_t r : cfg) devs += (devs.empty() ? "" : "+") + std::to_string(r);
      std::printf("ple-rate: %s, device %s: median %.2f us a replay (%u replays, %.0f tokens = %.0f rows each): %.3f us per token, "
                  "implied bus rate %.3f GB/s (%.0f rows x %zu B); readback %s (%zu launches checked)\n",
                  mode, devs.c_str(), med * 1e6, REPLAYS, tokens, rows, med * 1e6 / tokens, rows * double(row_b) / med / 1e9, rows,
                  row_b, bad == 0 ? "every row equal" : ("FAIL: " + std::to_string(bad) + " values differ").c_str(), checked);
      if (bad) ++bad_runs;
    }
  }
  return bad_runs ? 1 : 0;
}

// ---- the HC tail (q4_moe_union.cl HC_TAIL) -------------------------------------------------------------------------
// The wide lists' MoE finish with the next gated residual's combine and norm in its launch (_HCT) against the two
// launches it replaces, q4_moe_finish + q4_hc_combine_norm _Y, at 5..8 and 16 rows: H and xn bitwise from the same
// partials, route weights, H, inject weights and norm, at n_active M and M - 1 (the rows past it untouched). `timed`
// (--bench-hc-tail): lists of R blocks each, 3 warm-up replays, 3 rounds of NR replays A / B interleaved; the median
// round in us a block.
int hc_tail_test(Dev& d, const qk::Q4Shapes& sh, bool timed) {
  const uint32_t HCN = sh.hc_n(), D = sh.hidden, S = sh.top_k + 1, R = 80, NR = 20, ROUNDS = 3;
  for (uint32_t M : {5u, 8u, 16u}) {
    const std::string va = qk::wide_moe_variant(M, false, false, sh), vb = qk::wide_moe_tail_variant(M, sh),
                      vc = qk::hc_combine_norm_variant(M, qk::HcSrc::Y, 0, true, sh);
    if (!built(va) || !built(vb) || !built(vc)) {
      std::printf("hc tail %s M %u: not built, skipped\n", sh.name, M);
      continue;
    }
    l0::Module ma(d.ctx, kernels::path(va)), mb(d.ctx, kernels::path(vb)), mc(d.ctx, kernels::path(vc));
    const std::vector<float> part = random_f32(size_t(M) * S * D, -0.2f, 0.2f, 960 + M);
    std::vector<uint32_t> route(size_t(M) * qk::route::kWords, 0u);
    const std::vector<float> rw = bf16_vals(size_t(M) * 16, 0.01f, 0.9f, 961 + M);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < sh.top_k; ++k) std::memcpy(&route[m * qk::route::kWords + qk::route::kWeights + k], &rw[m * 16 + k], 4);
      std::memcpy(&route[m * qk::route::kWords + qk::route::kSharedGate], &rw[m * 16 + 15], 4);
    }
    const std::vector<uint16_t> H0 = random_bf16(size_t(M) * HCN, -2.f, 2.f, 962 + M);
    const std::vector<float> w = bf16_vals(HCN, 0.5f, 1.5f, 963), inj = bf16_vals(size_t(M) * 4, 0.25f, 2.f, 964 + M);
    l0::Mem pb = d.upload(part), rb = d.upload(route), wb = d.upload(w), ib = d.upload(inj), yb = d.zeros(size_t(M) * D * 2);
    for (uint32_t n : {M, M - 1}) {
      Ctl ctl(d.ctx);
      ctl.at(100, n);
      l0::Mem ha = d.upload(H0), hb = d.upload(H0), xa = d.zeros(size_t(M) * HCN * 2), xb = d.zeros(size_t(M) * HCN * 2);
      launch(d, ma, "q4_moe_finish", qk::kWideMoeFinishWg, {D / qk::kWideMoeFinishWg, M, 1}, {rb, pb, yb});
      launch(d, mc, "q4_hc_combine_norm", qk::kHcWg, {sh.hc, M, 1}, {ctl.m, ha, yb, ib, wb, xa});
      launch(d, mb, "q4_moe_finish", qk::kHcTailWg, {1, M, 1}, {rb, pb, ctl.m, hb, ib, wb, xb});
      Diff dh, dx;
      dh.all(d.read<uint16_t>(hb, size_t(M) * HCN), d.read<uint16_t>(ha, size_t(M) * HCN));
      dx.all(d.read<uint16_t>(xb, size_t(M) * HCN), d.read<uint16_t>(xa, size_t(M) * HCN));
      const std::string at = " (M " + std::to_string(M) + ", n_active " + std::to_string(n) + ")";
      report(vb + " H against finish + " + vc + at, dh);
      report(vb + " xn against finish + " + vc + at, dx);
    }
    if (!timed) continue;
    Ctl ctl(d.ctx);
    ctl.at(100, M);
    l0::Mem ha = d.upload(H0), hb = d.upload(H0), xa = d.zeros(size_t(M) * HCN * 2), xb = d.zeros(size_t(M) * HCN * 2);
    l0::Kernel kf = bind(ma, "q4_moe_finish", qk::kWideMoeFinishWg, {rb, pb, yb});
    l0::Kernel kc = bind(mc, "q4_hc_combine_norm", qk::kHcWg, {ctl.m, ha, yb, ib, wb, xa});
    l0::Kernel kt = bind(mb, "q4_moe_finish", qk::kHcTailWg, {rb, pb, ctl.m, hb, ib, wb, xb});
    l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
    for (uint32_t r = 0; r < R; ++r) {
      la.launch(kf, D / qk::kWideMoeFinishWg, M, 1);
      la.launch(kc, sh.hc, M, 1);
      lb.launch(kt, 1, M, 1);
    }
    la.close();
    lb.close();
    const auto replay = [&](l0::CmdList& l) {
      const auto t0 = std::chrono::steady_clock::now();
      d.q.execute(l, &d.f);
      d.f.wait();
      return seconds_since(t0);
    };
    for (int i = 0; i < 3; ++i) {
      replay(la);
      replay(lb);
    }
    std::vector<double> ta, tb;
    for (uint32_t round = 0; round < ROUNDS; ++round) {
      double sa = 0, sb = 0;
      for (uint32_t i = 0; i < NR; ++i) {
        sa += replay(la);
        sb += replay(lb);
      }
      ta.push_back(sa / (NR * R) * 1e6);
      tb.push_back(sb / (NR * R) * 1e6);
    }
    std::printf("bench-hc-tail (%s): M %2u: finish + combine %.2f us, the tail %.2f us a block (%.2fx; rounds %.2f / "
                "%.2f / %.2f vs %.2f / %.2f / %.2f)\n",
                sh.name, M, median(ta), median(tb), median(ta) / median(tb), ta[0], ta[1], ta[2], tb[0], tb[1], tb[2]);
  }
  return failures ? 1 : 0;
}

// ---- the verify lists' down + up-mix (5..8, 16, 32 and 64 rows) ------------------------------------------------
// A shape set's (q4m's, Flash-Next's) M-row list's down (_A, its rows split by hc_down_i8_mr) and up-mix (_KR8_A /
// _KR16_A). From one x, one down and one up linear (the down||inject pair and the final mixer's): the binaries the lists
// load (kernels::path) bitwise the variants' own (the same files unless an extra form is built: src/kernels/kernels.h)
// - the down's activations, the up-mix's x and inject weights - at n_active M and M - 3. At 32 rows (the 16-row list's
// down and up-mix twice) each half's rows bitwise the 16-row binaries' over that half too.
// `timed` (--bench-hc-rows32, --bench-hc-rows-at M): lists of 96 launches over 48 weight copies, the variant's own
// binary against the loaded one as ab_us - the down, the up-mix and the pair, in us a launch (with
// B70_EXTRA_KERNELS=0 both arms are one binary).
int hc_rows_test(Dev& d, const qk::Q4Shapes& sh, uint32_t M, bool timed) {
  const uint32_t W = qk::kWideRows, D = sh.hidden, HCN = sh.hc_n(), LOW = sh.hc_low, R = 96, NC = 48;
  const uint32_t gd = qk::hc_down_i8_mr(M) ? M / qk::hc_down_i8_mr(M) : 1, gu = qk::up_mix_groups(M),
                 wgu = qk::up_mix_wg(M, sh);
  const uint32_t gd16 = W / qk::hc_down_i8_mr(W), gu16 = qk::up_mix_groups(W);
  const auto own = [](const std::string& v) { return kernels::kernel_dir() + "/" + v + ".bin"; };
  for (bool inject : {true, false}) {
    const uint32_t DN = inject ? qk::hc_down_rows(sh) : LOW;
    const std::string dv = qk::hc_down_i8_variant(M, inject, true, sh, qk::hc_down_i8_mr(M)),
                      uv = qk::hc_up_mix_variant(M, inject, true, sh),
                      dv16 = qk::hc_down_i8_variant(W, inject, true, sh, qk::hc_down_i8_mr(W)),
                      uv16 = qk::hc_up_mix_variant(W, inject, true, sh);
    if (!built(dv) || !built(uv) || !built(dv16) || !built(uv16)) {
      std::printf("hc rows %u %s N %u: not built, skipped\n", M, sh.name, DN);
      continue;
    }
    std::printf("hc rows %u %s: %s + %s\n", M, sh.name, dv.c_str(), uv.c_str());
    const I8Lin ld = quantise(random_bf16(size_t(DN) * HCN, -0.05f, 0.05f, 1100 + inject), HCN, DN);
    const I8Lin lu = quantise(random_bf16(size_t(HCN) * LOW, -0.15f, 0.15f, 1110 + inject), LOW, HCN);
    const std::vector<uint16_t> xn = random_bf16(size_t(M) * HCN, -2.f, 2.f, 1120 + inject);
    std::vector<l0::Mem> wd, wu;
    for (uint32_t i = 0; i < (timed ? NC : 1u); ++i) wd.push_back(d.upload(ld.blob())), wu.push_back(d.upload(lu.blob()));
    l0::Mem xnb = d.upload(xn);
    l0::Module mda(d.ctx, own(dv)), mdb(d.ctx, kernels::path(dv)), mua(d.ctx, own(uv)), mub(d.ctx, kernels::path(uv)),
        md16(d.ctx, kernels::path(dv16)), mu16(d.ctx, kernels::path(uv16));
    l0::Mem oa = d.zeros(size_t(M) * DN * 4), ob = d.zeros(size_t(M) * DN * 4);
    launch(d, mda, "q4_hc_down_i8", qk::hc_down_i8_wg(), {DN / 16, gd, 1}, {wd[0], xnb, oa});
    launch(d, mdb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {DN / 16, gd, 1}, {wd[0], xnb, ob});
    {
      Diff dd;
      dd.all(d.read<float>(ob, size_t(M) * DN), d.read<float>(oa, size_t(M) * DN));
      report(dv + " the loaded binary against the variant's own", dd);
    }
    for (uint32_t n : {M, M - 3}) {
      Ctl ctl(d.ctx);
      ctl.at(100, n);
      l0::Mem xa = d.zeros(size_t(M) * D * 2), xb = d.zeros(size_t(M) * D * 2), ia = d.zeros(size_t(M) * 16),
              ib = d.zeros(size_t(M) * 16);
      launch(d, mua, "q4_hc_up_mix", wgu, {D / 16, gu, 1}, {ctl.m, oa, wu[0], xnb, xa, ia});
      launch(d, mub, "q4_hc_up_mix", wgu, {D / 16, gu, 1}, {ctl.m, oa, wu[0], xnb, xb, ib});
      const std::string at = " (n_active " + std::to_string(n) + ")";
      Diff dx, di;
      dx.all(d.read<uint16_t>(xb, size_t(M) * D), d.read<uint16_t>(xa, size_t(M) * D));
      di.all(d.read<float>(ib, size_t(M) * 4), d.read<float>(ia, size_t(M) * 4));
      report(uv + " x, the loaded binary against the variant's own" + at, dx);
      report(uv + " inj, the loaded binary against the variant's own" + at, di);
      for (uint32_t half = 0; M > W && half < M / W; ++half) {   // a row's bits whichever list holds it
        const size_t r0 = size_t(half) * W;
        const uint32_t n16 = n > r0 ? std::min<uint32_t>(W, n - uint32_t(r0)) : 0;
        if (!n16) continue;
        Ctl c16(d.ctx);
        c16.at(100, n16);
        l0::Mem x16 = d.upload(xn.data() + r0 * HCN, size_t(W) * HCN * 2), o16 = d.zeros(size_t(W) * DN * 4),
                y16 = d.zeros(size_t(W) * D * 2), i16 = d.zeros(size_t(W) * 16);
        launch(d, md16, "q4_hc_down_i8", qk::hc_down_i8_wg(), {DN / 16, gd16, 1}, {wd[0], x16, o16});
        launch(d, mu16, "q4_hc_up_mix", qk::up_mix_wg(W, sh), {D / 16, gu16, 1}, {c16.m, o16, wu[0], x16, y16, i16});
        const std::string rows = " (rows " + std::to_string(r0) + ".." + std::to_string(r0 + W - 1) + ", n_active " +
                                 std::to_string(n) + ")";
        Diff d0, d1, d2;
        d0.all(d.read<float>(ob, size_t(W) * DN, r0 * DN * 4), d.read<float>(o16, size_t(W) * DN));
        d1.all(d.read<uint16_t>(xb, size_t(W) * D, r0 * D * 2), d.read<uint16_t>(y16, size_t(W) * D));
        d2.all(d.read<float>(ib, size_t(W) * 4, r0 * 16), d.read<float>(i16, size_t(W) * 4));
        report(dv + " against " + dv16 + rows, d0);
        report(uv + " x against " + uv16 + rows, d1);
        report(uv + " inj against " + uv16 + rows, d2);
      }
    }
    if (!timed) continue;
    Ctl ctl(d.ctx);
    ctl.at(100, M);
    l0::Mem xa = d.zeros(size_t(M) * D * 2), xb = d.zeros(size_t(M) * D * 2), ia = d.zeros(size_t(M) * 16),
            ib = d.zeros(size_t(M) * 16);
    std::vector<l0::Kernel> kda, kdb, kua, kub;
    for (uint32_t i = 0; i < NC; ++i) {
      kda.push_back(bind(mda, "q4_hc_down_i8", qk::hc_down_i8_wg(), {wd[i], xnb, oa}));
      kdb.push_back(bind(mdb, "q4_hc_down_i8", qk::hc_down_i8_wg(), {wd[i], xnb, ob}));
      kua.push_back(bind(mua, "q4_hc_up_mix", wgu, {ctl.m, oa, wu[i], xnb, xa, ia}));
      kub.push_back(bind(mub, "q4_hc_up_mix", wgu, {ctl.m, ob, wu[i], xnb, xb, ib}));
    }
    for (int what = 0; what < 3; ++what) {   // the down, the up-mix, the pair
      l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
      for (uint32_t r = 0; r < R; ++r) {
        if (what != 1) la.launch(kda[r % NC], DN / 16, gd, 1), lb.launch(kdb[r % NC], DN / 16, gd, 1);
        if (what != 0) la.launch(kua[r % NC], D / 16, gu, 1), lb.launch(kub[r % NC], D / 16, gu, 1);
      }
      la.close();
      lb.close();
      const auto [ta, tb] = ab_us(d, la, lb, R);
      std::printf("bench-hc-rows %u (%s) N %u: %s: the variant's own %.2f us, the loaded binary %.2f us a launch (%.3fx)\n",
                  M, sh.name, DN, what == 0 ? "down" : what == 1 ? "up-mix" : "down + up-mix", ta, tb, ta / tb);
    }
  }
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  bool bench_dp = false, bench_abr = false, bench_r1 = false, bench = false, rate = false, bench8 = false, bench_hd = false, bench_hr = false, bench_gr = false, bench_ar = false, bench_pr = false, bench_sr = false, bench_gc = false, bench_bx = false, bench_i4 = false, bench_hn = false, bench_moe_ = false, bench_tgt = false, bench_sync = false, deep_i4 = false, bench_ht = false, bench_nt = false, bench_hk = false, long_pos = false;
  uint32_t bench_hrows = 0;   // --bench-hc-rows32 / --bench-hc-rows-at M: the list's rows
  const qk::Q4Shapes* hrows_set = &qk::kQwen4Moe;   // --bench-hc-rows-at M flash-next: Flash-Next's widths
  std::string moe_b_dir;   // --moe-b-dir: --bench-moe's probe arm directory
  std::string moe_rows_dir;   // --bench-moe-rows DIR: the B arm's directory
  const qk::Q4Shapes* set = nullptr;   // --shapes q4d | q4m: that shape set's family kernels alone
  double gb = 16.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bench-attn") {
      bench = true;
    } else if (a == "--long-pos") {
      long_pos = true;
    } else if (a == "--bench-hc8") {
      bench8 = true;
    } else if (a == "--bench-qsa-i4") {
      bench_i4 = true;
      if (i + 1 < argc && argv[i + 1] == std::string("deep")) deep_i4 = true, ++i;
    } else if (a == "--bench-hc-norm") {
      bench_hn = true;
    } else if (a == "--bench-hc-rows") {
      bench_hr = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-gdn-runs") {
      bench_gr = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-select-runs") {
      bench_sr = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-ple-rows") {
      bench_pr = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-head-rows") {
      bench_hk = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-attn-runs") {
      bench_ar = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-bf16-xreg") {
      bench_bx = true;
    } else if (a == "--bench-qsa-dpas") {
      bench_dp = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-gdn-cols") {
      bench_gc = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-gdn-row1") {
      bench_r1 = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-ab-rows") {
      bench_abr = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-hc-dpas") {
      bench_hd = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-hc-norm-tree") {
      bench_nt = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-qsa-tgt") {
      bench_tgt = true;
    } else if (a == "--bench-qsa-sync") {
      bench_sync = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-hc-tail") {
      bench_ht = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-hc-rows32") {
      bench_hrows = qk::kTpRows;
    } else if (a == "--bench-hc-rows-at" && i + 1 < argc) {
      bench_hrows = uint32_t(std::atoi(argv[++i]));
      if (!qk::up_mix_kr(bench_hrows)) {
        std::fprintf(stderr, "--bench-hc-rows-at %s: not a list's rows (5..8, 16, 32, 64)\n", argv[i]);
        return 2;
      }
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) hrows_set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-moe") {
      bench_moe_ = true;
      if (i + 1 < argc && argv[i + 1] == std::string("flash-next")) set = &qk::kFlashNext, ++i;
    } else if (a == "--bench-moe-rows" && i + 1 < argc) {
      moe_rows_dir = argv[++i];
    } else if (a == "--moe-b-dir" && i + 1 < argc) {
      moe_b_dir = argv[++i];
    } else if (a == "--shapes" && i + 1 < argc) {
      for (const qk::Q4Shapes* s : qk::kShapeSets)
        if (s != &qk::kFlashNext && argv[i + 1] == std::string(s->name)) set = s;
      if (!set) {
        std::fprintf(stderr, "--shapes %s: not a built shape set (q4d, q4m)\n", argv[i + 1]);
        return 2;
      }
      ++i;
    } else if (a == "--ple-rate") {
      rate = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') gb = std::atof(argv[++i]);
    } else {
      std::fprintf(stderr, "usage: qwen4exp_kernels_test [--long-pos | --bench-attn | --bench-hc8 | --bench-qsa-i4 | --bench-hc-norm | --bench-hc-rows | --bench-gdn-runs | --bench-attn-runs [flash-next] | --bench-ple-rows [flash-next] | --bench-head-rows [flash-next] | --bench-select-runs [flash-next] | --bench-gdn-cols | --bench-qsa-dpas [flash-next] | --bench-gdn-row1 | --bench-ab-rows | --bench-bf16-xreg | --bench-hc-dpas | --bench-hc-norm-tree | --bench-moe [--moe-b-dir DIR] | --bench-qsa-tgt | --bench-qsa-sync [flash-next] | --bench-hc-tail [flash-next] | --bench-hc-rows32 | --bench-hc-rows-at M [flash-next] | "
                           "--ple-rate [GB] | --shapes q4d|q4m]\n");
      return 2;
    }
  }
  try {
    if (l0::Context::gpu_count() == 0) {
      std::puts("SKIP qwen4exp_kernels_test: no GPU");
      return 77;
    }
  } catch (const std::exception& e) {
    std::printf("SKIP qwen4exp_kernels_test: no Level Zero GPU (%s)\n", e.what());
    return 77;
  }
  if (rate) return ple_rate(gb > 0 ? gb : 16.0);
  Dev d;
  if (bench) return bench_attn(d);
  if (bench8) return bench_hc8(d);
  if (bench_i4) return bench_qsa_i4(d, deep_i4);
  if (long_pos) return qsa_long_pos_tests(d);
  if (bench_hn) return bench_hc_norm(d, set ? *set : qk::kFlashNext);
  if (bench_hr) return bench_hc_rows(d, set ? *set : qk::kQwen4Moe);
  if (bench_gr) return bench_gdn_runs(d, set ? *set : qk::kQwen4Moe);
  if (bench_ar) return bench_attn_runs(d, set ? *set : qk::kQwen4Moe);
  if (bench_pr) return bench_ple_rows(d, set ? *set : qk::kQwen4Moe);
  if (bench_hk) return bench_head_rows(d, set ? *set : qk::kQwen4Moe);
  if (bench_sr) return bench_select_runs(d, set ? *set : qk::kQwen4Moe);
  if (bench_gc) return bench_gdn_cols(d, set ? *set : qk::kQwen4Moe);
  if (bench_dp) return bench_qsa_dpas(d, set ? *set : qk::kQwen4Moe);
  if (bench_abr) return bench_ab_rows(d, set ? *set : qk::kQwen4Moe);
  if (bench_r1) return bench_gdn_row1(d, set ? *set : qk::kQwen4Moe);
  if (bench_bx) return bench_bf16_xreg(d, qk::kQwen4Moe);
  if (bench_hd) return bench_hc_dpas(d, set ? *set : qk::kQwen4Moe);
  if (bench_nt) return bench_hc_norm_tree(d, set ? *set : qk::kQwen4Moe);
  if (bench_moe_) return bench_moe(d, set ? *set : qk::kQwen4Moe, moe_b_dir);
  if (!moe_rows_dir.empty()) return bench_moe_rows(d, set ? *set : qk::kQwen4Moe, moe_rows_dir);
  if (bench_tgt) return bench_qsa_tgt(d);
  if (bench_sync) return bench_qsa_sync(d, set ? *set : qk::kQwen4Moe);
  if (bench_ht) return hc_tail_test(d, set ? *set : qk::kQwen4Moe, true);
  if (bench_hrows) return hc_rows_test(d, *hrows_set, bench_hrows, true);
  std::printf("qwen4exp_kernels_test on %s\n", d.ctx.name().c_str());
  if (set) {   // the set's family kernels: HC, PLE, the indexer (when not Flash-Next's), the route and MoE, the sigmoid gated
               // head, the attention, the MTP head's fusion
    hc_tests(d, *set);
    hc8_tests(d, *set);
    if (set->ple_heads) ple_tests(d, *set);
    if (set->idx_heads != qk::kIdxHeads || set->idx_dim != qk::kIdxDim) {
      qsa_tests(d, *set);
      qsa_i4_tests(d, *set);
    }
    if (set->experts) {
      moe_tests(d, *set);
      if (set == &qk::kQwen4Moe) int8_tests(d);
      hc_moe_fold_test(d, *set);
      hc_tail_test(d, *set, false);
      if (qk::is_set(*set, qk::kQwen4Moe))
        for (uint32_t m : {5u, 6u, 7u, 8u, 16u, qk::kTpRows, qk::kTpRows64}) hc_rows_test(d, *set, m, false);
    }
    if (!set->gate_silu) gated_tests(d, *set);
    flash_tests(d, *set);
    mtp_tests(d, *set);
    std::printf("qwen4exp_kernels_test --shapes %s %s\n", set->name, failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
  }
  hc_tests(d);
  hc8_tests(d);
  ple_tests(d);
  qsa_tests(d);
  qsa_i4_tests(d);
  moe_tests(d);
  int3_moe_tests(d);
  hc_moe_fold_test(d, qk::kFlashNext);
  hc_tail_test(d, qk::kFlashNext, false);
  gated_tests(d);
  flash_tests(d);
  if (failures) {
    std::printf("qwen4exp_kernels_test FAILED (%d)\n", failures);
    return 1;
  }
  std::puts("qwen4exp_kernels_test OK");
  return 0;
}
