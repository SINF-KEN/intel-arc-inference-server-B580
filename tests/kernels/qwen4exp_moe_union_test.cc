// Qwen3.8-Flash-Next's union-read MoE (src/kernels/qwen4exp/q4_moe_union.cl, the _U binaries) is
// BITWISE the per-row form (q4_moe.cl at the same M) at the real shapes - one card's I 640 (_SH4, direct and
// the expert tier's table form) and a tensor-parallel card's I 320 halves (_TP_L, direct and table: the fp32 slots) - on random int4 expert blocks (layout 1), random rows and routes:
//   same        every row the same ten experts
//   permuted    the same ten in a different slot order a row (an expert at a different rank in each row)
//   disjoint    ten different experts a row
//   one         expert 5 in every row at a different slot, the rest distinct
//   random      ten distinct a row from a pool of 24 (overlapping)
//   repeat      row 0 holds one expert in all ten slots (a NaN row's form: more pairs than rows for one expert)
// In the table forms every expert id divisible by 5 lives in pinned host memory (l0::MemKind::Host), the rest in VRAM.
// The counting builds (_U_CNT, M 4, one card's table form and tp card 0's) read each chosen expert's gate||up tiles
// once per 4-tile block, its down tiles once per (n-tile, K slice), the shared expert likewise, every other expert
// never - each expert read once a verify. `--time` adds the MoE pair's time at M = 4, union against per-row.
// The int3 binaries (_X3: q4_moe_union.cl EXP_BITS 3, a tp card's; the routed experts' tiles int3, their gate||up over
// a rotated x given apart): the union bitwise the per-row _X3 at M 2..4, and the planned 8- / 16-row lists (_U_PL_X3)
// against the int4 planned binary over int4 blocks of the same codes - each routed slot's h over x_rot, the shared
// slot's over x, the partials over the same h; `--time` adds int3 against int4 at 4, 8 and 16 rows. The 32-row list
// and the 64-row list (_U_PLR, int4 and _X3): every row bitwise the 16-row list's same row, rows cut or not (the 64-row
// list's cut reaching the second cut word); `--bench-moe-rows32` times one
// 32-row list against two 16-row lists over the same rows and prints its entries' spill.
// Needs a B70, no checkpoint; exit 77 (SKIP) without a GPU.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

namespace {
namespace qk = kernels::qwen4exp;
constexpr uint32_t kD = qk::kHidden, kE = qk::kExperts, kK = qk::kTopK, kS = qk::kSlots, kRw = qk::route::kWords;
constexpr uint32_t kPool = 48, kHostPool = 8;   // distinct VRAM / host blocks behind the 512 ids

int failures = 0;
void report(const std::string& what, bool ok, const std::string& detail = "") {
  std::printf("  %s%s%s\n", ok ? "" : "FAIL ", what.c_str(), detail.c_str());
  if (!ok) ++failures;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template <class T>
  l0::Mem up(const std::vector<T>& v, l0::MemKind kind = l0::MemKind::Device) {
    l0::Mem m(ctx, kind, v.size() * sizeof(T));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m) {
    std::vector<T> v(m.size() / sizeof(T));
    imm.copy(v.data(), m.ptr(), m.size());
    return v;
  }
};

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
std::vector<uint16_t> random_bf16(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = common::f32_to_bf16(d(rng));
  return v;
}
float bf(float x) { return common::bf16_to_f32(common::f32_to_bf16(x)); }
uint32_t u32(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// One shape's weights: the 512 ids' gate||up and down blocks, direct (every id its own copy of a pool block) and as
// the table row (u64 [1024]: gate||up at 0..511, down at 512..1023; ids divisible by 5 in host memory).
struct Weights {
  size_t gub, dnb;   // u32 words of one expert's blocks
  l0::Mem gu_all, dn_all, gu_pool, dn_pool, gu_host, dn_host, table, sh_gu, sh_dn;
  static size_t gu_words(uint32_t inter) { return size_t(2 * inter / 16) * (kD / 64) * 136; }
  static size_t dn_words(uint32_t inter) { return size_t(kD / 16) * (inter / 64) * 136; }
  Weights(Dev& d, uint32_t inter, uint32_t seed)
      : Weights(d, gu_words(inter), dn_words(inter), random_blocks(gu_words(inter) * kPool, seed),
                random_blocks(dn_words(inter) * kPool, seed + 1), random_blocks(gu_words(inter) * kHostPool, seed + 2),
                random_blocks(dn_words(inter) * kHostPool, seed + 3), random_blocks(gu_words(inter), seed + 4),
                random_blocks(dn_words(inter), seed + 5)) {}
  // from given pools (`gub` / `dnb` words a routed block; the shared expert's int4 blocks apart)
  Weights(Dev& d, size_t gub_, size_t dnb_, const std::vector<uint32_t>& gp, const std::vector<uint32_t>& dp,
          const std::vector<uint32_t>& gh, const std::vector<uint32_t>& dh, const std::vector<uint32_t>& sg,
          const std::vector<uint32_t>& sd)
      : gub(gub_),
        dnb(dnb_),
        gu_all(d.ctx, l0::MemKind::Device, gub * kE * 4),
        dn_all(d.ctx, l0::MemKind::Device, dnb * kE * 4),
        gu_pool(d.up(gp)),
        dn_pool(d.up(dp)),
        gu_host(d.up(gh, l0::MemKind::Host)),
        dn_host(d.up(dh, l0::MemKind::Host)),
        table(d.ctx, l0::MemKind::Device, 2 * kE * 8),
        sh_gu(d.up(sg)),
        sh_dn(d.up(sd)) {
    std::vector<uint64_t> row(2 * kE);
    const auto at = [](const l0::Mem& m, size_t words) { return static_cast<const uint8_t*>(m.ptr()) + words * 4; };
    for (uint32_t e = 0; e < kE; ++e) {
      const bool host = e % 5 == 0;
      const uint8_t* g = host ? at(gu_host, gub * (e / 5 % kHostPool)) : at(gu_pool, gub * (e % kPool));
      const uint8_t* n = host ? at(dn_host, dnb * (e / 5 % kHostPool)) : at(dn_pool, dnb * (e % kPool));
      row[e] = reinterpret_cast<uint64_t>(g);
      row[kE + e] = reinterpret_cast<uint64_t>(n);
      d.imm.copy(const_cast<uint8_t*>(at(gu_all, gub * e)), g, gub * 4);
      d.imm.copy(const_cast<uint8_t*>(at(dn_all, dnb * e)), n, dnb * 4);
    }
    d.imm.copy(table.ptr(), row.data(), row.size() * 8);
  }
  const void* gu(bool tbl) const { return tbl ? table.ptr() : gu_all.ptr(); }
  const void* dn(bool tbl) const { return tbl ? static_cast<const uint8_t*>(table.ptr()) + kE * 8 : dn_all.ptr(); }
};

// int4 blocks whose nibbles are all code + 4 (code 0 .. 7) and the same tiles as int3 (q4_exp3.h's planes)
void int3_codes(std::vector<uint32_t>& b) {
  for (size_t t = 0; t < b.size() / 136; ++t)
    for (int i = 0; i < 128; ++i) b[t * 136 + i] = (b[t * 136 + i] & 0x77777777u) + 0x44444444u;
}
std::vector<uint32_t> int3_tiles(const std::vector<uint32_t>& b4) {
  const size_t n = b4.size() / 136;
  std::vector<uint32_t> b3(n * 104, 0);
  for (size_t t = 0; t < n; ++t) {
    const uint32_t* s = b4.data() + t * 136;
    uint32_t* o = b3.data() + t * 104;
    for (uint32_t lane = 0; lane < 16; ++lane)
      for (uint32_t j = 0; j < 8; ++j)
        for (uint32_t p = 0; p < 8; ++p) {
          const uint32_t code = ((s[j * 16 + lane] >> (4 * p)) & 15u) - 4u;
          o[(j / 2) * 16 + lane] |= (code & 3u) << (4 * p + 2 * (j % 2));
          o[64 + (j / 4) * 16 + lane] |= (code >> 2) << (4 * p + j % 4);
        }
    std::copy(s + 128, s + 136, o + 96);
  }
  return b3;
}
// A tp card's weights twice: int4 blocks of codes 0 .. 7 (+ 4) and the same as int3 tiles; the shared expert int4 in
// both. Direct and the table row as Weights' (ids divisible by 5 in host memory).
struct Pools {
  std::vector<uint32_t> gp, dp, gh, dh, sg, sd;
  Pools(uint32_t inter, uint32_t seed)
      : gp(random_blocks(Weights::gu_words(inter) * kPool, seed)), dp(random_blocks(Weights::dn_words(inter) * kPool, seed + 1)),
        gh(random_blocks(Weights::gu_words(inter) * kHostPool, seed + 2)),
        dh(random_blocks(Weights::dn_words(inter) * kHostPool, seed + 3)), sg(random_blocks(Weights::gu_words(inter), seed + 4)),
        sd(random_blocks(Weights::dn_words(inter), seed + 5)) {
    for (std::vector<uint32_t>* v : {&gp, &dp, &gh, &dh}) int3_codes(*v);
  }
};
struct Weights3 {
  Pools p;
  Weights w4, w3;
  Weights3(Dev& d, uint32_t inter, uint32_t seed)
      : p(inter, seed),
        w4(d, Weights::gu_words(inter), Weights::dn_words(inter), p.gp, p.dp, p.gh, p.dh, p.sg, p.sd),
        w3(d, Weights::gu_words(inter) / 136 * 104, Weights::dn_words(inter) / 136 * 104, int3_tiles(p.gp),
           int3_tiles(p.dp), int3_tiles(p.gh), int3_tiles(p.dh), p.sg, p.sd) {}
};

struct Case {
  std::string name;
  std::vector<uint32_t> route;   // [M][32]
};
std::vector<Case> cases(uint32_t M, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> wd(0.02f, 0.3f), gd(0.1f, 0.9f);
  const auto row_of = [&](const std::vector<uint32_t>& ids) {
    std::vector<uint32_t> r(kRw, 0);
    for (uint32_t k = 0; k < kK; ++k) {
      r[qk::route::kIds + k] = ids[k];
      r[qk::route::kWeights + k] = u32(bf(wd(rng)));
    }
    r[qk::route::kSharedGate] = u32(bf(gd(rng)));
    return r;
  };
  const std::vector<uint32_t> base = {511, 0, 17, 128, 255, 256, 300, 383, 400, 480};
  std::vector<std::vector<std::vector<uint32_t>>> rows(6);
  for (uint32_t m = 0; m < M; ++m) {
    rows[0].push_back(base);
    std::vector<uint32_t> p = base;
    std::rotate(p.begin(), p.begin() + (3 * m) % kK, p.end());
    if (m % 2) std::reverse(p.begin(), p.end());
    rows[1].push_back(p);
    std::vector<uint32_t> dj(kK), one(kK);
    for (uint32_t k = 0; k < kK; ++k) dj[k] = 7 + 50 * m + 3 * k;
    rows[2].push_back(dj);
    for (uint32_t k = 0; k < kK; ++k) one[k] = 100 + 40 * m + k;
    one[m % kK] = 5;
    rows[3].push_back(one);
    std::vector<uint32_t> pool(24);
    for (uint32_t i = 0; i < 24; ++i) pool[i] = 5 * i + i % 3;   // every third a host expert
    std::shuffle(pool.begin(), pool.end(), rng);
    rows[4].emplace_back(pool.begin(), pool.begin() + kK);
    rows[5].push_back(m == 0 ? std::vector<uint32_t>(kK, 25) : rows[4].back());
  }
  const char* names[6] = {"same", "permuted", "disjoint", "one", "random", "repeat"};
  std::vector<Case> out;
  for (uint32_t c = 0; c < 6; ++c) {
    Case cs{names[c], {}};
    for (const auto& r : rows[c]) {
      const std::vector<uint32_t> w = row_of(r);
      cs.route.insert(cs.route.end(), w.begin(), w.end());
    }
    out.push_back(std::move(cs));
  }
  return out;
}

struct Out {
  std::vector<uint16_t> h, y;
  std::vector<uint32_t> slots, cnt;
};
// gate||up then down of one binary at M rows; tp: the card's fp32 slots.
Out run(Dev& d, const std::string& variant, uint32_t M, bool tp, bool tbl, bool count, const Weights& W,
        const l0::Mem& rb, const l0::Mem& xb, uint32_t inter, const l0::Mem* xr = nullptr) {
  l0::Module mod(d.ctx, kernels::path(variant));
  l0::Mem hb = d.zeros(size_t(M) * kS * inter * 2);
  l0::Mem yb = d.zeros(tp ? size_t(kS) * M * kD * 4 : size_t(M) * kD * 2);
  l0::Mem cnt = d.zeros(2 * (kE + 1) * 4);
  const void* sgu = W.sh_gu.ptr();
  const void* sdn = W.sh_dn.ptr();
  l0::Kernel gu(mod, "q4_moe_gate_up"), dn(mod, "q4_moe_down");
  if (tbl) {
    gu.indirect_host();
    dn.indirect_host();
  }
  gu.group_size(qk::moe_gate_up_wg());
  dn.group_size(variant.find("_U") != std::string::npos ? qk::moe_down_union_wg()
                : tp ? qk::tp_moe_down_wg() : qk::moe_down_wg());
  const void* ga[5] = {rb.ptr(), xb.ptr(), W.gu(tbl), sgu, hb.ptr()};
  for (uint32_t i = 0; i < 5; ++i) gu.arg_ptr(i, ga[i]);
  if (count) gu.arg_ptr(5, cnt.ptr());
  if (xr) gu.arg_ptr(5, xr->ptr());   // an _X3 binary's rotated x
  const void* da[5] = {rb.ptr(), hb.ptr(), W.dn(tbl), sdn, yb.ptr()};
  for (uint32_t i = 0; i < 5; ++i) dn.arg_ptr(i, da[i]);
  if (count) dn.arg_ptr(5, cnt.ptr());
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  list.launch(gu, kS * (2 * inter / 16 / 4), M);
  list.launch(dn, kD / 16, M);
  list.close();
  d.q.execute(list, &d.f);
  d.f.wait();
  Out o;
  o.h = d.read<uint16_t>(hb);
  if (tp) {
    o.slots = d.read<uint32_t>(yb);
  } else {
    o.y = d.read<uint16_t>(yb);
  }
  if (count) o.cnt = d.read<uint32_t>(cnt);
  return o;
}

// Equal, and not trivially (the outputs were written: h, and y or the slots, hold nonzero values).
bool same(const Out& a, const Out& b) {
  const auto written = [](const auto& v) { return std::any_of(v.begin(), v.end(), [](auto x) { return x != 0; }); };
  return a.h == b.h && a.y == b.y && a.slots == b.slots && written(a.h) &&
         (written(a.y) || written(a.slots));
}

// Each chosen expert (and the shared one) read once a 4-tile gate||up block and once a down (n-tile, K slice).
bool counts_ok(const std::vector<uint32_t>& cnt, const std::vector<uint32_t>& route, uint32_t M, uint32_t inter,
               uint32_t dn_ks, std::string& detail) {
  std::set<uint32_t> chosen;
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t k = 0; k < kK; ++k) chosen.insert(std::min(route[m * kRw + k], kE - 1));
  const uint32_t up_want = 2 * inter / 16 / 4, dn_want = (kD / 16) * dn_ks;
  bool ok = cnt[kE] == up_want && cnt[kE + 1 + kE] == dn_want;
  for (uint32_t e = 0; e < kE; ++e) {
    const bool c = chosen.count(e) != 0;
    ok = ok && cnt[e] == (c ? up_want : 0u) && cnt[kE + 1 + e] == (c ? dn_want : 0u);
  }
  detail = ": " + std::to_string(chosen.size()) + " distinct of " + std::to_string(M * kK) + " pairs + the shared";
  return ok;
}

// A tp card's planned list form (_U_PL, the 8- and 16-row lists): q4_moe_plan, gate||up into h, down into the fp32
// partials [M][11][2560]. xr: an _X3 binary's rotated x; h_in: the down over these h rows (no gate||up). `reps` > 0:
// the plan, gate||up and down 50 times a list, the median microseconds a block in `us`. `cut`: Control::cut_rows and,
// past 32 rows, cut_rows_hi (bit r: row r planned for no pair).
struct PlOut {
  std::vector<uint16_t> h;
  std::vector<uint32_t> part;
};
PlOut run_pl(Dev& d, const std::string& variant, uint32_t M, bool tbl, const Weights& W, const l0::Mem& rb,
             const l0::Mem& xb, const l0::Mem* xr, const std::vector<uint16_t>* h_in, int reps = 0, double* us = nullptr,
             uint64_t cut_rows = 0) {
  const uint32_t inter = qk::kTpInter;
  l0::Module mod(d.ctx, kernels::path(variant));
  l0::Mem plan = d.zeros(size_t(qk::wide_moe_plan_words(M, kK)) * 4),
          cut = d.up(std::vector<uint32_t>{uint32_t(cut_rows), uint32_t(cut_rows >> 32)});
  l0::Mem hb = h_in ? d.up(*h_in) : d.zeros(size_t(M) * kS * inter * 2), pb = d.zeros(size_t(M) * kS * kD * 4);
  l0::Kernel pk(mod, "q4_moe_plan"), gu(mod, "q4_moe_gate_up"), dn(mod, "q4_moe_down");
  if (tbl) {
    gu.indirect_host();
    dn.indirect_host();
  }
  pk.group_size(qk::wide_moe_plan_wg(M, kK));
  gu.group_size(qk::tp_moe_gate_up_wg());
  dn.group_size(qk::moe_down_union_wg());
  pk.arg_ptr(0, rb.ptr());
  pk.arg_ptr(1, plan.ptr());
  pk.arg_ptr(2, cut.ptr());
  const void* ga[5] = {plan.ptr(), xb.ptr(), W.gu(tbl), W.sh_gu.ptr(), hb.ptr()};
  for (uint32_t i = 0; i < 5; ++i) gu.arg_ptr(i, ga[i]);
  if (xr) gu.arg_ptr(5, xr->ptr());
  const void* da[5] = {plan.ptr(), hb.ptr(), W.dn(tbl), W.sh_dn.ptr(), pb.ptr()};
  for (uint32_t i = 0; i < 5; ++i) dn.arg_ptr(i, da[i]);
  // Flash-Next's planned form is the rows form's scalar chain: its grids' y x kRowsMoeChunks (the capture's)
  const uint32_t ch = qk::wide_moe_scalar(qk::kFlashNext) ? qk::kRowsMoeChunks : 1;
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  for (int i = 0; i < (reps ? 50 : 1); ++i) {
    list.launch(pk, 1, 1);
    if (!h_in) list.launch(gu, qk::tp_moe_gate_up_groups(), M * ch);
    list.launch(dn, kD / 16, (M * kK + 1 + kK) / (kK + 1) * ch);
  }
  list.close();
  std::vector<double> t;
  for (int r = 0; r < std::max(reps, 1); ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(list, &d.f);
    d.f.wait();
    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50);
  }
  std::sort(t.begin(), t.end());
  if (us) *us = t[t.size() / 2];
  return {d.read<uint16_t>(hb), d.read<uint32_t>(pb)};
}

// which: 0 both kernels, 1 gate||up alone, 2 down alone (over whatever h holds).
double time_pair(Dev& d, const std::string& variant, uint32_t M, bool tp, bool tbl, const Weights& W, const l0::Mem& rb,
                 const l0::Mem& xb, uint32_t inter, int reps, int which = 0, const l0::Mem* xr = nullptr) {
  l0::Module mod(d.ctx, kernels::path(variant));
  l0::Mem hb = d.zeros(size_t(M) * kS * inter * 2), yb = d.zeros(size_t(kS) * M * kD * 4);
  l0::Kernel gu(mod, "q4_moe_gate_up"), dn(mod, "q4_moe_down");
  if (tbl) {
    gu.indirect_host();
    dn.indirect_host();
  }
  gu.group_size(qk::moe_gate_up_wg());
  dn.group_size(variant.find("_U") != std::string::npos ? qk::moe_down_union_wg()
                : tp ? qk::tp_moe_down_wg() : qk::moe_down_wg());
  const void* ga[5] = {rb.ptr(), xb.ptr(), W.gu(tbl), W.sh_gu.ptr(), hb.ptr()};
  for (uint32_t i = 0; i < 5; ++i) gu.arg_ptr(i, ga[i]);
  if (xr) gu.arg_ptr(5, xr->ptr());
  const void* da[5] = {rb.ptr(), hb.ptr(), W.dn(tbl), W.sh_dn.ptr(), yb.ptr()};
  for (uint32_t i = 0; i < 5; ++i) dn.arg_ptr(i, da[i]);
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  for (int i = 0; i < 50; ++i) {   // 50 MoE blocks back to back (a verify's 48 layers)
    if (which != 2) list.launch(gu, kS * (2 * inter / 16 / 4), M);
    if (which != 1) list.launch(dn, kD / 16, M);
  }
  list.close();
  std::vector<double> t;
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(list, &d.f);
    d.f.wait();
    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::string(argv[1]) == "--time";
  const bool bench_rows32 = argc > 1 && std::string(argv[1]) == "--bench-moe-rows32";
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  Dev d;
  const Weights pp(d, qk::kInter, 900), tpw(d, qk::kTpInter, 950);
  for (uint32_t M = 2; M <= 4; ++M) {
    const l0::Mem xb = d.up(random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1000 + M));
    for (const Case& c : cases(M, 2000 + M)) {
      const l0::Mem rb = d.up(c.route);
      std::string bad;
      for (bool tbl : {false, true}) {
        const Out a = run(d, qk::moe_variant(M, false, tbl), M, false, tbl, false, pp, rb, xb, qk::kInter);
        const Out b = run(d, qk::moe_variant(M, false, tbl, true), M, false, tbl, false, pp, rb, xb, qk::kInter);
        if (!same(a, b)) bad += " " + qk::moe_variant(M, false, tbl, true);
      }
      for (bool tbl : {false, true}) {
        const Out a = run(d, qk::tp_moe_mail_variant(tbl, M), M, true, tbl, false, tpw, rb, xb, qk::kTpInter);
        const Out b = run(d, qk::tp_moe_mail_variant(tbl, M, true), M, true, tbl, false, tpw, rb, xb, qk::kTpInter);
        if (!same(a, b)) bad += " " + qk::tp_moe_mail_variant(tbl, M, true);
      }
      report("M " + std::to_string(M) + " " + c.name + ": h, y / the tp slots bitwise the per-row form",
             bad.empty(), bad.empty() ? " (2 one-card + 2 tp binaries)" : " - differ:" + bad);
      if (M == 4) {
        std::string det;
        const Out a = run(d, qk::moe_variant(M, false, true), M, false, true, false, pp, rb, xb, qk::kInter);
        const Out b = run(d, qk::moe_variant(M, false, true, true) + "_CNT", M, false, true, true, pp, rb, xb,
                          qk::kInter);
        report("M 4 " + c.name + ": one card, each chosen expert read once", counts_ok(b.cnt, c.route, M, qk::kInter, qk::kDnKs, det) && same(a, b), det);
        const Out t0 = run(d, qk::tp_moe_mail_variant(true, M), M, true, true, false, tpw, rb, xb, qk::kTpInter);
        const Out t1 = run(d, qk::tp_moe_mail_variant(true, M, true) + "_CNT", M, true, true, true, tpw, rb, xb,
                           qk::kTpInter);
        report("M 4 " + c.name + ": tp card 0, each chosen expert read once", counts_ok(t1.cnt, c.route, M, qk::kTpInter, 1, det) && same(t0, t1), det);
      }
    }
  }
  // the int3 binaries
  {
    const Weights3 w3(d, qk::kTpInter, 970);
    for (uint32_t M = 2; M <= 4; ++M) {
      const l0::Mem xb = d.up(random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1100 + M));
      const l0::Mem xr = d.up(random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1200 + M));   // any rows stand in for R x
      for (const Case& c : cases(M, 2100 + M)) {
        const l0::Mem rb = d.up(c.route);
        std::string bad;
        for (bool tbl : {false, true}) {
          const std::string pr = qk::tp_moe_mail_variant(tbl, M, false, false, qk::kFlashNext, true),
                            un = qk::tp_moe_mail_variant(tbl, M, true, false, qk::kFlashNext, true);
          const Out a = run(d, pr, M, true, tbl, false, w3.w3, rb, xb, qk::kTpInter, &xr);
          const Out b = run(d, un, M, true, tbl, false, w3.w3, rb, xb, qk::kTpInter, &xr);
          if (!same(a, b)) bad += " " + un;
        }
        report("int3 M " + std::to_string(M) + " " + c.name + ": h and the tp slots bitwise the per-row _X3",
               bad.empty(), bad.empty() ? " (direct + table)" : " - differ:" + bad);
      }
    }
    for (const uint32_t M : {8u, 16u}) {
      if (!std::ifstream(kernels::path(qk::tp_wide_moe_variant(M, false) + "_X3")).good()) continue;   // B70_VERIFY_M8
      const l0::Mem xb = d.up(random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1300 + M));
      const l0::Mem xr = d.up(random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1400 + M));
      for (const Case& c : cases(M, 2300 + M)) {
        const l0::Mem rb = d.up(c.route);
        for (bool tbl : {false, true}) {
          const std::string v4 = qk::tp_wide_moe_variant(M, tbl), v3 = v4 + "_X3";   // the table pass its _TBL binaries
          const PlOut a = run_pl(d, v3, M, tbl, w3.w3, rb, xb, &xr, nullptr);
          const PlOut r = run_pl(d, v4, M, tbl, w3.w4, rb, xr, nullptr, nullptr);   // every slot over x_rot
          const PlOut x = run_pl(d, v4, M, tbl, w3.w4, rb, xb, nullptr, nullptr);   // every slot over x
          bool hok = std::any_of(a.h.begin(), a.h.end(), [](uint16_t u) { return u != 0; });
          for (uint32_t m = 0; m < M; ++m)
            for (uint32_t s = 0; s < kS; ++s) {
              const size_t o = (size_t(m) * kS + s) * qk::kTpInter;
              const std::vector<uint16_t>& want = s == kK ? x.h : r.h;
              hok = hok && std::equal(a.h.begin() + o, a.h.begin() + o + qk::kTpInter, want.begin() + o);
            }
          const PlOut dn4 = run_pl(d, v4, M, tbl, w3.w4, rb, xb, nullptr, &a.h);   // the int4 down over the same h
          report("int3 " + v3 + (tbl ? " (table) " : " ") + c.name +
                     ": h the int4 form's (routed over x_rot, shared over x), the partials its down's",
                 hok && a.part == dn4.part);
        }
      }
    }
    // The 32- and 64-row lists (two to four groups of requests in one list, _U_PLR): every row's h and partials bitwise
    // the 16-row _U_PL's over the same route row (each 16 rows their own 16-row list), int4 and _X3, direct and table;
    // with rows cut (Control::cut_rows, past 32 rows cut_rows_hi too) every kept row the same and the cut rows' h and
    // partials not written. (The route cases' expert ids mod 512: their disjoint rows run past the 512 ids from row 10.)
    for (const uint32_t M : {32u, 64u}) {
      if (!std::ifstream(kernels::path(qk::tp_rows_moe_variant(M, false))).good()) continue;
      constexpr uint32_t H = 16;
      const uint32_t L = M / H;
      const std::vector<uint16_t> x = random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1600 + M),
                                  xr = random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1700 + M);
      const auto part_of = [](const std::vector<uint16_t>& v, uint32_t i) {
        return std::vector<uint16_t>(v.begin() + size_t(i) * H * kD, v.begin() + size_t(i + 1) * H * kD);
      };
      const l0::Mem xb = d.up(x), xrb = d.up(xr);
      std::vector<l0::Mem> xs, xrs;
      for (uint32_t i = 0; i < L; ++i) xs.push_back(d.up(part_of(x, i))), xrs.push_back(d.up(part_of(xr, i)));
      // rows 3, 17 and 30 cut, and at 64 rows 40 and 63 in the second word
      const uint64_t cut = (1ull << 3) | (1ull << 17) | (1ull << 30) | (M > 32 ? (1ull << 40) | (1ull << 63) : 0);
      const std::string cut_name = M > 32 ? "rows 3 / 17 / 30 / 40 / 63 cut" : "rows 3 / 17 / 30 cut";
      for (Case c : cases(M, 2600 + M)) {
        for (uint32_t m = 0; m < M; ++m)
          for (uint32_t k = 0; k < kK; ++k) c.route[m * kRw + qk::route::kIds + k] %= kE;
        const l0::Mem rb = d.up(c.route);
        std::vector<l0::Mem> rs;
        for (uint32_t i = 0; i < L; ++i)
          rs.push_back(d.up(std::vector<uint32_t>(c.route.begin() + size_t(i) * H * kRw,
                                                  c.route.begin() + size_t(i + 1) * H * kRw)));
        for (const bool x3 : {false, true})
          for (const bool tbl : {false, true}) {
            const std::string sfx = x3 ? "_X3" : "", vm = qk::tp_rows_moe_variant(M, tbl) + sfx,
                              v16 = qk::tp_wide_moe_variant(H, tbl) + sfx;
            const Weights& w = x3 ? w3.w3 : w3.w4;
            const PlOut a = run_pl(d, vm, M, tbl, w, rb, xb, x3 ? &xrb : nullptr, nullptr);
            std::vector<uint16_t> h;
            std::vector<uint32_t> part;
            for (uint32_t i = 0; i < L; ++i) {
              const PlOut b = run_pl(d, v16, H, tbl, w, rs[i], xs[i], x3 ? &xrs[i] : nullptr, nullptr);
              h.insert(h.end(), b.h.begin(), b.h.end());
              part.insert(part.end(), b.part.begin(), b.part.end());
            }
            const bool nz = std::any_of(a.part.begin(), a.part.end(), [](uint32_t u) { return u != 0; });
            // the cut rows: the others bitwise, the cut rows' h and partials left at 0
            const PlOut ac = run_pl(d, vm, M, tbl, w, rb, xb, x3 ? &xrb : nullptr, nullptr, 0, nullptr, cut);
            bool cok = true;
            const size_t hr = size_t(kS) * qk::kTpInter, pr = size_t(kS) * kD;
            for (uint32_t m = 0; m < M; ++m) {
              const bool gone = cut >> m & 1;
              for (size_t i = 0; i < hr; ++i) cok = cok && ac.h[m * hr + i] == (gone ? 0 : a.h[m * hr + i]);
              for (size_t i = 0; i < pr; ++i) cok = cok && ac.part[m * pr + i] == (gone ? 0u : a.part[m * pr + i]);
            }
            report(vm + " " + c.name + ": h and partials bitwise the 16-row " + v16 + "'s rows; " + cut_name,
                   nz && a.h == h && a.part == part && cok,
                   std::string(a.h == h ? "" : " (h differs)") + (a.part == part ? "" : " (partials differ)") +
                       (cok ? "" : " (cut rows)"));
          }
      }
      if (bench_rows32 && M == 32) {
        const l0::Mem &xb0 = xs[0], &xb1 = xs[1], &xr0 = xrs[0], &xr1 = xrs[1];   // one 32-row list against two 16-row lists over the same rows (the random case)
        Case c = cases(M, 2700)[4];
        const l0::Mem rb = d.up(c.route);
        const l0::Mem r0 = d.up(std::vector<uint32_t>(c.route.begin(), c.route.begin() + H * kRw));
        const l0::Mem r1 = d.up(std::vector<uint32_t>(c.route.begin() + H * kRw, c.route.end()));
        for (const bool x3 : {false, true}) {
          const std::string sfx = x3 ? "_X3" : "", v32 = qk::tp_rows_moe_variant(M, false) + sfx,
                            v16 = qk::tp_wide_moe_variant(H, false) + sfx;
          const Weights& w = x3 ? w3.w3 : w3.w4;
          {
            l0::Module mod(d.ctx, kernels::path(v32));
            for (const char* e : {"q4_moe_plan", "q4_moe_gate_up", "q4_moe_down", "q4_moe_finish_part"}) {
              l0::Kernel k(mod, e);
              ze_kernel_properties_t pr{};
              pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
              zeKernelGetProperties(k.handle(), &pr);
              std::printf("  %s %s: spill %u B, private %u B, local %u B\n", v32.c_str(), e, pr.spillMemSize,
                          pr.privateMemSize, pr.localMemSize);
            }
          }
          double a = 0, b0 = 0, b1 = 0;
          run_pl(d, v32, M, false, w, rb, xb, x3 ? &xrb : nullptr, nullptr, 9, &a);   // the warm-up
          run_pl(d, v32, M, false, w, rb, xb, x3 ? &xrb : nullptr, nullptr, 9, &a);
          run_pl(d, v16, H, false, w, r0, xb0, x3 ? &xr0 : nullptr, nullptr, 9, &b0);
          run_pl(d, v16, H, false, w, r1, xb1, x3 ? &xr1 : nullptr, nullptr, 9, &b1);
          std::printf("  bench-moe-rows32%s: one 32-row list %.1f us, two 16-row lists %.1f + %.1f = %.1f us a MoE "
                      "block (x%.3f)\n", x3 ? " int3" : " int4", a, b0, b1, b0 + b1, a / (b0 + b1));
        }
      }
    }
    if (timing) {   // x stands in for x_rot (the bytes read are the same)
      for (const uint32_t M : {4u, 8u, 16u}) {
        const l0::Mem xb = d.up(random_bf16(size_t(M) * kD, -0.5f, 0.5f, 1500 + M));
        const l0::Mem rb = d.up(cases(M, 2500 + M)[4].route);   // the random case
        for (bool tbl : {false, true}) {
          if (M == 4) {
            const std::string a = qk::tp_moe_mail_variant(tbl, 4, true), b = qk::tp_moe_mail_variant(tbl, 4, true, false, qk::kFlashNext, true);
            const double ta = time_pair(d, a, 4, true, tbl, w3.w4, rb, xb, qk::kTpInter, 9);
            const double tb = time_pair(d, b, 4, true, tbl, w3.w3, rb, xb, qk::kTpInter, 9, 0, &xb);
            std::printf("  time int3 M 4 tp card 0%s: int4 union %.1f us, int3 union %.1f us a MoE block (x%.3f)\n",
                        tbl ? " table" : " direct", ta, tb, tb / ta);
            continue;
          }
          const std::string v4 = qk::tp_wide_moe_variant(M, tbl), v3 = v4 + "_X3";
          if (!std::ifstream(kernels::path(v3)).good()) continue;
          double ta = 0, tb = 0;
          run_pl(d, v4, M, tbl, w3.w4, rb, xb, nullptr, nullptr, 9, &ta);
          run_pl(d, v3, M, tbl, w3.w3, rb, xb, &xb, nullptr, 9, &tb);
          std::printf("  time int3 M %u tp card 0%s: int4 planned %.1f us, int3 planned %.1f us a MoE block (x%.3f)\n",
                      M, tbl ? " table" : " direct", ta, tb, tb / ta);
        }
      }
    }
  }
  if (timing) {
    for (const std::string& v : {qk::moe_variant(4, false), qk::moe_variant(4, false, false, true), qk::tp_moe_mail_variant(false, 4),
                                 qk::tp_moe_mail_variant(false, 4, true)}) {
      l0::Module mod(d.ctx, kernels::path(v));
      for (const char* e : {"q4_moe_gate_up", "q4_moe_down"}) {
        l0::Kernel k(mod, e);
        ze_kernel_properties_t pr{};
        pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        zeKernelGetProperties(k.handle(), &pr);
        std::printf("  %s %s: spill %u B, private %u B, local %u B\n", v.c_str(), e, pr.spillMemSize, pr.privateMemSize,
                    pr.localMemSize);
      }
    }
    // M 4 on the random case (about 0.6 distinct experts a pair), every expert in VRAM and with the host ones
    const std::vector<Case> cs = cases(4, 2004);
    const l0::Mem xb = d.up(random_bf16(size_t(4) * kD, -0.5f, 0.5f, 1004));
    for (int ci : {4, 0, 2})
    for (bool tp : {false, true})
      for (bool tbl : {false, true}) {
        if (ci != 4 && tbl) continue;   // the route shapes beside random: VRAM only
        const l0::Mem rb = d.up(cs[ci].route);
        std::printf("  [%s]", cs[ci].name.c_str());
        const Weights& W = tp ? tpw : pp;
        const uint32_t I = tp ? qk::kTpInter : qk::kInter;
        const std::string a = tp ? qk::tp_moe_mail_variant(tbl, 4) : qk::moe_variant(4, false, tbl);
        const std::string b = tp ? qk::tp_moe_mail_variant(tbl, 4, true) : qk::moe_variant(4, false, tbl, true);
        double ta = 0, tb = 0;
        for (int r = 0; r < 3; ++r) {   // interleaved pairs after the first round's warm-up
          const double x = time_pair(d, a, 4, tp, tbl, W, rb, xb, I, 9), y = time_pair(d, b, 4, tp, tbl, W, rb, xb, I, 9);
          if (r > 0) {
            ta += x / 2;
            tb += y / 2;
          }
        }
        std::printf("  time M 4 %s%s: per-row %.1f us, union %.1f us a MoE block (x%.3f)", tp ? "tp card 0" : "one card",
                    tbl ? " table (ids % 5 in host memory)" : " direct", ta, tb, tb / ta);
        for (int which : {1, 2})
          std::printf("; %s per-row %.1f / union %.1f us", which == 1 ? "gate||up" : "down",
                      time_pair(d, a, 4, tp, tbl, W, rb, xb, I, 9, which), time_pair(d, b, 4, tp, tbl, W, rb, xb, I, 9, which));
        std::printf("\n");
      }
  }
  if (failures) {
    std::printf("qwen4exp_moe_union_test: %d FAILED\n", failures);
    return 1;
  }
  std::printf("qwen4exp_moe_union_test OK\n");
  return 0;
}
