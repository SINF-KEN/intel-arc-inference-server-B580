// The union MoE with its schedule (src/kernels/qwen4exp/q4_moe_union.cl UNION_PLAN: the 8-row lists' and the 16-row
// list's _U_PL, one card and a tensor-parallel card, and the several-request list's _PLR) at a shape set's widths, on
// random int4 expert blocks (layout 1), random rows and routes: q4_moe_plan, gate||up, the down into fp32 partials and
// the combine (one card: q4_moe_finish into y; a tp card: q4_moe_finish_part into the card's sums).
//   default    every 5..8-row list's y / sums bitwise the 16-row list's first rows on the same routes (each pair's
//              gate||up is its own row of the DPAS, or of the scalar chain where qk::wide_moe_scalar, each slot's
//              partial its own row's)
//   --ref DIR  every binary also bitwise the same-named binary in DIR (another build's kernel directory: a build
//              change against main's); with --time each binary's MoE block timed against DIR's on the random routes
//              (their union of experts well past the L2 at every row count) and on every row's same experts: a list of
//              48 blocks (a verify's layers), 3 warm-up replays, then 3 rounds of 20 replays A / B interleaved; the
//              median round in us a block, then the same for a list of 48 downs alone (the block's down) and of 48
//              plans alone
//   cut rows   (always) each 16-row binary with rows cut (Control::cut_rows: four 4-row runs at K 1 / 3 / 0 / 2, and
//              two 8-row runs at K 4 / 2): every kept row's h and y / sums bitwise the uncut block's; with --time the
//              cut block against the uncut one (no --ref needed), random routes and every row's same experts
//   32 / 64    (always, q4m) the tp card's 32- and 64-row lists (the rows form): each row's sums bitwise the 16-row
//              list's on the same rows, and at 64 rows the kept rows bitwise with rows cut in both cut words; with
//              --time one 32- or 64-row block against the 16-row blocks
// --set q4m (default) | flash-next. Needs a B70, no checkpoint; exit 77 (SKIP) without a GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "cpu/expert_q4.h"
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
constexpr uint32_t kRw = qk::route::kWords, kBlocks = 48;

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
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, v.size() * sizeof(T));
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
uint32_t bf_bits(float x) { return uint32_t(common::f32_to_bf16(x)) << 16; }

// One width's experts: every id its own random blocks (gate||up, down), the table row (u64 [2 E]: gate||up, then
// down), the shared expert.
struct Weights {
  size_t gub, dnb;   // u32 words of one expert's blocks
  l0::Mem gu, dn, table, sh_gu, sh_dn;
  Weights(Dev& d, const qk::Q4Shapes& sh, uint32_t inter, uint32_t seed)
      : gub(size_t(2 * inter / 16) * (sh.hidden / 64) * 136),
        dnb(size_t(sh.hidden / 16) * (inter / 64) * 136),
        gu(d.up(random_blocks(gub * sh.experts, seed))),
        dn(d.up(random_blocks(dnb * sh.experts, seed + 1))),
        table(d.ctx, l0::MemKind::Device, size_t(2) * sh.experts * 8),
        sh_gu(d.up(random_blocks(gub, seed + 4))),
        sh_dn(d.up(random_blocks(dnb, seed + 5))) {
    std::vector<uint64_t> row(2 * sh.experts);
    for (uint32_t e = 0; e < sh.experts; ++e) {
      row[e] = reinterpret_cast<uint64_t>(static_cast<const uint8_t*>(gu.ptr()) + gub * 4 * e);
      row[sh.experts + e] = reinterpret_cast<uint64_t>(static_cast<const uint8_t*>(dn.ptr()) + dnb * 4 * e);
    }
    d.imm.copy(table.ptr(), row.data(), row.size() * 8);
  }
};

// [rows][32] route words: top_k distinct ids a row (random, or every row the same ids), bf16 weights, the shared gate.
std::vector<uint32_t> routes(const qk::Q4Shapes& sh, uint32_t rows, bool same, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> wd(0.02f, 0.3f), gd(0.1f, 0.9f);
  std::vector<uint32_t> ids(sh.experts), out;
  for (uint32_t e = 0; e < sh.experts; ++e) ids[e] = e;
  for (uint32_t m = 0; m < rows; ++m) {
    if (!same || m == 0) std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<uint32_t> r(kRw, 0);
    for (uint32_t k = 0; k < sh.top_k; ++k) {
      r[qk::route::kIds + k] = ids[k];
      r[qk::route::kWeights + k] = bf_bits(wd(rng));
    }
    r[qk::route::kSharedGate] = bf_bits(gd(rng));
    out.insert(out.end(), r.begin(), r.end());
  }
  return out;
}

struct Form {
  std::string name;
  unsigned M;
  bool tp, tbl, rows;   // rows: the rows form (_PLR, or a wide_moe_scalar set's _PL: its grids' y x kRowsMoeChunks)
};

// One binary's launches of a MoE block, bound to its buffers.
struct Block {
  std::unique_ptr<l0::Module> mod;
  std::vector<l0::Kernel> k;   // plan, gate||up, down, finish (_part)
  l0::Mem plan, h, part, y, cut;
  Block(Dev& d, const std::string& dir, const Form& f, const qk::Q4Shapes& sh, const Weights& W, const l0::Mem& rb,
        const l0::Mem& xb, uint64_t cut_rows = 0)
      : mod(std::make_unique<l0::Module>(d.ctx, dir + "/" + f.name + ".bin")),
        plan(d.zeros(size_t(qk::wide_moe_plan_words(f.M, sh.top_k)) * 4)),
        h(d.zeros(size_t(f.M) * sh.slots() * (f.tp ? qk::tp_inter(sh) : sh.inter) * 2)),
        part(d.zeros(size_t(f.M) * (sh.top_k + 1 + (f.tp ? 2 : 0)) * sh.hidden * 4)),
        y(d.zeros(size_t(f.M) * sh.hidden * 2)),
        cut(d.up(std::vector<uint32_t>{uint32_t(cut_rows), uint32_t(cut_rows >> 32)})) {
    for (const char* e : {"q4_moe_plan", "q4_moe_gate_up", "q4_moe_down", f.tp ? "q4_moe_finish_part" : "q4_moe_finish"})
      k.emplace_back(*mod, e);
    for (l0::Kernel& x : k)
      if (f.tbl) x.indirect_host();
    k[0].group_size(qk::wide_moe_plan_wg(f.M, sh.top_k));
    k[0].arg_ptr(0, rb.ptr());
    k[0].arg_ptr(1, plan.ptr());
    k[0].arg_ptr(2, cut.ptr());
    k[1].group_size(f.tp ? qk::tp_moe_gate_up_wg() : qk::moe_gate_up_wg(sh));
    const auto* tb = static_cast<const uint8_t*>(W.table.ptr());
    const void* ga[5] = {plan.ptr(), xb.ptr(), f.tbl ? tb : W.gu.ptr(), W.sh_gu.ptr(), h.ptr()};
    for (uint32_t i = 0; i < 5; ++i) k[1].arg_ptr(i, ga[i]);
    k[2].group_size(qk::moe_down_union_wg(sh));
    const void* da[5] = {plan.ptr(), h.ptr(), f.tbl ? tb + size_t(sh.experts) * 8 : W.dn.ptr(), W.sh_dn.ptr(),
                         part.ptr()};
    for (uint32_t i = 0; i < 5; ++i) k[2].arg_ptr(i, da[i]);
    k[3].group_size(qk::kWideMoeFinishWg);
    k[3].arg_ptr(0, rb.ptr());
    k[3].arg_ptr(1, part.ptr());
    k[3].arg_ptr(2, f.tp ? static_cast<const uint8_t*>(part.ptr()) + size_t(f.M) * (sh.top_k + 1) * sh.hidden * 4
                         : y.ptr());
  }
  void append(l0::CmdList& list, const Form& f, const qk::Q4Shapes& sh, bool down_only = false,
              bool plan_only = false) {
    const uint32_t ch = f.rows ? qk::kRowsMoeChunks : 1;
    if (plan_only) {
      list.launch(k[0], 1);
      return;
    }
    if (!down_only) {
      list.launch(k[0], 1);
      list.launch(k[1], f.tp ? qk::tp_moe_gate_up_groups(sh) : qk::moe_gate_up_groups(sh), f.M * ch);
    }
    list.launch(k[2], sh.hidden / 16, (f.M * sh.top_k + 1 + sh.top_k) / (sh.top_k + 1) * ch);
    if (!down_only) list.launch(k[3], sh.hidden / qk::kWideMoeFinishWg, f.M);
  }
};

struct Out {
  std::vector<uint16_t> h, y;
  std::vector<uint32_t> sums, plan;
};
Out run(Dev& d, const std::string& dir, const Form& f, const qk::Q4Shapes& sh, const Weights& W, const l0::Mem& rb,
        const l0::Mem& xb, uint64_t cut_rows = 0) {
  Block b(d, dir, f, sh, W, rb, xb, cut_rows);
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  b.append(list, f, sh);
  list.close();
  d.q.execute(list, &d.f);
  d.f.wait();
  Out o;
  o.h = d.read<uint16_t>(b.h);
  o.plan = d.read<uint32_t>(b.plan);
  if (f.tp) {
    const std::vector<uint32_t> p = d.read<uint32_t>(b.part);
    o.sums.assign(p.begin() + size_t(f.M) * (sh.top_k + 1) * sh.hidden, p.end());
  } else {
    o.y = d.read<uint16_t>(b.y);
  }
  return o;
}
bool written(const Out& o) {
  const auto nz = [](const auto& v) { return std::any_of(v.begin(), v.end(), [](auto x) { return x != 0; }); };
  return nz(o.h) && (nz(o.y) || nz(o.sums));
}

// The M-row list's y / sums against the 16-row list's first M rows (both row-major: [rows][hidden] bf16, [rows][2][hidden]
// fp32).
bool rows_match(const Out& a, const Out& b) {
  return std::equal(a.y.begin(), a.y.end(), b.y.begin()) && std::equal(a.sums.begin(), a.sums.end(), b.sums.begin());
}

double time_list(Dev& d, l0::CmdList& list) {
  const auto t0 = std::chrono::steady_clock::now();
  d.q.execute(list, &d.f);
  d.f.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kBlocks;
}
}  // namespace

int main(int argc, char** argv) {
  std::string ref, set = "q4m";
  bool timing = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--ref" && i + 1 < argc) {
      ref = argv[++i];
    } else if (a == "--set" && i + 1 < argc) {
      set = argv[++i];
    } else if (a == "--time") {
      timing = true;
    } else {
      std::fprintf(stderr, "usage: qwen4exp_moe_plan_test [--set q4m|flash-next] [--ref DIR] [--time]\n");
      return 2;
    }
  }
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  const qk::Q4Shapes& sh = set == "flash-next" ? qk::kFlashNext : qk::kQwen4Moe;
  const std::string dir = kernels::kernel_dir();
  Dev d;
  std::vector<Form> forms;
  for (unsigned M : {5u, 6u, 7u, 8u, 16u})
    for (bool tp : {false, true})
      for (bool tbl : {false, true})
        forms.push_back({tp ? qk::tp_wide_moe_variant(M, tbl, false, sh) : qk::wide_moe_variant(M, tbl, false, sh), M,
                         tp, tbl, qk::wide_moe_scalar(sh)});
  for (bool tbl : {false, true}) forms.push_back({qk::rows_moe_variant(16, tbl, sh), 16, false, tbl, true});
  if (set == "q4m")   // the 8-row rows form: two requests' verifies beside the drafter
    for (bool tbl : {false, true}) forms.push_back({qk::rows_moe_variant(8, tbl, sh), 8, false, tbl, true});

  const Weights one(d, sh, sh.inter, 900), half(d, sh, qk::tp_inter(sh), 950);
  const l0::Mem xb = d.up([&] {
    std::mt19937 rng(1000);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<uint16_t> v(size_t(16) * sh.hidden);
    for (uint16_t& e : v) e = common::f32_to_bf16(u(rng));
    return v;
  }());
  for (bool same : {false, true}) {
    const l0::Mem rb = d.up(routes(sh, 16, same, same ? 7 : 3));
    const char* rname = same ? "same experts every row" : "random routes";
    for (bool tp : {false, true})
      for (bool tbl : {false, true}) {
        const Weights& W = tp ? half : one;
        const Form wide{tp ? qk::tp_wide_moe_variant(16, tbl, false, sh) : qk::wide_moe_variant(16, tbl, false, sh), 16, tp,
                        tbl, qk::wide_moe_scalar(sh)};
        const Out w = run(d, dir, wide, sh, W, rb, xb);
        std::string bad;
        for (unsigned M : {5u, 6u, 7u, 8u}) {
          const Form f{tp ? qk::tp_wide_moe_variant(M, tbl, false, sh) : qk::wide_moe_variant(M, tbl, false, sh), M, tp, tbl,
                       qk::wide_moe_scalar(sh)};
          const Out o = run(d, dir, f, sh, W, rb, xb);
          if (!written(o) || !rows_match(o, w)) bad += " " + f.name;
        }
        report(std::string(sh.name) + (tp ? " tp card" : " one card") + (tbl ? " table" : " direct") + ", " + rname +
                   ": the 5..8-row lists' rows bitwise the 16-row list's",
               bad.empty() && written(w), bad.empty() ? "" : " - differ:" + bad);
      }
    if (ref.empty()) continue;
    std::string bad;
    for (const Form& f : forms) {
      const Weights& W = f.tp ? half : one;
      const Out a = run(d, ref, f, sh, W, rb, xb), b = run(d, dir, f, sh, W, rb, xb);
      if (!written(a) || a.h != b.h || a.y != b.y || a.sums != b.sums || a.plan != b.plan) bad += " " + f.name;
    }
    // the CPU route's plan (_CPU): the first half of the experts' gate||up blocks taken as the host mirror, dec[n] =
    // n / 2 of the n host experts to the CPU
    if (sh.experts == qk::kFlashNext.experts) {
      const l0::Mem dec = d.up([&] {
        std::vector<uint32_t> v(16 * sh.top_k + 1);
        for (uint32_t n = 0; n < v.size(); ++n) v[n] = n / 2;
        return v;
      }());
      std::string bad_cpu;
      for (unsigned M : {5u, 6u, 7u, 8u, 16u})
        for (bool tp : {false, true}) {
          const Weights& W = tp ? half : one;
          const std::string name =
              tp ? qk::tp_wide_moe_variant(M, true, true, sh) : qk::wide_moe_variant(M, true, true, sh);
          std::vector<uint32_t> got[2];
          for (int side = 0; side < 2; ++side) {
            l0::Module mod(d.ctx, (side ? dir : ref) + "/" + name + ".bin");
            l0::Kernel k(mod, "q4_moe_plan");
            k.indirect_host();
            k.group_size(qk::wide_moe_plan_wg(M, sh.top_k));
            l0::Mem plan = d.zeros(size_t(qk::wide_moe_plan_words(M, sh.top_k)) * 4), cut = d.zeros(4);
            k.arg_ptr(0, rb.ptr());
            k.arg_ptr(1, plan.ptr());
            k.arg_ptr(2, cut.ptr());
            k.arg_ptr(3, W.table.ptr());
            k.arg<uint64_t>(4, reinterpret_cast<uint64_t>(W.gu.ptr()));
            k.arg<uint64_t>(5, uint64_t(W.gub) * 4 * (sh.experts / 2));
            k.arg_ptr(6, dec.ptr());
            l0::CmdList list = l0::CmdList::regular(d.ctx);
            list.launch(k, 1);
            list.close();
            d.q.execute(list, &d.f);
            d.f.wait();
            got[side] = d.read<uint32_t>(plan);
          }
          if (got[0] != got[1] || got[1][0] == 0) bad_cpu += " " + name;
        }
      report(std::string(sh.name) + ", " + rname + ": every _CPU plan bitwise " + ref + "'s", bad_cpu.empty(),
             bad_cpu.empty() ? "" : " - differ:" + bad_cpu);
    }
    report(std::string(sh.name) + ", " + rname + ": every planned MoE binary bitwise " + ref + "'s", bad.empty(),
           bad.empty() ? " (" + std::to_string(forms.size()) + " binaries)" : " - differ:" + bad);
  }
  if (timing && !ref.empty()) {
    // the A / B median of 3 rounds of 20 replays, in us a list entry
    const auto ab = [&](l0::CmdList& la, l0::CmdList& lb, double& a, double& b) {
      for (int w = 0; w < 3; ++w) {
        time_list(d, la);
        time_list(d, lb);
      }
      std::vector<double> ra, rbt;
      for (int r = 0; r < 3; ++r) {
        std::vector<double> ta, tb;
        for (int i = 0; i < 20; ++i) {
          ta.push_back(time_list(d, la));
          tb.push_back(time_list(d, lb));
        }
        std::sort(ta.begin(), ta.end());
        std::sort(tb.begin(), tb.end());
        ra.push_back(ta[10]);
        rbt.push_back(tb[10]);
      }
      std::sort(ra.begin(), ra.end());
      std::sort(rbt.begin(), rbt.end());
      a = ra[1];
      b = rbt[1];
    };
    for (bool same : {false, true}) {
      const l0::Mem rb = d.up(routes(sh, 16, same, same ? 7 : 3));
      for (const Form& f : forms) {
        const Weights& W = f.tp ? half : one;
        Block ba(d, ref, f, sh, W, rb, xb), bb(d, dir, f, sh, W, rb, xb);
        l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
        l0::CmdList da = l0::CmdList::regular(d.ctx), db = l0::CmdList::regular(d.ctx);
        l0::CmdList pa = l0::CmdList::regular(d.ctx), pb = l0::CmdList::regular(d.ctx);
        for (uint32_t i = 0; i < kBlocks; ++i) {
          ba.append(la, f, sh);
          bb.append(lb, f, sh);
          ba.append(da, f, sh, true);
          bb.append(db, f, sh, true);
          ba.append(pa, f, sh, false, true);
          bb.append(pb, f, sh, false, true);
        }
        for (l0::CmdList* l : {&la, &lb, &da, &db, &pa, &pb}) l->close();
        double a, b, a_dn, b_dn, a_pl, b_pl;
        ab(la, lb, a, b);   // also leaves each block's plan and h for its downs
        ab(da, db, a_dn, b_dn);
        ab(pa, pb, a_pl, b_pl);
        std::printf("  time %s, %s: ref %.2f us, this build %.2f us a MoE block (x%.3f); down %.2f -> %.2f us (x%.3f); "
                    "plan %.2f -> %.2f us (x%.3f)\n",
                    f.name.c_str(), same ? "same experts" : "random routes", a, b, b / a, a_dn, b_dn, b_dn / a_dn, a_pl,
                    b_pl, b_pl / a_pl);
      }
    }
  }
  // the cut rows: each 16-row binary's kept rows bitwise its uncut block's, the cut block timed against the uncut one
  struct Cut {
    const char* name;
    uint32_t bits;
  };
  const Cut cuts[] = {{"4 runs at K 1/3/0/2", (3u << 2) | (7u << 9) | (1u << 15)},
                      {"2 runs at K 4/2", (7u << 5) | (31u << 11)}};
  // row r of a [M][..] vector, a and b equal there
  const auto row_eq = [](const auto& a, const auto& b, uint32_t M, uint32_t r) {
    const size_t n = a.size() / M;
    return std::equal(a.begin() + r * n, a.begin() + (r + 1) * n, b.begin() + r * n);
  };
  const auto kept_match = [&](const Out& a, const Out& b, const Form& f, uint32_t bits) {
    for (uint32_t r = 0; r < f.M; ++r)
      if (!(bits >> r & 1) &&
          !(row_eq(a.h, b.h, f.M, r) && row_eq(a.y, b.y, f.M, r) && row_eq(a.sums, b.sums, f.M, r)))
        return false;
    return true;
  };
  for (bool same : {false, true}) {
    const l0::Mem rb = d.up(routes(sh, 16, same, same ? 7 : 3));
    for (const Form& f : forms) {
      if (f.M != 16) continue;
      const Weights& W = f.tp ? half : one;
      const Out full = run(d, dir, f, sh, W, rb, xb);
      for (const Cut& c : cuts) {
        const Out o = run(d, dir, f, sh, W, rb, xb, c.bits);
        report(f.name + ", " + (same ? "same experts" : "random routes") + ", " + c.name +
                   " cut: the kept rows bitwise",
               written(o) && kept_match(o, full, f, c.bits));
        if (!timing) continue;
        Block ba(d, dir, f, sh, W, rb, xb), bb(d, dir, f, sh, W, rb, xb, c.bits);
        l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
        for (uint32_t i = 0; i < kBlocks; ++i) {
          ba.append(la, f, sh);
          bb.append(lb, f, sh);
        }
        la.close();
        lb.close();
        for (int w = 0; w < 3; ++w) time_list(d, la), time_list(d, lb);
        std::vector<double> ra, rc;
        for (int r = 0; r < 3; ++r) {
          std::vector<double> ta, tb;
          for (int i = 0; i < 20; ++i) ta.push_back(time_list(d, la)), tb.push_back(time_list(d, lb));
          std::sort(ta.begin(), ta.end());
          std::sort(tb.begin(), tb.end());
          ra.push_back(ta[10]);
          rc.push_back(tb[10]);
        }
        std::sort(ra.begin(), ra.end());
        std::sort(rc.begin(), rc.end());
        std::printf("  time %s, %s, %s cut: %.2f -> %.2f us a MoE block (x%.3f)\n", f.name.c_str(),
                    same ? "same experts" : "random routes", c.name, ra[1], rc[1], rc[1] / ra[1]);
      }
    }
  }
  // the tp card's 32- and 64-row lists (the rows form, _U_PLR): each row's sums bitwise the 16-row list's over the same
  // rows, each 16 rows one 16-row list; at 64 rows also rows cut in both cut words (cut_rows, cut_rows_hi), every kept
  // row the uncut list's; with --time one 32- or 64-row block against the 16-row blocks. Qwen4-35B-A3B's: Flash-Next's
  // lists are checked in qwen4exp_moe_union_test
  if (set == "q4m") {
    for (const unsigned M : {32u, 64u}) {
      const unsigned L = M / 16;
      std::mt19937 rng(1100 + M);
      std::uniform_real_distribution<float> u(-0.5f, 0.5f);
      std::vector<uint16_t> xm(size_t(M) * sh.hidden);
      for (uint16_t& e : xm) e = common::f32_to_bf16(u(rng));
      const size_t xh = size_t(16) * sh.hidden;
      const l0::Mem xmb = d.up(xm);
      std::vector<l0::Mem> xs;
      for (unsigned i = 0; i < L; ++i)
        xs.push_back(d.up(std::vector<uint16_t>(xm.begin() + i * xh, xm.begin() + (i + 1) * xh)));
      for (bool same : {false, true}) {
        const std::vector<uint32_t> rm = routes(sh, M, same, same ? 17 + M : 13 + M);
        const size_t rh = rm.size() / L;
        const l0::Mem rbm = d.up(rm);
        std::vector<l0::Mem> rs;
        for (unsigned i = 0; i < L; ++i)
          rs.push_back(d.up(std::vector<uint32_t>(rm.begin() + i * rh, rm.begin() + (i + 1) * rh)));
        const char* rname = same ? "same experts" : "random routes";
        for (bool tbl : {false, true}) {
          const Form w16{qk::tp_wide_moe_variant(16, tbl, false, sh), 16, true, tbl, false};
          const Form rmf{qk::tp_rows_moe_variant(M, tbl, sh), M, true, tbl, true};
          std::vector<Out> lists;
          std::vector<uint32_t> all;
          bool ok = true;
          for (unsigned i = 0; i < L; ++i) {
            lists.push_back(run(d, dir, w16, sh, half, rs[i], xs[i]));
            ok = ok && written(lists.back());
            all.insert(all.end(), lists.back().sums.begin(), lists.back().sums.end());
          }
          const Out o = run(d, dir, rmf, sh, half, rbm, xmb);
          ok = ok && written(o) && o.sums == all;
          if (tbl) {   // the 16-row rows form on the tp card: the wide form's bitwise
            const Out r16 = run(d, dir, {qk::tp_rows_moe_variant(16, true, sh), 16, true, true, true}, sh, half, rs[0],
                                xs[0]);
            ok = ok && r16.sums == lists[0].sums;
          }
          report(rmf.name + ", " + rname + ": each row's sums bitwise the 16-row list's", ok);
          if (M == 64) {   // rows 3, 17, 30, 40 and 63 cut: the kept rows' h and sums the uncut list's
            const uint64_t cut = (1ull << 3) | (1ull << 17) | (1ull << 30) | (1ull << 40) | (1ull << 63);
            const Out c = run(d, dir, rmf, sh, half, rbm, xmb, cut);
            bool kept = written(c);
            const size_t hn = c.h.size() / M, sn = c.sums.size() / M;
            for (unsigned r = 0; r < M; ++r)
              if (!(cut >> r & 1))
                kept = kept && std::equal(c.h.begin() + r * hn, c.h.begin() + (r + 1) * hn, o.h.begin() + r * hn) &&
                       std::equal(c.sums.begin() + r * sn, c.sums.begin() + (r + 1) * sn, o.sums.begin() + r * sn);
            report(rmf.name + ", " + rname + ", rows 3 / 17 / 30 / 40 / 63 cut: the kept rows bitwise", kept);
          }
          if (!timing) continue;
          std::vector<std::unique_ptr<Block>> as;
          for (unsigned i = 0; i < L; ++i) as.push_back(std::make_unique<Block>(d, dir, w16, sh, half, rs[i], xs[i]));
          Block b(d, dir, rmf, sh, half, rbm, xmb);
          l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
          for (uint32_t i = 0; i < kBlocks; ++i) {
            for (auto& a : as) a->append(la, w16, sh);
            b.append(lb, rmf, sh);
          }
          la.close();
          lb.close();
          for (int w = 0; w < 3; ++w) time_list(d, la), time_list(d, lb);
          std::vector<double> ra, rc;
          for (int r = 0; r < 3; ++r) {
            std::vector<double> ta, tb;
            for (int i = 0; i < 20; ++i) ta.push_back(time_list(d, la)), tb.push_back(time_list(d, lb));
            std::sort(ta.begin(), ta.end());
            std::sort(tb.begin(), tb.end());
            ra.push_back(ta[10]);
            rc.push_back(tb[10]);
          }
          std::sort(ra.begin(), ra.end());
          std::sort(rc.begin(), rc.end());
          std::printf("  time %s, %s: %u 16-row blocks %.2f us, one %u-row block %.2f us (x%.3f)\n", rmf.name.c_str(),
                      rname, L, ra[1], M, rc[1], rc[1] / ra[1]);
        }
      }
    }
  }
  // one card's 32-row list over five to eight requests beside the drafter (the rows form, _U_PLR): each row's sums
  // bitwise the one-card 16-row rows form's over the same rows, its two halves one 16-row list each; with --time one
  // 32-row block against the two 16-row blocks. Qwen4-35B-A3B's (Flash-Next's rows form is not built past 16 rows)
  if (set == "q4m") {
    std::mt19937 rng(1200);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::vector<uint16_t> x32(size_t(32) * sh.hidden);
    for (uint16_t& e : x32) e = common::f32_to_bf16(u(rng));
    const size_t xh = size_t(16) * sh.hidden;
    const l0::Mem x32b = d.up(x32), x_lo = d.up(std::vector<uint16_t>(x32.begin(), x32.begin() + xh)),
                  x_hi = d.up(std::vector<uint16_t>(x32.begin() + xh, x32.end()));
    for (bool same : {false, true}) {
      const std::vector<uint32_t> r32 = routes(sh, 32, same, same ? 19 : 23);
      const size_t rh = r32.size() / 2;
      const l0::Mem rb32 = d.up(r32), rb_lo = d.up(std::vector<uint32_t>(r32.begin(), r32.begin() + rh)),
                    rb_hi = d.up(std::vector<uint32_t>(r32.begin() + rh, r32.end()));
      const char* rname = same ? "same experts" : "random routes";
      for (bool tbl : {false, true}) {
        const Form r16f{qk::rows_moe_variant(16, tbl, sh), 16, false, tbl, true};
        const Form r32f{qk::rows_moe_variant(32, tbl, sh), 32, false, tbl, true};
        const Out lo = run(d, dir, r16f, sh, one, rb_lo, x_lo), hi = run(d, dir, r16f, sh, one, rb_hi, x_hi);
        const Out o = run(d, dir, r32f, sh, one, rb32, x32b);
        std::vector<uint32_t> both = lo.sums;
        both.insert(both.end(), hi.sums.begin(), hi.sums.end());
        report(r32f.name + ", " + rname + ": each row's sums bitwise the 16-row list's",
               written(o) && written(lo) && o.sums == both);
        if (!timing) continue;
        Block a_lo(d, dir, r16f, sh, one, rb_lo, x_lo), a_hi(d, dir, r16f, sh, one, rb_hi, x_hi),
            b(d, dir, r32f, sh, one, rb32, x32b);
        l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
        for (uint32_t i = 0; i < kBlocks; ++i) {
          a_lo.append(la, r16f, sh);
          a_hi.append(la, r16f, sh);
          b.append(lb, r32f, sh);
        }
        la.close();
        lb.close();
        for (int w = 0; w < 3; ++w) time_list(d, la), time_list(d, lb);
        std::vector<double> ra, rc;
        for (int r = 0; r < 3; ++r) {
          std::vector<double> ta, tb;
          for (int i = 0; i < 20; ++i) ta.push_back(time_list(d, la)), tb.push_back(time_list(d, lb));
          std::sort(ta.begin(), ta.end());
          std::sort(tb.begin(), tb.end());
          ra.push_back(ta[10]);
          rc.push_back(tb[10]);
        }
        std::sort(ra.begin(), ra.end());
        std::sort(rc.begin(), rc.end());
        std::printf("  time %s, %s: two 16-row blocks %.2f us, one 32-row block %.2f us (x%.3f)\n", r32f.name.c_str(),
                    rname, ra[1], rc[1], rc[1] / ra[1]);
      }
    }
  }
  // Post-down CPU_ROUTE + PL_MASK bit-exactness (including cut_rows != 0): run GPU-only reference to obtain exact
  // fp32 down partials as cpu_y, poison CPU block's part with NaN so any missed GPU slot or misread CPU slot fails
  // immediately, and verify kept rows of y / sums are bitwise identical to GPU-only.
  {
    const l0::Mem dec = d.up([&] {
      std::vector<uint32_t> v(32 * sh.top_k + 1);
      for (uint32_t n = 0; n < v.size(); ++n) v[n] = (n + 1) / 2;
      return v;
    }());
    const auto check_cpu = [&](const std::string& ref_name, const std::string& cpu_name, uint32_t M, bool tp, bool rows,
                               uint32_t cut_rows) {
      if (!std::ifstream(dir + "/" + cpu_name + ".bin").good()) return;
      const Weights& W = tp ? half : one;
      const Form rf{ref_name, M, tp, true, rows};
      const std::vector<uint32_t> rv = routes(sh, M, false, 701 + M + (tp ? 100 : 0) + (rows ? 50 : 0));
      std::vector<uint16_t> xv(size_t(M) * sh.hidden);
      std::mt19937 rng(801 + M);
      std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
      for (uint16_t& e : xv) e = common::f32_to_bf16(ud(rng));
      const l0::Mem rbm = d.up(rv), xbm = d.up(xv);

      // Reference GPU-only run: produces both exact ref_part (used as cpu_y) and expected y / sums.
      Block rb_ref(d, dir, rf, sh, W, rbm, xbm, cut_rows);
      {
        l0::CmdList cl = l0::CmdList::regular(d.ctx);
        rb_ref.append(cl, rf, sh);
        cl.close();
        d.q.execute(cl, &d.f);
        d.f.wait();
      }
      const std::vector<uint16_t> want_y = d.read<uint16_t>(rb_ref.y);
      const std::vector<uint32_t> ref_part_all = d.read<uint32_t>(rb_ref.part);
      const size_t part_words = size_t(M) * (sh.top_k + 1) * sh.hidden;
      std::vector<uint32_t> want_sums;
      if (tp) want_sums.assign(ref_part_all.begin() + part_words, ref_part_all.end());

      // CPU_ROUTE run: part initialized to NaN so any misrouted slot immediately diverges.
      l0::Module cmod(d.ctx, dir + "/" + cpu_name + ".bin");
      l0::Kernel kp(cmod, "q4_moe_plan"), kg(cmod, "q4_moe_gate_up"), kd(cmod, "q4_moe_down"),
          kf(cmod, tp ? "q4_moe_finish_part" : "q4_moe_finish");
      for (l0::Kernel* kk : {&kp, &kg, &kd, &kf}) kk->indirect_host();
      l0::Mem plan = d.zeros(size_t(qk::wide_moe_plan_words(M, sh.top_k)) * 4);
      l0::Mem h = d.zeros(size_t(M) * sh.slots() * (tp ? qk::tp_inter(sh) : sh.inter) * 2);
      l0::Mem part(d.ctx, l0::MemKind::Device, rb_ref.part.size());
      d.imm.fill(part.ptr(), 0x7FC00000u, part.size());
      l0::Mem y = d.zeros(size_t(M) * sh.hidden * 2);
      l0::Mem cut = d.up(std::vector<uint32_t>{cut_rows});
      const uint64_t mlo = reinterpret_cast<uint64_t>(W.gu.ptr()), msz = W.gu.size() / 2;
      const auto* tb = static_cast<const uint8_t*>(W.table.ptr());

      kp.group_size(qk::wide_moe_plan_wg(M, sh.top_k));
      kp.arg_ptr(0, rbm.ptr()); kp.arg_ptr(1, plan.ptr()); kp.arg_ptr(2, cut.ptr());
      kp.arg_ptr(3, tb); kp.arg<uint64_t>(4, mlo); kp.arg<uint64_t>(5, msz); kp.arg_ptr(6, dec.ptr());

      kg.group_size(tp ? qk::tp_moe_gate_up_wg() : qk::moe_gate_up_wg(sh));
      kg.arg_ptr(0, plan.ptr()); kg.arg_ptr(1, xbm.ptr()); kg.arg_ptr(2, tb); kg.arg_ptr(3, W.sh_gu.ptr()); kg.arg_ptr(4, h.ptr());

      kd.group_size(qk::moe_down_union_wg(sh));
      kd.arg_ptr(0, plan.ptr()); kd.arg_ptr(1, h.ptr()); kd.arg_ptr(2, tb + size_t(sh.experts) * 8);
      kd.arg_ptr(3, W.sh_dn.ptr()); kd.arg_ptr(4, part.ptr());

      kf.group_size(qk::kWideMoeFinishWg);
      kf.arg_ptr(0, rbm.ptr()); kf.arg_ptr(1, part.ptr());
      kf.arg_ptr(2, tp ? static_cast<const uint8_t*>(part.ptr()) + part_words * 4 : y.ptr());
      kf.arg_ptr(3, plan.ptr()); kf.arg_ptr(4, rb_ref.part.ptr());

      const uint32_t ch = rows ? qk::kRowsMoeChunks : 1;
      l0::CmdList cl = l0::CmdList::regular(d.ctx);
      cl.launch(kp, 1);
      cl.launch(kg, tp ? qk::tp_moe_gate_up_groups(sh) : qk::moe_gate_up_groups(sh), M * ch);
      cl.launch(kd, sh.hidden / 16, (M * sh.top_k + 1 + sh.top_k) / (sh.top_k + 1) * ch);
      cl.launch(kf, sh.hidden / qk::kWideMoeFinishWg, M);
      cl.close();
      d.q.execute(cl, &d.f);
      d.f.wait();

      const std::vector<uint32_t> plan_v = d.read<uint32_t>(plan);
      const uint32_t pl_mask_off = qk::wide_moe_plan_words(M, sh.top_k) - M;
      uint32_t any_mask = 0;
      for (uint32_t m = 0; m < M; ++m) any_mask |= plan_v[pl_mask_off + m];

      bool ok = any_mask != 0;
      if (!tp) {
        const std::vector<uint16_t> got_y = d.read<uint16_t>(y);
        for (uint32_t m = 0; m < M && ok; ++m) {
          if ((cut_rows >> m) & 1u) continue;
          ok = std::equal(want_y.begin() + size_t(m) * sh.hidden, want_y.begin() + size_t(m + 1) * sh.hidden,
                          got_y.begin() + size_t(m) * sh.hidden);
        }
      } else {
        const std::vector<uint32_t> got_part = d.read<uint32_t>(part);
        for (uint32_t m = 0; m < M && ok; ++m) {
          if ((cut_rows >> m) & 1u) continue;
          const size_t s0 = size_t(m) * 2 * sh.hidden, s1 = size_t(m + 1) * 2 * sh.hidden;
          ok = std::equal(want_sums.begin() + s0, want_sums.begin() + s1, got_part.begin() + part_words + s0);
        }
      }
      report(cpu_name + " (cut=0x" + ([&] { char b[16]; std::snprintf(b, sizeof(b), "%x", cut_rows); return std::string(b); })() +
                 "): post-down CPU_ROUTE bitwise GPU-only", ok);
    };
    check_cpu(qk::wide_moe_variant(8, true, false, sh), qk::wide_moe_variant(8, true, true, sh), 8, false, qk::wide_moe_scalar(sh), 0u);
    check_cpu(qk::rows_moe_variant(16, true, sh, false), qk::rows_moe_variant(16, true, sh, true), 16, false, true, 0u);
    check_cpu(qk::rows_moe_variant(16, true, sh, false), qk::rows_moe_variant(16, true, sh, true), 16, false, true, 0xA240u);
    check_cpu(qk::tp_wide_moe_variant(16, true, false, sh), qk::tp_wide_moe_variant(16, true, true, sh), 16, true, qk::wide_moe_scalar(sh), 0x8420u);
    if (set == "q4m") {
      check_cpu(qk::rows_moe_variant(32, true, sh, false), qk::rows_moe_variant(32, true, sh, true), 32, false, true, 0xFF00A240u);
      check_cpu(qk::tp_rows_moe_variant(32, true, sh, false), qk::tp_rows_moe_variant(32, true, sh, true), 32, true, true, 0xFF00A240u);
    }
    // Narrow (M = 1..4) post-down CPU_ROUTE bit-exactness (one card, q4_moe.cl & q4_moe_union.cl):
    // 1) Verify GPU-only ref_name matches cpu_name with dec = 0 (proves split down + finish is bitwise GPU-only).
    // 2) Mixed CPU/GPU split: poison GPU part with NaN AND poison GPU/shared slots in cpu_y with NaN,
    //    verify y is bitwise GPU-only AND CPU-assigned GPU part slots remain NaN (skipped by q4_moe_down).
    // 3) Run real cpu::q4_experts on CPU-assigned experts and verify bitwise parity (scalar GPU) or tight numeric parity (DPAS GPU).
    const l0::Mem dec_zero = d.zeros(size_t(32 * sh.top_k + 1) * 4);
    const std::vector<uint32_t> dec_host = [&] {
      std::vector<uint32_t> v(32 * sh.top_k + 1);
      for (uint32_t n = 0; n < v.size(); ++n) v[n] = (n + 1) / 2;
      return v;
    }();
    cpu::Pool cpu_pool(4);
    const cpu::Isa cpu_isa = cpu::best_isa();
    const auto check_narrow_cpu = [&](const std::string& ref_name, const std::string& cpu_name, uint32_t M, bool un) {
      if (!std::ifstream(dir + "/" + ref_name + ".bin").good() || !std::ifstream(dir + "/" + cpu_name + ".bin").good()) {
        report(cpu_name + ": required narrow CPU_ROUTE binary missing", false);
        return;
      }
      const std::vector<uint32_t> rv = routes(sh, M, false, 901 + M);
      std::vector<uint16_t> xv(size_t(M) * sh.hidden);
      std::mt19937 rng(951 + M);
      std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
      for (uint16_t& e : xv) e = common::f32_to_bf16(ud(rng));
      const l0::Mem rbm = d.up(rv), xbm = d.up(xv);
      const auto* tb = static_cast<const uint8_t*>(one.table.ptr());
      const uint64_t mlo = reinterpret_cast<uint64_t>(one.gu.ptr()), msz = one.gu.size() / 2;

      // Determine exact CPU-assigned experts matching the kernel's first-occurrence host-mirror rule.
      std::vector<uint32_t> host_order;
      std::unordered_map<uint32_t, uint32_t> host_rank;
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < sh.top_k; ++s) {
          const uint32_t eid = rv[size_t(m) * kRw + qk::route::kIds + s];
          const uint64_t addr = reinterpret_cast<uint64_t>(static_cast<const uint8_t*>(one.gu.ptr()) + one.gub * 4 * eid);
          if (addr - mlo < msz && !host_rank.contains(eid)) {
            host_rank[eid] = uint32_t(host_order.size());
            host_order.push_back(eid);
          }
        }
      }
      const uint32_t cpu_lim = dec_host[host_order.size()];
      auto is_cpu_slot = [&](uint32_t m, uint32_t s) -> bool {
        if (s >= sh.top_k) return false;
        const uint32_t eid = rv[size_t(m) * kRw + qk::route::kIds + s];
        auto it = host_rank.find(eid);
        return it != host_rank.end() && it->second < cpu_lim;
      };

      // Reference non-CPU binary.
      l0::Mem ref_h = d.zeros(size_t(M) * sh.slots() * sh.inter * 2);
      l0::Mem ref_y = d.zeros(size_t(M) * sh.hidden * 2);
      {
        l0::Module rmod(d.ctx, dir + "/" + ref_name + ".bin");
        l0::Kernel rg(rmod, "q4_moe_gate_up"), rd(rmod, "q4_moe_down");
        rg.indirect_host(); rd.indirect_host();
        rg.group_size(qk::moe_gate_up_wg(sh));
        rg.arg_ptr(0, rbm.ptr()); rg.arg_ptr(1, xbm.ptr()); rg.arg_ptr(2, tb); rg.arg_ptr(3, one.sh_gu.ptr());
        rg.arg_ptr(4, ref_h.ptr());
        rd.group_size(un ? qk::moe_down_union_wg(sh) : qk::moe_down_wg(sh));
        rd.arg_ptr(0, rbm.ptr()); rd.arg_ptr(1, ref_h.ptr()); rd.arg_ptr(2, tb + size_t(sh.experts) * 8);
        rd.arg_ptr(3, one.sh_dn.ptr()); rd.arg_ptr(4, ref_y.ptr());
        l0::CmdList cl = l0::CmdList::regular(d.ctx);
        cl.launch(rg, qk::moe_gate_up_groups(sh), M);
        cl.launch(rd, sh.hidden / 16, M);
        cl.close();
        d.q.execute(cl, &d.f);
        d.f.wait();
      }
      const std::vector<uint16_t> want_y = d.read<uint16_t>(ref_y);

      l0::Module cmod(d.ctx, dir + "/" + cpu_name + ".bin");
      l0::Kernel cg(cmod, "q4_moe_gate_up"), cd(cmod, "q4_moe_down"), cf(cmod, "q4_moe_finish");
      for (l0::Kernel* kk : {&cg, &cd, &cf}) kk->indirect_host();
      l0::Mem ch = d.zeros(size_t(M) * sh.slots() * sh.inter * 2);
      l0::Mem part0 = d.zeros(size_t(M) * sh.slots() * sh.hidden * 4);
      l0::Mem cy0 = d.zeros(size_t(M) * sh.hidden * 2);
      const auto run_cpu = [&](const l0::Mem& dtab, l0::Mem& part_buf, const l0::Mem& cpu_y_buf, l0::Mem& out_y) {
        cg.group_size(qk::moe_gate_up_wg(sh));
        cg.arg_ptr(0, rbm.ptr()); cg.arg_ptr(1, xbm.ptr()); cg.arg_ptr(2, tb); cg.arg_ptr(3, one.sh_gu.ptr());
        cg.arg_ptr(4, ch.ptr()); cg.arg<uint64_t>(5, mlo); cg.arg<uint64_t>(6, msz); cg.arg_ptr(7, dtab.ptr());
        cd.group_size(un ? qk::moe_down_union_wg(sh) : qk::moe_down_wg(sh));
        cd.arg_ptr(0, rbm.ptr()); cd.arg_ptr(1, ch.ptr()); cd.arg_ptr(2, tb + size_t(sh.experts) * 8);
        cd.arg_ptr(3, one.sh_dn.ptr()); cd.arg_ptr(4, part_buf.ptr());
        cd.arg<uint64_t>(5, mlo); cd.arg<uint64_t>(6, msz); cd.arg_ptr(7, dtab.ptr()); cd.arg_ptr(8, tb);
        cf.group_size(qk::kWideMoeFinishWg);
        cf.arg_ptr(0, rbm.ptr()); cf.arg_ptr(1, part_buf.ptr()); cf.arg_ptr(2, out_y.ptr());
        cf.arg_ptr(3, tb); cf.arg<uint64_t>(4, mlo); cf.arg<uint64_t>(5, msz);
        cf.arg_ptr(6, dtab.ptr()); cf.arg_ptr(7, cpu_y_buf.ptr());
        l0::CmdList cl = l0::CmdList::regular(d.ctx);
        cl.launch(cg, qk::moe_gate_up_groups(sh), M);
        cl.launch(cd, sh.hidden / 16, M);
        cl.launch(cf, sh.hidden / qk::kWideMoeFinishWg, M);
        cl.close();
        d.q.execute(cl, &d.f);
        d.f.wait();
      };
      // Pass 1: dec = 0 gives exact GPU-only partials in part0 and must match ref_y.
      run_cpu(dec_zero, part0, part0, cy0);
      const bool ok0 = d.read<uint16_t>(cy0) == want_y;

      // Pass 2: independently poison part1 (GPU output) AND unassigned entries of cpu_y with NaN.
      const std::vector<uint32_t> part0_u32 = d.read<uint32_t>(part0);
      std::vector<uint32_t> cpu_y_u32(part0_u32.size(), 0x7FC00000u);
      uint32_t cpu_slots = 0, gpu_slots = 0;
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < sh.slots(); ++s) {
          if (is_cpu_slot(m, s)) {
            ++cpu_slots;
            const size_t off = (size_t(m) * sh.slots() + s) * sh.hidden;
            std::copy_n(part0_u32.data() + off, sh.hidden, cpu_y_u32.data() + off);
          } else if (s < sh.top_k) {
            ++gpu_slots;
          }
        }
      }
      const l0::Mem cpu_y_poisoned = d.up(cpu_y_u32);
      l0::Mem part1(d.ctx, l0::MemKind::Device, part0.size());
      d.imm.fill(part1.ptr(), 0x7FC00000u, part1.size());
      l0::Mem cy1 = d.zeros(size_t(M) * sh.hidden * 2);
      run_cpu(dec, part1, cpu_y_poisoned, cy1);
      const bool ok1 = cpu_slots > 0 && gpu_slots > 0 && d.read<uint16_t>(cy1) == want_y;
      // Verify q4_moe_down skipped every CPU-assigned slot (still NaN in part1).
      const std::vector<uint32_t> part1_u32 = d.read<uint32_t>(part1);
      bool ok_skip = true;
      for (uint32_t m = 0; m < M && ok_skip; ++m) {
        for (uint32_t s = 0; s < sh.top_k && ok_skip; ++s) {
          if (!is_cpu_slot(m, s)) continue;
          const size_t off = (size_t(m) * sh.slots() + s) * sh.hidden;
          for (uint32_t c = 0; c < sh.hidden; ++c) {
            if (part1_u32[off + c] != 0x7FC00000u) {
              ok_skip = false;
              break;
            }
          }
        }
      }

      // Pass 3: compute real cpu::q4_experts partials for CPU-assigned experts (GPU/shared entries poisoned).
      std::vector<std::vector<uint32_t>> h_gu(cpu_lim), h_dn(cpu_lim);
      std::vector<uint32_t> real_cpu_y_u32(part0_u32.size(), 0x7FC00000u);
      std::vector<float> real_cpu_y(part0_u32.size());
      std::memcpy(real_cpu_y.data(), real_cpu_y_u32.data(), real_cpu_y_u32.size() * 4);
      std::vector<cpu::Q4Job> jobs;
      jobs.reserve(cpu_lim);
      for (uint32_t rnk = 0; rnk < cpu_lim; ++rnk) {
        const uint32_t eid = host_order[rnk];
        h_gu[rnk].resize(one.gub);
        h_dn[rnk].resize(one.dnb);
        d.imm.copy(h_gu[rnk].data(), static_cast<const uint8_t*>(one.gu.ptr()) + one.gub * 4 * eid, one.gub * 4);
        d.imm.copy(h_dn[rnk].data(), static_cast<const uint8_t*>(one.dn.ptr()) + one.dnb * 4 * eid, one.dnb * 4);
        cpu::Q4Job jb{};
        jb.gu = h_gu[rnk].data();
        jb.dn = h_dn[rnk].data();
        for (uint32_t m = 0; m < M; ++m) {
          for (uint32_t s = 0; s < sh.top_k; ++s) {
            if (rv[size_t(m) * kRw + qk::route::kIds + s] == eid) {
              jb.x[jb.n] = xv.data() + size_t(m) * sh.hidden;
              jb.out[jb.n] = real_cpu_y.data() + (size_t(m) * sh.slots() + s) * sh.hidden;
              ++jb.n;
            }
          }
        }
        if (jb.n > 0) jobs.push_back(jb);
      }
      const cpu::Q4Shape csh{sh.hidden, sh.inter, sh.moe_up_ks, sh.moe_dn_ks};
      if (!jobs.empty()) cpu::q4_experts(jobs.data(), uint32_t(jobs.size()), &cpu_pool, cpu_isa, csh);
      const l0::Mem cpu_y_real = d.up(real_cpu_y);
      l0::Mem part2(d.ctx, l0::MemKind::Device, part0.size());
      d.imm.fill(part2.ptr(), 0x7FC00000u, part2.size());
      l0::Mem cy2 = d.zeros(size_t(M) * sh.hidden * 2);
      run_cpu(dec, part2, cpu_y_real, cy2);
      const std::vector<uint16_t> got_real = d.read<uint16_t>(cy2);
      bool ok_real = true;
      float max_diff = 0.0f;
      if (!qk::moe_union_one_row(sh)) {
        // Scalar GPU gate||up (Flash-Next): real CPU partials must match GPU bitwise.
        ok_real = (got_real == want_y);
      } else {
        // DPAS GPU gate||up (Qwen4-35B-A3B): check finite and tight numeric parity against GPU DPAS.
        for (size_t i = 0; i < want_y.size(); ++i) {
          const float a = common::bf16_to_f32(want_y[i]), b = common::bf16_to_f32(got_real[i]);
          if (!std::isfinite(b)) {
            ok_real = false;
            break;
          }
          max_diff = std::max(max_diff, std::fabs(a - b));
        }
        ok_real = ok_real && max_diff < 5e-2f;
      }
      report(cpu_name + ": narrow post-down CPU_ROUTE (dec=0, dual-poison, skip, real CPU)",
             ok0 && ok1 && ok_skip && ok_real);
    };
    const bool un1 = qk::moe_union_one_row(sh);
    check_narrow_cpu(qk::moe_variant(1, false, true, un1, false, sh), qk::moe_variant(1, false, true, un1, true, sh), 1, un1);
    for (uint32_t M = 2; M <= 4; ++M) {
      check_narrow_cpu(qk::moe_variant(M, false, true, true, false, sh), qk::moe_variant(M, false, true, true, true, sh), M, true);
    }
  }
  if (failures) {
    std::printf("qwen4exp_moe_plan_test: %d FAILED\n", failures);
    return 1;
  }
  std::printf("qwen4exp_moe_plan_test OK\n");
  return 0;
}
