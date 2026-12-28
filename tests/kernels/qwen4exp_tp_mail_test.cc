// The tp MoE crossing of the wide-form verify lists (M 5..8, 16) as one launch: q4_moe_finish_mail (the card's combine
// stored straight into the peer's box, tp_mail.h) BITWISE the four launches it replaces - q4_moe_finish_part, tp_send,
// tp_sum, q4_moe_finish_sum - on two cards, each its own random slot partials and route weights. Per shape set and M:
// both paths run on both cards; each card's y equal between the paths, the two cards' y equal, the boxes empty again
// and the state words clear after two calls of the new one.
// The decode and verify lists' form (M 1..4, the per-row binary's q4_moe_finish_mail over the down's slot-major
// slots): each of its rows bitwise the wide form's at M 5 on the same partials (one arithmetic at every row count).
// `--bench` (M 8): a list of 40 crossings a card (the verify's layers; the boxes alternate as the mixer crossing
// between two MoE layers would allow), the four-launch path against the one, interleaved after a warm-up pair:
// microseconds a crossing (both cards' lists submitted together, wall time to both fences).
// The HC tail (q4_moe_union.cl HC_TAIL, _HCT): q4_moe_finish_mail with the next gated residual's combine and norm in its
// launch BITWISE the mailbox launch + q4_hc_combine_norm _Y on each card (H and xn, M 5, 8, 16; the boxes empty, the
// state clear); `--bench` also times the two against the one at M 8 and 16 (40 a list, as above).
// The int3 experts' SwiGLU rotation across the cut (q4_exp_rot.cl ROT_TP: the 128-block [256, 384) half on each card,
// its last butterfly stage through the rotation mailbox): each card's 320 columns BITWISE the one-card rotation's
// (q4_rot_h_M1_I640 over the whole 640) - the decode lists' form at M 1, 4 and 16 (rows (m, slot), the shared slot
// untouched) and the prompt pass's (_P: rows [0, hdr[1]), the rows past it untouched); the boxes empty and the state
// clear, twice on the same boxes. The prompt pass's rotations also in two parts (rot_two_parts): each card alone puts
// its words into its own rows, a copy carries them into the peer's box, the second launch gives the one launch's bytes.
// `--bench-own M`: the 32- or 64-row list's q4_moe_finish_mail, its own binary against the loaded one (bench_own).
// Needs two B70s with peer access; exit 77 otherwise.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "kernels/rotq_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/tp_protocol.h"

namespace {
namespace qk = kernels::qwen4exp;
namespace tp = runtime::tp;
constexpr uint32_t kSpin = 1u << 22, kRw = 32, kRwW = 16, kRwSg = 26, kRows = 16, kLayers = 40;

int failures = 0;
void report(const std::string& what, bool ok) {
  std::printf("  %s%s\n", ok ? "" : "FAIL ", what.c_str());
  if (!ok) ++failures;
}

struct Card {
  l0::Context& ctx;
  uint32_t rank;
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::vector<std::unique_ptr<l0::Module>> mods;
  std::vector<std::unique_ptr<l0::Kernel>> ks;
  Card(l0::Context& c, uint32_t r) : ctx(c), rank(r) {}
  l0::Mem zeros(size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
    l0::Mem m(ctx, kind, bytes, 4096);
    if (kind == l0::MemKind::Shared)
      std::memset(m.ptr(), 0, bytes);
    else
      imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, v.size() * sizeof(T), 4096);
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m) {
    std::vector<T> v(m.size() / sizeof(T));
    imm.copy(v.data(), m.ptr(), m.size());
    return v;
  }
  l0::Kernel& kernel(const std::string& variant, const char* name, uint32_t wg) {
    mods.push_back(std::make_unique<l0::Module>(ctx, kernels::path(variant)));
    ks.push_back(std::make_unique<l0::Kernel>(*mods.back(), name));
    ks.back()->group_size(wg);
    return *ks.back();
  }
};

// one card's buffers at shape `sh`, M rows
struct Bufs {
  uint32_t rows;   // a box half's rows: kRows, or M past it (the 32- and 64-row lists)
  l0::Mem part, route, sums, land, sctr, fctr, box, state, y_old, y_new;
  Bufs(Card& c, const qk::Q4Shapes& sh, uint32_t M, std::mt19937& rng)
      : rows(std::max(M, kRows)),
        part(c.up(rand_part(sh, M, rng))),
        route(c.up(rand_route(sh, M))),
        sums(c.zeros(size_t(M) * 2 * sh.hidden * 4)),
        land(c.zeros(layout(sh).total_bytes())),
        sctr(c.zeros(layout(sh).counter_bytes())),
        fctr(c.zeros(layout(sh).counter_bytes())),
        box(c.zeros(size_t(2) * std::max(M, kRows) * 2 * sh.hidden * 4)),
        state(c.zeros(tp::kStateWords * 4, l0::MemKind::Shared)),
        y_old(c.zeros(size_t(M) * sh.hidden * 2)),
        y_new(c.zeros(size_t(M) * sh.hidden * 2)) {}
  static tp::Layout layout(const qk::Q4Shapes& sh) {
    return tp::Layout{2 * sh.hidden, 1, qk::tp_wide_moe_fold_g(sh), kRows};
  }
  static std::vector<float> rand_part(const qk::Q4Shapes& sh, uint32_t M, std::mt19937& rng) {
    std::normal_distribution<float> n(0.f, 0.05f);
    std::vector<float> v(size_t(M) * (sh.top_k + 1) * sh.hidden);
    for (float& x : v) x = n(rng);
    return v;
  }
  // the same on both cards (both route on the same bits)
  static std::vector<uint32_t> rand_route(const qk::Q4Shapes& sh, uint32_t M) {
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(0.01f, 0.3f);
    std::vector<uint32_t> v(size_t(M) * kRw, 0u);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < sh.top_k; ++k) {
        const float w = u(rng);
        std::memcpy(&v[m * kRw + kRwW + k], &w, 4);
      }
      const float g = u(rng) * 3.f;
      std::memcpy(&v[m * kRw + kRwSg], &g, 4);
    }
    return v;
  }
};

struct Paths {
  l0::Kernel *part, *send, *sum, *fin, *mail;
};

Paths kernels_for(Card& c, const qk::Q4Shapes& sh, uint32_t M) {
  const std::string mv = qk::tp_wide_moe_variant(M, false, false, sh);
  const std::string xv = qk::tp_wide_moe_cross_variant(c.rank, M, sh);
  return {&c.kernel(mv, "q4_moe_finish_part", qk::kWideMoeFinishWg), &c.kernel(xv, "tp_send", qk::kTpWg),
          &c.kernel(xv, "tp_sum", qk::kTpWg), &c.kernel(mv, "q4_moe_finish_sum", qk::kWideMoeFinishWg),
          &c.kernel(mv, "q4_moe_finish_mail", qk::kWideMoeFinishWg)};
}

// the four launches, appended to `l`
void old_path(l0::CmdList& l, const Paths& p, const qk::Q4Shapes& sh, uint32_t M, Bufs& me, Bufs& peer) {
  p.part->arg_ptr(0, me.route.ptr());
  p.part->arg_ptr(1, me.part.ptr());
  p.part->arg_ptr(2, me.sums.ptr());
  l.launch(*p.part, sh.hidden / qk::kWideMoeFinishWg, M);
  p.send->arg_ptr(0, me.sums.ptr());
  p.send->arg_ptr(1, peer.land.ptr());
  p.send->arg_ptr(2, me.sctr.ptr());
  p.send->arg_ptr(3, me.sums.ptr());
  l.launch(*p.send, qk::tp_wide_moe_fold_g(sh), M);
  p.sum->arg_ptr(0, me.sums.ptr());
  p.sum->arg_ptr(1, me.land.ptr());
  p.sum->arg_ptr(2, me.sums.ptr());
  p.sum->arg_ptr(3, me.fctr.ptr());
  p.sum->arg_ptr(4, me.state.ptr());
  p.sum->arg<uint32_t>(5, kSpin);
  l.launch(*p.sum, qk::tp_wide_moe_fold_g(sh), M);
  p.fin->arg_ptr(0, me.route.ptr());
  p.fin->arg_ptr(1, me.sums.ptr());
  p.fin->arg_ptr(2, me.y_old.ptr());
  l.launch(*p.fin, sh.hidden / qk::kWideMoeFinishWg, M);
}

// the one launch into box half `half`
void new_path(l0::CmdList& l, const Paths& p, const qk::Q4Shapes& sh, uint32_t M, Bufs& me, Bufs& peer, uint32_t rank,
              uint32_t half) {
  const size_t off = size_t(half) * me.rows * 2 * sh.hidden * 4;
  p.mail->arg_ptr(0, me.route.ptr());
  p.mail->arg_ptr(1, me.part.ptr());
  p.mail->arg_ptr(2, static_cast<uint8_t*>(peer.box.ptr()) + off);
  p.mail->arg_ptr(3, static_cast<uint8_t*>(me.box.ptr()) + off);
  p.mail->arg_ptr(4, me.state.ptr());
  p.mail->arg<uint32_t>(5, kSpin);
  p.mail->arg<uint32_t>(6, rank);
  p.mail->arg_ptr(7, me.y_new.ptr());
  l.launch(*p.mail, sh.hidden / qk::kWideMoeFinishWg, M);
}

bool run_both(Card* c[2], l0::CmdList* l[2]) {
  for (int r = 0; r < 2; ++r) c[r]->q.execute(*l[r], &c[r]->f);
  bool ok = true;
  for (int r = 0; r < 2; ++r) ok &= c[r]->f.wait_for(uint64_t(30) * 1000000000ull);
  return ok;
}

void check(Card* c[2], const qk::Q4Shapes& sh, uint32_t M) {
  if (!std::ifstream(kernels::path(qk::tp_wide_moe_variant(M, false, false, sh))).good()) {
    std::printf("%s M %u: not built, skipped\n", sh.name, M);
    return;
  }
  std::printf("%s M %u\n", sh.name, M);
  std::mt19937 rng(1234 + M);
  std::unique_ptr<Bufs> b[2] = {std::make_unique<Bufs>(*c[0], sh, M, rng), std::make_unique<Bufs>(*c[1], sh, M, rng)};
  Paths p[2] = {kernels_for(*c[0], sh, M), kernels_for(*c[1], sh, M)};
  l0::CmdList lo[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  l0::CmdList ln[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    old_path(lo[r], p[r], sh, M, *b[r], *b[1 - r]);
    lo[r].close();
    new_path(ln[r], p[r], sh, M, *b[r], *b[1 - r], r, 0);
    ln[r].close();
  }
  l0::CmdList* lop[2] = {&lo[0], &lo[1]};
  l0::CmdList* lnp[2] = {&ln[0], &ln[1]};
  report("the four-launch path finished", run_both(c, lop));
  for (int call = 1; call <= 2; ++call) {
    report("the mailbox call " + std::to_string(call) + " finished", run_both(c, lnp));
    std::vector<uint16_t> yo[2], yn[2];
    for (uint32_t r = 0; r < 2; ++r) {
      yo[r] = c[r]->read<uint16_t>(b[r]->y_old);
      yn[r] = c[r]->read<uint16_t>(b[r]->y_new);
      const std::vector<uint32_t> box = c[r]->read<uint32_t>(b[r]->box);
      const uint32_t* st = b[r]->state.as<uint32_t>();
      report("card " + std::to_string(r) + ": y bitwise the four launches'", yo[r] == yn[r]);
      report("card " + std::to_string(r) + ": the box empty after the call",
             std::all_of(box.begin(), box.end(), [](uint32_t w) { return w == 0u; }));
      report("card " + std::to_string(r) + ": state clear (status " + std::to_string(st[tp::kStatus]) + ")",
             st[tp::kStatus] == 0u);
    }
    report("the two cards' y equal", yn[0] == yn[1]);
  }
}

// The HC tail's per-card state: H, the inject weights, the norm weights, xn, a Control with n_active M.
struct Tail {
  l0::Mem H, inj, w, xn, ctrl;
  Tail(Card& c, const qk::Q4Shapes& sh, uint32_t M, uint32_t seed)
      : H(c.up(rand_bf16(size_t(M) * sh.hc_n(), seed))),
        inj(c.up(bf16_vals(size_t(M) * 4, 0.25f, 2.f, seed + 1))),
        w(c.up(bf16_vals(sh.hc_n(), 0.5f, 1.5f, seed + 2))),
        xn(c.zeros(size_t(M) * sh.hc_n() * 2)),
        ctrl(c.zeros(256, l0::MemKind::Shared)) {
    ctrl.as<uint32_t>()[1] = M;   // CTRL_NACT
  }
  static std::vector<float> bf16_vals(size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) {
      uint32_t b;
      const float f = u(rng);
      std::memcpy(&b, &f, 4);
      b &= 0xFFFF0000u;
      std::memcpy(&x, &b, 4);
    }
    return v;
  }
  static std::vector<uint16_t> rand_bf16(size_t n, uint32_t seed) {
    std::vector<uint16_t> v(n);
    const std::vector<float> f = bf16_vals(n, -2.f, 2.f, seed);
    for (size_t i = 0; i < n; ++i) {
      uint32_t b;
      std::memcpy(&b, &f[i], 4);
      v[i] = uint16_t(b >> 16);
    }
    return v;
  }
};

// the mailbox launch + the combine into `la`, the _HCT launch into `lb`
void tail_paths(l0::CmdList& la, l0::CmdList& lb, const qk::Q4Shapes& sh, uint32_t M, Bufs& me, Bufs& peer,
                Tail& ta, Tail& tb, uint32_t rank, uint32_t half, const Paths& p, l0::Kernel& comb, l0::Kernel& tail) {
  new_path(la, p, sh, M, me, peer, rank, half);
  comb.arg_ptr(0, ta.ctrl.ptr());
  comb.arg_ptr(1, ta.H.ptr());
  comb.arg_ptr(2, me.y_new.ptr());
  comb.arg_ptr(3, ta.inj.ptr());
  comb.arg_ptr(4, ta.w.ptr());
  comb.arg_ptr(5, ta.xn.ptr());
  la.launch(comb, sh.hc, M);
  const size_t off = size_t(half) * me.rows * 2 * sh.hidden * 4;
  tail.arg_ptr(0, me.route.ptr());
  tail.arg_ptr(1, me.part.ptr());
  tail.arg_ptr(2, static_cast<uint8_t*>(peer.box.ptr()) + off);
  tail.arg_ptr(3, static_cast<uint8_t*>(me.box.ptr()) + off);
  tail.arg_ptr(4, me.state.ptr());
  tail.arg<uint32_t>(5, kSpin);
  tail.arg<uint32_t>(6, rank);
  tail.arg_ptr(7, tb.ctrl.ptr());
  tail.arg_ptr(8, tb.H.ptr());
  tail.arg_ptr(9, tb.inj.ptr());
  tail.arg_ptr(10, tb.w.ptr());
  tail.arg_ptr(11, tb.xn.ptr());
  lb.launch(tail, 1, M);
}

void check_tail(Card* c[2], const qk::Q4Shapes& sh, uint32_t M, bool timed) {
  const std::string tv = qk::tp_wide_moe_tail_variant(M, sh), cv = qk::hc_combine_norm_variant(M, qk::HcSrc::Y, 0, true, sh);
  if (!std::ifstream(kernels::path(tv)).good() || !std::ifstream(kernels::path(cv)).good()) {
    std::printf("%s HC tail M %u: not built, skipped\n", sh.name, M);
    return;
  }
  std::printf("%s HC tail M %u\n", sh.name, M);
  std::mt19937 rng(4321 + M);
  std::unique_ptr<Bufs> b[2] = {std::make_unique<Bufs>(*c[0], sh, M, rng), std::make_unique<Bufs>(*c[1], sh, M, rng)};
  std::unique_ptr<Tail> ta[2], tb[2];
  Paths p[2] = {kernels_for(*c[0], sh, M), kernels_for(*c[1], sh, M)};
  l0::Kernel* comb[2];
  l0::Kernel* tail[2];
  const uint32_t n = timed ? kLayers : 1;
  l0::CmdList la[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  l0::CmdList lb[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    ta[r] = std::make_unique<Tail>(*c[r], sh, M, 50 + r);
    tb[r] = std::make_unique<Tail>(*c[r], sh, M, 50 + r);
    comb[r] = &c[r]->kernel(cv, "q4_hc_combine_norm", qk::kHcWg);
    tail[r] = &c[r]->kernel(tv, "q4_moe_finish_mail", qk::kHcTailWg);
    for (uint32_t i = 0; i < n; ++i)
      tail_paths(la[r], lb[r], sh, M, *b[r], *b[1 - r], *ta[r], *tb[r], r, i & 1u, p[r], *comb[r], *tail[r]);
    la[r].close();
    lb[r].close();
  }
  l0::CmdList* lap[2] = {&la[0], &la[1]};
  l0::CmdList* lbp[2] = {&lb[0], &lb[1]};
  if (!timed) {
    report("the mailbox + combine finished", run_both(c, lap));
    report("the HC tail finished", run_both(c, lbp));
    for (uint32_t r = 0; r < 2; ++r) {
      const std::vector<uint32_t> box = c[r]->read<uint32_t>(b[r]->box);
      report("card " + std::to_string(r) + ": H bitwise the mailbox + combine's",
             c[r]->read<uint16_t>(ta[r]->H) == c[r]->read<uint16_t>(tb[r]->H));
      report("card " + std::to_string(r) + ": xn bitwise the mailbox + combine's",
             c[r]->read<uint16_t>(ta[r]->xn) == c[r]->read<uint16_t>(tb[r]->xn));
      report("card " + std::to_string(r) + ": the box empty after the call",
             std::all_of(box.begin(), box.end(), [](uint32_t w) { return w == 0u; }));
      report("card " + std::to_string(r) + ": state clear", b[r]->state.as<uint32_t>()[tp::kStatus] == 0u);
    }
    return;
  }
  const auto time = [&](l0::CmdList* l[2]) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!run_both(c, l)) ++failures;
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kLayers;
  };
  for (int w = 0; w < 4; ++w) {
    time(lap);
    time(lbp);
  }
  std::vector<double> t1, t2;
  for (int i = 0; i < 30; ++i) {
    t1.push_back(time(lap));
    t2.push_back(time(lbp));
  }
  std::sort(t1.begin(), t1.end());
  std::sort(t2.begin(), t2.end());
  std::printf("BENCH %s M %u: a block (%u in a list, both cards) mailbox + combine %.2f us, the HC tail %.2f us (x%.3f); "
              "medians of 30 interleaved; state %u / %u\n",
              sh.name, M, kLayers, t1[15], t2[15], t2[15] / t1[15], b[0]->state.as<uint32_t>()[tp::kStatus],
              b[1]->state.as<uint32_t>()[tp::kStatus]);
  if (b[0]->state.as<uint32_t>()[tp::kStatus] || b[1]->state.as<uint32_t>()[tp::kStatus]) ++failures;
}

// ---- the int3 rotation across the cut ----------------------------------------------------------------------------
constexpr uint32_t kSlots = 11, kRouted = 10, kInter = 640, kHalf = 320;

std::vector<uint16_t> rand_rows(size_t rows, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-2.f, 2.f);
  std::vector<uint16_t> v(rows * kInter);
  for (uint16_t& x : v) {
    const float f = u(rng);
    uint32_t b;
    std::memcpy(&b, &f, 4);
    x = uint16_t(b >> 16);
  }
  return v;
}
std::vector<uint16_t> half_of(const std::vector<uint16_t>& full, uint32_t r) {   // card r's columns of [rows][640]
  const size_t rows = full.size() / kInter;
  std::vector<uint16_t> v(rows * kHalf);
  for (size_t i = 0; i < rows; ++i)
    std::copy_n(full.begin() + i * kInter + r * kHalf, kHalf, v.begin() + i * kHalf);
  return v;
}

// one card's rotation over decode's [M][11][640] (rows (m, slot < 10)): the reference, on card 0
std::vector<uint16_t> one_card_rot(Card& c, const std::vector<uint16_t>& full, uint32_t M) {
  l0::Kernel& k = c.kernel(qk::rot_h_variant(1, false), "q4_rot_h", 16);
  l0::Mem h = c.up(full);
  for (uint32_t m = 0; m < M; ++m) {
    k.arg_ptr(0, h.as<uint16_t>() + size_t(m) * kSlots * kInter);
    l0::CmdList l = l0::CmdList::regular(c.ctx);
    l.launch(k, kInter / 128, kRouted, 1);
    l.close();
    c.q.execute(l, &c.f);
    c.f.wait();
  }
  return c.read<uint16_t>(h);
}

// A prompt-pass rotation in two parts, as the prompt walk runs it with other chunks in flight: first each card's launch
// alone - its words into `stage`, nothing waited for (the failure record it reads is a word that is never 0), `sink`
// for the box it empties - over `first` (the bf16 form rotates in place: a copy of its rows); then every row of `stage`
// copied into the peer's box, and the launch over `h` with its own words into `sink`. `args`: the buffers between hdr
// and the mailbox (the int8 rows and scales, or none).
void rot_two_parts(Card* c[2], l0::Kernel* k[2], const std::unique_ptr<l0::Mem> (&first)[2],
                   const std::unique_ptr<l0::Mem> (&h)[2], const std::unique_ptr<l0::Mem> (&hd)[2],
                   const std::vector<const l0::Mem*> (&args)[2], const std::unique_ptr<l0::Mem> (&box)[2],
                   const std::unique_ptr<l0::Mem> (&st)[2], uint32_t rows) {
  std::unique_ptr<l0::Mem> stage[2], sink[2], no_wait[2];
  const auto launch = [&](uint32_t r, bool up) {
    uint32_t a = 0;
    k[r]->arg_ptr(a++, (up ? first : h)[r]->ptr());
    k[r]->arg_ptr(a++, hd[r]->ptr());
    for (const l0::Mem* m : args[r]) k[r]->arg_ptr(a++, m->ptr());
    k[r]->arg_ptr(a++, (up ? stage : sink)[r]->ptr());
    k[r]->arg_ptr(a++, (up ? sink : box)[r]->ptr());
    k[r]->arg_ptr(a++, (up ? no_wait : st)[r]->ptr());
    k[r]->arg<uint32_t>(a++, up ? 0u : kSpin);
    k[r]->arg<uint32_t>(a++, r);
    k[r]->arg<uint32_t>(a++, 0u);
    l0::CmdList l = l0::CmdList::regular(c[r]->ctx);
    l.launch(*k[r], qk::kRotTpGroups, rows, 1);
    l.close();
    c[r]->q.execute(l, &c[r]->f);
    return c[r]->f.wait_for(uint64_t(30) * 1000000000ull);
  };
  for (uint32_t r = 0; r < 2; ++r) {
    stage[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(rows) * 64 * 4));
    sink[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(rows) * 64 * 4));
    no_wait[r] = std::make_unique<l0::Mem>(c[r]->zeros(64, l0::MemKind::Shared));
    *no_wait[r]->as<uint32_t>() = 1;
    report("two parts, card " + std::to_string(r) + ": the first alone finished", launch(r, true));
  }
  for (uint32_t r = 0; r < 2; ++r) c[r]->imm.copy(box[1 - r]->ptr(), stage[r]->ptr(), stage[r]->size());
  for (uint32_t r = 0; r < 2; ++r)
    report("two parts, card " + std::to_string(r) + ": the second alone finished", launch(r, false));
}

void rot_tp(Card* c[2], uint32_t M) {
  const bool prompt = M == 0;   // the prompt pass's form: 4 lists' rows (40) routed, 7 shared rows after them
  const std::string v = prompt ? qk::tp_pf_rot_h_variant() : qk::rot_h_variant(M, true);
  if (!std::ifstream(kernels::path(v)).good() || !std::ifstream(kernels::path(qk::rot_h_variant(1, false))).good()) {
    std::printf("%s: not built, skipped\n", v.c_str());
    return;
  }
  std::printf("%s\n", v.c_str());
  const uint32_t Mr = prompt ? 4 : M;
  const std::vector<uint16_t> full = rand_rows(size_t(Mr) * kSlots, 77 + M);
  const std::vector<uint16_t> ref = one_card_rot(*c[0], full, Mr);
  // the prompt form's rows: the routed (m, slot) rows in order, then the shared rows
  const uint32_t rows = Mr * kSlots, routed = Mr * kRouted;
  std::vector<uint16_t> in(size_t(rows) * kInter), want(size_t(rows) * kInter);
  if (prompt) {
    size_t o = 0;
    for (uint32_t pass : {0u, 1u})
      for (uint32_t m = 0; m < Mr; ++m)
        for (uint32_t sl = 0; sl < kSlots; ++sl) {
          if ((sl < kRouted) != (pass == 0)) continue;
          const size_t at = (size_t(m) * kSlots + sl) * kInter;
          std::copy_n(full.begin() + at, kInter, in.begin() + o);
          std::copy_n(ref.begin() + at, kInter, want.begin() + o);
          o += kInter;
        }
  } else {
    in = full;
    want = ref;
  }
  const std::vector<uint32_t> hdr = {0u, routed, 0u, 0u};
  std::unique_ptr<l0::Mem> h[2], box[2], st[2], hd[2];
  l0::Kernel* k[2];
  for (uint32_t r = 0; r < 2; ++r) {
    h[r] = std::make_unique<l0::Mem>(c[r]->up(half_of(in, r)));
    box[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(rows) * 64 * 4));
    st[r] = std::make_unique<l0::Mem>(c[r]->zeros(tp::kStateWords * 4, l0::MemKind::Shared));
    hd[r] = std::make_unique<l0::Mem>(c[r]->up(hdr));
    k[r] = &c[r]->kernel(v, "q4_rot_h", 16);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    uint32_t a = 0;
    k[r]->arg_ptr(a++, h[r]->ptr());
    if (prompt) k[r]->arg_ptr(a++, hd[r]->ptr());
    k[r]->arg_ptr(a++, box[1 - r]->ptr());
    k[r]->arg_ptr(a++, box[r]->ptr());
    k[r]->arg_ptr(a++, st[r]->ptr());
    k[r]->arg<uint32_t>(a++, kSpin);
    k[r]->arg<uint32_t>(a++, r);
    k[r]->arg<uint32_t>(a++, 0u);
  }
  l0::CmdList l[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    if (prompt)
      l[r].launch(*k[r], qk::kRotTpGroups, rows, 1);
    else
      l[r].launch(*k[r], qk::kRotTpGroups, kRouted, M);
    l[r].close();
  }
  l0::CmdList* lp[2] = {&l[0], &l[1]};
  for (int call = 1; call <= 2; ++call) {
    if (call == 2)
      for (uint32_t r = 0; r < 2; ++r) {
        const std::vector<uint16_t> hv = half_of(in, r);
        c[r]->imm.copy(h[r]->ptr(), hv.data(), hv.size() * 2);
      }
    report("call " + std::to_string(call) + " finished", run_both(c, lp));
    for (uint32_t r = 0; r < 2; ++r) {
      const std::vector<uint16_t> got = c[r]->read<uint16_t>(*h[r]);
      const std::vector<uint32_t> bx = c[r]->read<uint32_t>(*box[r]);
      report("card " + std::to_string(r) + ": its 320 columns bitwise the one-card rotation's", got == half_of(want, r));
      report("card " + std::to_string(r) + ": the box empty after the call",
             std::all_of(bx.begin(), bx.end(), [](uint32_t w) { return w == 0u; }));
      report("card " + std::to_string(r) + ": state clear", st[r]->as<uint32_t>()[tp::kStatus] == 0u);
    }
  }
  if (!prompt) return;
  std::unique_ptr<l0::Mem> first[2];
  for (uint32_t r = 0; r < 2; ++r) {
    const std::vector<uint16_t> hv = half_of(in, r);
    first[r] = std::make_unique<l0::Mem>(c[r]->up(hv));
    c[r]->imm.copy(h[r]->ptr(), hv.data(), hv.size() * 2);
  }
  rot_two_parts(c, k, first, h, hd, {}, box, st, rows);
  for (uint32_t r = 0; r < 2; ++r) {
    report("two parts, card " + std::to_string(r) + ": its 320 columns bitwise the one-card rotation's",
           c[r]->read<uint16_t>(*h[r]) == half_of(want, r));
    report("two parts, card " + std::to_string(r) + ": state clear", st[r]->as<uint32_t>()[tp::kStatus] == 0u);
  }
}

// The prompt pass's rotation ending in the 64-column group quantiser (q4_rot_h_quant, ROT_Q64: gate||up's fp32 h of
// the routed rows in, int8 h and its scales out): each card's 320 columns' words and scales BITWISE
// tests/kernels/rotq_ref.h's H_128 x kInt3Scale rotation of the whole 640-wide fp32 row then quant_g64, the rows past
// hdr[1] untouched, the boxes empty and the state clear - twice on the same boxes.
void rot_tp_quant(Card* c[2]) {
  const std::string v = qk::tp_pf_rot_h_quant_variant();
  if (!std::ifstream(kernels::path(v)).good()) {
    std::printf("%s: not built, skipped\n", v.c_str());
    return;
  }
  std::printf("%s\n", v.c_str());
  constexpr uint32_t rows = 47, routed = 40, G = kHalf / 64;
  std::mt19937 rng(91);
  std::uniform_real_distribution<float> u(-3.f, 3.f);
  std::vector<float> full(size_t(rows) * kInter);
  for (float& x : full) x = u(rng);
  std::vector<uint8_t> want_q[2];
  std::vector<float> want_s[2];
  for (uint32_t r = 0; r < 2; ++r) {
    want_q[r].assign(size_t(rows) * kHalf, 0);
    want_s[r].assign(size_t(rows + 7) / 8 * G * 8, 0.f);
  }
  std::vector<int8_t> q(kInter);
  std::vector<float> sc(kInter / 64);
  for (uint32_t m = 0; m < routed; ++m) {
    std::vector<float> row(full.begin() + size_t(m) * kInter, full.begin() + size_t(m + 1) * kInter);
    rotq_ref::rotate(row, 128, rotq_ref::kInt3Scale, nullptr);
    rotq_ref::quant_g64(row, q.data(), sc.data());
    for (uint32_t r = 0; r < 2; ++r) {
      for (uint32_t k = 0; k < kHalf; ++k) want_q[r][size_t(m) * kHalf + k] = uint8_t(q[r * kHalf + k]);
      for (uint32_t g = 0; g < G; ++g) want_s[r][(size_t(m / 8) * G + g) * 8 + m % 8] = sc[r * G + g];
    }
  }
  const std::vector<uint32_t> hdr = {0u, routed, 0u, 0u};
  std::unique_ptr<l0::Mem> h[2], hq[2], hs[2], box[2], st[2], hd[2];
  l0::Kernel* k[2];
  for (uint32_t r = 0; r < 2; ++r) {
    std::vector<float> half(size_t(rows) * kHalf);
    for (uint32_t m = 0; m < rows; ++m)
      std::copy_n(full.begin() + size_t(m) * kInter + r * kHalf, kHalf, half.begin() + size_t(m) * kHalf);
    h[r] = std::make_unique<l0::Mem>(c[r]->up(half));
    hq[r] = std::make_unique<l0::Mem>(c[r]->zeros(want_q[r].size()));
    hs[r] = std::make_unique<l0::Mem>(c[r]->zeros(want_s[r].size() * 4));
    box[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(rows) * 64 * 4));
    st[r] = std::make_unique<l0::Mem>(c[r]->zeros(tp::kStateWords * 4, l0::MemKind::Shared));
    hd[r] = std::make_unique<l0::Mem>(c[r]->up(hdr));
    k[r] = &c[r]->kernel(v, "q4_rot_h_quant", 16);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    uint32_t a = 0;
    for (const l0::Mem* m : {h[r].get(), hd[r].get(), hq[r].get(), hs[r].get(), box[1 - r].get(), box[r].get(),
                             st[r].get()})
      k[r]->arg_ptr(a++, m->ptr());
    k[r]->arg<uint32_t>(a++, kSpin);
    k[r]->arg<uint32_t>(a++, r);
    k[r]->arg<uint32_t>(a++, 0u);
  }
  l0::CmdList l[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    l[r].launch(*k[r], qk::kRotTpGroups, rows, 1);
    l[r].close();
  }
  l0::CmdList* lp[2] = {&l[0], &l[1]};
  for (int call = 1; call <= 2; ++call) {
    report("call " + std::to_string(call) + " finished", run_both(c, lp));
    for (uint32_t r = 0; r < 2; ++r) {
      const std::vector<uint8_t> gq = c[r]->read<uint8_t>(*hq[r]);
      const std::vector<float> gs = c[r]->read<float>(*hs[r]);
      const std::vector<uint32_t> bx = c[r]->read<uint32_t>(*box[r]);
      report("card " + std::to_string(r) + ": its 320 columns' int8 words bitwise rotq_ref's", gq == want_q[r]);
      report("card " + std::to_string(r) + ": its 5 group scales a row bitwise rotq_ref's",
             std::memcmp(gs.data(), want_s[r].data(), gs.size() * 4) == 0);
      report("card " + std::to_string(r) + ": the box empty after the call",
             std::all_of(bx.begin(), bx.end(), [](uint32_t w) { return w == 0u; }));
      report("card " + std::to_string(r) + ": state clear", st[r]->as<uint32_t>()[tp::kStatus] == 0u);
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    c[r]->imm.fill(hq[r]->ptr(), 0u, hq[r]->size());
    c[r]->imm.fill(hs[r]->ptr(), 0u, hs[r]->size());
  }
  rot_two_parts(c, k, h, h, hd, {{hq[0].get(), hs[0].get()}, {hq[1].get(), hs[1].get()}}, box, st, rows);
  for (uint32_t r = 0; r < 2; ++r) {
    report("two parts, card " + std::to_string(r) + ": its int8 words bitwise rotq_ref's",
           c[r]->read<uint8_t>(*hq[r]) == want_q[r]);
    const std::vector<float> gs = c[r]->read<float>(*hs[r]);
    report("two parts, card " + std::to_string(r) + ": its group scales bitwise rotq_ref's",
           std::memcmp(gs.data(), want_s[r].data(), gs.size() * 4) == 0);
    report("two parts, card " + std::to_string(r) + ": state clear", st[r]->as<uint32_t>()[tp::kStatus] == 0u);
  }
}

// q4_moe_finish_mail of the M-row lists (M 1..4) against the wide M 5 one: the same partials, slot-major for the former
void narrow(Card* c[2], const qk::Q4Shapes& sh, uint32_t M) {
  const std::string nv = qk::tp_moe_mail_variant(false, M, false, false, sh);
  if (!std::ifstream(kernels::path(nv)).good() ||
      !std::ifstream(kernels::path(qk::tp_wide_moe_variant(5, false, false, sh))).good()) {
    std::printf("%s narrow M %u: not built, skipped\n", sh.name, M);
    return;
  }
  std::printf("%s narrow M %u against the wide M 5\n", sh.name, M);
  const uint32_t W = 5, S = sh.top_k + 1, H = sh.hidden;
  std::mt19937 rng(77 + M);
  std::unique_ptr<Bufs> b[2] = {std::make_unique<Bufs>(*c[0], sh, W, rng), std::make_unique<Bufs>(*c[1], sh, W, rng)};
  Paths p[2] = {kernels_for(*c[0], sh, W), kernels_for(*c[1], sh, W)};
  std::unique_ptr<l0::Mem> slots[2], yn[2];
  l0::Kernel* nk[2];
  for (uint32_t r = 0; r < 2; ++r) {   // [W][S][H] -> [S][M][H]
    const std::vector<float> part = c[r]->read<float>(b[r]->part);
    std::vector<float> sm(size_t(S) * M * H);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t k = 0; k < S; ++k)
        std::copy_n(&part[(size_t(m) * S + k) * H], H, &sm[(size_t(k) * M + m) * H]);
    slots[r] = std::make_unique<l0::Mem>(c[r]->up(sm));
    yn[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(M) * H * 2));
    nk[r] = &c[r]->kernel(nv, "q4_moe_finish_mail", qk::kTpFinishWg);
  }
  l0::CmdList lw[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  l0::CmdList ln[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    new_path(lw[r], p[r], sh, W, *b[r], *b[1 - r], r, 0);
    lw[r].close();
    l0::Kernel& k = *nk[r];
    k.arg_ptr(0, b[r]->route.ptr());
    k.arg_ptr(1, slots[r]->ptr());
    k.arg_ptr(2, b[1 - r]->box.ptr());
    k.arg_ptr(3, b[r]->box.ptr());
    k.arg_ptr(4, b[r]->state.ptr());
    k.arg<uint32_t>(5, kSpin);
    k.arg<uint32_t>(6, r);
    k.arg_ptr(7, yn[r]->ptr());
    ln[r].launch(k, H / qk::kTpFinishWg, M);
    ln[r].close();
  }
  l0::CmdList* lwp[2] = {&lw[0], &lw[1]};
  l0::CmdList* lnp[2] = {&ln[0], &ln[1]};
  report("the wide call finished", run_both(c, lwp));
  report("the narrow call finished", run_both(c, lnp));
  for (uint32_t r = 0; r < 2; ++r) {
    const std::vector<uint16_t> w = c[r]->read<uint16_t>(b[r]->y_new), n = c[r]->read<uint16_t>(*yn[r]);
    report("card " + std::to_string(r) + ": rows 0.." + std::to_string(M - 1) + " bitwise the wide list's",
           std::equal(n.begin(), n.end(), w.begin()));
    report("card " + std::to_string(r) + ": state clear", b[r]->state.as<uint32_t>()[tp::kStatus] == 0u);
  }
}

// Narrow tp post-down CPU_ROUTE (M 1..4): verifies q4_moe_finish_mail with CPU_ROUTE=1 on BOTH mailbox ranks
// (rank 0 and rank 1), independently poisoning GPU slots for CPU-assigned experts and cpu_y for GPU-assigned experts.
void narrow_cpu(Card* c[2], const qk::Q4Shapes& sh, uint32_t M) {
  const bool un = M > 1 || qk::moe_union_one_row(sh);
  const std::string ref_v = qk::tp_moe_mail_variant(false, M, false, false, sh);
  const std::string cpu_v = qk::tp_moe_mail_variant(true, M, un, true, sh);
  if (!std::ifstream(kernels::path(ref_v)).good() || !std::ifstream(kernels::path(cpu_v)).good()) {
    report(std::string(sh.name) + " narrow_cpu M " + std::to_string(M) + ": missing binary", false);
    return;
  }
  std::printf("%s narrow_cpu M %u (dual-poison, both ranks)\n", sh.name, M);
  const uint32_t S = sh.top_k + 1, H = sh.hidden;
  std::mt19937 rng(177 + M);
  // Build routes with distinct expert IDs per row across [0, sh.experts) and bf16-clean weights.
  std::vector<uint32_t> rv(size_t(M) * kRw, 0u);
  std::vector<uint32_t> perm(sh.experts);
  for (uint32_t e = 0; e < sh.experts; ++e) perm[e] = e;
  std::uniform_real_distribution<float> ud(0.01f, 0.3f);
  for (uint32_t m = 0; m < M; ++m) {
    std::shuffle(perm.begin(), perm.end(), rng);
    for (uint32_t k = 0; k < sh.top_k; ++k) {
      rv[m * kRw + qk::route::kIds + k] = perm[k];
      const float w = ud(rng);
      std::memcpy(&rv[m * kRw + kRwW + k], &w, 4);
    }
    const float g = ud(rng) * 3.f;
    std::memcpy(&rv[m * kRw + kRwSg], &g, 4);
  }
  // Synthetic address table: even expert IDs in [mlo, mlo + msz) (host mirror), odd IDs outside (VRAM).
  const uint64_t mlo = 0x100000000ull, msz = uint64_t(sh.experts) * 4096ull;
  std::vector<uint64_t> tbl_host(size_t(2) * sh.experts, 0ull);
  for (uint32_t e = 0; e < sh.experts; ++e) {
    tbl_host[e] = (e % 2 == 0) ? (mlo + uint64_t(e) * 4096ull) : (mlo + msz + uint64_t(e) * 4096ull);
  }
  std::vector<uint32_t> dec_v(size_t(32) * sh.top_k + 1, 0u);
  for (size_t n = 0; n < dec_v.size(); ++n) dec_v[n] = uint32_t((n + 1) / 2);

  std::vector<uint32_t> host_order;
  std::unordered_map<uint32_t, uint32_t> host_rank;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t k = 0; k < sh.top_k; ++k) {
      const uint32_t eid = rv[m * kRw + qk::route::kIds + k];
      if (tbl_host[eid] - mlo < msz && !host_rank.contains(eid)) {
        host_rank[eid] = uint32_t(host_order.size());
        host_order.push_back(eid);
      }
    }
  }
  const uint32_t cpu_lim = dec_v[host_order.size()];
  auto is_cpu = [&](uint32_t m, uint32_t k) -> bool {
    if (k >= sh.top_k) return false;
    auto it = host_rank.find(rv[m * kRw + qk::route::kIds + k]);
    return it != host_rank.end() && it->second < cpu_lim;
  };

  const uint32_t kNan = 0x7FC00000u;
  float nan_f = 0.0f;
  std::memcpy(&nan_f, &kNan, 4);

  std::unique_ptr<l0::Mem> d_rt[2], d_tbl[2], d_dec[2], d_box[2], d_st[2];
  std::unique_ptr<l0::Mem> d_slots_ref[2], d_slots_cpu[2], d_cpu_y[2], d_y_ref[2], d_y_cpu[2];
  for (uint32_t r = 0; r < 2; ++r) {
    const std::vector<float> part = Bufs::rand_part(sh, M, rng);
    std::vector<float> sm_ref(size_t(S) * M * H), sm_cpu(size_t(S) * M * H, nan_f);
    std::vector<float> cy(size_t(M) * S * H, nan_f);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < S; ++k) {
        const float* src = &part[(size_t(m) * S + k) * H];
        std::copy_n(src, H, &sm_ref[(size_t(k) * M + m) * H]);
        if (is_cpu(m, k)) {
          std::copy_n(src, H, &cy[(size_t(m) * S + k) * H]);
        } else {
          std::copy_n(src, H, &sm_cpu[(size_t(k) * M + m) * H]);
        }
      }
    }
    d_rt[r] = std::make_unique<l0::Mem>(c[r]->up(rv));
    d_tbl[r] = std::make_unique<l0::Mem>(c[r]->up(tbl_host));
    d_dec[r] = std::make_unique<l0::Mem>(c[r]->up(dec_v));
    d_box[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(2) * kRows * 2 * H * 4));
    d_st[r] = std::make_unique<l0::Mem>(c[r]->zeros(tp::kStateWords * 4, l0::MemKind::Shared));
    d_slots_ref[r] = std::make_unique<l0::Mem>(c[r]->up(sm_ref));
    d_slots_cpu[r] = std::make_unique<l0::Mem>(c[r]->up(sm_cpu));
    d_cpu_y[r] = std::make_unique<l0::Mem>(c[r]->up(cy));
    d_y_ref[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(M) * H * 2));
    d_y_cpu[r] = std::make_unique<l0::Mem>(c[r]->zeros(size_t(M) * H * 2));
  }

  l0::CmdList lref[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  l0::CmdList lcpu[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Kernel& kr = c[r]->kernel(ref_v, "q4_moe_finish_mail", qk::kTpFinishWg);
    kr.arg_ptr(0, d_rt[r]->ptr());
    kr.arg_ptr(1, d_slots_ref[r]->ptr());
    kr.arg_ptr(2, d_box[1 - r]->ptr());
    kr.arg_ptr(3, d_box[r]->ptr());
    kr.arg_ptr(4, d_st[r]->ptr());
    kr.arg<uint32_t>(5, kSpin);
    kr.arg<uint32_t>(6, r);
    kr.arg_ptr(7, d_y_ref[r]->ptr());
    lref[r].launch(kr, H / qk::kTpFinishWg, M);
    lref[r].close();

    l0::Kernel& kc = c[r]->kernel(cpu_v, "q4_moe_finish_mail", qk::kTpFinishWg);
    kc.indirect_host();
    kc.arg_ptr(0, d_rt[r]->ptr());
    kc.arg_ptr(1, d_slots_cpu[r]->ptr());
    kc.arg_ptr(2, d_box[1 - r]->ptr());
    kc.arg_ptr(3, d_box[r]->ptr());
    kc.arg_ptr(4, d_st[r]->ptr());
    kc.arg<uint32_t>(5, kSpin);
    kc.arg<uint32_t>(6, r);
    kc.arg_ptr(7, d_y_cpu[r]->ptr());
    kc.arg_ptr(8, d_tbl[r]->ptr());
    kc.arg<uint64_t>(9, mlo);
    kc.arg<uint64_t>(10, msz);
    kc.arg_ptr(11, d_dec[r]->ptr());
    kc.arg_ptr(12, d_cpu_y[r]->ptr());
    lcpu[r].launch(kc, H / qk::kTpFinishWg, M);
    lcpu[r].close();
  }
  l0::CmdList* lrp[2] = {&lref[0], &lref[1]};
  l0::CmdList* lcp[2] = {&lcpu[0], &lcpu[1]};
  report("narrow_cpu ref finished", run_both(c, lrp));
  report("narrow_cpu cpu_route finished", run_both(c, lcp));
  for (uint32_t r = 0; r < 2; ++r) {
    const std::vector<uint16_t> yr = c[r]->read<uint16_t>(*d_y_ref[r]), yc = c[r]->read<uint16_t>(*d_y_cpu[r]);
    report("card " + std::to_string(r) + ": narrow_cpu bitwise ref (dual-poisoned)", yr == yc);
    report("card " + std::to_string(r) + ": narrow_cpu state clear", d_st[r]->as<uint32_t>()[tp::kStatus] == 0u);
  }
}

void bench(Card* c[2], const qk::Q4Shapes& sh, uint32_t M) {
  if (!std::ifstream(kernels::path(qk::tp_wide_moe_variant(M, false, false, sh))).good()) return;
  std::mt19937 rng(99);
  std::unique_ptr<Bufs> b[2] = {std::make_unique<Bufs>(*c[0], sh, M, rng), std::make_unique<Bufs>(*c[1], sh, M, rng)};
  Paths p[2] = {kernels_for(*c[0], sh, M), kernels_for(*c[1], sh, M)};
  l0::CmdList lo[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  l0::CmdList ln[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  for (uint32_t r = 0; r < 2; ++r) {
    for (uint32_t i = 0; i < kLayers; ++i) {
      old_path(lo[r], p[r], sh, M, *b[r], *b[1 - r]);
      new_path(ln[r], p[r], sh, M, *b[r], *b[1 - r], r, i & 1u);
    }
    lo[r].close();
    ln[r].close();
  }
  l0::CmdList* lop[2] = {&lo[0], &lo[1]};
  l0::CmdList* lnp[2] = {&ln[0], &ln[1]};
  const auto time = [&](l0::CmdList* l[2]) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = run_both(c, l);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) ++failures;
    return us / kLayers;
  };
  for (int w = 0; w < 4; ++w) {
    time(lop);
    time(lnp);
  }
  std::vector<double> to, tn;
  for (int i = 0; i < 30; ++i) {
    to.push_back(time(lop));
    tn.push_back(time(lnp));
  }
  std::sort(to.begin(), to.end());
  std::sort(tn.begin(), tn.end());
  const uint32_t* s0 = b[0]->state.as<uint32_t>();
  const uint32_t* s1 = b[1]->state.as<uint32_t>();
  std::printf("BENCH %s M %u: a crossing (%u in a list, both cards) four launches %.2f us, the mailbox %.2f us "
              "(x%.3f); medians of 30 interleaved; state %u / %u\n",
              sh.name, M, kLayers, to[15], tn[15], tn[15] / to[15], s0[tp::kStatus], s1[tp::kStatus]);
  if (s0[tp::kStatus] || s1[tp::kStatus]) ++failures;
}
// the mailbox's 40-crossing list (M 8) on both cards beside 32 MiB copies on each, until `seconds` pass: every list's
// state clear and its y the first list's
void stress(Card* c[2], const qk::Q4Shapes& sh, double seconds) {
  constexpr uint32_t M = 8;
  std::mt19937 rng(7);
  std::unique_ptr<Bufs> b[2] = {std::make_unique<Bufs>(*c[0], sh, M, rng), std::make_unique<Bufs>(*c[1], sh, M, rng)};
  Paths p[2] = {kernels_for(*c[0], sh, M), kernels_for(*c[1], sh, M)};
  l0::CmdList ln[2] = {l0::CmdList::regular(c[0]->ctx), l0::CmdList::regular(c[1]->ctx)};
  std::unique_ptr<l0::Mem> src[2], dst[2];
  std::unique_ptr<l0::Queue> lq[2];
  std::unique_ptr<l0::Fence> lf[2];
  std::vector<l0::CmdList> load;
  for (uint32_t r = 0; r < 2; ++r) {
    for (uint32_t i = 0; i < kLayers; ++i) new_path(ln[r], p[r], sh, M, *b[r], *b[1 - r], r, i & 1u);
    ln[r].close();
    src[r] = std::make_unique<l0::Mem>(c[r]->zeros(32u << 20));
    dst[r] = std::make_unique<l0::Mem>(c[r]->zeros(32u << 20));
    lq[r] = std::make_unique<l0::Queue>(c[r]->ctx);
    lf[r] = std::make_unique<l0::Fence>(*lq[r]);
    load.push_back(l0::CmdList::regular(c[r]->ctx));
    for (int i = 0; i < 8; ++i) load.back().copy(dst[r]->ptr(), src[r]->ptr(), 32u << 20);
    load.back().close();
  }
  l0::CmdList* lnp[2] = {&ln[0], &ln[1]};
  std::vector<uint16_t> y0[2];
  uint64_t lists = 0, bad = 0;
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
    for (uint32_t r = 0; r < 2; ++r) lq[r]->execute(load[r], lf[r].get());
    const bool done = run_both(c, lnp);
    for (uint32_t r = 0; r < 2; ++r) lf[r]->wait_for(uint64_t(30) * 1000000000ull);
    bool ok = done;
    for (uint32_t r = 0; r < 2; ++r) {
      const std::vector<uint16_t> y = c[r]->read<uint16_t>(b[r]->y_new);
      if (y0[r].empty()) y0[r] = y;
      uint32_t* st = b[r]->state.as<uint32_t>();
      if (st[tp::kStatus] != 0u || y != y0[r]) {
        ok = false;
        std::printf("FAIL list %llu card %u: status %u, y %s\n", (unsigned long long)lists, r, st[tp::kStatus],
                    y == y0[r] ? "same" : "differs");
        std::memset(st, 0, tp::kStateWords * 4);
        c[r]->imm.fill(b[r]->box.ptr(), 0u, b[r]->box.size());
      }
    }
    bad += !ok;
    ++lists;
  }
  std::printf("STRESS %s: %llu of %llu lists failed (%u crossings a list)\n", sh.name, (unsigned long long)bad,
              (unsigned long long)lists, kLayers);
  if (bad) ++failures;
}
// `--bench-own M` (M 32 or 64, the rows form's _U_PLR binary of the 32- and 64-row lists): q4_moe_finish_mail of the
// variant's own binary (the kernel directory's) against the one the engine loads (kernels::path: a form where one is
// built) - each card's y bitwise between the two and the state clear, then a 40-crossing list a card, both cards
// together, 4 warm-up pairs and 30 interleaved, medians and B / A (with B70_EXTRA_KERNELS=0 both arms are one binary).
void bench_own(Card* c[2], const qk::Q4Shapes& sh, uint32_t M) {
  const std::string v = qk::tp_rows_moe_variant(M, false, sh), own = kernels::kernel_dir() + "/" + v + ".bin";
  if (!std::ifstream(own).good()) {
    std::printf("%s M %u: %s not built, skipped\n", sh.name, M, v.c_str());
    return;
  }
  std::mt19937 rng(4321 + M);
  std::unique_ptr<Bufs> b[2] = {std::make_unique<Bufs>(*c[0], sh, M, rng), std::make_unique<Bufs>(*c[1], sh, M, rng)};
  Paths pa[2], pb[2];
  for (uint32_t r = 0; r < 2; ++r) {
    c[r]->mods.push_back(std::make_unique<l0::Module>(c[r]->ctx, own));
    c[r]->ks.push_back(std::make_unique<l0::Kernel>(*c[r]->mods.back(), "q4_moe_finish_mail"));
    c[r]->ks.back()->group_size(qk::kWideMoeFinishWg);
    pa[r].mail = c[r]->ks.back().get();
    pb[r].mail = &c[r]->kernel(v, "q4_moe_finish_mail", qk::kWideMoeFinishWg);
  }
  const auto lists = [&](Paths p[2], uint32_t n) {
    std::vector<l0::CmdList> l;
    for (uint32_t r = 0; r < 2; ++r) {
      l.push_back(l0::CmdList::regular(c[r]->ctx));
      for (uint32_t i = 0; i < n; ++i) new_path(l.back(), p[r], sh, M, *b[r], *b[1 - r], r, i & 1u);
      l.back().close();
    }
    return l;
  };
  std::vector<l0::CmdList> a1 = lists(pa, 1), b1 = lists(pb, 1), an = lists(pa, kLayers), bn = lists(pb, kLayers);
  l0::CmdList* a1p[2] = {&a1[0], &a1[1]};
  l0::CmdList* b1p[2] = {&b1[0], &b1[1]};
  l0::CmdList* anp[2] = {&an[0], &an[1]};
  l0::CmdList* bnp[2] = {&bn[0], &bn[1]};
  std::printf("%s M %u: %s, its own binary against the loaded one\n", sh.name, M, v.c_str());
  report("the own binary's call finished", run_both(c, a1p));
  std::vector<uint16_t> ya[2];
  for (uint32_t r = 0; r < 2; ++r) ya[r] = c[r]->read<uint16_t>(b[r]->y_new);
  report("the loaded binary's call finished", run_both(c, b1p));
  for (uint32_t r = 0; r < 2; ++r) {
    report("card " + std::to_string(r) + ": y bitwise", c[r]->read<uint16_t>(b[r]->y_new) == ya[r]);
    report("card " + std::to_string(r) + ": state clear", b[r]->state.as<uint32_t>()[tp::kStatus] == 0u);
  }
  const auto time = [&](l0::CmdList* l[2]) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!run_both(c, l)) ++failures;
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kLayers;
  };
  for (int w = 0; w < 4; ++w) time(anp), time(bnp);
  std::vector<double> ta, tb;
  for (int i = 0; i < 30; ++i) {
    if (i % 2) tb.push_back(time(bnp)), ta.push_back(time(anp));
    else ta.push_back(time(anp)), tb.push_back(time(bnp));
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("BENCH-OWN %s M %u: a crossing (%u in a list, both cards) own %.2f us, loaded %.2f us (B / A %.3f)\n",
              sh.name, M, kLayers, ta[15], tb[15], tb[15] / ta[15]);
}
}  // namespace

int main(int argc, char** argv) {
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::printf("SKIP: no peer access both ways\n");
    return 77;
  }
  Card c0(d0, 0), c1(d1, 1);
  Card* c[2] = {&c0, &c1};
  const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
  if (argc > 2 && std::string(argv[1]) == "--bench-own") {
    for (const qk::Q4Shapes* sh : {&qk::kQwen4Moe, &qk::kFlashNext}) bench_own(c, *sh, uint32_t(std::atoi(argv[2])));
    std::printf("qwen4exp_tp_mail_test: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
  }
  if (argc > 2 && std::string(argv[1]) == "--stress") {
    stress(c, qk::kQwen4Moe, std::atof(argv[2]));
    std::printf("qwen4exp_tp_mail_test: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
  }
  for (const qk::Q4Shapes* sh : {&qk::kQwen4Moe, &qk::kFlashNext}) {
    if (do_bench) {
      bench(c, *sh, 8);
      for (uint32_t M : {8u, 16u}) check_tail(c, *sh, M, true);
      continue;
    }
    for (uint32_t M : {5u, 8u, 16u}) check(c, *sh, M);
    for (uint32_t M : {5u, 8u, 16u}) check_tail(c, *sh, M, false);
    for (uint32_t M : {1u, 4u}) {
      narrow(c, *sh, M);
      narrow_cpu(c, *sh, M);
    }
  }
  if (!do_bench) {
    for (uint32_t M : {1u, 4u, 16u, 0u}) rot_tp(c, M);   // 0: the prompt pass's form
    rot_tp_quant(c);
  }
  std::printf("qwen4exp_tp_mail_test: %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
