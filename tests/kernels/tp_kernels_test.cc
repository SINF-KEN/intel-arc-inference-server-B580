// tp.cl's crossing on the two cards against prep_res_fold - no checkpoint.
//
//   slices  one-card partials P [4][1][5120] (fp32, random) and a residual row; card r holds slices 2 r, 2 r + 1. Each
//           card's list: the residual restored, tp_send (its two slices into the other card's landing), tp_res_fold.
//           Both cards' residual and sums of squares must be BITWISE prep_res_fold_M1_K5120_SP4_G20's on card 0 over
//           all of P - after every one of 300 replays (the counters advance in the kernels; slots alternate).
//   folded  card r holds four slices of its own; both cards' residuals bitwise equal and equal to the host's
//           rne(r + rne((0 + a) + b)), a / b the cards' slice sums in slice order.
//   wide    the folded form at 16 rows on the landing laid out for 32 rows with its bf16 wire (the 16-row lists'
//           _MR32_BF16 build, a work-group and a flag a chunk for all rows): both cards' residuals and sums of squares
//           bitwise the host's rne(r + rne((0 + bf16(a)) + bf16(b))) and the fold's tree over each chunk row's 256
//           squares.
//   draft   the DFlash drafter's crossing (TP_SUM: tp_send, then tp_sum's fp32 sum into slice 0 of the output and zeros
//           in slices 1..3) at 16 and 32 rows on the 32-row landing: the production build's flag a chunk (tp_send grid
//           (FOLD_G, 1), TP_CHUNK_FLAG) and its twin with a flag a row (_RF, grid (FOLD_G, M)) each replayed 300 times;
//           both cards' outputs bitwise each other, the host's (0 + a) + b and the twin's, every counter at the call.
//   tp_kernels_test bench-draft   the draft case's two forms timed: a list a card of 10 crossings (a DSpine draft's)
//           at 16 and 32 rows, both cards at once, A (a flag a row) / B (a flag a chunk) interleaved after a warm-up,
//           the median of 7 rounds of 20 lists, in us a crossing.
// Exits 77 (SKIP) with fewer than two GPUs or without peer access both ways; the draft case and its bench need the
// drafter's tp builds (B70_TP with B70_DFLASH, B70_VERIFY_M8 and B70_MTP) and say so when they are not there.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/tp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/tp_protocol.h"

namespace {
using runtime::tp::Layout;
constexpr uint32_t K = 5120, G = 20, kReplays = 300;

struct Side {
  Side(l0::Context& c, const Layout& L, uint32_t slices, uint32_t M = 1)
      : ctx(c),
        partials(c, l0::MemKind::Device, size_t(slices) * M * K * 4),
        resid0(c, l0::MemKind::Device, size_t(M) * K * 2),
        resid(c, l0::MemKind::Device, size_t(M) * K * 2),
        sumsq(c, l0::MemKind::Device, size_t(G) * M * 4),
        land(c, l0::MemKind::Device, L.total_bytes(), 4096),
        send_ctr(c, l0::MemKind::Device, L.counter_bytes()),
        fold_ctr(c, l0::MemKind::Device, L.counter_bytes()),
        state(c, l0::MemKind::Shared, runtime::tp::kStateWords * 4),
        own(c, l0::MemKind::Device, size_t(L.mrows) * K * 4),
        queue(c),
        fence(queue),
        imm(l0::CmdList::immediate(c)) {
    imm.fill(land.ptr(), 0u, land.size());
    imm.fill(send_ctr.ptr(), 0u, send_ctr.size());
    imm.fill(fold_ctr.ptr(), 0u, fold_ctr.size());
    std::memset(state.ptr(), 0, state.size());
  }
  l0::Context& ctx;
  l0::Mem partials, resid0, resid, sumsq, land, send_ctr, fold_ctr, state, own;
  l0::Queue queue;
  l0::Fence fence;
  l0::CmdList imm;
  std::unique_ptr<l0::Module> mod;
  std::unique_ptr<l0::Kernel> send, fold;
  std::unique_ptr<l0::CmdList> list;
};

void build(Side& s, Side& peer, uint32_t rank, uint32_t s_loc, bool folded, uint32_t M = 1,
           uint32_t mrows = runtime::tp::kMRows, bool wire_bf16 = false) {
  s.mod = std::make_unique<l0::Module>(
      s.ctx, kernels::path(kernels::tp_cross_variant(M, K, G, s_loc, folded, rank, mrows, wire_bf16)));
  s.send = std::make_unique<l0::Kernel>(*s.mod, "tp_send");
  s.fold = std::make_unique<l0::Kernel>(*s.mod, "tp_res_fold");
  s.send->group_size(256);
  s.fold->group_size(256);
  s.send->arg_ptr(0, s.partials.ptr());
  s.send->arg_ptr(1, peer.land.ptr());
  s.send->arg_ptr(2, s.send_ctr.ptr());
  s.send->arg_ptr(3, s.own.ptr());
  s.fold->arg_ptr(0, folded ? s.own.ptr() : s.partials.ptr());
  s.fold->arg_ptr(1, s.land.ptr());
  s.fold->arg_ptr(2, s.resid.ptr());
  s.fold->arg_ptr(3, s.sumsq.ptr());
  s.fold->arg_ptr(4, s.fold_ctr.ptr());
  s.fold->arg_ptr(5, s.state.ptr());
  s.fold->arg(6, uint32_t(1u << 22));
  s.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(s.ctx));
  s.list->copy(s.resid.ptr(), s.resid0.ptr(), size_t(M) * K * 2);
  s.list->launch(*s.send, G, wire_bf16 ? 1 : M);   // the 32-row landing's bf16 wire: a flag a chunk (TP_CHUNK_FLAG)
  s.list->launch(*s.fold, G, M);
  s.list->close();
}

template <class T>
std::vector<T> read(Side& s, const l0::Mem& m, size_t n) {
  std::vector<T> v(n);
  s.imm.copy(v.data(), m.ptr(), n * sizeof(T));
  return v;
}

void replay(Side& a, Side& b) {
  for (uint32_t i = 0; i < kReplays; ++i) {
    a.queue.execute(*a.list, &a.fence);
    b.queue.execute(*b.list, &b.fence);
    CHECK(a.fence.wait_for(uint64_t(20) * 1000000000ull));
    CHECK(b.fence.wait_for(uint64_t(20) * 1000000000ull));
  }
  for (Side* s : {&a, &b}) CHECK_EQ(s->state.as<uint32_t>()[runtime::tp::kStatus], 0u);
}

// `stress <seconds> [pairs]`: how often the folded crossing goes stale, as the verify lists run it. Each arm is a list a
// card of `pairs` tp_send + tp_res_fold, the pairs' M cycling through 1..8 in a fixed mixed order (verify lists of
// every K: the per-row counters levelled, the grid and so the work-groups' cores changing between calls), replayed on
// both cards; arms take turns, a list each, until `seconds` pass. Arms: the trailers packed 16 to a line (the _T1
// binaries, the layout that lost stamps) or the production layout (one 64-byte line a trailer); alone, or beside a
// second queue of 32 MiB copies on each card (memory traffic and other work on the cores, as in serving). The wide arms
// run the 16- and 32-row lists' crossing instead: the _MR32_BF16 builds on the landing laid out for 32 rows, a flag a
// chunk for all rows (tp.cl TP_CHUNK_FLAG), M 16 / 32 in a fixed mixed order. A failed list is printed with its state
// words and the arm reset (landing, counters, state on both cards).
constexpr uint32_t kStressM[16] = {8, 3, 8, 1, 6, 8, 2, 5, 8, 4, 7, 8, 1, 8, 6, 2};
constexpr uint32_t kStressWideM[16] = {16, 32, 16, 16, 32, 32, 16, 32, 16, 16, 16, 32, 32, 16, 32, 16};

struct StressArm {
  struct SSide {
    SSide(l0::Context& c, uint32_t stride, uint32_t rank, uint32_t mrows)
        : ctx(c),
          partials(c, l0::MemKind::Device, size_t(4) * mrows * K * 4),
          resid(c, l0::MemKind::Device, size_t(mrows) * K * 2),
          sumsq(c, l0::MemKind::Device, size_t(G) * mrows * 4),
          land(c, l0::MemKind::Device, land_bytes(stride, mrows), 4096),
          send_ctr(c, l0::MemKind::Device, size_t(G) * mrows * 4),
          fold_ctr(c, l0::MemKind::Device, size_t(G) * mrows * 4),
          state(c, l0::MemKind::Shared, runtime::tp::kStateWords * 4),
          own(c, l0::MemKind::Device, size_t(mrows) * K * 4),
          load_src(c, l0::MemKind::Device, size_t(32) << 20),
          load_dst(c, l0::MemKind::Device, size_t(32) << 20),
          queue(c),
          fence(queue),
          load_queue(c),
          load_fence(load_queue),
          imm(l0::CmdList::immediate(c)) {
      std::mt19937 rng(rank + 5u);
      std::normal_distribution<float> nd(0.f, 0.05f);
      std::vector<float> p(size_t(4) * mrows * K);
      for (float& x : p) x = nd(rng);
      imm.copy(partials.ptr(), p.data(), p.size() * 4);
      imm.fill(resid.ptr(), 0u, resid.size());
    }
    l0::Context& ctx;
    l0::Mem partials, resid, sumsq, land, send_ctr, fold_ctr, state, own, load_src, load_dst;
    l0::Queue queue;
    l0::Fence fence;
    l0::Queue load_queue;
    l0::Fence load_fence;
    l0::CmdList imm;
    std::unique_ptr<l0::Module> mod[32];   // by M - 1
    std::unique_ptr<l0::Kernel> send[32], fold[32];
    std::unique_ptr<l0::CmdList> list, load;
  };

  StressArm(l0::Context& c0, l0::Context& c1, uint32_t stride, bool load, uint32_t pairs, bool wide = false)
      : load(load),
        wide(wide),
        sides{std::make_unique<SSide>(c0, stride, 0u, wide ? kernels::kTpWideMRows : runtime::tp::kMRows),
              std::make_unique<SSide>(c1, stride, 1u, wide ? kernels::kTpWideMRows : runtime::tp::kMRows)} {
    const std::vector<uint32_t> ms =
        wide ? std::vector<uint32_t>{16, 32} : std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 7, 8};
    for (uint32_t r = 0; r < 2; ++r) {
      SSide& s = *sides[r];
      SSide& peer = *sides[1 - r];
      for (uint32_t M : ms) {
        const std::string v = wide ? kernels::tp_cross_variant(M, K, G, 4, true, r, kernels::kTpWideMRows, true)
                                   : kernels::tp_cross_variant(M, K, G, 4, true, r);
        s.mod[M - 1] = std::make_unique<l0::Module>(
            s.ctx, kernels::path(stride == 1 ? v.substr(0, v.size() - 3) + "_T1" + v.substr(v.size() - 3) : v));
        l0::Kernel& snd = *(s.send[M - 1] = std::make_unique<l0::Kernel>(*s.mod[M - 1], "tp_send"));
        l0::Kernel& fld = *(s.fold[M - 1] = std::make_unique<l0::Kernel>(*s.mod[M - 1], "tp_res_fold"));
        snd.group_size(256);
        fld.group_size(256);
        snd.arg_ptr(0, s.partials.ptr());
        snd.arg_ptr(1, peer.land.ptr());
        snd.arg_ptr(2, s.send_ctr.ptr());
        snd.arg_ptr(3, s.own.ptr());
        fld.arg_ptr(0, s.own.ptr());
        fld.arg_ptr(1, s.land.ptr());
        fld.arg_ptr(2, s.resid.ptr());
        fld.arg_ptr(3, s.sumsq.ptr());
        fld.arg_ptr(4, s.fold_ctr.ptr());
        fld.arg_ptr(5, s.state.ptr());
        fld.arg(6, uint32_t(1u << 22));
      }
      s.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(s.ctx));
      for (uint32_t i = 0; i < pairs; ++i) {
        const uint32_t M = wide ? kStressWideM[i % 16] : kStressM[i % 16];
        s.list->launch(*s.send[M - 1], G, wide ? 1 : M);   // TP_CHUNK_FLAG: a work-group a chunk for all rows
        s.list->launch(*s.fold[M - 1], G, M);
      }
      s.list->close();
      s.load = std::make_unique<l0::CmdList>(l0::CmdList::regular(s.ctx));
      for (uint32_t i = 0; i < 16; ++i) s.load->copy(s.load_dst.ptr(), s.load_src.ptr(), s.load_src.size());
      s.load->close();
    }
    reset();
  }
  // The landing at a trailer stride: data, trailers, page, flags, page (runtime::tp::Layout's at kTrailerStride).
  static size_t land_bytes(uint32_t stride, uint32_t mrows) {
    const Layout L{K, 1, G, mrows};
    const size_t flag_base = runtime::tp::round_up(runtime::tp::kSlots * L.data_words() +
                                                   size_t(runtime::tp::kSlots) * L.chunks() * stride,
                                                   runtime::tp::kPageWords);
    return runtime::tp::round_up(flag_base + size_t(runtime::tp::kSlots) * L.chunks() * runtime::tp::kFlagStride,
                                 runtime::tp::kPageWords) * 4;
  }
  void reset() {
    for (auto& s : sides) {
      s->imm.fill(s->land.ptr(), 0u, s->land.size());
      s->imm.fill(s->send_ctr.ptr(), 0u, s->send_ctr.size());
      s->imm.fill(s->fold_ctr.ptr(), 0u, s->fold_ctr.size());
      std::memset(s->state.ptr(), 0, s->state.size());
    }
  }
  // One list on both cards; false (printed, the arm reset) when either card recorded a failure.
  bool run(const char* name, uint64_t list_no) {
    if (load)
      for (auto& s : sides) s->load_queue.execute(*s->load, &s->load_fence);
    for (auto& s : sides) s->queue.execute(*s->list, &s->fence);
    for (auto& s : sides) CHECK(s->fence.wait_for(uint64_t(60) * 1000000000ull));
    if (load)
      for (auto& s : sides) CHECK(s->load_fence.wait_for(uint64_t(60) * 1000000000ull));
    bool ok = true;
    for (uint32_t r = 0; r < 2; ++r) {
      const uint32_t* w = sides[r]->state.as<uint32_t>();
      if (w[runtime::tp::kStatus] == 0u) continue;
      ok = false;
      const std::string late = w[6] == 0u ? "-" : w[6] == ~0u ? "never (lost)" : std::to_string(w[6] - 1u) + " loads";
      std::printf("FAIL %s list %llu card %u: status %u (1 timeout, 2 stale), call %u, chunk %u (g %u, m %u), flag %u, "
                  "trailer %u, %u failed chunk(s), trailer arrived late: %s\n",
                  name, (unsigned long long)list_no, r, w[0], w[3], w[4], w[4] / mrows(), w[4] % mrows(), w[1], w[2],
                  w[5],
                  late.c_str());
    }
    if (!ok) reset();
    return ok;
  }
  uint32_t mrows() const { return wide ? kernels::kTpWideMRows : runtime::tp::kMRows; }
  bool load, wide;
  std::unique_ptr<SSide> sides[2];
  uint64_t lists = 0, fails = 0;
};

// The drafter's crossing (tp.cl TP_SUM at 4 slices on the 32-row landing): card r's partials [4][M][K], tp_send (the
// slices summed into `own`, pushed to the peer) and tp_sum (card 0's part + card 1's into `out` slice 0, zeros in
// slices 1..3). `rf`: the twin with a flag a row (_RF), else the production build with a flag a chunk.
struct DraftSide {
  static constexpr uint32_t kS = 4;
  DraftSide(l0::Context& c, uint32_t M)
      : ctx(c),
        M(M),
        partials(c, l0::MemKind::Device, size_t(kS) * M * K * 4),
        out(c, l0::MemKind::Device, size_t(kS) * M * K * 4),
        land(c, l0::MemKind::Device, layout().total_bytes(), 4096),
        send_ctr(c, l0::MemKind::Device, layout().counter_bytes()),
        fold_ctr(c, l0::MemKind::Device, layout().counter_bytes()),
        state(c, l0::MemKind::Shared, runtime::tp::kStateWords * 4),
        own(c, l0::MemKind::Device, size_t(kernels::kTpWideMRows) * K * 4),
        queue(c),
        fence(queue),
        imm(l0::CmdList::immediate(c)) {
    imm.fill(land.ptr(), 0u, land.size());
    imm.fill(send_ctr.ptr(), 0u, send_ctr.size());
    imm.fill(fold_ctr.ptr(), 0u, fold_ctr.size());
    imm.fill(out.ptr(), 0xFFu, out.size());
    std::memset(state.ptr(), 0, state.size());
  }
  static Layout layout() { return Layout{K, 1, G, kernels::kTpWideMRows, true}; }
  static std::string variant(uint32_t M, uint32_t rank, bool rf) {
    return "tp_cross_M" + std::to_string(M) + "_K5120_G20_S4_F_R" + std::to_string(rank) + "_sum_MR32" +
           (rf ? "_RF" : "");
  }
  // a list of `pairs` crossings into `peer`'s landing
  void build(DraftSide& peer, uint32_t rank, bool rf, uint32_t pairs) {
    mod = std::make_unique<l0::Module>(ctx, kernels::path(variant(M, rank, rf)));
    send = std::make_unique<l0::Kernel>(*mod, "tp_send");
    sum = std::make_unique<l0::Kernel>(*mod, "tp_sum");
    send->group_size(256);
    sum->group_size(256);
    send->arg_ptr(0, partials.ptr());
    send->arg_ptr(1, peer.land.ptr());
    send->arg_ptr(2, send_ctr.ptr());
    send->arg_ptr(3, own.ptr());
    sum->arg_ptr(0, own.ptr());
    sum->arg_ptr(1, land.ptr());
    sum->arg_ptr(2, out.ptr());
    sum->arg_ptr(3, fold_ctr.ptr());
    sum->arg_ptr(4, state.ptr());
    sum->arg(5, uint32_t(1u << 22));
    list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx));
    for (uint32_t i = 0; i < pairs; ++i) {
      list->launch(*send, G, rf ? M : 1u);
      list->launch(*sum, G, M);
    }
    list->close();
  }
  l0::Context& ctx;
  uint32_t M;
  l0::Mem partials, out, land, send_ctr, fold_ctr, state, own;
  l0::Queue queue;
  l0::Fence fence;
  l0::CmdList imm;
  std::unique_ptr<l0::Module> mod;
  std::unique_ptr<l0::Kernel> send, sum;
  std::unique_ptr<l0::CmdList> list;
};

bool draft_built() {
  for (uint32_t M : {16u, 32u})
    for (uint32_t r : {0u, 1u})
      for (bool rf : {false, true})
        if (!std::ifstream(kernels::path(DraftSide::variant(M, r, rf))).good()) {
          std::printf("draft: %s is not built (the drafter's tp builds) - not run\n",
                      DraftSide::variant(M, r, rf).c_str());
          return false;
        }
  return true;
}

// both cards' lists at once; the wall in us
double run_pair(DraftSide& a, DraftSide& b) {
  const auto t0 = std::chrono::steady_clock::now();
  a.queue.execute(*a.list, &a.fence);
  b.queue.execute(*b.list, &b.fence);
  CHECK(a.fence.wait_for(uint64_t(20) * 1000000000ull));
  CHECK(b.fence.wait_for(uint64_t(20) * 1000000000ull));
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void check_draft(l0::Context& d0, l0::Context& d1, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 0.05f);
  for (uint32_t M : {16u, 32u}) {
    const size_t n = size_t(DraftSide::kS) * M * K;
    std::vector<float> P[2] = {std::vector<float>(n), std::vector<float>(n)};
    for (auto& p : P)
      for (float& x : p) x = nd(rng);
    std::vector<uint32_t> want(n, 0u);   // slice 0 the sum's bits, slices 1..3 zeros
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t k = 0; k < K; ++k) {
        float x = 0.f, y = 0.f;
        for (uint32_t s = 0; s < DraftSide::kS; ++s) x += P[0][(size_t(s) * M + m) * K + k];
        for (uint32_t s = 0; s < DraftSide::kS; ++s) y += P[1][(size_t(s) * M + m) * K + k];
        const float acc = (0.f + x) + y;
        std::memcpy(&want[size_t(m) * K + k], &acc, 4);
      }
    for (bool rf : {true, false}) {
      DraftSide a(d0, M), b(d1, M);
      a.imm.copy(a.partials.ptr(), P[0].data(), n * 4);
      b.imm.copy(b.partials.ptr(), P[1].data(), n * 4);
      a.build(b, 0, rf, 1);
      b.build(a, 1, rf, 1);
      for (uint32_t i = 0; i < kReplays; ++i) run_pair(a, b);
      for (DraftSide* s : {&a, &b}) {
        CHECK_EQ(s->state.as<uint32_t>()[runtime::tp::kStatus], 0u);
        std::vector<uint32_t> got(n), sc(G * kernels::kTpWideMRows), fc(G * kernels::kTpWideMRows);
        s->imm.copy(got.data(), s->out.ptr(), n * 4);
        s->imm.copy(sc.data(), s->send_ctr.ptr(), sc.size() * 4);
        s->imm.copy(fc.data(), s->fold_ctr.ptr(), fc.size() * 4);
        CHECK(got == want);   // both cards, both forms: the host's bits, so each other's
        CHECK(std::all_of(sc.begin(), sc.end(), [](uint32_t c) { return c == kReplays; }));
        CHECK(std::all_of(fc.begin(), fc.end(), [](uint32_t c) { return c == kReplays; }));
      }
    }
    std::printf("draft: %u rows, %u replays a form, both cards' sums bitwise the host's card-0-then-card-1 sum with a "
                "flag a chunk and with a flag a row, every counter at the call\n", M, kReplays);
  }
}

int bench_draft(l0::Context& d0, l0::Context& d1) {
  constexpr uint32_t kPairs = 10, kLists = 20, kRounds = 7;
  std::mt19937 rng(23);
  std::normal_distribution<float> nd(0.f, 0.05f);
  for (uint32_t M : {16u, 32u}) {
    const size_t n = size_t(DraftSide::kS) * M * K;
    std::vector<float> P(n);
    for (float& x : P) x = nd(rng);
    std::unique_ptr<DraftSide> arm[2][2];   // [form: 0 a flag a row, 1 a flag a chunk][card]
    for (uint32_t f = 0; f < 2; ++f) {
      arm[f][0] = std::make_unique<DraftSide>(d0, M);
      arm[f][1] = std::make_unique<DraftSide>(d1, M);
      for (uint32_t r = 0; r < 2; ++r) {
        arm[f][r]->imm.copy(arm[f][r]->partials.ptr(), P.data(), n * 4);
        arm[f][r]->build(*arm[f][1 - r], r, f == 0, kPairs);
      }
    }
    const auto lists = [&](uint32_t f) {
      double us = 0;
      for (uint32_t i = 0; i < kLists; ++i) us += run_pair(*arm[f][0], *arm[f][1]);
      return us / (kLists * kPairs);
    };
    lists(0);
    lists(1);
    std::vector<double> t[2];
    for (uint32_t i = 0; i < kRounds; ++i)
      for (uint32_t f = 0; f < 2; ++f) t[f].push_back(lists(f));
    for (auto& v : t) std::sort(v.begin(), v.end());
    for (uint32_t f = 0; f < 2; ++f)
      for (uint32_t r = 0; r < 2; ++r) CHECK_EQ(arm[f][r]->state.as<uint32_t>()[runtime::tp::kStatus], 0u);
    std::printf("bench-draft %u rows: A (a flag a row) %.2f us, B (a flag a chunk) %.2f us a crossing (tp_send + "
                "tp_sum, both cards, %u a list)\n", M, t[0][kRounds / 2], t[1][kRounds / 2], kPairs);
  }
  return 0;
}

int stress(l0::Context& d0, l0::Context& d1, double seconds, uint32_t pairs) {
  std::vector<std::unique_ptr<StressArm>> arms;
  const char* names[] = {"packed", "packed+load", "production", "production+load", "wide", "wide+load"};
  for (uint32_t stride : {1u, runtime::tp::kTrailerStride})
    for (bool load : {false, true}) arms.push_back(std::make_unique<StressArm>(d0, d1, stride, load, pairs));
  for (bool load : {false, true})
    arms.push_back(std::make_unique<StressArm>(d0, d1, runtime::tp::kTrailerStride, load, pairs, true));
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds)
    for (size_t i = 0; i < arms.size(); ++i) {
      StressArm& a = *arms[i];
      if (!a.run(names[i], a.lists)) ++a.fails;
      ++a.lists;
    }
  uint64_t fails = 0;
  for (size_t i = 0; i < arms.size(); ++i) {
    std::printf("STRESS %-15s %llu of %llu lists failed (%llu crossings, %u a list, M %s mixed)\n", names[i],
                (unsigned long long)arms[i]->fails, (unsigned long long)arms[i]->lists,
                (unsigned long long)(arms[i]->lists * pairs), pairs, arms[i]->wide ? "16 / 32" : "1..8");
    if (i >= 2) fails += arms[i]->fails;
  }
  return fails ? 1 : 0;   // the packed arms are the reproducer; only the production layout (and wide) must not fail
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
  if (argc > 1 && std::string(argv[1]) == "stress")
    return stress(d0, d1, argc > 2 ? std::atof(argv[2]) : 60.0, argc > 3 ? uint32_t(std::atoi(argv[3])) : 64);
  if (argc > 1 && std::string(argv[1]) == "bench-draft") return draft_built() ? bench_draft(d0, d1) : 77;
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.f, 0.05f);
  std::vector<uint16_t> resid(K);
  for (uint16_t& r : resid) r = common::f32_to_bf16(nd(rng) * 20.f);

  // --- slices: bitwise prep_res_fold over the one-card slices --------------------------------------------------------
  {
    std::vector<float> P(size_t(4) * K);
    for (float& p : P) p = nd(rng);
    Side ref(d0, Layout{K, 2, G}, 4);
    ref.imm.copy(ref.partials.ptr(), P.data(), P.size() * 4);
    ref.imm.copy(ref.resid.ptr(), resid.data(), K * 2);
    {
      l0::Module m(d0, kernels::path(kernels::prep_res_fold_variant(1, K, 4, G)));
      l0::Kernel k(m, "prep_res_fold");
      k.group_size(256);
      k.arg_ptr(0, ref.partials.ptr());
      k.arg_ptr(1, ref.resid.ptr());
      k.arg_ptr(2, ref.sumsq.ptr());
      l0::CmdList l = l0::CmdList::regular(d0);
      l.launch(k, G, 1);
      l.close();
      ref.queue.execute(l, &ref.fence);
      ref.fence.wait();
    }
    const std::vector<uint16_t> want_r = read<uint16_t>(ref, ref.resid, K);
    const std::vector<float> want_s = read<float>(ref, ref.sumsq, G);
    const Layout L{K, 2, G};
    Side a(d0, L, 2), b(d1, L, 2);
    a.imm.copy(a.partials.ptr(), P.data(), size_t(2) * K * 4);
    b.imm.copy(b.partials.ptr(), P.data() + size_t(2) * K, size_t(2) * K * 4);
    for (Side* s : {&a, &b}) s->imm.copy(s->resid0.ptr(), resid.data(), K * 2);
    build(a, b, 0, 2, false);
    build(b, a, 1, 2, false);
    replay(a, b);
    for (Side* s : {&a, &b}) {
      CHECK(read<uint16_t>(*s, s->resid, K) == want_r);
      const std::vector<float> got = read<float>(*s, s->sumsq, G);
      CHECK(std::memcmp(got.data(), want_s.data(), G * 4) == 0);
    }
    std::printf("slices: %u replays, both cards' residual and sums of squares bitwise prep_res_fold SP4's\n", kReplays);
  }
  // --- folded: both cards equal, the host's two-row sum ------------------------------------------------------------
  {
    std::vector<float> P(size_t(8) * K);
    for (float& p : P) p = nd(rng);
    const Layout L{K, 1, G};
    Side a(d0, L, 4), b(d1, L, 4);
    a.imm.copy(a.partials.ptr(), P.data(), size_t(4) * K * 4);
    b.imm.copy(b.partials.ptr(), P.data() + size_t(4) * K, size_t(4) * K * 4);
    for (Side* s : {&a, &b}) s->imm.copy(s->resid0.ptr(), resid.data(), K * 2);
    build(a, b, 0, 4, true);
    build(b, a, 1, 4, true);
    replay(a, b);
    const std::vector<uint16_t> ra = read<uint16_t>(a, a.resid, K), rb = read<uint16_t>(b, b.resid, K);
    CHECK(ra == rb);
    CHECK(read<float>(a, a.sumsq, G) == read<float>(b, b.sumsq, G));
    for (uint32_t k = 0; k < K; ++k) {
      float x = 0.f, y = 0.f;
      for (uint32_t s = 0; s < 4; ++s) x += P[size_t(s) * K + k];
      for (uint32_t s = 4; s < 8; ++s) y += P[size_t(s) * K + k];
      const float acc = (0.f + x) + y;
      const uint16_t want = common::f32_to_bf16(common::bf16_to_f32(resid[k]) +
                                                common::bf16_to_f32(common::f32_to_bf16(acc)));
      CHECK_EQ(ra[k], want);
    }
    std::printf("folded: %u replays, both cards bitwise each other and the host's card-0-then-card-1 sum\n", kReplays);
  }
  // --- wide: 16 rows on the 32-row landing, the bf16 wire; the host's sums and squares' tree ------------------------
  {
    constexpr uint32_t M = 16, kChunk = K / G;
    std::vector<float> P(size_t(8) * M * K);
    for (float& p : P) p = nd(rng);
    std::vector<uint16_t> r16(size_t(M) * K);
    for (uint16_t& r : r16) r = common::f32_to_bf16(nd(rng) * 20.f);
    const Layout L{K, 1, G, kernels::kTpWideMRows};
    Side a(d0, L, 4, M), b(d1, L, 4, M);
    a.imm.copy(a.partials.ptr(), P.data(), size_t(4) * M * K * 4);
    b.imm.copy(b.partials.ptr(), P.data() + size_t(4) * M * K, size_t(4) * M * K * 4);
    for (Side* s : {&a, &b}) s->imm.copy(s->resid0.ptr(), r16.data(), r16.size() * 2);
    build(a, b, 0, 4, true, M, L.mrows, true);
    build(b, a, 1, 4, true, M, L.mrows, true);
    replay(a, b);
    std::vector<uint16_t> want(size_t(M) * K);
    std::vector<float> want_s(size_t(G) * M);
    const auto bf = [](float v) { return common::bf16_to_f32(common::f32_to_bf16(v)); };
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t g = 0; g < G; ++g) {
        float red[kChunk];
        for (uint32_t i = 0; i < kChunk; ++i) {
          const uint32_t k = g * kChunk + i;
          float x = 0.f, y = 0.f;
          for (uint32_t s = 0; s < 4; ++s) x += P[(size_t(s) * M + m) * K + k];
          for (uint32_t s = 4; s < 8; ++s) y += P[(size_t(s) * M + m) * K + k];
          const float acc = (0.f + bf(x)) + bf(y);
          const size_t e = size_t(m) * K + k;
          want[e] = common::f32_to_bf16(common::bf16_to_f32(r16[e]) + bf(acc));
          const float v = common::bf16_to_f32(want[e]);
          red[i] = v * v;
        }
        for (uint32_t stride = kChunk / 2; stride > 0; stride >>= 1)
          for (uint32_t i = 0; i < stride; ++i) red[i] += red[i + stride];
        want_s[size_t(g) * M + m] = red[0];
      }
    for (Side* s : {&a, &b}) {
      CHECK(read<uint16_t>(*s, s->resid, want.size()) == want);
      const std::vector<float> got = read<float>(*s, s->sumsq, want_s.size());
      CHECK(std::memcmp(got.data(), want_s.data(), want_s.size() * 4) == 0);
    }
    std::printf("wide: %u replays, both cards' residual and sums of squares bitwise the host's at 16 rows, bf16 wire\n",
                kReplays);
  }
  // --- draft: the drafter's fp32 sums at 16 and 32 rows, a flag a chunk and a flag a row ----------------------------
  if (draft_built()) check_draft(d0, d1, rng);
  std::printf("tp_kernels_test: OK\n");
  return 0;
}
