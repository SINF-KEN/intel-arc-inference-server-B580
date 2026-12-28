// full-vocabulary top-64 candidates, then exact int8-row reranking to the selector's top 16.
//   dflash_head_kernels_test                 the checks
//   dflash_head_kernels_test --bench <dir>   the drafters' df_candidate_select1 / select2 (64 and 80 candidates;
//                                            select1's pairs and select2's outputs compared byte for byte first)
//                                            timed against the same names' binaries in <dir> (another tree's
//                                            build/kernels): a list of 40 launches, A / B interleaved, the median of 7
//                                            rounds in us a launch; the candidate readback's df_candidate_stage1 and
//                                            df_candidate_values the same way (their outputs compared on random rows
//                                            and on masked, penalised and tied ones); the selector walk (df_select at
//                                            248320-row codebooks, K 7, T 0 and 0.7: A's and B's readback and Control
//                                            compared byte for byte first)
//   dflash_head_kernels_test --bench-rerank <dir>  every drafter's df_rerank build (Qwen4-35B-A3B's K 2048,
//                                            Flash-Next's 2560, Qwen3.8's 5120 at 80 candidates, Inkling's 2304; the
//                                            full vocabulary and a tp half) against the same names' binaries in <dir>,
//                                            each in its own form (one launch a work-group a row, or df_rerank over
//                                            C / kRerankCands work-groups a row and df_rerank_top): A's and B's
//                                            cand / unary compared byte for byte first, then a list of 40 reranks
//                                            (new random ids each), A / B interleaved, the median of 7 rounds in us
//                                            a rerank
//   dflash_head_kernels_test --bench-attn <NH> <NKV> <A part> <A WG> <A PB> <A reduce> <B part> <B WG> <B PB> <B reduce>
//                                            the drafter's attention (part + reduce, 8 rows, K 7, the window full of a
//                                            2048-slot ring at position 4300) as 5 layers' pairs in one list, A / B
//                                            binaries by path, interleaved, the median of 7 rounds in us a layer;
//                                            the outputs and the parts' partials compared byte for byte
//   dflash_head_kernels_test --bench-spine-attn [<part>:<KS>[:<PB>:<reduce>] ...]  DSpine's causal attention over
//                                            its 8192-slot ring (16 rows, K 15): the tiled part (H4 B4) against the
//                                            production DPAS part, or against each named DPAS part (df_attn_dpas.cl at
//                                            M 16, its KS, PB and reduce; PB 64 and the tiled binary's reduce by
//                                            default), 5 layers of part + reduce in one list at
//                                            positions 4096 and 32768, A / B interleaved, the median of 7 rounds in us
//                                            a layer (the default run checks them first: the tiled part byte for byte,
//                                            the production DPAS part by cosine)
//   dflash_head_kernels_test --bench-spine-rb2  DSpine's DPAS part with both 8-row blocks of a kv head in one
//                                            work-group (df_attn_dpas.cl RB2, grid (NKV, TGT)) against the grid-z part
//                                            (grid (NKV, TGT, 2)), one card's shape and a tp card's half, each with its
//                                            reduce: 5 layers of part + reduce in one list at positions 4096 and 32768,
//                                            K 15, A / B interleaved, the median of 7 rounds in us a layer (the default
//                                            run checks them first: partials and outputs byte for byte at positions
//                                            600 / 4100 / 9000 / 33000 and K 15 / 5 / 0)
//   dflash_head_kernels_test --draft-attn [<dir>]  the drafters' draft attention at every batched list (Qwen4-35B-A3B's
//                                            8-row ring form and its batched forms at 8 / 16 / 32 / 64 rows, Qwen3.8 /
//                                            Flash-Next's at 8 / 16 / 32 / 64, a tp card's half's at 16 / 32, packed as
//                                            the drafters pack 1..16 requests): the binaries the drafters load against the
//                                            variants' own (or the same names in <dir>), partials and outputs byte for
//                                            byte (the default run checks it against the own binaries)
//   dflash_head_kernels_test --bench-draft-attn [<dir>]  the same, then each list's part, reduce and pair timed: 5
//                                            layers a pass, own / loaded interleaved, the median of 15 rounds in us a
//                                            layer
//   dflash_head_kernels_test --bench-prep <dir>  the drafters' df_norm (8 rows) and df_qkv_prep (8 rows at position
//                                            4000) - every model's df_prep build, one card and a tp card - timed
//                                            against the same names' binaries in <dir> (another tree's
//                                            build/kernels): a list of 40 launches, A / B interleaved, the median of
//                                            7 rounds in us a launch; A's and B's outputs compared byte for byte first
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "check.h"
#include "kernels/dflash_kernels.h"
#include "kernels/dflash_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_rows.h"

namespace kd = kernels::dflash;

struct Env {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence fence{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template<class T> l0::Mem up(const std::vector<T>& v) {
    l0::Mem b(ctx, l0::MemKind::Device, v.size() * sizeof(T));
    imm.copy(b.ptr(), v.data(), b.size());
    return b;
  }
  template<class T> std::vector<T> read(const l0::Mem& b, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), b.ptr(), n * sizeof(T));
    return v;
  }
  void run(l0::Kernel& k, unsigned x, unsigned y = 1) {
    auto list = l0::CmdList::regular(ctx);
    list.launch(k, x, y);
    list.close();
    q.execute(list, &fence);
    fence.wait();
  }
};

// R logits rows of N for the candidate readback (runtime::TopLogits), by the row's number mod 4: masked ids (-inf,
// a chunk all -inf, so real ids at -inf are candidates) and penalised ones; ties (more of one value in a chunk than
// places, a whole chunk of one value, one value across chunks); a chunk with fewer live ids than places (the rest NaN)
// and the float range's ends; a row all -inf but 5 ids. Ids at or above `used` hold +inf, as a head's padding may.
std::vector<float> readback_rows(unsigned N, unsigned used, unsigned R, std::mt19937& g) {
  std::normal_distribution<float> nd(0, 3);
  std::vector<float> logits(size_t(R) * N);
  for (auto& x : logits) x = nd(g);
  for (unsigned r = 0; r < R; ++r) {
    float* row = logits.data() + size_t(r) * N;
    switch (r % 4) {
      case 0:
        for (unsigned i = 0; i < 2000; ++i) row[g() % used] = -INFINITY;
        for (unsigned i = 4096; i < 8192; ++i) row[i] = -INFINITY;
        for (unsigned i = 0; i < 2000; ++i) {
          float& x = row[g() % used];
          x = x > 0 ? x / 1.3f : x * 1.3f;
        }
        for (unsigned i = 0; i < 40; ++i) row[g() % used] = -1e30f;
        break;
      case 1:
        for (unsigned i = 0; i < 300; ++i) row[2 * 4096 + 13 * i] = 9.5f;
        for (unsigned i = 3 * 4096; i < 4 * 4096; ++i) row[i] = 9.5f;
        for (unsigned i = 0; i < 90; ++i) row[(4093 * i + 7) % used] = 11.0f;
        break;
      case 2:
        for (unsigned i = 0; i < 4096; ++i)
          if (i % 400 != 3) row[i] = NAN;
        row[g() % used] = INFINITY;
        row[g() % used] = std::numeric_limits<float>::max();
        row[g() % used] = std::numeric_limits<float>::lowest();
        break;
      default:
        for (unsigned i = 0; i < used; ++i) row[i] = -INFINITY;
        for (unsigned i = 0; i < 5; ++i) row[g() % used] = nd(g);
    }
    for (unsigned i = used; i < N; ++i) row[i] = INFINITY;
  }
  return logits;
}

// The candidate readback's two kernels on readback_rows at 1, 8, 16 and 32 rows: df_candidate_stage1's part is each
// chunk's C best (the larger logit, then the lower id; NaN never), best first, each value bitwise its logit, (-inf,
// 2^31) past the live ones; df_candidate_values' ids and values are the row's C best the same way, (0x7FFFFFFF, -inf)
// past them. A row's bytes are the same at every row count (row r of 32 is row r of 8). `variant`: the binary of rows
// of N with `used` real ids at C; one not built is skipped.
void check_readback(Env& e, const std::string& variant, unsigned N, unsigned used, unsigned C) {
  if (!std::filesystem::exists(kernels::path(variant))) {
    std::printf("check_readback: %s not built, skipped\n", variant.c_str());
    return;
  }
  const unsigned chunks = (N + 4095) / 4096, RMAX = 32;
  std::mt19937 g(97);
  const auto logits = readback_rows(N, used, RMAX, g);
  auto in = e.up(logits);
  auto part = e.up(std::vector<float>(size_t(RMAX) * chunks * C * 2));
  auto cand = e.up(std::vector<uint32_t>(size_t(RMAX) * C));
  auto val = e.up(std::vector<float>(size_t(RMAX) * C));
  l0::Module mod(e.ctx, kernels::path(variant));
  l0::Kernel k1(mod, "df_candidate_stage1"), k2v(mod, "df_candidate_values");
  k1.group_size(256);
  k1.arg_ptr(0, in.ptr());
  k1.arg_ptr(1, part.ptr());
  k2v.group_size(256);
  k2v.arg_ptr(0, part.ptr());
  k2v.arg_ptr(1, cand.ptr());
  k2v.arg_ptr(2, val.ptr());
  const float ninf = -INFINITY, none = 2147483648.0f;
  // row r's expected part [chunks][C][2], ids [C] and values [C]
  std::vector<float> want_part(size_t(RMAX) * chunks * C * 2), want_val(size_t(RMAX) * C);
  std::vector<uint32_t> want_ids(size_t(RMAX) * C);
  for (unsigned r = 0; r < RMAX; ++r) {
    const float* row = logits.data() + size_t(r) * N;
    const auto better = [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); };
    std::vector<uint32_t> all;
    for (unsigned ch = 0; ch < chunks; ++ch) {
      std::vector<uint32_t> live;
      for (uint32_t i = ch * 4096; i < std::min(used, (ch + 1) * 4096); ++i)
        if (!std::isnan(row[i])) live.push_back(i);
      std::sort(live.begin(), live.end(), better);
      live.resize(std::min<size_t>(C, live.size()));
      all.insert(all.end(), live.begin(), live.end());
      for (unsigned c = 0; c < C; ++c) {
        const size_t at = (size_t(r) * chunks + ch) * C * 2 + c * 2;
        want_part[at] = c < live.size() ? row[live[c]] : ninf;
        want_part[at + 1] = c < live.size() ? float(live[c]) : none;
      }
    }
    std::sort(all.begin(), all.end(), better);
    for (unsigned c = 0; c < C; ++c) {
      want_ids[size_t(r) * C + c] = c < all.size() ? all[c] : 0x7FFFFFFFu;
      want_val[size_t(r) * C + c] = c < all.size() ? row[all[c]] : ninf;
    }
  }
  for (const unsigned R : {1u, 8u, 16u, 32u}) {
    e.imm.copy(part.ptr(), std::vector<uint32_t>(part.size() / 4, 0xFFFFFFFFu).data(), part.size());
    e.imm.copy(cand.ptr(), std::vector<uint32_t>(cand.size() / 4, 0xFFFFFFFFu).data(), cand.size());
    e.imm.copy(val.ptr(), std::vector<uint32_t>(val.size() / 4, 0xFFFFFFFFu).data(), val.size());
    e.run(k1, chunks, R);
    e.run(k2v, R);
    const auto parts = e.read<float>(part, size_t(R) * chunks * C * 2);
    const auto ids = e.read<uint32_t>(cand, size_t(R) * C);
    const auto vals = e.read<float>(val, size_t(R) * C);
    CHECK(std::memcmp(parts.data(), want_part.data(), parts.size() * 4) == 0);
    CHECK(std::memcmp(ids.data(), want_ids.data(), ids.size() * 4) == 0);
    CHECK(std::memcmp(vals.data(), want_val.data(), vals.size() * 4) == 0);
  }
  std::printf("check_readback: %s OK\n", variant.c_str());
}

// C: 64 (the int4 head's) or 80 (2-bit head's default)
void check_candidates(Env& e, unsigned C) {
  constexpr unsigned N = 248320, used = 248077, R = 7, chunks = (N + 4095) / 4096;
  std::mt19937 g(91);
  std::uniform_real_distribution<float> rand(-2, 2);
  std::vector<float> logits(size_t(R) * N);
  for (auto& v : logits) v = rand(g);
  for (unsigned r = 0; r < R; ++r) {
    // ties across lanes/chunks; row 3's 300 more than stage 2's threshold path holds (its radix select)
    for (unsigned i = 0; i < (r == 0 ? 80u : r == 3 ? 300u : 8u); ++i)
      logits[size_t(r) * N + (4093 * i + 7) % used] = 10.0f;
    logits[size_t(r) * N + 5] = NAN;
    for (unsigned i = used; i < N; ++i) logits[size_t(r) * N + i] = INFINITY;
  }
  // a chunk with more ties at the 64th place than places (row 2, chunk 5: 300 x 3.0, row 2's best after
  // its 8 x 10.0) - the lowest ids among the ties win.
  for (unsigned i = 0; i < 300; ++i) logits[size_t(2) * N + 5 * 4096 + 13 * i] = 3.0f;
  auto in = e.up(logits);
  auto part = e.up(std::vector<float>(size_t(R) * chunks * C * 2));
  auto cand = e.up(std::vector<uint32_t>(size_t(R) * C));
  l0::Module mod(e.ctx, kernels::path(kd::candidate_topk_variant(C)));
  l0::Kernel k1(mod, "df_candidate_stage1"), k2(mod, "df_candidate_stage2");
  k1.group_size(256);
  k1.arg_ptr(0, in.ptr());
  k1.arg_ptr(1, part.ptr());
  k2.group_size(256);
  k2.arg_ptr(0, part.ptr());
  k2.arg_ptr(1, cand.ptr());
  l0::Kernel k1r(mod, "df_candidate_select1");   // stage 1 by radix select, the same cand
  k1r.group_size(256);
  k1r.arg_ptr(0, in.ptr());
  k1r.arg_ptr(1, part.ptr());
  for (unsigned repeat = 0; repeat < 4; ++repeat) {
    e.run(repeat < 2 ? k1 : k1r, chunks, R);
    e.run(k2, R);
    const auto got = e.read<uint32_t>(cand, size_t(R) * C);
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::topk(logits.data() + size_t(r) * N, used, C, 1, 0);
      for (unsigned c = 0; c < C; ++c) CHECK_EQ(got[r * C + c], want[c].i);
    }
    if (repeat < 2) continue;
    // select1's pairs: each chunk's C best (larger value, then the lower id; NaN never) in the lanes' order - lane
    // by lane, each lane's ids ascending - byte for byte (the threshold path and, on row 2's tied chunk, the radix)
    const auto parts = e.read<float>(part, size_t(R) * chunks * C * 2);
    for (unsigned r = 0; r < R; ++r)
      for (unsigned ch = 0; ch < chunks; ++ch) {
        std::vector<uint32_t> live;
        for (uint32_t i = ch * 4096; i < std::min(used, (ch + 1) * 4096); ++i)
          if (!std::isnan(logits[size_t(r) * N + i])) live.push_back(i);
        const float* row = logits.data() + size_t(r) * N;
        std::sort(live.begin(), live.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        live.resize(std::min<size_t>(C, live.size()));
        std::sort(live.begin(), live.end(), [](uint32_t a, uint32_t b) {
          return a % 256 < b % 256 || (a % 256 == b % 256 && a < b);
        });
        for (unsigned c = 0; c < live.size(); ++c) {
          const size_t at = (size_t(r) * chunks + ch) * C * 2 + c * 2;
          CHECK(std::memcmp(&parts[at], &row[live[c]], 4) == 0);
          CHECK_EQ(uint32_t(parts[at + 1]), live[c]);
        }
      }
  }
  // stage 2 with the values (a sampled verify's candidate rows): the same ids in the same order, each value bitwise its
  // logit, -inf past the live ones
  auto val = e.up(std::vector<float>(size_t(R) * C));
  l0::Kernel k2v(mod, "df_candidate_values");
  k2v.group_size(256);
  k2v.arg_ptr(0, part.ptr());
  k2v.arg_ptr(1, cand.ptr());
  k2v.arg_ptr(2, val.ptr());
  e.run(k1, chunks, R);
  e.run(k2v, R);
  {
    const auto got = e.read<uint32_t>(cand, size_t(R) * C);
    const auto vals = e.read<float>(val, size_t(R) * C);
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::topk(logits.data() + size_t(r) * N, used, C, 1, 0);
      for (unsigned c = 0; c < C; ++c) {
        CHECK_EQ(got[r * C + c], want[c].i);
        const float v = got[r * C + c] == 0x7FFFFFFFu ? -INFINITY : logits[size_t(r) * N + got[r * C + c]];
        CHECK(std::memcmp(&vals[r * C + c], &v, 4) == 0);
      }
    }
  }
  // stage 2 by a threshold or radix select - the same ids, in the lanes' order of stage 1's pairs (lane by lane, each
  // lane's pairs ascending), ties at the C-th place included
  l0::Kernel k2s(mod, "df_candidate_select2");
  k2s.group_size(256);
  k2s.arg_ptr(0, part.ptr());
  k2s.arg_ptr(1, cand.ptr());
  for (unsigned repeat = 0; repeat < 2; ++repeat) {
    e.run(k1r, chunks, R);
    e.run(k2s, R);
    const auto got = e.read<uint32_t>(cand, size_t(R) * C);
    const auto parts = e.read<float>(part, size_t(R) * chunks * C * 2);
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::topk(logits.data() + size_t(r) * N, used, C, 1, 0);
      std::vector<uint32_t> set;
      for (unsigned c = 0; c < C; ++c) set.push_back(want[c].i);
      std::sort(set.begin(), set.end());
      std::vector<uint32_t> order;   // pair i is lane i % 256's (i / 256)-th
      for (unsigned l = 0; l < 256; ++l)
        for (unsigned i = l; i < chunks * C; i += 256) {
          const float fi = parts[(size_t(r) * chunks * C + i) * 2 + 1];
          if (fi < float(used) && std::binary_search(set.begin(), set.end(), uint32_t(fi)))
            order.push_back(uint32_t(fi));
        }
      CHECK(order.size() == C);
      CHECK(std::equal(order.begin(), order.end(), got.begin() + r * C));
    }
  }
  std::printf("candidate top%u OK: real shape, padding mask, NaN, ties and deterministic replay; the select stage 1 "
              "the same ids and its pairs in the lanes' order byte for byte, the select stage 2 the same ids in the pairs' lanes' order (threshold and radix), the values stage the same ids with their logits\n", C);
}

// The rerank reads the real head's layout (N 248320 rows: k-major tiles at that width, loader::
// int8_tiled_index); rows 0..127 hold random weights, the rest zero. Against the host reference, and byte for byte
// against the n-major order (the test's own df_rerank_*_NM build over the same rows tiled n-major).
void check_rerank(Env& e, unsigned C) {
  constexpr unsigned K = 5120, N = 248320, ROWS = 128, USED = 248077, R = 7;
  std::mt19937 g(92);
  std::vector<int8_t> w(size_t(N) * K, 0), wn(w.size(), 0);
  for (unsigned n = 0; n < ROWS; ++n)
    for (unsigned k = 0; k < K; ++k) {
      const int8_t v = int8_t(int(g() % 255) - 127);
      w[dfref::i8_index(K, N, k, n)] = v;
      wn[(size_t(n / 16) * (K / 16) + k / 16) * 256 + size_t(k % 16) * 16 + n % 16] = v;
    }
  std::vector<float> scale(N, 0.0f);
  for (unsigned n = 0; n < ROWS; ++n) scale[n] = 0.0007f + float(g() % 100) * 0.00001f;
  std::vector<uint16_t> x(size_t(R) * K);
  for (auto& v : x) v = dfref::rne(float(int(g() % 10001) - 5000) / 10000.0f);
  std::fill(x.begin(), x.begin() + K, uint16_t(0));   // all scores tie: lower real id wins
  std::vector<uint32_t> ids(size_t(R) * C);
  for (unsigned r = 0; r < R; ++r) {
    for (unsigned c = 0; c < C; ++c) ids[r * C + c] = (c * 37 + r * 11) % ROWS;
    ids[r * C] = 0x7FFFFFFFu;
    ids[r * C + 1] = USED;   // padded/masked vocabulary id, never gather it
  }
  auto bs = e.up(scale), bx = e.up(x), bi = e.up(ids);
  auto out = e.up(std::vector<uint32_t>(R * 16));
  auto unary = e.up(std::vector<float>(R * 16));
  auto score = e.up(std::vector<float>(size_t(R) * C));
  // One rerank of build `v` over weights `w`: the candidates and their values.
  auto rerank = [&](const std::string& v, const std::vector<int8_t>& wt, float cap, std::vector<uint32_t>& got,
                    std::vector<float>& vals) {
    l0::Mem bw = e.up(wt);
    l0::Module mod(e.ctx, kernels::path(v));
    l0::Kernel k(mod, "df_rerank"), top(mod, "df_rerank_top");
    k.group_size(kd::kRerankCands * 16);
    k.arg_ptr(0, bw.ptr());
    k.arg_ptr(1, bs.ptr());
    k.arg_ptr(2, bx.ptr());
    k.arg_ptr(3, bi.ptr());
    k.arg_ptr(4, score.ptr());
    top.group_size(C);
    top.arg_ptr(0, bi.ptr());
    top.arg_ptr(1, score.ptr());
    top.arg(2, 1.5f);
    top.arg(3, cap);
    top.arg_ptr(4, out.ptr());
    top.arg_ptr(5, unary.ptr());
    e.run(k, C / kd::kRerankCands, R);
    e.run(top, R);
    got = e.read<uint32_t>(out, R * 16);
    vals = e.read<float>(unary, R * 16);
  };
  for (float cap : {0.0f, 30.0f}) {
    std::vector<uint32_t> got, got_nm;
    std::vector<float> vals, vals_nm;
    rerank(kd::rerank_variant(C), w, cap, got, vals);
    rerank(kd::rerank_variant(C) + "_NM", wn, cap, got_nm, vals_nm);
    CHECK(got == got_nm);
    CHECK(std::memcmp(vals.data(), vals_nm.data(), vals.size() * 4) == 0);   // bitwise the n-major order
    for (unsigned r = 0; r < R; ++r) {
      const auto want = dfref::rerank_candidates(w.data(), scale.data(), K, N, USED, x.data() + size_t(r) * K,
                                                ids.data() + r * C, 1.5f, cap, C);
      for (unsigned c = 0; c < 16; ++c) {
        CHECK_EQ(got[r * 16 + c], want[c].i);
        CHECK(vals[r * 16 + c] == want[c].v ||
              std::fabs(vals[r * 16 + c] - want[c].v) <= 4e-7f * std::fabs(want[c].v));
      }
    }
  }
  std::printf("exact int8 rerank OK: all %u candidates, real K, masked ids, ties, scaling and softcap; bitwise "
              "today's n-major order\n", C);
}

// us an entry of a list of `L` entries, `append(list, i)` recording entry i, timed after two warm replays
template<class Append>
double time_appends(Env& e, unsigned L, Append append) {
  auto list = l0::CmdList::regular(e.ctx);
  for (unsigned i = 0; i < L; ++i) append(list, i);
  list.close();
  for (unsigned i = 0; i < 2; ++i) {
    e.q.execute(list, &e.fence);
    e.fence.wait();
  }
  const auto t0 = std::chrono::steady_clock::now();
  e.q.execute(list, &e.fence);
  e.fence.wait();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
}
// us a launch of `k` (grid x, y), a list of `L` launches
template<class Bind>
double time_list(Env& e, l0::Kernel& k, unsigned x, unsigned y, unsigned L, Bind bind) {
  return time_appends(e, L, [&](l0::CmdList& list, unsigned i) {
    bind(k, i);
    list.launch(k, x, y);
  });
}

void bench(Env& e, const std::string& adir) {
  constexpr unsigned L = 40, ROUNDS = 7;
  const auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  std::mt19937 g(93);
  for (const unsigned R : {7u, 8u, 31u})
  for (const auto& [N, used, C] : {std::tuple{248320u, 248077u, 64u}, std::tuple{124160u, 123917u, 64u},
                                   std::tuple{248320u, 248077u, 80u}, std::tuple{124160u, 123917u, 80u},
                                   std::tuple{200064u, 200058u, 64u}}) {
    const std::string v =
        "df_candidate_R7_N" + std::to_string(N) + "_U" + std::to_string(used) + "_K" + std::to_string(C);
    const std::string a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(kernels::path(v)) || !std::filesystem::exists(a)) continue;
    const unsigned chunks = (N + 4095) / 4096;
    std::normal_distribution<float> nd(0, 3);
    std::vector<float> logits(size_t(R) * N);
    for (auto& x : logits) x = nd(g);
    auto in = e.up(logits);
    auto part = e.up(std::vector<float>(size_t(R) * chunks * C * 2));
    auto cand = e.up(std::vector<uint32_t>(size_t(R) * C));
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    l0::Kernel ka(ma, "df_candidate_select1"), kb(mb, "df_candidate_select1");
    std::vector<double> ta, tb;
    for (l0::Kernel* k : {&ka, &kb}) {
      k->group_size(256);
      k->arg_ptr(0, in.ptr());
      k->arg_ptr(1, part.ptr());
    }
    // A's pairs and B's compared byte for byte first (both over the same filled part)
    std::vector<float> pa;
    for (l0::Kernel* k : {&ka, &kb}) {
      e.imm.copy(part.ptr(), std::vector<uint32_t>(part.size() / 4, 0xFFFFFFFFu).data(), part.size());
      e.run(*k, chunks, R);
      const auto got = e.read<float>(part, part.size() / 4);
      if (k == &ka) pa = got;
      else
        std::printf("bench %s R%u select1: A and B outputs %s\n", v.c_str(), R,
                    std::memcmp(got.data(), pa.data(), part.size()) == 0 ? "identical" : "DIFFER");
    }
    const auto nop = [](l0::Kernel&, unsigned) {};
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, ka, chunks, R, L, nop));
      tb.push_back(time_list(e, kb, chunks, R, L, nop));
    }
    std::printf("bench %s R%u select1: A %.2f us, B %.2f us a launch\n", v.c_str(), R, median(ta), median(tb));
    // stage 2 on B's pairs: A's cand and B's compared byte for byte first
    l0::Kernel sa(ma, "df_candidate_select2"), sb(mb, "df_candidate_select2");
    for (l0::Kernel* k : {&sa, &sb}) {
      k->group_size(256);
      k->arg_ptr(0, part.ptr());
      k->arg_ptr(1, cand.ptr());
    }
    std::vector<uint32_t> ca;
    for (l0::Kernel* k : {&sa, &sb}) {
      e.imm.copy(cand.ptr(), std::vector<uint32_t>(size_t(R) * C, 0xFFFFFFFFu).data(), cand.size());
      e.run(*k, R);
      const auto got = e.read<uint32_t>(cand, size_t(R) * C);
      if (k == &sa) ca = got;
      else std::printf("bench %s R%u select2: A and B outputs %s\n", v.c_str(), R, got == ca ? "identical" : "DIFFER");
    }
    ta.clear();
    tb.clear();
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, sa, R, 1, L, nop));
      tb.push_back(time_list(e, sb, R, 1, L, nop));
    }
    std::printf("bench %s R%u select2: A %.2f us, B %.2f us a launch\n", v.c_str(), R, median(ta), median(tb));
    // the candidate readback (runtime::TopLogits): stage 1's part, then the ids and values, A's and B's compared byte
    // for byte on these rows and on readback_rows' masked, penalised and tied ones
    auto val = e.up(std::vector<float>(size_t(R) * C));
    auto hard = e.up(readback_rows(N, used, R, g));
    l0::Kernel ra(ma, "df_candidate_stage1"), rb(mb, "df_candidate_stage1");
    l0::Kernel va(ma, "df_candidate_values"), vb(mb, "df_candidate_values");
    for (l0::Kernel* k : {&ra, &rb}) {
      k->group_size(256);
      k->arg_ptr(1, part.ptr());
    }
    for (l0::Kernel* k : {&va, &vb}) {
      k->group_size(256);
      k->arg_ptr(0, part.ptr());
      k->arg_ptr(1, cand.ptr());
      k->arg_ptr(2, val.ptr());
    }
    for (const l0::Mem* rows : {&hard, &in}) {   // the random rows last: the timed lists read them
      std::vector<float> a_part, a_val;
      std::vector<uint32_t> a_ids;
      for (const bool b : {false, true}) {
        l0::Kernel& k1 = b ? rb : ra;
        k1.arg_ptr(0, rows->ptr());
        e.imm.copy(part.ptr(), std::vector<uint32_t>(part.size() / 4, 0xFFFFFFFFu).data(), part.size());
        e.imm.copy(cand.ptr(), std::vector<uint32_t>(cand.size() / 4, 0xFFFFFFFFu).data(), cand.size());
        e.imm.copy(val.ptr(), std::vector<uint32_t>(val.size() / 4, 0xFFFFFFFFu).data(), val.size());
        e.run(k1, chunks, R);
        e.run(b ? vb : va, R);
        const auto got_part = e.read<float>(part, part.size() / 4);
        const auto got_ids = e.read<uint32_t>(cand, size_t(R) * C);
        const auto got_val = e.read<float>(val, size_t(R) * C);
        if (!b) {
          a_part = got_part;
          a_ids = got_ids;
          a_val = got_val;
        } else {
          std::printf("bench %s R%u readback (%s rows): A and B part %s, ids %s, values %s\n", v.c_str(), R,
                      rows == &in ? "random" : "masked / tied",
                      std::memcmp(got_part.data(), a_part.data(), part.size()) == 0 ? "identical" : "DIFFER",
                      got_ids == a_ids ? "identical" : "DIFFER",
                      std::memcmp(got_val.data(), a_val.data(), val.size()) == 0 ? "identical" : "DIFFER");
        }
      }
    }
    ta.clear();
    tb.clear();
    std::vector<double> ua, ub;
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, ra, chunks, R, L, nop));
      tb.push_back(time_list(e, rb, chunks, R, L, nop));
      ua.push_back(time_list(e, va, R, 1, L, nop));
      ub.push_back(time_list(e, vb, R, 1, L, nop));
    }
    std::printf("bench %s R%u readback: stage1 A %.2f us, B %.2f us; values A %.2f us, B %.2f us a launch\n",
                v.c_str(), R, median(ta), median(tb), median(ua), median(ub));
  }
  {
    const std::string v = kd::select_variant(true);
    const std::string a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(a)) return;
    constexpr unsigned R = 7, V = 248320, RK = 256;
    std::vector<uint16_t> book(size_t(V) * RK);
    for (auto& h : book) h = dfref::rne(float(int(g() % 2001) - 1000) / 2000.0f);
    auto pred = e.up(book), succ = e.up(book);
    std::vector<uint32_t> cand(R * 16);
    for (auto& c : cand) c = g() % V;
    std::normal_distribution<float> nu(10, 3), nh(0, 1);
    std::vector<float> unary(R * 16), hid(8 * RK);
    for (auto& x : unary) x = nu(g);
    for (auto& x : hid) x = nh(g);
    auto bc = e.up(cand), bu = e.up(unary), bh = e.up(hid);
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    for (float T : {0.0f, 0.7f}) {   // greedy, and sampled (the served default)
      runtime::Control c{};
      c.pos = 3000;
      c.cur_token[0] = 1234;
      runtime::dflash::DFlashCtl dc{};
      dc.k = 7;
      dc.temperature = T;
      dc.seed_lo = 0x9E3779B9u;
      dc.seed_hi = 7;
      l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof c), dctl(e.ctx, l0::MemKind::Shared, sizeof dc),
          out(e.ctx, l0::MemKind::Shared, sizeof(runtime::dflash::DFlashDraftOut));
      std::memcpy(dctl.ptr(), &dc, sizeof dc);
      l0::Kernel ka(ma, "df_select"), kb(mb, "df_select");
      for (l0::Kernel* k : {&ka, &kb}) {
        k->group_size(kd::kWg);
        k->arg_ptr(0, ctrl.ptr());
        k->arg_ptr(1, dctl.ptr());
        k->arg_ptr(2, bc.ptr());
        k->arg_ptr(3, bu.ptr());
        k->arg_ptr(4, bh.ptr());
        k->arg_ptr(5, pred.ptr());
        k->arg_ptr(6, succ.ptr());
        k->arg_ptr(7, out.ptr());
      }
      // the outputs first: A's readback and Control, then B's on the same inputs - word for word
      std::vector<uint8_t> oa, ca;
      for (l0::Kernel* k : {&ka, &kb}) {
        std::memcpy(ctrl.ptr(), &c, sizeof c);
        std::memset(out.ptr(), 0, out.size());
        e.run(*k, 1);
        const auto* o = static_cast<const uint8_t*>(out.ptr());
        const auto* t = static_cast<const uint8_t*>(ctrl.ptr());
        if (k == &ka) {
          oa.assign(o, o + out.size());
          ca.assign(t, t + sizeof c);
        } else {
          size_t d = 0;
          for (size_t i = 0; i < oa.size(); ++i) d += oa[i] != o[i];
          for (size_t i = 0; i < ca.size(); ++i) d += ca[i] != t[i];
          std::printf("bench %s T %.1f: A and B outputs %s (%zu bytes differ)\n", v.c_str(), double(T),
                      d ? "DIFFER" : "identical", d);
        }
      }
      const auto reset = [&](l0::Kernel&, unsigned) { std::memcpy(ctrl.ptr(), &c, sizeof c); };
      std::vector<double> ta, tb;
      for (unsigned i = 0; i < ROUNDS; ++i) {
        ta.push_back(time_list(e, ka, 1, 1, L, reset));
        tb.push_back(time_list(e, kb, 1, 1, L, reset));
      }
      std::printf("bench %s T %.1f: A %.2f us, B %.2f us a launch\n", v.c_str(), double(T), median(ta), median(tb));
    }
  }
}

void bench_attn(Env& e, char** a) {
  const unsigned NH = std::stoul(a[0]), NKV = std::stoul(a[1]), HD = 128, RING = 2048, M = 8;
  const unsigned TGT = RING / 32, LAYERS = 5, REPS = 8, ROUNDS = 7;   // part sized for blocks down to 32 keys
  std::mt19937 g(94);
  std::vector<uint16_t> ring(size_t(RING) * NKV * HD);
  for (auto& h : ring) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
  std::vector<l0::Mem> rk, rv;
  for (unsigned l = 0; l < LAYERS; ++l) {
    rk.push_back(e.up(ring));
    rv.push_back(e.up(ring));
  }
  std::vector<float> q(size_t(M) * NH * HD), kv(size_t(M) * NKV * HD);
  for (auto& x : q) x = float(int(g() % 2001) - 1000) / 1000.0f;
  for (auto& x : kv) x = float(int(g() % 2001) - 1000) / 1000.0f;
  auto bq = e.up(dfref::q_image(q, M, NH, HD)), bk = e.up(kv), bv = e.up(kv);   // fp32 rows and their split
  auto part = e.up(std::vector<float>(size_t(NH) * TGT * M * (HD + 2)));
  auto out = e.up(std::vector<uint16_t>(size_t(M) * NH * HD));
  runtime::Control c{};
  c.pos = 4300;
  runtime::dflash::DFlashCtl dc{};
  dc.k = 7;
  l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof c), dctl(e.ctx, l0::MemKind::Shared, sizeof dc);
  std::memcpy(ctrl.ptr(), &c, sizeof c);
  std::memcpy(dctl.ptr(), &dc, sizeof dc);
  const float scale = 0.0883883f;
  struct Arm {
    l0::Module mp, mr;
    l0::Kernel kp, kr;
    unsigned wg, tgt;
    l0::CmdList list;
    Arm(l0::Context& ctx, const char* p, const char* r, unsigned w, unsigned t)
        : mp(ctx, p), mr(ctx, r), kp(mp, "df_attn_part"), kr(mr, "df_attn_reduce"), wg(w), tgt(t),
          list(l0::CmdList::regular(ctx)) {}
  };
  const auto arm = [&](const char* pbin, const char* wg, const char* pb, const char* rbin) {
    auto* x = new Arm(e.ctx, pbin, rbin, unsigned(std::stoul(wg)), RING / unsigned(std::stoul(pb)));
    x->kp.group_size(x->wg);
    x->kr.group_size(HD);
    for (unsigned r = 0; r < REPS; ++r)
      for (unsigned l = 0; l < LAYERS; ++l) {
        x->kp.arg_ptr(0, ctrl.ptr());
        x->kp.arg_ptr(1, dctl.ptr());
        x->kp.arg_ptr(2, bq.ptr());
        x->kp.arg_ptr(3, rk[l].ptr());
        x->kp.arg_ptr(4, rv[l].ptr());
        x->kp.arg(5, scale);
        x->kp.arg_ptr(6, part.ptr());
        x->list.launch(x->kp, NKV, x->tgt);
        x->kr.arg_ptr(0, ctrl.ptr());
        x->kr.arg_ptr(1, dctl.ptr());
        x->kr.arg_ptr(2, part.ptr());
        x->kr.arg_ptr(3, bq.ptr());
        x->kr.arg_ptr(4, bk.ptr());
        x->kr.arg_ptr(5, bv.ptr());
        x->kr.arg(6, scale);
        x->kr.arg_ptr(7, out.ptr());
        x->list.launch(x->kr, NH, M);
      }
    x->list.close();
    return x;
  };
  Arm* A = arm(a[2], a[3], a[4], a[5]);
  Arm* B = arm(a[6], a[7], a[8], a[9]);
  const auto run = [&](Arm* x) {
    const auto t0 = std::chrono::steady_clock::now();
    e.q.execute(x->list, &e.fence);
    e.fence.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (REPS * LAYERS);
  };
  std::vector<uint16_t> oa, ob;
  std::vector<uint32_t> pa, pb;   // the partials as bits: -0 and +0 or two NaNs apart too
  const size_t parts = size_t(NH) * TGT * M * (HD + 2);
  run(A);
  oa = e.read<uint16_t>(out, size_t(M) * NH * HD);
  pa = e.read<uint32_t>(part, parts);
  run(B);
  ob = e.read<uint16_t>(out, size_t(M) * NH * HD);
  pb = e.read<uint32_t>(part, parts);
  double worst = 0;
  for (size_t i = 0; i < oa.size(); ++i) worst = std::max(worst, double(std::fabs(dfref::bf(oa[i]) - dfref::bf(ob[i]))));
  std::vector<double> ta, tb;
  for (unsigned i = 0; i < ROUNDS; ++i) {
    ta.push_back(run(A));
    tb.push_back(run(B));
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-attn: A %.2f us, B %.2f us a layer (part + reduce); outputs %s, largest difference %.3g; "
              "partials %s\n",
              ta[ROUNDS / 2], tb[ROUNDS / 2], oa == ob ? "bitwise" : "differ", worst, pa == pb ? "bitwise" : "differ");
  delete A;
  delete B;
}

void bench_prep(Env& e, const std::string& adir) {
  constexpr unsigned M = 8, HD = 128, L = 40, ROUNDS = 7, POS = 4000;
  const auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const auto field = [](const std::string& v, const char* tag) {   // the number after `tag` in the name
    const size_t at = v.find(tag);
    return at == std::string::npos ? 0u : unsigned(std::stoul(v.substr(at + std::strlen(tag))));
  };
  std::mt19937 g(96);
  std::uniform_real_distribution<float> u(-1, 1);
  const auto rnd = [&](size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = lo + (hi - lo) * (u(g) + 1) / 2;
    return v;
  };
  // Qwen4-35B-A3B's, Qwen3.8's, its tp card's, Flash-Next's and Inkling's drafters; Inkling's own draft layers
  // (df_norm only: no df_qkv_prep in that build)
  for (const char* name : {"df_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320",
                           "df_prep_M8_H5120_I17408_Q32KV8_D128_G16T2_R2048_V248320",
                           "df_prep_M8_H5120_I8704_Q16KV4_D128_G16T2_R2048_V248320",
                           "df_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320",
                           "df_prep_M8_H2304_I6912_Q32KV8_D128_G16T2_R2048_V201024",
                           "df_prep_M8_H2304_I9216_Q24KV8_D128_R2048"}) {
    const std::string v = name, a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(kernels::path(v)) || !std::filesystem::exists(a)) continue;
    const unsigned H = field(v, "_H"), NH = field(v, "_Q"), NKV = field(v, "KV"), QKVN = (NH + 2 * NKV) * HD;
    const bool qkv = v.find("_G16T2_") != std::string::npos;
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    const auto nop = [](l0::Kernel&, unsigned) {};
    {
      auto src = e.up(rnd(size_t(M) * H, -3, 3)), w = e.up(rnd(H, 0.5f, 1.5f));
      auto h = e.up(std::vector<float>(size_t(M) * H)), x = e.up(std::vector<uint16_t>(size_t(M) * H));
      l0::Kernel ka(ma, "df_norm"), kb(mb, "df_norm");
      for (l0::Kernel* k : {&ka, &kb}) {
        k->group_size(kd::kWg);
        k->arg_ptr(0, src.ptr());
        k->arg_ptr(1, w.ptr());
        k->arg_ptr(2, h.ptr());
        k->arg_ptr(3, x.ptr());
      }
      e.run(ka, 1, M);
      const auto ha = e.read<uint8_t>(h, h.size()), xa = e.read<uint8_t>(x, x.size());
      e.run(kb, 1, M);
      const auto hb = e.read<uint8_t>(h, h.size()), xb = e.read<uint8_t>(x, x.size());
      std::vector<double> ta, tb;
      for (unsigned i = 0; i < ROUNDS; ++i) {
        ta.push_back(time_list(e, ka, 1, M, L, nop));
        tb.push_back(time_list(e, kb, 1, M, L, nop));
      }
      std::printf("bench %s df_norm: A %.2f us, B %.2f us a launch; outputs %s\n", v.c_str(), median(ta), median(tb),
                  ha == hb && xa == xb ? "bitwise" : "DIFFER");
    }
    if (!qkv) continue;
    runtime::Control c{};
    c.pos = POS;
    l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof c);
    std::memcpy(ctrl.ptr(), &c, sizeof c);
    auto in = e.up(rnd(size_t(M) * QKVN, -2, 2)), qn = e.up(rnd(2 * HD, 0.5f, 1.5f)),
         rope = e.up(rnd(size_t(POS + M) * HD, -1, 1));
    auto q = e.up(std::vector<uint8_t>(size_t(M) * NH * HD * 10)), kv = e.up(std::vector<float>(size_t(M) * NKV * HD)),
         vv = e.up(std::vector<float>(size_t(M) * NKV * HD));
    l0::Kernel ka(ma, "df_qkv_prep"), kb(mb, "df_qkv_prep");
    for (l0::Kernel* k : {&ka, &kb}) {
      k->group_size(HD);
      k->arg_ptr(0, ctrl.ptr());
      k->arg_ptr(1, in.ptr());
      k->arg_ptr(2, qn.ptr());
      k->arg_ptr(3, rope.ptr());
      k->arg_ptr(4, q.ptr());
      k->arg_ptr(5, kv.ptr());
      k->arg_ptr(6, vv.ptr());
    }
    const auto outputs = [&](l0::Kernel& k) {   // q (fp32 and its bf16 split), the block's k and v
      e.run(k, NH + 2 * NKV, M);
      std::vector<uint8_t> o = e.read<uint8_t>(q, q.size());
      for (const l0::Mem* m : {&kv, &vv}) {
        const auto b = e.read<uint8_t>(*m, m->size());
        o.insert(o.end(), b.begin(), b.end());
      }
      return o;
    };
    const bool same = outputs(ka) == outputs(kb);
    std::vector<double> ta, tb;
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_list(e, ka, NH + 2 * NKV, M, L, nop));
      tb.push_back(time_list(e, kb, NH + 2 * NKV, M, L, nop));
    }
    std::printf("bench %s df_qkv_prep: A %.2f us, B %.2f us a launch; outputs %s\n", v.c_str(), median(ta),
                median(tb), same ? "bitwise" : "DIFFER");
  }
}

// --bench-head <A variant> <B variant> <N>: two gemm_sm 2-bit candidate pass builds (K 2048, 7 rows, grid split-K)
void bench_head(Env& e, char** a) {
  const unsigned K = 2048, N = std::stoul(a[2]), R = 7, L = 10, ROUNDS = 7;
  std::vector<uint32_t> w(size_t(N / 16) * (K / 64) * 72);
  std::mt19937 g(95);
  for (size_t i = 0; i < w.size(); ++i) w[i] = i % 72 < 64 ? g() : 0x1C001C00u;   // codes, then f16 scales 0.0039
  auto bw = e.up(w);
  std::vector<uint16_t> x(size_t(8) * K);
  for (auto& h : x) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
  auto bx = e.up(x);
  auto out = e.up(std::vector<float>(size_t(R) * N));
  l0::Module ma(e.ctx, kernels::path(a[0])), mb(e.ctx, kernels::path(a[1]));
  l0::Kernel ka(ma, "gemm_sm"), kb(mb, "gemm_sm");
  for (l0::Kernel* k : {&ka, &kb}) {
    k->group_size(64);
    k->arg_ptr(0, bw.ptr());
    k->arg_ptr(1, bw.ptr());
    k->arg_ptr(2, bx.ptr());
    k->arg_ptr(3, out.ptr());
  }
  const auto nop = [](l0::Kernel&, unsigned) {};
  std::vector<double> ta, tb;
  for (unsigned i = 0; i < ROUNDS; ++i) {
    ta.push_back(time_list(e, ka, N / 64, 1, L, nop));
    tb.push_back(time_list(e, kb, N / 64, 1, L, nop));
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-head N %u: %s %.2f us, %s %.2f us a launch\n", N, a[0], ta[ROUNDS / 2], a[1], tb[ROUNDS / 2]);
}

void bench_rerank(Env& e, const std::string& adir) {
  constexpr unsigned R = 7, L = 40, ROUNDS = 7;
  std::mt19937 g(94);
  for (const auto& [v, K, N, C] : {std::tuple{"df_rerank_R7_K2048_U248077_C64_Q4", 2048u, 248320u, 64u},
                                   std::tuple{"df_rerank_R7_K2048_U123917_C64_Q4_B124160", 2048u, 124160u, 64u},
                                   std::tuple{"df_rerank_R7_K2560_U248077_C64_Q4", 2560u, 248320u, 64u},
                                   std::tuple{"df_rerank_R7_K2560_U123917_C64_Q4_B124160", 2560u, 124160u, 64u},
                                   std::tuple{"df_rerank_R7_K5120_U248077_C80_Q4", 5120u, 248320u, 80u},
                                   std::tuple{"df_rerank_R7_K5120_U123917_C80_Q4_B124160", 5120u, 124160u, 80u},
                                   std::tuple{"df_rerank_R7_K2304_U200058_C64_Q4", 2304u, 200064u, 64u}}) {
    const std::string a = adir + "/" + v + ".bin";
    if (!std::filesystem::exists(kernels::path(v)) || !std::filesystem::exists(a)) continue;
    const unsigned used = unsigned(std::stoul(std::strstr(v, "_U") + 2));
    std::vector<int8_t> wh(size_t(K) * N);
    for (size_t i = 0; i < wh.size(); ++i) wh[i] = int8_t(uint8_t(uint32_t(i * 2654435761u) >> 24));
    auto w = e.up(wh);
    wh = {};
    std::vector<float> scale(N);
    for (auto& s : scale) s = 0.0005f + float(g() % 1000) * 0.000001f;
    auto sc = e.up(scale);
    std::vector<uint16_t> x(size_t(R) * K);
    for (auto& h : x) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
    auto bx = e.up(x);
    std::vector<l0::Mem> ids;
    for (unsigned i = 0; i < L; ++i) {
      std::vector<uint32_t> id(R * C);
      for (auto& d : id) d = g() % used;
      ids.push_back(e.up(id));
    }
    auto out = e.up(std::vector<uint32_t>(R * 16));
    auto unary = e.up(std::vector<float>(R * 16));
    auto score = e.up(std::vector<float>(size_t(R) * C));
    l0::Module ma(e.ctx, a), mb(e.ctx, kernels::path(v));
    // a build's kernels in its form: df_rerank alone (main's one launch, a work-group of C x 16 lanes - 512 past 64
    // candidates - a row) or with df_rerank_top (this tree's kRerankCands candidates a work-group)
    using Form = std::vector<std::unique_ptr<l0::Kernel>>;
    const auto form = [&](l0::Module& m) {
      Form f;
      f.push_back(std::make_unique<l0::Kernel>(m, "df_rerank"));
      try {
        f.push_back(std::make_unique<l0::Kernel>(m, "df_rerank_top"));
      } catch (const l0::Error&) {
      }
      l0::Kernel& d = *f[0];
      d.arg_ptr(0, w.ptr());
      d.arg_ptr(1, sc.ptr());
      d.arg_ptr(2, bx.ptr());
      if (f.size() == 1) {
        d.group_size(C * 16 <= 1024 ? C * 16 : 512);
        d.arg(4, 1.0f);
        d.arg(5, 0.0f);
        d.arg_ptr(6, out.ptr());
        d.arg_ptr(7, unary.ptr());
      } else {
        d.group_size(kd::kRerankCands * 16);
        d.arg_ptr(4, score.ptr());
        l0::Kernel& t = *f[1];
        t.group_size(C);
        t.arg_ptr(1, score.ptr());
        t.arg(2, 1.0f);
        t.arg(3, 0.0f);
        t.arg_ptr(4, out.ptr());
        t.arg_ptr(5, unary.ptr());
      }
      return f;
    };
    Form fa = form(ma), fb = form(mb);
    const auto append = [&](Form& f, l0::CmdList& list, unsigned i) {
      f[0]->arg_ptr(3, ids[i].ptr());
      if (f.size() == 1) {
        list.launch(*f[0], R);
        return;
      }
      list.launch(*f[0], C / kd::kRerankCands, R);
      f[1]->arg_ptr(0, ids[i].ptr());
      list.launch(*f[1], R);
    };
    // the outputs first: A's cand and unary, then B's on the same inputs - byte for byte
    std::vector<uint32_t> ca;
    std::vector<float> ua;
    for (Form* f : {&fa, &fb}) {
      e.imm.copy(out.ptr(), std::vector<uint32_t>(R * 16, 0xFFFFFFFFu).data(), out.size());
      e.imm.copy(unary.ptr(), std::vector<float>(R * 16, 0.0f).data(), unary.size());
      auto list = l0::CmdList::regular(e.ctx);
      append(*f, list, 0);
      list.close();
      e.q.execute(list, &e.fence);
      e.fence.wait();
      const auto c = e.read<uint32_t>(out, R * 16);
      const auto u = e.read<float>(unary, R * 16);
      if (f == &fa) {
        ca = c;
        ua = u;
      } else {
        const bool same = c == ca && std::memcmp(u.data(), ua.data(), u.size() * 4) == 0;
        std::printf("bench-rerank %s: A (%s) and B (%s) outputs %s\n", v, fa.size() == 1 ? "one launch" : "two",
                    fb.size() == 1 ? "one launch" : "two", same ? "identical" : "DIFFER");
      }
    }
    std::vector<double> ta, tb;
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(time_appends(e, L, [&](l0::CmdList& list, unsigned j) { append(fa, list, j); }));
      tb.push_back(time_appends(e, L, [&](l0::CmdList& list, unsigned j) { append(fb, list, j); }));
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    std::printf("bench-rerank %s: A %.2f us, B %.2f us a rerank\n", v, ta[ROUNDS / 2], tb[ROUNDS / 2]);
  }
}

// DSpine's attention (kQwen38Spine: 16 rows, 32 / 8 heads x 128, causal, the 8192-window over an 8192-slot ring):
// the tiled part (attn_variant(s, 4, 4), grid (NKV, TGT, M / 4), WG PB) against the scalar H1 B4 part (grid (NH, TGT,
// M / 4), WG 128), each with its binary's reduce. check: at positions 600, 4100, 9000 and 33000 and K 15 / 5 / 0,
// every partial and output word byte for byte; the DPAS part (attn_dpas_variant(s, kSpineAttnKs), grid (NKV, TGT,
// M / 8), WG 16 G KS, kSpineAttnPb keys a block, its reduce attn_dpas_reduce_variant) against the tiled outputs, cosine
// >= 0.99999 per (head, row) and zeros past K. bench: 5 layers' pairs in one list at 4096 / 32768, K 15 - the tiled
// part against the grid-z DPAS part (one card binds its RB2 twin, bitwise: spine_rb2), or against each of `dpas`.
struct SpineArm {
  std::string part;
  unsigned ks, pb;
  std::string reduce;
};
void spine_attn(Env& e, bool bench, const std::vector<SpineArm>& dpas = {}) {
  const kd::Shape& s = kd::kQwen38Spine;
  const unsigned M = s.M, NH = s.NH, NKV = s.NKV, HD = s.HD, RING = s.ring, TGT = RING / kd::kAttnPb, LAYERS = 5;
  std::mt19937 g(53);
  std::vector<l0::Mem> rk, rv;
  for (unsigned l = 0; l < LAYERS; ++l) {
    std::vector<uint16_t> ring(size_t(RING) * NKV * HD);
    for (auto& h : ring) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
    rk.push_back(e.up(ring));
    for (auto& h : ring) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
    rv.push_back(e.up(ring));
  }
  std::vector<float> q(size_t(M) * NH * HD), kv(size_t(M) * NKV * HD);
  for (auto& x : q) x = float(int(g() % 2001) - 1000) / 500.0f;
  for (auto& x : kv) x = float(int(g() % 2001) - 1000) / 1000.0f;
  auto bq = e.up(dfref::q_image(q, M, NH, HD)), bk = e.up(kv), bv = e.up(kv);
  const size_t parts = size_t(NH) * TGT * M * (HD + 2);
  l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
      dctl(e.ctx, l0::MemKind::Shared, sizeof(runtime::dflash::DFlashCtl));
  std::memset(ctrl.ptr(), 0, ctrl.size());
  std::memset(dctl.ptr(), 0, dctl.size());
  const float scale = 0.0883883f;
  struct Arm {
    l0::Module m, mr;
    l0::Kernel kp, kr;
    l0::Mem part, out;
    l0::CmdList list;
    Arm(Env& e, const std::string& v, const std::string& redv, size_t parts, size_t outs)
        : m(e.ctx, kernels::path(v)), mr(e.ctx, kernels::path(redv)), kp(m, "df_attn_part"), kr(mr, "df_attn_reduce"),
          part(e.ctx, l0::MemKind::Device, parts * 4), out(e.ctx, l0::MemKind::Device, outs * 2),
          list(l0::CmdList::regular(e.ctx)) {}
  };
  // a part binary (`pv`, the reduce from `redv`) at its work-group and grid (gx, tgt, gz)
  const auto part_arm = [&](const std::string& pv, const std::string& redv, unsigned wg, unsigned gx, unsigned gz,
                            unsigned reps, unsigned tgt) {
    auto x = std::make_unique<Arm>(e, pv, redv, parts, size_t(M) * NH * HD);
    x->kp.group_size(wg);
    x->kr.group_size(HD);
    for (unsigned r = 0; r < reps; ++r)
      for (unsigned l = 0; l < (reps > 1 ? LAYERS : 1u); ++l) {
        x->kp.arg_ptr(0, ctrl.ptr());
        x->kp.arg_ptr(1, dctl.ptr());
        x->kp.arg_ptr(2, bq.ptr());
        x->kp.arg_ptr(3, rk[l].ptr());
        x->kp.arg_ptr(4, rv[l].ptr());
        x->kp.arg(5, scale);
        x->kp.arg_ptr(6, x->part.ptr());
        x->list.launch(x->kp, gx, tgt, gz);
        x->kr.arg_ptr(0, ctrl.ptr());
        x->kr.arg_ptr(1, dctl.ptr());
        x->kr.arg_ptr(2, x->part.ptr());
        x->kr.arg_ptr(3, bq.ptr());
        x->kr.arg_ptr(4, bk.ptr());
        x->kr.arg_ptr(5, bv.ptr());
        x->kr.arg(6, scale);
        x->kr.arg_ptr(7, x->out.ptr());
        x->list.launch(x->kr, NH, M);
      }
    x->list.close();
    return x;
  };
  const auto arm = [&](unsigned heads, unsigned wg, unsigned gx, unsigned reps) {
    const std::string v = kd::attn_variant(s, heads, 4);
    return part_arm(v, v, wg, gx, M / 4, reps, TGT);
  };
  const std::string tiled = kd::attn_variant(s, NH / NKV, 4);
  const auto dpas_arm = [&](const std::string& pv, unsigned ks, unsigned reps, unsigned pb = kd::kAttnPb,
                            const std::string& redv = "") {
    return part_arm(pv, redv.empty() ? tiled : redv, 16 * (NH / NKV) * ks, NKV, M / 8, reps, RING / pb);
  };
  const auto run = [&](Arm& x) {
    const auto t0 = std::chrono::steady_clock::now();
    e.q.execute(x.list, &e.fence);
    e.fence.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  };
  const auto set = [&](uint32_t pos, uint32_t K) {
    ctrl.as<runtime::Control>()->pos = pos;
    dctl.as<runtime::dflash::DFlashCtl>()->k = K;
  };
  if (!bench) {
    auto A = arm(1, kd::kAttnWg, NH, 1), B = arm(NH / NKV, kd::kAttnPb, NKV, 1);
    for (uint32_t pos : {600u, 4100u, 9000u, 33000u})
      for (uint32_t K : {15u, 5u, 0u}) {
        set(pos, K);
        e.imm.copy(B->part.ptr(), std::vector<uint32_t>(parts, 0x7FC00001u).data(), parts * 4);
        run(*A);
        run(*B);
        const bool pe = e.read<uint32_t>(A->part, parts) == e.read<uint32_t>(B->part, parts),
                   oe = e.read<uint16_t>(A->out, size_t(M) * NH * HD) == e.read<uint16_t>(B->out, size_t(M) * NH * HD);
        std::printf("DSpine attention, position %u, K %u: tiled part %s, outputs %s\n", pos, K,
                    pe ? "bitwise" : "DIFFER", oe ? "bitwise" : "DIFFER");
        CHECK(pe && oe);
      }
    auto D = dpas_arm(kd::attn_dpas_variant(s, kd::kSpineAttnKs), kd::kSpineAttnKs, 1, kd::kSpineAttnPb,
                      kd::attn_dpas_reduce_variant(s));
    for (uint32_t pos : {600u, 4100u, 9000u, 33000u})
      for (uint32_t K : {15u, 5u, 0u}) {
        set(pos, K);
        run(*B);
        run(*D);
        const auto want = e.read<uint16_t>(B->out, size_t(M) * NH * HD), got = e.read<uint16_t>(D->out, size_t(M) * NH * HD);
        double worst = 1.0;
        int nonzero = 0;
        for (uint32_t r = 0; r < M; ++r)
          for (uint32_t h = 0; h < NH; ++h) {
            double ab = 0, aa = 0, bb = 0;
            for (uint32_t i = 0; i < HD; ++i) {
              const size_t at = (size_t(r) * NH + h) * HD + i;
              const double x = dfref::bf(got[at]), y = dfref::bf(want[at]);
              ab += x * y;
              aa += x * x;
              bb += y * y;
              nonzero += r > K && got[at] != 0;
            }
            if (r <= K) worst = std::min(worst, aa == 0 && bb == 0 ? 1.0 : ab / std::sqrt(aa * bb));
          }
        std::printf("DSpine attention, position %u, K %u: DPAS part worst cosine %.9f per (head, row), %d nonzero "
                    "past K\n", pos, K, worst, nonzero);
        CHECK(worst >= 0.99999 && nonzero == 0);
      }
    return;
  }
  constexpr unsigned REPS = 8, ROUNDS = 7;
  std::vector<std::pair<std::string, std::unique_ptr<Arm>>> arms;
  arms.emplace_back("tiled", arm(NH / NKV, kd::kAttnPb, NKV, REPS));
  if (dpas.empty())
    arms.emplace_back("DPAS", dpas_arm(kd::attn_dpas_variant(s, kd::kSpineAttnKs), kd::kSpineAttnKs, REPS,
                                       kd::kSpineAttnPb, kd::attn_dpas_reduce_variant(s)));
  for (const SpineArm& a : dpas) arms.emplace_back(a.part, dpas_arm(a.part, a.ks, REPS, a.pb, a.reduce));
  for (uint32_t pos : {4096u, 32768u}) {
    set(pos, 15);
    for (auto& a : arms) run(*a.second);
    std::vector<std::vector<double>> t(arms.size());
    for (unsigned i = 0; i < ROUNDS; ++i)
      for (size_t j = 0; j < arms.size(); ++j) t[j].push_back(run(*arms[j].second) / (REPS * LAYERS));
    for (size_t j = 0; j < arms.size(); ++j) {
      std::sort(t[j].begin(), t[j].end());
      std::printf("bench-spine-attn position %u: %s %.2f us a layer (part + reduce)\n", pos, arms[j].first.c_str(),
                  t[j][ROUNDS / 2]);
    }
  }
}

// DSpine's DPAS part, grid-z (A) against RB2 (B), at shape `s` (kQwen38Spine or kQwen38SpineTp) with its reduce.
// check: byte for byte at positions 600 / 4100 / 9000 / 33000, K 15 / 5 / 0 (K < 8: row block 1 dead; the early
// positions: dead ring blocks). bench: 5 layers' pairs a list at 4096 / 32768, K 15.
void spine_rb2(Env& e, bool bench, const kd::Shape& s, const std::string& rb2) {
  const std::string grid_z = kd::attn_dpas_variant(s, kd::kSpineAttnKs), red = kd::attn_dpas_reduce_variant(s);
  for (const std::string& v : {grid_z, rb2, red})
    if (!std::ifstream(kernels::path(v)).good()) {
      std::printf("DSpine RB2 at %u / %u heads: %s is not built - not run\n", s.NH, s.NKV, v.c_str());
      return;
    }
  const unsigned M = s.M, NH = s.NH, NKV = s.NKV, HD = s.HD, RING = s.ring, TGT = RING / kd::kSpineAttnPb,
                 G = NH / NKV, LAYERS = 5, REPS = 8, ROUNDS = 7;
  std::mt19937 g(57);
  std::vector<l0::Mem> rk, rv;
  for (unsigned l = 0; l < LAYERS; ++l) {
    std::vector<uint16_t> ring(size_t(RING) * NKV * HD);
    for (auto& h : ring) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
    rk.push_back(e.up(ring));
    for (auto& h : ring) h = dfref::rne(float(int(g() % 2001) - 1000) / 1000.0f);
    rv.push_back(e.up(ring));
  }
  std::vector<float> q(size_t(M) * NH * HD), kv(size_t(M) * NKV * HD);
  for (auto& x : q) x = float(int(g() % 2001) - 1000) / 500.0f;
  for (auto& x : kv) x = float(int(g() % 2001) - 1000) / 1000.0f;
  auto bq = e.up(dfref::q_image(q, M, NH, HD)), bk = e.up(kv), bv = e.up(kv);
  const size_t parts = size_t(NH) * TGT * M * (HD + 2), outs = size_t(M) * NH * HD;
  l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
      dctl(e.ctx, l0::MemKind::Shared, sizeof(runtime::dflash::DFlashCtl));
  std::memset(ctrl.ptr(), 0, ctrl.size());
  std::memset(dctl.ptr(), 0, dctl.size());
  struct Arm {
    l0::Module m, mr;
    l0::Kernel kp, kr;
    l0::Mem part, out;
    l0::CmdList list;
    Arm(Env& e, const std::string& v, const std::string& redv, size_t parts, size_t outs)
        : m(e.ctx, kernels::path(v)), mr(e.ctx, kernels::path(redv)), kp(m, "df_attn_part"), kr(mr, "df_attn_reduce"),
          part(e.ctx, l0::MemKind::Device, parts * 4), out(e.ctx, l0::MemKind::Device, outs * 2),
          list(l0::CmdList::regular(e.ctx)) {}
  };
  const auto make = [&](const std::string& v, bool both, unsigned reps) {
    auto x = std::make_unique<Arm>(e, v, red, parts, outs);
    x->kp.group_size(16 * G * (both ? 2 : 1));
    x->kr.group_size(HD);
    for (unsigned r = 0; r < reps; ++r)
      for (unsigned l = 0; l < (reps > 1 ? LAYERS : 1u); ++l) {
        x->kp.arg_ptr(0, ctrl.ptr());
        x->kp.arg_ptr(1, dctl.ptr());
        x->kp.arg_ptr(2, bq.ptr());
        x->kp.arg_ptr(3, rk[l].ptr());
        x->kp.arg_ptr(4, rv[l].ptr());
        x->kp.arg(5, 0.0883883f);
        x->kp.arg_ptr(6, x->part.ptr());
        x->list.launch(x->kp, NKV, TGT, both ? 1 : M / 8);
        x->kr.arg_ptr(0, ctrl.ptr());
        x->kr.arg_ptr(1, dctl.ptr());
        x->kr.arg_ptr(2, x->part.ptr());
        x->kr.arg_ptr(3, bq.ptr());
        x->kr.arg_ptr(4, bk.ptr());
        x->kr.arg_ptr(5, bv.ptr());
        x->kr.arg(6, 0.0883883f);
        x->kr.arg_ptr(7, x->out.ptr());
        x->list.launch(x->kr, NH, M);
      }
    x->list.close();
    return x;
  };
  const auto run = [&](Arm& x) {
    const auto t0 = std::chrono::steady_clock::now();
    e.q.execute(x.list, &e.fence);
    e.fence.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  };
  const auto set = [&](uint32_t pos, uint32_t K) {
    ctrl.as<runtime::Control>()->pos = pos;
    dctl.as<runtime::dflash::DFlashCtl>()->k = K;
  };
  if (!bench) {
    auto A = make(grid_z, false, 1), B = make(rb2, true, 1);
    for (uint32_t pos : {600u, 4100u, 9000u, 33000u})
      for (uint32_t K : {15u, 5u, 0u}) {
        set(pos, K);
        for (Arm* x : {A.get(), B.get()}) {   // every partial written this run, none left from the last
          e.imm.copy(x->part.ptr(), std::vector<uint32_t>(parts, 0x7FC00001u).data(), parts * 4);
          run(*x);
        }
        const bool pe = e.read<uint32_t>(A->part, parts) == e.read<uint32_t>(B->part, parts),
                   oe = e.read<uint16_t>(A->out, outs) == e.read<uint16_t>(B->out, outs);
        std::printf("DSpine attention %u / %u heads, position %u, K %u: RB2 part %s, outputs %s\n", NH, NKV, pos, K,
                    pe ? "bitwise" : "DIFFER", oe ? "bitwise" : "DIFFER");
        CHECK(pe && oe);
      }
    return;
  }
  auto A = make(grid_z, false, REPS), B = make(rb2, true, REPS);
  for (uint32_t pos : {4096u, 32768u}) {
    set(pos, 15);
    run(*A);
    run(*B);
    std::vector<double> ta, tb;
    for (unsigned i = 0; i < ROUNDS; ++i) {
      ta.push_back(run(*A) / (REPS * LAYERS));
      tb.push_back(run(*B) / (REPS * LAYERS));
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    std::printf("bench-spine-rb2 %u / %u heads, position %u: A (grid z) %.2f us, B (RB2) %.2f us a layer (part + "
                "reduce)\n", NH, NKV, pos, ta[ROUNDS / 2], tb[ROUNDS / 2]);
  }
}

// ---- the drafters' batched draft attention at every list (Qwen4-35B-A3B; Qwen3.8 / Flash-Next; a tp card's half) ----
// draft_attn: Qwen4-35B-A3B's 8-row ring form (the KS 2 DPAS part, its 2D reads and SLM K / V, and the H1 B4 causal
// reduce) and its batched forms (the SEQS part at KS 1 and its reduce) at 8 / 16 / 32 / 64 rows; the batched forms
// Qwen3.8's and Flash-Next's one-card drafter binds (32 / 8 heads) at 8 / 16 / 32 rows and a tp card's half's (16 / 4)
// at 16 / 32 rows; the blocks packed as the drafter packs them (runtime::dflash::pack_rows) at the request counts that
// take each list. Per list: the binaries the
// drafter loads (kernels::path) against the variants' own (kernel_dir()/<v>.bin, or <bdir>/<v>.bin) - every partial
// and output word byte for byte at positions 600 (the window part-filled), 4300 and 33000; `bench`: 5 layers (each
// layer and request its own rings) of the part alone, the reduce alone and the pair, 8 passes a list, own / loaded
// interleaved, the median of 15 rounds in us a layer (with B70_EXTRA_KERNELS=0 and no bdir both arms are one binary).
// Exits 1 on any difference.
int draft_attn(Env& e, bool bench, const std::string& bdir) {
  namespace rd = runtime::dflash;
  constexpr unsigned HD = 128, RING = 2048, TGT = RING / kd::kAttnPb, PART = HD + 2, LAYERS = 5, REPS = 8,
                     ROUNDS = 15;
  struct Case {
    const char* what;
    const kd::Shape* s0;
    unsigned M, slots;              // M 8 slots 0: the ring form (Qwen4-35B-A3B's)
    std::vector<unsigned> need;     // each request's rows (K + 1)
  };
  const kd::Shape *q4 = &kd::kQwen4Moe, *q38 = &kd::kQwen38, *tp = &kd::kQwen38Tp;
  const std::vector<Case> cases = {
      {"Qwen4-35B-A3B 1 request, K 7", q4, 8, 0, {8}},
      {"Qwen4-35B-A3B 2 requests, K 3", q4, 8, 4, {4, 4}},
      {"Qwen4-35B-A3B 2 requests, K 7", q4, 16, 4, {8, 8}},
      {"Qwen4-35B-A3B 4 requests, K 3", q4, 16, 4, {4, 4, 4, 4}},
      {"Qwen4-35B-A3B 4 requests, K 7", q4, 32, 4, {8, 8, 8, 8}},
      {"Qwen4-35B-A3B 8 requests, K 3", q4, 32, 8, {4, 4, 4, 4, 4, 4, 4, 4}},
      {"Qwen4-35B-A3B 8 requests, K 7", q4, 64, 8, {8, 8, 8, 8, 8, 8, 8, 8}},
      {"Qwen4-35B-A3B 16 requests, K 3", q4, 64, 16, {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}},
      {"Qwen4-35B-A3B 3 requests, K 0 / 6 / 7", q4, 16, 4, {1, 7, 8}},
      {"Qwen4-35B-A3B 8 requests, K 0..7", q4, 32, 8, {3, 5, 2, 6, 1, 7, 4, 4}},
      {"Qwen3.8 / Flash-Next 2 requests, K 3", q38, 8, 4, {4, 4}},
      {"Qwen3.8 / Flash-Next 4 requests, K 3", q38, 16, 4, {4, 4, 4, 4}},
      {"Qwen3.8 / Flash-Next 4 requests, K 7", q38, 32, 4, {8, 8, 8, 8}},
      {"Qwen3.8 / Flash-Next 4 requests, K 2..5", q38, 16, 4, {3, 5, 2, 6}},
      {"Flash-Next 16 requests, K 3", q38, 64, 16, {4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4}},
      {"tp half 4 requests, K 3", tp, 16, 4, {4, 4, 4, 4}},
      {"tp half 4 requests, K 7", tp, 32, 4, {8, 8, 8, 8}},
  };
  constexpr unsigned NKV_MAX = 8;
  std::mt19937 g(4242);
  const auto uni = [&] { return float(int(g() % 2001) - 1000) / 1000.0f; };
  std::vector<std::vector<uint16_t>> hring(3, std::vector<uint16_t>(size_t(RING) * NKV_MAX * HD));
  for (auto& r : hring)
    for (auto& h : r) h = dfref::rne(uni());
  std::vector<l0::Mem> rk, rv;   // [layer][request]
  for (unsigned i = 0; i < LAYERS * kd::kSeqsMost; ++i) {
    rk.push_back(e.up(hring[i % 3]));
    rv.push_back(e.up(hring[(i + 1) % 3]));
  }
  const auto own = [&](const std::string& v) {
    return (bdir.empty() ? kernels::kernel_dir() : bdir) + "/" + v + ".bin";
  };
  const float scale = 0.0883883f;
  bool all_ok = true;
  for (const Case& c : cases) {
    const kd::Shape& s0 = *c.s0;
    const unsigned NH = s0.NH, NKV = s0.NKV, G = NH / NKV;
    kd::Shape s = s0;
    s.M = c.M;
    const bool ring = c.slots == 0;
    const std::string pv = ring ? kd::attn_dpas_variant(s0, kd::kQwen4MoeAttnKs) : kd::attn_seqs_part_variant(s, c.slots);
    const std::string rv_ = ring ? kd::attn_variant(s0, 1, 4) : kd::attn_seqs_reduce_variant(s);
    const unsigned wg = ring ? 16 * G * kd::kQwen4MoeAttnKs : 16 * G;
    if (!std::filesystem::exists(own(pv)) || !std::filesystem::exists(own(rv_))) {   // a build without Qwen4-35B-A3B's
      std::printf("draft-attn %s: %s not built, skipped\n", c.what, pv.c_str());
      continue;
    }
    rd::RowsPack pk;
    if (!ring) {
      const std::vector<rd::SeqsList> lists = {{c.M, c.slots}};
      pk = rd::pack_rows(c.need, lists);
      CHECK(pk.rows == c.M);
    }
    std::vector<float> q(size_t(c.M) * NH * HD), kv(size_t(c.M) * NKV * HD);
    for (auto& x : q) x = uni() * 2.0f;
    for (auto& x : kv) x = uni();
    auto bq = e.up(dfref::q_image(q, c.M, NH, HD)), bk = e.up(kv), bv = e.up(kv);
    const size_t parts = size_t(NH) * TGT * c.M * PART, outs = size_t(c.M) * NH * HD;
    auto part = e.up(std::vector<float>(parts)), out = e.up(std::vector<uint16_t>(outs));
    l0::Mem ctrl(e.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
        dctl(e.ctx, l0::MemKind::Shared, sizeof(runtime::dflash::DFlashCtl)),
        tab(e.ctx, l0::MemKind::Shared, rd::seqs_table_words(c.M, ring ? kd::kSeqs : c.slots) * 4);
    const auto place = [&](unsigned pos) {
      runtime::Control ct{};
      ct.pos = pos;
      runtime::dflash::DFlashCtl dc{};
      dc.k = c.need[0] - 1;
      std::memcpy(ctrl.ptr(), &ct, sizeof ct);
      std::memcpy(dctl.ptr(), &dc, sizeof dc);
      if (!ring) {
        std::vector<rd::SeqsBlock> blocks;
        for (unsigned z = 0; z < c.need.size(); ++z)
          blocks.push_back({z, pk.row0[z], c.need[z], pos + 977 * z, c.need[z] - 1, 0, 0.0f, 0, 0});
        rd::fill_seqs_table(static_cast<uint32_t*>(tab.ptr()), c.M, c.slots, blocks);
      }
    };
    struct Arm {
      l0::Module mp, mr;
      l0::Kernel kp, kr;
      l0::CmdList both, parts_only, reduce_only;
      Arm(l0::Context& ctx, const std::string& p, const std::string& r)
          : mp(ctx, p), mr(ctx, r), kp(mp, "df_attn_part"), kr(mr, "df_attn_reduce"),
            both(l0::CmdList::regular(ctx)), parts_only(l0::CmdList::regular(ctx)),
            reduce_only(l0::CmdList::regular(ctx)) {}
    };
    const auto arm = [&](const std::string& pbin, const std::string& rbin) {
      auto x = std::make_unique<Arm>(e.ctx, pbin, rbin);
      x->kp.group_size(wg);
      x->kr.group_size(HD);
      const auto add = [&](l0::CmdList& list, unsigned l, bool p, bool r) {
        if (p) {
          unsigned a = 0;
          if (ring) {
            x->kp.arg_ptr(a++, ctrl.ptr());
            x->kp.arg_ptr(a++, dctl.ptr());
            x->kp.arg_ptr(a++, bq.ptr());
            x->kp.arg_ptr(a++, rk[l * kd::kSeqsMost].ptr());
            x->kp.arg_ptr(a++, rv[l * kd::kSeqsMost].ptr());
          } else {
            x->kp.arg_ptr(a++, tab.ptr());
            x->kp.arg_ptr(a++, bq.ptr());
            for (unsigned z = 0; z < c.slots; ++z) x->kp.arg_ptr(a++, rk[l * kd::kSeqsMost + z].ptr());
            for (unsigned z = 0; z < c.slots; ++z) x->kp.arg_ptr(a++, rv[l * kd::kSeqsMost + z].ptr());
          }
          x->kp.arg(a++, scale);
          x->kp.arg_ptr(a, part.ptr());
          list.launch(x->kp, NKV, TGT, ring ? 1 : unsigned(c.need.size()));
        }
        if (r) {
          unsigned a = 0;
          if (ring) {
            x->kr.arg_ptr(a++, ctrl.ptr());
            x->kr.arg_ptr(a++, dctl.ptr());
          } else {
            x->kr.arg_ptr(a++, tab.ptr());
          }
          x->kr.arg_ptr(a++, part.ptr());
          x->kr.arg_ptr(a++, bq.ptr());
          x->kr.arg_ptr(a++, bk.ptr());
          x->kr.arg_ptr(a++, bv.ptr());
          x->kr.arg(a++, scale);
          x->kr.arg_ptr(a, out.ptr());
          list.launch(x->kr, NH, c.M);
        }
      };
      for (unsigned i = 0; i < REPS; ++i)
        for (unsigned l = 0; l < LAYERS; ++l) {
          add(x->both, l, true, true);
          add(x->parts_only, l, true, false);
          add(x->reduce_only, l, false, true);
        }
      x->both.close();
      x->parts_only.close();
      x->reduce_only.close();
      return x;
    };
    const auto A = arm(own(pv), own(rv_));
    const auto B = arm(kernels::path(pv), kernels::path(rv_));
    const auto run = [&](l0::CmdList& list) {
      const auto t0 = std::chrono::steady_clock::now();
      e.q.execute(list, &e.fence);
      e.fence.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
             (REPS * LAYERS);
    };
    // the bytes: one layer's pair from the same cleared partials, the loaded binaries against the own ones
    bool same = true;
    for (const unsigned pos : {600u, 4300u, 33000u}) {
      place(pos);
      std::vector<std::vector<uint32_t>> pw(2);
      std::vector<std::vector<uint16_t>> ow(2);
      for (unsigned w = 0; w < 2; ++w) {
        e.imm.copy(part.ptr(), std::vector<uint32_t>(parts, 0x7FA5A5A5u).data(), parts * 4);
        e.imm.copy(out.ptr(), std::vector<uint16_t>(outs, 0x7FA5).data(), outs * 2);
        run((w ? B : A)->both);
        pw[w] = e.read<uint32_t>(part, parts);
        ow[w] = e.read<uint16_t>(out, outs);
      }
      bool nonzero = false;
      for (uint16_t h : ow[0]) nonzero |= h != 0 && h != 0x7FA5;
      const bool ok = pw[0] == pw[1] && ow[0] == ow[1] && nonzero;
      if (!ok)
        std::printf("draft-attn %s (M %u): position %u - partials %s, outputs %s%s\n", c.what, c.M, pos,
                    pw[0] == pw[1] ? "bitwise" : "DIFFER", ow[0] == ow[1] ? "bitwise" : "DIFFER",
                    nonzero ? "" : ", outputs all zero");
      same &= ok;
    }
    all_ok &= same;
    std::printf("draft-attn %s: %s + %s (%s) - loaded %s own at positions 600 / 4300 / 33000\n", c.what, pv.c_str(),
                rv_.c_str(), kernels::path(pv).find("/extra_") != std::string::npos ? "the part an extra form"
                : kernels::path(rv_).find("/extra_") != std::string::npos ? "the reduce an extra form"
                                                                          : "the variants' own binaries",
                same ? "bitwise" : "DIFFERS from");
    if (!bench) continue;
    place(4300);
    const auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    std::vector<double> t[3][2];
    for (unsigned w = 0; w < 2; ++w) run((w ? B : A)->both);   // warm-up
    for (unsigned i = 0; i < ROUNDS; ++i)
      for (unsigned j = 0; j < 2; ++j) {   // A B, then B A
        const unsigned first = i % 2 ? 1 - j : j;
        Arm* x = (first ? B : A).get();
        t[0][first].push_back(run(x->parts_only));
        t[1][first].push_back(run(x->reduce_only));
        t[2][first].push_back(run(x->both));
      }
    std::printf("bench draft-attn %s (M %u, position 4300): own / loaded us a layer - part %.2f / %.2f (%.3fx), reduce "
                "%.2f / %.2f (%.3fx), pair %.2f / %.2f (%.3fx)\n",
                c.what, c.M, median(t[0][0]), median(t[0][1]), median(t[0][1]) / median(t[0][0]), median(t[1][0]),
                median(t[1][1]), median(t[1][1]) / median(t[1][0]), median(t[2][0]), median(t[2][1]),
                median(t[2][1]) / median(t[2][0]));
  }
  std::printf("draft-attn: %s\n", all_ok ? "every list bitwise" : "DIFFERS");
  return all_ok ? 0 : 1;
}

// Sixteen requests' blocks in one 64-row list (the attention part over sixteen rings, the selector walk over sixteen
// Controls and readbacks) against the same blocks in two 32-row lists over eight, requests 0..7 and 8..15 - what the
// drafter runs where the blocks do not fit one list: each block's partials, the reduce's outputs, its Control and its
// readback byte for byte. Every request has its own ring, so a block that reads another's shows. Positions: a few keys,
// a window part filled, the ring just full (no atom wraps), atoms and the block itself across the ring's end. Mixes:
// all at K 3; K 0..7; a third of the slots without rows (their Control and readback stay as they were). True when every
// one matches; skipped where the binaries are not built.
bool sixteen_in_one(Env& e) {
  namespace rd = runtime::dflash;
  constexpr unsigned HD = 128, RING = 2048, TGT = RING / kd::kAttnPb, PART = HD + 2, S16 = kd::kSeqsMost,
                     S8 = kd::kSeqsWide, M64 = kd::kSeqsRowsWide, M32 = kd::kSeqsRows;
  const std::vector<std::vector<unsigned>> mixes = {   // each request's rows (K + 1), 0: none
      std::vector<unsigned>(16, 4),
      {3, 5, 2, 6, 1, 7, 4, 4, 2, 2, 8, 3, 1, 5, 4, 4},
      {0, 4, 0, 4, 4, 0, 8, 1, 5, 0, 4, 3, 3, 0, 4, 4}};
  const unsigned pos[S16] = {5,    600,   2046,  2048,  4096,  4300,  6143,  8190,
                             9001, 12287, 16384, 20001, 33000, 40959, 65533, 100003};
  // the three lists of a mix: [0] all sixteen at 64 rows, [1] and [2] requests 0..7 and 8..15 at 32
  struct List {
    unsigned M = 0, slots = 0, first = 0;
    std::vector<unsigned> who;    // the runs' requests
    std::vector<uint32_t> row0;   // ... and their first rows
  };
  const auto lists_of = [&](const std::vector<unsigned>& need) {
    std::vector<List> ls = {{M64, S16, 0, {}, {}}, {M32, S8, 0, {}, {}}, {M32, S8, 8, {}, {}}};
    for (List& l : ls) {
      std::vector<uint32_t> n;
      for (unsigned z = l.first; z < l.first + l.slots; ++z)
        if (need[z]) {
          l.who.push_back(z);
          n.push_back(need[z]);
        }
      const std::vector<rd::SeqsList> one = {{l.M, l.slots}};
      const rd::RowsPack p = rd::pack_rows(n, one);
      CHECK_EQ(p.rows, l.M);
      l.row0 = p.row0;
    }
    return ls;
  };
  const auto table = [&](const List& l, const std::vector<unsigned>& need, float T) {
    std::vector<rd::SeqsBlock> b;
    for (size_t i = 0; i < l.who.size(); ++i) {
      const unsigned z = l.who[i];
      b.push_back({z - l.first, l.row0[i], need[z], pos[z], need[z] - 1, 1000 + 37 * z, z % 2 ? T : 0.0f,
                   0x9E3779B9u * z, z});
    }
    std::vector<uint32_t> t(rd::seqs_table_words(l.M, l.slots));
    rd::fill_seqs_table(t.data(), l.M, l.slots, b);
    return t;
  };
  const auto launch = [&](l0::Kernel& k, unsigned x, unsigned y, unsigned z) {
    auto list = l0::CmdList::regular(e.ctx);
    list.launch(k, x, y, z);
    list.close();
    e.q.execute(list, &e.fence);
    e.fence.wait();
  };
  std::mt19937 g(1616);
  const auto uni = [&] { return float(int(g() % 2001) - 1000) / 1000.0f; };
  bool all_ok = true;

  for (const kd::Shape* s0 : {&kd::kQwen4Moe, &kd::kFlashNext}) {
    const unsigned NH = s0->NH, NKV = s0->NKV;
    const auto shape = [&](unsigned M) {
      kd::Shape s = *s0;
      s.M = M;
      return s;
    };
    const auto part_of = [&](const List& l) { return kd::attn_seqs_part_variant(shape(l.M), l.slots); };
    const auto reduce_of = [&](const List& l) { return kd::attn_seqs_reduce_variant(shape(l.M)); };
    bool built = true;
    for (const List& l : {List{M64, S16, 0, {}, {}}, List{M32, S8, 0, {}, {}}})
      for (const std::string& v : {part_of(l), reduce_of(l)}) built &= std::filesystem::exists(kernels::path(v));
    if (!built) {
      std::printf("sixteen in one list, %u / %u heads: not built, skipped\n", NH, NKV);
      continue;
    }
    // each request's K and V: one random run read from its own offset
    const size_t ring = size_t(RING) * NKV * HD, off = 4099;
    std::vector<uint16_t> all(ring + 2 * S16 * off);
    for (auto& h : all) h = dfref::rne(uni());
    std::vector<l0::Mem> rk, rv;
    for (unsigned z = 0; z < S16; ++z)
      for (unsigned kv = 0; kv < 2; ++kv) {
        const auto at = all.begin() + std::ptrdiff_t((2 * z + kv) * off);
        (kv ? rv : rk).push_back(e.up(std::vector<uint16_t>(at, at + std::ptrdiff_t(ring))));
      }
    for (size_t mix = 0; mix < mixes.size(); ++mix) {
      const std::vector<unsigned>& need = mixes[mix];
      const size_t qrow = size_t(NH) * HD, krow = size_t(NKV) * HD;
      std::vector<float> q(S16 * 8 * qrow), kb(S16 * 8 * krow), vb(S16 * 8 * krow);   // request z's row i at 8 z + i
      for (auto& x : q) x = uni() * 2.0f;
      for (auto& x : kb) x = uni();
      for (auto& x : vb) x = uni();
      std::vector<std::vector<uint32_t>> parts;
      std::vector<std::vector<uint16_t>> outs;
      const std::vector<List> ls = lists_of(need);
      for (const List& l : ls) {
        std::vector<float> lq(l.M * qrow), lk(l.M * krow), lv(l.M * krow);
        for (size_t i = 0; i < l.who.size(); ++i) {
          const size_t from = l.who[i] * 8, to = l.row0[i], n = need[l.who[i]];
          std::copy_n(q.begin() + std::ptrdiff_t(from * qrow), n * qrow, lq.begin() + std::ptrdiff_t(to * qrow));
          std::copy_n(kb.begin() + std::ptrdiff_t(from * krow), n * krow, lk.begin() + std::ptrdiff_t(to * krow));
          std::copy_n(vb.begin() + std::ptrdiff_t(from * krow), n * krow, lv.begin() + std::ptrdiff_t(to * krow));
        }
        auto bq = e.up(dfref::q_image(lq, l.M, NH, HD)), bk = e.up(lk), bv = e.up(lv), tab = e.up(table(l, need, 0.0f));
        const size_t pn = size_t(NH) * TGT * l.M * PART;
        auto part = e.up(std::vector<uint32_t>(pn, 0x7FA5A5A5u));
        auto out = e.up(std::vector<uint16_t>(l.M * qrow, 0x7FA5));
        const float scale = 0.0883883f;
        l0::Module mp(e.ctx, kernels::path(part_of(l))), mr(e.ctx, kernels::path(reduce_of(l)));
        l0::Kernel kp(mp, "df_attn_part"), kr(mr, "df_attn_reduce");
        kp.group_size(16 * (NH / NKV));
        kp.arg_ptr(0, tab.ptr());
        kp.arg_ptr(1, bq.ptr());
        for (unsigned z = 0; z < l.slots; ++z) {
          kp.arg_ptr(2 + z, rk[l.first + z].ptr());
          kp.arg_ptr(2 + l.slots + z, rv[l.first + z].ptr());
        }
        kp.arg(2 + 2 * l.slots, scale);
        kp.arg_ptr(3 + 2 * l.slots, part.ptr());
        launch(kp, NKV, TGT, l.slots);
        parts.push_back(e.read<uint32_t>(part, pn));
        // the reduce over the block rows alone: the partials of unused rows hold the fill
        kr.group_size(HD);
        kr.arg_ptr(0, tab.ptr());
        kr.arg_ptr(1, part.ptr());
        kr.arg_ptr(2, bq.ptr());
        kr.arg_ptr(3, bk.ptr());
        kr.arg_ptr(4, bv.ptr());
        kr.arg(5, scale);
        kr.arg_ptr(6, out.ptr());
        launch(kr, NH, l.M, 1);
        outs.push_back(e.read<uint16_t>(out, l.M * qrow));
      }
      size_t dp = 0, dout = 0, stray = 0, live = 0;
      std::vector<bool> used(M64, false);
      for (size_t i = 0; i < ls[0].who.size(); ++i) {
        const unsigned z = ls[0].who[i], w = z < 8 ? 1 : 2;
        const size_t j = size_t(std::find(ls[w].who.begin(), ls[w].who.end(), z) - ls[w].who.begin());
        for (unsigned r = 0; r < need[z]; ++r) {
          const size_t a = ls[0].row0[i] + r, b = ls[w].row0[j] + r;
          used[a] = true;
          for (size_t hb = 0; hb < size_t(NH) * TGT; ++hb)
            for (unsigned x = 0; x < PART; ++x) {
              const uint32_t v = parts[0][(hb * M64 + a) * PART + x];
              dp += v != parts[w][(hb * M32 + b) * PART + x];
              live += v != 0 && v != 0xFF800000u && v != 0x7FA5A5A5u;
            }
          for (size_t x = 0; x < qrow; ++x) dout += outs[0][a * qrow + x] != outs[w][b * qrow + x];
        }
      }
      for (size_t hb = 0; hb < size_t(NH) * TGT; ++hb)   // a row in no block: no partial written
        for (unsigned r = 0; r < M64; ++r)
          for (unsigned x = 0; x < PART && !used[r]; ++x) stray += parts[0][(hb * M64 + r) * PART + x] != 0x7FA5A5A5u;
      const bool ok = dp == 0 && dout == 0 && stray == 0 && live != 0;
      all_ok &= ok;
      std::printf("sixteen in one list, %s, mix %zu (%zu requests): %zu partial words and %zu outputs differ from two "
                  "lists of eight, %zu words written outside the blocks%s\n", part_of(ls[0]).c_str(), mix, ls[0].who.size(),
                  dp, dout, stray, live ? "" : "; every partial zero");
    }
  }

  const std::string one = kd::select_seqs_variant(M64, false, S16), two = kd::select_seqs_variant(M32, false, S8);
  if (!std::filesystem::exists(kernels::path(one)) || !std::filesystem::exists(kernels::path(two))) {
    std::printf("sixteen in one list, %s: not built, skipped\n", one.c_str());
    return all_ok;
  }
  constexpr unsigned V = 248320, RK = 256, TOP = kd::kTopK;
  std::vector<uint16_t> run(1048573), book(size_t(V) * RK);
  for (auto& h : run) h = dfref::rne(uni() * 0.5f);
  for (size_t i = 0; i < book.size(); ++i) book[i] = run[i % run.size()];
  auto pred = e.up(book), succ = e.up(std::vector<uint16_t>(book.rbegin(), book.rend()));
  for (size_t mix = 0; mix < mixes.size(); ++mix) {
    const std::vector<unsigned>& need = mixes[mix];
    std::vector<uint32_t> cand(S16 * 8 * TOP);   // request z's draft row j at 8 z + j, its hid row i at 8 z + i
    std::vector<float> unary(cand.size()), hid(S16 * 8 * RK);
    for (auto& c : cand) c = g() % V;
    for (auto& x : unary) x = 10.0f + 3.0f * uni();
    for (auto& x : hid) x = uni();
    constexpr size_t CB = sizeof(runtime::Control), OB = sizeof(rd::DFlashDraftOut);
    std::vector<std::vector<uint8_t>> got[2];   // [one list, two lists][request]: the Control's bytes, the readback's
    for (const List& l : lists_of(need)) {
      std::vector<uint32_t> lc((l.M - 1) * TOP, 0u);
      std::vector<float> lu(lc.size(), 0.0f), lh(size_t(l.M) * RK, 0.0f);
      for (size_t i = 0; i < l.who.size(); ++i) {
        const size_t from = l.who[i] * 8, to = l.row0[i], n = need[l.who[i]];
        std::copy_n(cand.begin() + std::ptrdiff_t(from * TOP), (n - 1) * TOP, lc.begin() + std::ptrdiff_t(to * TOP));
        std::copy_n(unary.begin() + std::ptrdiff_t(from * TOP), (n - 1) * TOP, lu.begin() + std::ptrdiff_t(to * TOP));
        std::copy_n(hid.begin() + std::ptrdiff_t(from * RK), n * RK, lh.begin() + std::ptrdiff_t(to * RK));
      }
      auto tab = e.up(table(l, need, 0.7f)), bc = e.up(lc), bu = e.up(lu), bh = e.up(lh);
      std::vector<l0::Mem> ctrl, out;
      for (unsigned z = 0; z < l.slots; ++z) {
        ctrl.push_back(e.up(std::vector<uint8_t>(CB, 0xA5)));
        out.push_back(e.up(std::vector<uint8_t>(OB, 0xA5)));
      }
      l0::Module m(e.ctx, kernels::path(l.slots == S16 ? one : two));
      l0::Kernel k(m, "df_select");
      k.group_size(kd::kWg);
      k.arg_ptr(0, tab.ptr());
      for (unsigned z = 0; z < l.slots; ++z) {
        k.arg_ptr(1 + z, ctrl[z].ptr());
        k.arg_ptr(6 + l.slots + z, out[z].ptr());
      }
      k.arg_ptr(1 + l.slots, bc.ptr());
      k.arg_ptr(2 + l.slots, bu.ptr());
      k.arg_ptr(3 + l.slots, bh.ptr());
      k.arg_ptr(4 + l.slots, pred.ptr());
      k.arg_ptr(5 + l.slots, succ.ptr());
      launch(k, l.slots, 1, 1);
      for (unsigned z = 0; z < l.slots; ++z) {
        std::vector<uint8_t> w = e.read<uint8_t>(ctrl[z], CB);
        const std::vector<uint8_t> o = e.read<uint8_t>(out[z], OB);
        w.insert(w.end(), o.begin(), o.end());
        got[l.slots == S16 ? 0 : 1].push_back(std::move(w));
      }
    }
    unsigned differ = 0, idle = 0, drafted = 0;
    const std::vector<uint8_t> untouched(CB + OB, 0xA5);
    for (unsigned z = 0; z < S16; ++z) {
      differ += got[0][z] != got[1][z];
      if (need[z] == 0) idle += got[0][z] != untouched;
      if (need[z] > 1) {   // it drafted its K
        uint32_t k = 0;
        std::memcpy(&k, got[0][z].data() + CB, 4);
        drafted += k == need[z] - 1;
      }
    }
    const auto drafts = unsigned(std::count_if(need.begin(), need.end(), [](unsigned n) { return n > 1; }));
    const bool ok = differ == 0 && idle == 0 && drafted == drafts;
    all_ok &= ok;
    std::printf("sixteen in one list, %s, mix %zu: %u of 16 requests' Control or readback differ from two lists of eight, "
                "%u without rows written, %u of %u drafted their K\n", one.c_str(), mix, differ, idle, drafted, drafts);
  }
  return all_ok;
}

const char* const kSpineRb2Tp = "df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2";

int main(int argc, char** argv) {
  Env e;
  if (argc == 2 && std::string(argv[1]) == "--bench-spine-rb2") {
    spine_rb2(e, true, kd::kQwen38Spine, kd::attn_dpas_rb2_variant(kd::kQwen38Spine));
    spine_rb2(e, true, kd::kQwen38SpineTp, kSpineRb2Tp);
    return 0;
  }
  if (argc >= 2 && argc <= 3 && (std::string(argv[1]) == "--draft-attn" || std::string(argv[1]) == "--bench-draft-attn"))
    return draft_attn(e, std::string(argv[1]) == "--bench-draft-attn", argc == 3 ? argv[2] : "");
  if (argc == 5 && std::string(argv[1]) == "--bench-head") {
    bench_head(e, argv + 2);
    return 0;
  }
  if (argc == 12 && std::string(argv[1]) == "--bench-attn") {
    bench_attn(e, argv + 2);
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "--bench-spine-attn") {
    std::vector<SpineArm> dpas;
    for (int i = 2; i < argc; ++i) {   // part:KS[:PB:reduce]
      std::vector<std::string> f;
      for (std::string a = argv[i]; ; ) {
        const size_t c = a.find(':');
        f.push_back(a.substr(0, c));
        if (c == std::string::npos) break;
        a = a.substr(c + 1);
      }
      dpas.push_back({f[0], unsigned(std::stoul(f[1])), f.size() > 2 ? unsigned(std::stoul(f[2])) : kd::kAttnPb,
                      f.size() > 3 ? f[3] : ""});
    }
    spine_attn(e, true, dpas);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--bench-prep") {
    bench_prep(e, argv[2]);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--bench-rerank") {
    bench_rerank(e, argv[2]);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--bench") {
    bench(e, argv[2]);
    return 0;
  }
  for (unsigned C : {64u, 80u}) {
    check_candidates(e, C);
    check_readback(e, kd::candidate_topk_variant(C), 248320, 248077, C);
    check_rerank(e, C);
  }
  // a tp card's half (card 1's real ids end at 123917) and Kolibri-1's 128000-row head at C 128
  check_readback(e, kd::candidate_half_variant(123917, 64), kd::kTpVocabHalf, 123917, 64);
  check_readback(e, "df_candidate_R7_N128000_U127998_K128", 128000, 127998, 128);
  // Muse Glimmer 1.5's logits rows, one card's and a tp card's half
  check_readback(e, "muse_candidates_K64", 202048, 202048, 64);
  check_readback(e, "muse_candidates_K64_TP", 101024, 101024, 64);
  spine_attn(e, false);
  CHECK(draft_attn(e, false, "") == 0);
  CHECK(sixteen_in_one(e));
  spine_rb2(e, false, kd::kQwen38Spine, kd::attn_dpas_rb2_variant(kd::kQwen38Spine));
  spine_rb2(e, false, kd::kQwen38SpineTp, kSpineRb2Tp);
  std::puts("dflash_head_kernels_test: PASS");
}
