// Inkling's kernels for several requests on the KV page pool, each against its one-request build, bitwise, at one card's
// heads (24 q / 8 kv) and at a tp card's (12 q / 4 kv; the prompt pass's PAIR forms, no deep verify there):
//   * a request's own forms (_PAGED: the full visits through its page table) against the contiguous builds - one
//     request with an identity page table and with a scattered one: the decode prep (bf16, int8 cache), the decode
//     attention (F, F_KV8 at 1..8 rows), the prompt prep and the bound prompt flash forms (PAIR, KV8 / I8S), the deep
//     verify;
//   * the row step's forms (_ROWS: rows of several requests, the row table) against each request's rows run alone:
//     the decode prep (window ring, full bf16 / int8), the output convolution, the experts' finish, the convolution
//     histories' commit - three requests at different positions, runs of 3, 2 and 1 rows, a run crossing a page; and
//     steps of 16 rows (runs of 8, 5 and 3) and 12 (7, 4 and 1);
//   * the row step's attention (the prompt flash's row form on DPAS: window, F, F_KV8): bitwise each request's run as
//     a row step alone, and within q's and P's bf16 rounding of the one-request decode attention (cosine); kol_attn's
//     row form (_ROWS) and o_proj's with the output convolution (attn_post's _ROWS) bitwise the one-request builds.
//   * kol_attn's row build (window, F, F_KV8; steps of 2 .. the requests' rows, a lone request's list among them):
//     every row bitwise the one-request decode attention of its request's rows.
// inkling2_pool_kernels_test --prep-against <kernel dir>: the prompt pass's prep (one card and a tp card: a full visit
// over the bf16 and the int8 cache, contiguous and paged, a window visit into its ring) over 4096 rows at pos 0, BITWISE
// the same-named binary of that directory (another tree's) on q, relative and the cache rows and scales, then timed
// interleaved with it (lists of 20 launches, a warm-up, 3 rounds; the median in us a launch).
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "check.h"
#include "kernels/inkling2_kernels.h"
#include "l0/cmdlist.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "l0/fence.h"
#include "runtime/batch_rows.h"
#include "runtime/control.h"

namespace {
namespace ink = kernels::inkling2;
using D = ink::D;
constexpr uint32_t HD = D::head_dim, H = D::hidden, REL = D::relative_dim;
// The card's heads: one card's, or a tp card's half.
template <bool TP>
struct Heads {
  static constexpr uint32_t Q = TP ? D::q_heads / 2 : D::q_heads, KV = TP ? D::kv_heads / 2 : D::kv_heads;
  static constexpr uint32_t KW = KV * HD, QN = Q * HD;
};
constexpr uint32_t kPage = 2048, kRing = ink::kWindowRing, kParts = ink::kPartitions;

// A deterministic fill in [-scale, scale).
template <class T>
void fill(std::vector<T>& a, uint32_t seed, float scale);
// int8 codes into a byte buffer.
void fill_codes(std::vector<uint8_t>& a, uint32_t seed) {
  std::vector<int8_t> c(a.size());
  fill(c, seed, 1.f);
  std::memcpy(a.data(), c.data(), a.size());
}
template <class T>
void fill(std::vector<T>& a, uint32_t seed, float scale) {
  uint32_t x = seed * 2654435761u + 1;
  for (auto& v : a) {
    x = x * 1664525u + 1013904223u;
    const float f = (float((x >> 8) & 0xFFFF) / 32768.f - 1.f) * scale;
    if constexpr (std::is_same_v<T, float>) v = f;
    else if constexpr (std::is_same_v<T, uint16_t>) v = uint16_t(std::bit_cast<uint32_t>(f) >> 16);   // bf16
    else v = T(int(f * 127));   // int8 codes
  }
}

template <class... A>
void args(l0::Kernel& k, A... a) {
  uint32_t i = 0;
  ([&] {
    if constexpr (std::is_pointer_v<A> || std::is_null_pointer_v<A>) k.arg_ptr(i++, a);
    else k.arg(i++, a);
  }(), ...);
}

struct Gpu {
  l0::Context ctx{0};
  l0::CmdList list = l0::CmdList::immediate(ctx);
  std::map<std::string, std::unique_ptr<l0::Module>> mods;
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 4));
    if (!v.empty()) list.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  template <class T>
  std::vector<T> down(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    list.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  template <class... A>
  void run(const std::string& variant, const char* entry, uint32_t group, uint32_t gx, uint32_t gy, uint32_t gz, A... a) {
    auto& m = mods[variant];
    if (!m) m = std::make_unique<l0::Module>(ctx, kernels::path(variant));
    auto k = m->kernel(entry);
    k.group_size(group);
    args(k, a...);
    list.launch(k, gx, gy, gz);
  }
  l0::Mem control(uint32_t pos, uint32_t n) {
    std::vector<runtime::Control> c(1);
    c[0].pos = pos;
    c[0].n_active = n;
    return up(c);
  }
};

// A request: its slot, its first row's position, its rows.
struct Req {
  uint32_t slot, pos, rows;
};
// Three requests of a row step: a run crossing a page (4095 -> 4097), one at a page's end, one from position 0; and a
// 16-row step's (runs of 8, 5 and 3, the first two crossing a page) and a 12-row step's (7, 4, 1).
const std::vector<Req> kReqs{{1, 4094, 3}, {0, 2046, 2}, {2, 0, 1}};
const std::vector<Req> kReqs16{{1, 4090, 8}, {0, 2044, 5}, {2, 0, 3}};
const std::vector<Req> kReqs12{{1, 4091, 7}, {0, 2046, 4}, {2, 0, 1}};
constexpr uint32_t kCapPages = 4;   // each request's table: 4 pages (its kv_base slot x 8192)
constexpr uint32_t kPoolPages = 12;
// The pool's page for request `slot`'s page i: scattered.
uint32_t pool_page(uint32_t slot, uint32_t i) { return (7 * (slot * kCapPages + i) + 3) % kPoolPages; }
std::vector<uint32_t> page_table(bool identity) {
  std::vector<uint32_t> t(3 * kCapPages);
  for (uint32_t s = 0; s < 3; ++s)
    for (uint32_t i = 0; i < kCapPages; ++i) t[s * kCapPages + i] = identity ? s * kCapPages + i : pool_page(s, i);
  return t;
}
std::vector<runtime::BatchRow> row_table(const std::vector<Req>& reqs) {
  std::vector<runtime::BatchRow> t;
  for (const Req& r : reqs)
    for (uint32_t j = 0; j < r.rows; ++j) {
      runtime::BatchRow b;
      b.pos = r.pos + j;
      b.kv_base = r.slot * kCapPages * kPage;
      b.slot = r.slot;
      t.push_back(b);
    }
  t.resize(32);
  return t;
}
// The pool row of request slot's position p under `table`.
size_t pool_row(const std::vector<uint32_t>& table, uint32_t slot, uint32_t p) {
  return size_t(table[slot * kCapPages + p / kPage]) * kPage + p % kPage;
}
// A contiguous cache's rows copied into the pool at a request's pages (row width `w` elements).
template <class T>
void scatter(std::vector<T>& pool, const std::vector<T>& cache, const std::vector<uint32_t>& table, uint32_t slot,
             uint32_t rows, size_t w) {
  for (uint32_t p = 0; p < rows; ++p)
    std::copy_n(cache.begin() + size_t(p) * w, w, pool.begin() + pool_row(table, slot, p) * w);
}

// ---- the decode prep ------------------------------------------------------------------------------------------
// One request's prep inputs (rows x widths) and its history; the outputs compared: q, relative, the cache rows.
struct PrepIn {
  std::vector<float> q, rel, k, v, kd, vd;
};
template <bool TP>
PrepIn prep_in(uint32_t rows, uint32_t seed) {
  using S = Heads<TP>;
  PrepIn in{std::vector<float>(rows * S::QN), std::vector<float>(rows * S::Q * REL), std::vector<float>(rows * S::KW),
            std::vector<float>(rows * S::KW), std::vector<float>(rows * 64), std::vector<float>(rows * 64)};
  fill(in.q, seed, .5f); fill(in.rel, seed + 1, .5f); fill(in.k, seed + 2, 1.f); fill(in.v, seed + 3, 1.f);
  fill(in.kd, seed + 4, .1f); fill(in.vd, seed + 5, .1f);
  return in;
}
template <class T>
std::vector<T> concat(const std::vector<std::vector<T>>& parts) {
  std::vector<T> out;
  for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
  return out;
}

template <bool TP>
void test_prep(Gpu& g, const std::vector<Req>& reqs) {
  using S = Heads<TP>;
  constexpr uint32_t Q = S::Q, KV = S::KV, KW = S::KW;
  const char* card = TP ? "tp" : "one card";
  const std::string prep = TP ? std::string(ink::kTpPrep) : std::string(ink::kPrep) + "_FUSED";
  // the taps whole ([4][kv_n] full, [channel][4] window): a tp card reads its channels' (rank 0: the first)
  std::vector<float> qs(S::QN), rs(Q * REL), kt_full(4 * D::kv_n), vt_full(4 * D::kv_n), kt_win(D::kv_n * 4),
      vt_win(D::kv_n * 4);
  fill(qs, 1, .25f); fill(rs, 2, .25f); fill(kt_full, 3, .1f); fill(vt_full, 4, .1f); fill(kt_win, 5, .1f);
  fill(vt_win, 6, .1f);
  for (auto& x : qs) x += 1.f;
  for (auto& x : rs) x += 1.f;
  auto qsd = g.up(qs), rsd = g.up(rs), ktf = g.up(kt_full), vtf = g.up(vt_full), ktw = g.up(kt_win), vtw = g.up(vt_win);
  const float eps = 1e-6f, clip = 22.6274f, r_clip = 8.f, alpha = .1f;
  const uint32_t floor = 8192;
  std::vector<PrepIn> in;
  std::vector<std::vector<float>> hist_k, hist_v;
  for (uint32_t i = 0; i < reqs.size(); ++i) {
    in.push_back(prep_in<TP>(reqs[i].rows, 10 * i + 7));
    hist_k.emplace_back(3 * KW);
    hist_v.emplace_back(3 * KW);
    fill(hist_k.back(), 50 + i, 1.f);
    fill(hist_v.back(), 60 + i, 1.f);
  }
  for (const bool kv8 : {false, true})
    for (const bool window : {false, true}) {
      if (kv8 && window) continue;   // the rings stay bf16
      const std::string kv = kv8 ? "_KV8" : "";
      const uint32_t ring = window ? kRing : 0;
      const size_t row_bytes = kv8 ? KW : KW * 2;   // a cache row's bytes
      const size_t rows_of = window ? kRing : size_t(kCapPages) * kPage;   // a request's contiguous cache rows
      // Each request alone, contiguous (the one-request build): its outputs and its cache.
      std::vector<std::vector<float>> want_q, want_r;
      std::vector<std::vector<uint8_t>> want_c[2], want_s[2];
      for (uint32_t i = 0; i < reqs.size(); ++i) {
        const Req& r = reqs[i];
        auto qd = g.up(in[i].q), rd = g.up(in[i].rel), kd = g.up(in[i].k), vd = g.up(in[i].v);
        auto kpd = g.up(in[i].kd), vpd = g.up(in[i].vd), khd = g.up(hist_k[i]), vhd = g.up(hist_v[i]);
        auto ctrl = g.control(r.pos, r.rows);
        std::vector<uint8_t> zero(rows_of * row_bytes), zs(rows_of * KV * 2);
        auto ck = g.up(zero), cv = g.up(zero), ks = g.up(zs), vs = g.up(zs);
        if (kv8)
          g.run(prep + kv, "ink_qkv_prep", HD, Q + 2 * KV, r.rows, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(),
                kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), ktf.ptr(), vtf.ptr(), kpd.ptr(), vpd.ptr(), ck.ptr(),
                cv.ptr(), ks.ptr(), vs.ptr(), ctrl.ptr(), ring, eps, clip, r_clip, floor, alpha);
        else
          g.run(prep, "ink_qkv_prep", HD, Q + 2 * KV, r.rows, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(),
                vd.ptr(), khd.ptr(), vhd.ptr(), window ? ktw.ptr() : ktf.ptr(), window ? vtw.ptr() : vtf.ptr(),
                window ? nullptr : kpd.ptr(), window ? nullptr : vpd.ptr(), ck.ptr(), cv.ptr(), ctrl.ptr(), ring,
                eps, clip, r_clip, floor, alpha);
        want_q.push_back(g.down<float>(qd, in[i].q.size()));
        want_r.push_back(g.down<float>(rd, in[i].rel.size()));
        want_c[0].push_back(g.down<uint8_t>(ck, zero.size()));
        want_c[1].push_back(g.down<uint8_t>(cv, zero.size()));
        want_s[0].push_back(g.down<uint8_t>(ks, zs.size()));
        want_s[1].push_back(g.down<uint8_t>(vs, zs.size()));
      }
      const auto check_cache = [&](const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, size_t got_row,
                                   size_t want_row, size_t bytes, const char* what) {
        if (std::memcmp(got.data() + got_row * bytes, want.data() + want_row * bytes, bytes) != 0) {
          std::fprintf(stderr, "%s%s %s: row differs\n", prep.c_str(), kv.c_str(), what);
          CHECK(false);
        }
      };
      // A request's own form (_PAGED), the full visits: request 0 of reqs alone, identity and scattered pages.
      if (!window)
        for (const bool identity : {true, false}) {
          const auto table = page_table(identity);
          const Req& r = reqs[0];
          auto qd = g.up(in[0].q), rd = g.up(in[0].rel), kd = g.up(in[0].k), vd = g.up(in[0].v);
          auto kpd = g.up(in[0].kd), vpd = g.up(in[0].vd), khd = g.up(hist_k[0]), vhd = g.up(hist_v[0]);
          auto ctrl = g.control(r.pos, r.rows);
          std::vector<uint8_t> zero(size_t(kPoolPages) * kPage * row_bytes), zs(size_t(kPoolPages) * kPage * KV * 2);
          auto ck = g.up(zero), cv = g.up(zero), ks = g.up(zs), vs = g.up(zs);
          auto pages = g.up(std::vector<uint32_t>(table.begin() + r.slot * kCapPages, table.end()));
          if (kv8)
            g.run(prep + kv + "_PAGED", "ink_qkv_prep", HD, Q + 2 * KV, r.rows, 1, qd.ptr(), rd.ptr(), qsd.ptr(),
                  rsd.ptr(), kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), ktf.ptr(), vtf.ptr(), kpd.ptr(), vpd.ptr(),
                  ck.ptr(), cv.ptr(), ks.ptr(), vs.ptr(), ctrl.ptr(), 0u, eps, clip, r_clip, floor, alpha, pages.ptr());
          else
            g.run(prep + "_PAGED", "ink_qkv_prep", HD, Q + 2 * KV, r.rows, 1, qd.ptr(), rd.ptr(), qsd.ptr(),
                  rsd.ptr(), kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), ktf.ptr(), vtf.ptr(), kpd.ptr(), vpd.ptr(),
                  ck.ptr(), cv.ptr(), ctrl.ptr(), 0u, eps, clip, r_clip, floor, alpha, pages.ptr());
          CHECK(g.down<float>(qd, in[0].q.size()) == want_q[0]);
          CHECK(g.down<float>(rd, in[0].rel.size()) == want_r[0]);
          const std::array<std::vector<uint8_t>, 2> c{g.down<uint8_t>(ck, zero.size()), g.down<uint8_t>(cv, zero.size())};
          const std::array<std::vector<uint8_t>, 2> sc{g.down<uint8_t>(ks, zs.size()), g.down<uint8_t>(vs, zs.size())};
          for (uint32_t kvi = 0; kvi < 2; ++kvi)
            for (uint32_t p = r.pos; p < r.pos + r.rows; ++p) {
              check_cache(c[kvi], want_c[kvi][0], pool_row(table, r.slot, p), p, row_bytes, "_PAGED");
              if (kv8) check_cache(sc[kvi], want_s[kvi][0], pool_row(table, r.slot, p), p, KV * 2, "_PAGED scales");
            }
        }
      // The row step's form (_ROWS): every request's rows in one launch.
      {
        const auto table = page_table(false);
        const auto rows = row_table(reqs);
        std::vector<std::vector<float>> qq, rr, kk, vv, kkd, vvd;
        for (const auto& x : in) {
          qq.push_back(x.q); rr.push_back(x.rel); kk.push_back(x.k); vv.push_back(x.v); kkd.push_back(x.kd);
          vvd.push_back(x.vd);
        }
        std::vector<std::vector<float>> hk(3, std::vector<float>(3 * KW)), hv = hk;
        for (uint32_t i = 0; i < reqs.size(); ++i) {
          hk[reqs[i].slot] = hist_k[i];
          hv[reqs[i].slot] = hist_v[i];
        }
        uint32_t m = 0;
        for (const Req& r : reqs) m += r.rows;
        auto qd = g.up(concat(qq)), rd = g.up(concat(rr)), kd = g.up(concat(kk)), vd = g.up(concat(vv));
        auto kpd = g.up(concat(kkd)), vpd = g.up(concat(vvd)), khd = g.up(concat(hk)), vhd = g.up(concat(hv));
        auto ctrl = g.control(0, m);
        auto rowd = g.up(rows), pages = g.up(table);
        const size_t cache_rows = window ? 3 * size_t(kRing) : size_t(kPoolPages) * kPage;
        std::vector<uint8_t> zero(cache_rows * row_bytes), zs(cache_rows * KV * 2);
        auto ck = g.up(zero), cv = g.up(zero), ks = g.up(zs), vs = g.up(zs);
        const uint32_t hist_stride = 3 * KW, ring_stride = kRing * KW;
        if (kv8)
          g.run(prep + kv + "_ROWS", "ink_qkv_prep", HD, Q + 2 * KV, m, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(),
                kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), ktf.ptr(), vtf.ptr(), kpd.ptr(), vpd.ptr(), ck.ptr(),
                cv.ptr(), ks.ptr(), vs.ptr(), ctrl.ptr(), 0u, eps, clip, r_clip, floor, alpha, rowd.ptr(), hist_stride,
                ring_stride, pages.ptr());
        else
          g.run(prep + "_ROWS", "ink_qkv_prep", HD, Q + 2 * KV, m, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(),
                kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), window ? ktw.ptr() : ktf.ptr(), window ? vtw.ptr() : vtf.ptr(),
                window ? nullptr : kpd.ptr(), window ? nullptr : vpd.ptr(), ck.ptr(), cv.ptr(), ctrl.ptr(), ring, eps,
                clip, r_clip, floor, alpha, rowd.ptr(), hist_stride, ring_stride, window ? nullptr : pages.ptr());
        const auto gq = g.down<float>(qd, m * S::QN), gr = g.down<float>(rd, m * Q * REL);
        const std::array<std::vector<uint8_t>, 2> c{g.down<uint8_t>(ck, zero.size()), g.down<uint8_t>(cv, zero.size())};
        const std::array<std::vector<uint8_t>, 2> sc{g.down<uint8_t>(ks, zs.size()), g.down<uint8_t>(vs, zs.size())};
        uint32_t r0 = 0;
        for (uint32_t i = 0; i < reqs.size(); ++i) {
          const Req& r = reqs[i];
          CHECK(std::equal(want_q[i].begin(), want_q[i].end(), gq.begin() + size_t(r0) * S::QN));
          CHECK(std::equal(want_r[i].begin(), want_r[i].end(), gr.begin() + size_t(r0) * Q * REL));
          for (uint32_t kvi = 0; kvi < 2; ++kvi)
            for (uint32_t p = r.pos; p < r.pos + r.rows; ++p) {
              const size_t got = window ? size_t(r.slot) * kRing + (p & (kRing - 1)) : pool_row(table, r.slot, p);
              const size_t want = window ? (p & (kRing - 1)) : p;
              check_cache(c[kvi], want_c[kvi][i], got, want, row_bytes, "_ROWS");
              if (kv8) check_cache(sc[kvi], want_s[kvi][i], got, want, KV * 2, "_ROWS scales");
            }
          r0 += r.rows;
        }
      }
      std::printf("%s decode prep%s %s: _PAGED and _ROWS bitwise the one-request build\n", card, kv.c_str(),
                  window ? "window" : "full");
    }
}

// ---- the decode attention ---------------------------------------------------------------------------------------
template <bool TP>
void test_attention(Gpu& g, const std::vector<Req>& reqs) {
  using S = Heads<TP>;
  constexpr uint32_t Q = S::Q, KV = S::KV, KW = S::KW;
  const char* card = TP ? "tp" : "one card";
  // Each request's keys: a contiguous cache of its positions [0, pos + rows); a window visit's ring holds them at
  // p & 4095 (written up to the request's last row).
  std::vector<float> table(REL * 1024), sinks_all(32 * 64);
  fill(table, 71, .25f);
  fill(sinks_all, 72, 1.f);
  for (auto& x : sinks_all) x += 2.f;
  auto td = g.up(table);
  for (const char* form : {"F", "F_KV8", "W"}) {
    const bool window = form[0] == 'W', kv8 = std::string(form) == "F_KV8";
    const size_t row_bytes = kv8 ? KW : KW * 2, rows_of = window ? kRing : size_t(kCapPages) * kPage;
    std::vector<std::vector<uint8_t>> cache_k, cache_v, scale_k, scale_v;
    std::vector<std::vector<float>> q, rel, gate, sinks;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      cache_k.emplace_back(rows_of * row_bytes);
      cache_v.emplace_back(rows_of * row_bytes);
      scale_k.emplace_back(rows_of * KV * 2);
      scale_v.emplace_back(rows_of * KV * 2);
      if (kv8) {
        fill_codes(cache_k.back(), 80 + i);
        fill_codes(cache_v.back(), 90 + i);
        // fp16 scales ~1/64, K's and V's apart and not periodic in the position (a scale read at another row or page,
        // or K's for V's, changes the output)
        for (auto* s : {&scale_k.back(), &scale_v.back()}) {
          auto* h = reinterpret_cast<uint16_t*>(s->data());
          uint32_t x = 0x9E3779B9u * (i + 1) + (s == &scale_v.back());
          for (size_t j = 0; j < s->size() / 2; ++j) {
            x = x * 1664525u + 1013904223u;
            h[j] = uint16_t(0x2000 + (x >> 23));
          }
        }
      } else {
        std::vector<uint16_t> k(rows_of * KW), v(k.size());
        fill(k, 80 + i, 1.f);
        fill(v, 90 + i, 1.f);
        std::memcpy(cache_k.back().data(), k.data(), cache_k.back().size());
        std::memcpy(cache_v.back().data(), v.data(), cache_v.back().size());
      }
      const uint32_t rows = reqs[i].rows;
      q.emplace_back(rows * S::QN); rel.emplace_back(rows * Q * REL); gate.emplace_back(rows * S::QN);
      fill(q.back(), 100 + i, .25f); fill(rel.back(), 110 + i, .25f); fill(gate.back(), 120 + i, 1.f);
      sinks.emplace_back(sinks_all.begin() + 64 * i, sinks_all.begin() + 64 * (i + rows));
      sinks.back().resize(rows * 64);
    }
    const auto variant = [&](uint32_t m) {
      return (TP ? ink::tp_attn(m, window) : ink::attn(m, window)) + (kv8 ? "_KV8" : "");
    };
    // tp: a request's own list of 2..8 rows runs the row-split build (its rows over grid z), a row step the plain one
    uint32_t split = 1;
    // the decode and its reduce of `m` rows; out [m][q_n] bf16
    const auto attend = [&](const std::string& v, uint32_t m, const l0::Mem& ctrl, const l0::Mem& qd, const l0::Mem& rd,
                            const l0::Mem& gd, const l0::Mem& sd, const l0::Mem& kc, const l0::Mem& vc,
                            const l0::Mem* ks, const l0::Mem* vs, const l0::Mem* rows, const l0::Mem* pages,
                            std::vector<float>* parts = nullptr) {
      auto part = g.up(std::vector<float>(size_t(Q) * kParts * m * (HD + 2)));
      auto out = g.up(std::vector<uint16_t>(size_t(m) * S::QN));
      const uint32_t ring_stride = kRing * KW;
      const void* pg = pages ? pages->ptr() : nullptr;
      const void* rw = rows ? rows->ptr() : nullptr;
      if (kv8 && rows)
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), ks->ptr(), vs->ptr(),
              part.ptr(), rd.ptr(), td.ptr(), rw, ring_stride, pg);
      else if (kv8 && pages)
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), ks->ptr(), vs->ptr(),
              part.ptr(), rd.ptr(), td.ptr(), pg);
      else if (kv8)
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), ks->ptr(), vs->ptr(),
              part.ptr(), rd.ptr(), td.ptr());
      else if (rows && pages)
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr(), rw, ring_stride, pg);
      else if (rows)   // the window's row form: no page table
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr(), rw, ring_stride);
      else if (pages)
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr(), pg);
      else
        g.run(v, "kol_attn_decode", 128, KV, kParts, split, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr());
      if (rows)
        g.run(v, "kol_attn_reduce", 128, Q, m, 1, ctrl.ptr(), part.ptr(), out.ptr(), sd.ptr(), gd.ptr(), rw);
      else
        g.run(v, "kol_attn_reduce", 128, Q, m, 1, ctrl.ptr(), part.ptr(), out.ptr(), sd.ptr(), gd.ptr());
      if (parts) *parts = g.down<float>(part, size_t(Q) * kParts * m * (HD + 2));
      return g.down<uint16_t>(out, size_t(m) * S::QN);
    };
    // A row's partials of every block (its max, its sum, its 128 sums) in a launch of `n` rows against row k of the
    // one-request build of `ref_rows` rows: the blocks that differ, the first one printed.
    const auto parts_differ = [&](const std::vector<float>& ref, uint32_t ref_rows, uint32_t k,
                                  const std::vector<float>& got, uint32_t n, uint32_t row) {
      uint32_t bad = 0;
      for (uint32_t h = 0; h < Q; ++h)
        for (uint32_t b = 0; b < kParts; ++b) {
          const float* x = &ref[((size_t(h) * kParts + b) * ref_rows + k) * (HD + 2)];
          const float* y = &got[((size_t(h) * kParts + b) * n + row) * (HD + 2)];
          const bool mx = std::memcmp(x, y, 4) != 0, sm = std::memcmp(x + 1, y + 1, 4) != 0,
                     acc = std::memcmp(x + 2, y + 2, HD * 4) != 0;
          if ((mx || sm || acc) && bad++ == 0)
            std::printf("%s decode attention %s: row %u of %u rows, head %u, block %u: the partial's%s%s%s differ from "
                        "the one-request build's (max %a / %a, sum %a / %a)\n", card, form, row, n, h, b,
                        mx ? " max" : "", sm ? " sum" : "", acc ? " 128 sums" : "", x[0], y[0], x[1], y[1]);
        }
      return bad;
    };
    // each request alone, contiguous
    std::vector<std::vector<uint16_t>> want;
    std::vector<std::vector<float>> want_part(reqs.size());
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      const Req& r = reqs[i];
      auto ctrl = g.control(r.pos, r.rows);
      auto qd = g.up(q[i]), rd = g.up(rel[i]), gd = g.up(gate[i]), sd = g.up(sinks[i]);
      auto kc = g.up(cache_k[i]), vc = g.up(cache_v[i]), ks = g.up(scale_k[i]), vs = g.up(scale_v[i]);
      want.push_back(
          attend(variant(r.rows), r.rows, ctrl, qd, rd, gd, sd, kc, vc, &ks, &vs, nullptr, nullptr, &want_part[i]));
    }
    // tp's row-split build alone, contiguous (a request's own lists of 2..8 rows)
    std::vector<std::vector<uint16_t>> want_split = want;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      const Req& r = reqs[i];
      if (!TP || r.rows < 2) continue;
      auto ctrl = g.control(r.pos, r.rows);
      auto qd = g.up(q[i]), rd = g.up(rel[i]), gd = g.up(gate[i]), sd = g.up(sinks[i]);
      auto kc = g.up(cache_k[i]), vc = g.up(cache_v[i]), ks = g.up(scale_k[i]), vs = g.up(scale_v[i]);
      split = ink::kTpAttnRowSplit;
      want_split[i] = attend(variant(r.rows) + "_RS2", r.rows, ctrl, qd, rd, gd, sd, kc, vc, &ks, &vs, nullptr, nullptr);
      split = 1;
    }
    // a request's own form (_PAGED): the full visits, each request alone at every row count it has, both tables
    if (!window)
      for (const bool identity : {true, false}) {
        const auto tab = page_table(identity);
        for (uint32_t i = 0; i < reqs.size(); ++i) {
          const Req& r = reqs[i];
          std::vector<uint8_t> pk(size_t(kPoolPages) * kPage * row_bytes), pv = pk, psk(size_t(kPoolPages) * kPage * KV * 2),
              psv = psk;
          scatter(pk, cache_k[i], tab, r.slot, kCapPages * kPage, row_bytes);
          scatter(pv, cache_v[i], tab, r.slot, kCapPages * kPage, row_bytes);
          scatter(psk, scale_k[i], tab, r.slot, kCapPages * kPage, KV * 2);
          scatter(psv, scale_v[i], tab, r.slot, kCapPages * kPage, KV * 2);
          auto ctrl = g.control(r.pos, r.rows);
          auto qd = g.up(q[i]), rd = g.up(rel[i]), gd = g.up(gate[i]), sd = g.up(sinks[i]);
          auto kc = g.up(pk), vc = g.up(pv), ks = g.up(psk), vs = g.up(psv);
          auto pages = g.up(std::vector<uint32_t>(tab.begin() + r.slot * kCapPages, tab.end()));
          const bool rs = TP && r.rows > 1;
          split = rs ? ink::kTpAttnRowSplit : 1;
          CHECK(attend(variant(r.rows) + (rs ? "_RS2_PAGED" : "_PAGED"), r.rows, ctrl, qd, rd, gd, sd, kc, vc, &ks, &vs,
                       nullptr, &pages) == want_split[i]);
          split = 1;
        }
      }
    // the row step's form (the prompt flash's verify form over the row table, on DPAS): every request's rows in one
    // launch, bitwise each request's run as a row step alone, and within the f32 rounding of the one-request build
    {
      const auto tab = page_table(false);
      std::vector<uint8_t> pk, pv, psk, psv;
      if (window) {   // the requests' rings, a request's at slot x 4096 rows
        pk.resize(3 * size_t(kRing) * row_bytes);
        pv = pk;
        for (uint32_t i = 0; i < reqs.size(); ++i) {
          std::copy(cache_k[i].begin(), cache_k[i].end(), pk.begin() + size_t(reqs[i].slot) * kRing * row_bytes);
          std::copy(cache_v[i].begin(), cache_v[i].end(), pv.begin() + size_t(reqs[i].slot) * kRing * row_bytes);
        }
      } else {
        pk.resize(size_t(kPoolPages) * kPage * row_bytes);
        pv = pk;
        psk.resize(size_t(kPoolPages) * kPage * KV * 2);
        psv = psk;
        for (uint32_t i = 0; i < reqs.size(); ++i) {
          scatter(pk, cache_k[i], tab, reqs[i].slot, kCapPages * kPage, row_bytes);
          scatter(pv, cache_v[i], tab, reqs[i].slot, kCapPages * kPage, row_bytes);
          scatter(psk, scale_k[i], tab, reqs[i].slot, kCapPages * kPage, KV * 2);
          scatter(psv, scale_v[i], tab, reqs[i].slot, kCapPages * kPage, KV * 2);
        }
      }
      auto kc = g.up(pk), vc = g.up(pv), ks = g.up(psk), vs = g.up(psv), pages = g.up(tab);
      const auto rows_form = (TP ? ink::tp_prefill_attn(window) : ink::prefill_attn(window)) +
                             (kv8 ? "_KV8_PAIR_ROWS" : "_PAIR_ROWS");
      const uint32_t ring_stride = kRing * KW;
      // the requests `sel` as one row step: a work-group a run and one past the runs (returns); out [rows][q_n]
      const auto step = [&](const std::vector<uint32_t>& sel) {
        std::vector<Req> part_reqs;
        std::vector<std::vector<float>> sq, sr, sg, ss;
        for (const uint32_t i : sel) {
          part_reqs.push_back(reqs[i]);
          sq.push_back(q[i]); sr.push_back(rel[i]); sg.push_back(gate[i]); ss.push_back(sinks[i]);
        }
        uint32_t n = 0;
        for (const Req& r : part_reqs) n += r.rows;
        auto ctrl = g.control(0, n);
        auto qd = g.up(concat(sq)), rd = g.up(concat(sr)), gd = g.up(concat(sg)), sd = g.up(concat(ss));
        auto rowd = g.up(row_table(part_reqs));
        auto part = g.up(std::vector<float>(size_t(kParts) * n * Q * (HD + 2)));
        auto out = g.up(std::vector<uint16_t>(size_t(n) * S::QN));
        const uint32_t runs = uint32_t(sel.size()) + 1;
        if (kv8)
          g.run(rows_form, "kol_pf_flash_attn", ink::kPrefillAttnGroup, runs, KV, kParts, qd.ptr(), kc.ptr(), vc.ptr(),
                ks.ptr(), vs.ptr(), out.ptr(), ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd.ptr(), part.ptr(),
                rowd.ptr(), ring_stride, pages.ptr());
        else if (window)
          g.run(rows_form, "kol_pf_flash_attn", ink::kPrefillAttnGroup, runs, KV, kParts, qd.ptr(), kc.ptr(), vc.ptr(),
                out.ptr(), ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd.ptr(), part.ptr(), rowd.ptr(), ring_stride);
        else
          g.run(rows_form, "kol_pf_flash_attn", ink::kPrefillAttnGroup, runs, KV, kParts, qd.ptr(), kc.ptr(), vc.ptr(),
                out.ptr(), ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd.ptr(), part.ptr(), rowd.ptr(), ring_stride,
                pages.ptr());
        g.run(rows_form, "kol_pf_flash_merge", HD, Q, n, 1, part.ptr(), out.ptr(), ctrl.ptr(), kParts, sd.ptr(),
              gd.ptr());
        return g.down<uint16_t>(out, size_t(n) * S::QN);
      };
      std::vector<uint32_t> all(reqs.size());
      for (uint32_t i = 0; i < all.size(); ++i) all[i] = i;
      const auto got = step(all);
      uint32_t r0 = 0;
      double worst = 0, dot = 0, nx = 0, ny = 0;
      for (uint32_t i = 0; i < reqs.size(); ++i) {
        const auto alone = step({i});
        CHECK(std::equal(alone.begin(), alone.end(), got.begin() + size_t(r0) * S::QN));
        // the one-request build's values: q and P rounded to bf16 for the DPAS, the key spans merged - within a few
        // bf16 ulp of the larger magnitude, the outputs' cosine 1 to 1e-6
        for (size_t e = 0; e < want[i].size(); ++e) {
          const float x = std::bit_cast<float>(uint32_t(got[size_t(r0) * S::QN + e]) << 16),
                      y = std::bit_cast<float>(uint32_t(want[i][e]) << 16);
          const float big = std::max(std::fabs(x), std::fabs(y));
          if (big > 0) worst = std::max(worst, double(std::fabs(x - y)) / std::ldexp(1.0, std::ilogb(big) - 7));
          dot += double(x) * y;
          nx += double(x) * x;
          ny += double(y) * y;
        }
        r0 += reqs[i].rows;
      }
      const double cosine = dot / std::sqrt(nx * ny);
      std::printf("%s decode attention %s: the row step's DPAS form bitwise each run alone; against the one-request "
                  "build max %.1f bf16 ulp, cosine 1 - %.2e\n", card, form, worst, 1 - cosine);
      CHECK(1 - cosine < 1e-6);
      // the row step's decode form (kol_attn BATCH_ROWS): every request's rows in one launch, a work-group a run (grid
      // z: the runs and one past them, which returns) - bitwise each request's rows in the one-request build
      uint32_t n = 0;
      for (const Req& r : reqs) n += r.rows;
      auto ctrl = g.control(0, n);
      auto qd = g.up(concat(q)), rd = g.up(concat(rel)), gd = g.up(concat(gate)), sd = g.up(concat(sinks));
      auto rowd = g.up(row_table(reqs));
      auto part = g.up(std::vector<float>(size_t(Q) * kParts * n * (HD + 2)));
      auto out = g.up(std::vector<uint16_t>(size_t(n) * S::QN));
      const auto v = TP ? ink::tp_attn_rows(n, window, kv8) : ink::attn_rows(n, window, kv8);
      const uint32_t runs = uint32_t(reqs.size()) + 1;
      if (kv8)
        g.run(v, "kol_attn_decode", 128, KV, kParts, runs, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), ks.ptr(), vs.ptr(),
              part.ptr(), rd.ptr(), td.ptr(), rowd.ptr(), ring_stride, pages.ptr());
      else if (window)
        g.run(v, "kol_attn_decode", 128, KV, kParts, runs, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr(), rowd.ptr(), ring_stride);
      else
        g.run(v, "kol_attn_decode", 128, KV, kParts, runs, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr(), rowd.ptr(), ring_stride, pages.ptr());
      g.run(v, "kol_attn_reduce", 128, Q, n, 1, ctrl.ptr(), part.ptr(), out.ptr(), sd.ptr(), gd.ptr(), rowd.ptr());
      {   // the partials first: which of a block's max, sum and sums parts from the one-request build
        const auto got_part = g.down<float>(part, size_t(Q) * kParts * n * (HD + 2));
        uint32_t row = 0, bad = 0;
        for (uint32_t i = 0; i < reqs.size(); ++i)
          for (uint32_t k = 0; k < reqs[i].rows; ++k, ++row)
            bad += parts_differ(want_part[i], reqs[i].rows, k, got_part, n, row);
        CHECK(bad == 0);
      }
      CHECK(g.down<uint16_t>(out, size_t(n) * S::QN) == concat(want));
      std::printf("%s decode attention %s: the row step's kol_attn form (_ROWS) bitwise each request's rows alone\n",
                  card, form);
      // kol_attn's row build (a work-group a run, one barrier a wave): steps of 2 .. the requests' rows - the first
      // request's rows alone (a lone request's list), then the next requests' beside them - every row bitwise the
      // one-request build of its request's rows
      std::vector<l0::Mem> ak, av, aks, avs;
      for (uint32_t i = 0; i < reqs.size(); ++i) {
        ak.push_back(g.up(cache_k[i])); av.push_back(g.up(cache_v[i]));
        aks.push_back(g.up(scale_k[i])); avs.push_back(g.up(scale_v[i]));
      }
      std::map<std::pair<uint32_t, uint32_t>, std::vector<uint16_t>> own;   // (request, rows): its one-request output
      std::map<std::pair<uint32_t, uint32_t>, std::vector<float>> own_part;   // and partials
      uint32_t total = 0;
      for (const Req& r : reqs) total += r.rows;
      for (uint32_t n = 2; n <= total; ++n) {
        std::vector<Req> part_reqs;
        std::vector<std::vector<float>> sq, sr, sg, ss;
        std::vector<uint16_t> expect;
        for (uint32_t i = 0, left = n; i < reqs.size() && left; ++i) {
          const uint32_t k = std::min(reqs[i].rows, left);
          left -= k;
          part_reqs.push_back({reqs[i].slot, reqs[i].pos, k});
          sq.emplace_back(q[i].begin(), q[i].begin() + k * S::QN);
          sr.emplace_back(rel[i].begin(), rel[i].begin() + k * Q * REL);
          sg.emplace_back(gate[i].begin(), gate[i].begin() + k * S::QN);
          ss.emplace_back(sinks[i].begin(), sinks[i].begin() + k * 64);
          auto& w = own[{i, k}];
          if (w.empty()) {
            auto ctrl = g.control(reqs[i].pos, k);
            auto qd = g.up(sq.back()), rd = g.up(sr.back()), gd = g.up(sg.back()), sd = g.up(ss.back());
            w = attend(variant(k), k, ctrl, qd, rd, gd, sd, ak[i], av[i], &aks[i], &avs[i], nullptr, nullptr,
                       &own_part[{i, k}]);
          }
          expect.insert(expect.end(), w.begin(), w.end());
        }
        auto ctrl = g.control(0, n);
        auto qd = g.up(concat(sq)), rd = g.up(concat(sr)), gd = g.up(concat(sg)), sd = g.up(concat(ss));
        auto rowd = g.up(row_table(part_reqs));
        const std::string rows_build = TP ? ink::tp_attn_rows(n, window, kv8) : ink::attn_rows(n, window, kv8);
        split = uint32_t(part_reqs.size()) + 1;   // a work-group a run and one past the runs (returns)
        std::vector<float> rows_part;
        const auto rows_out =
            attend(rows_build, n, ctrl, qd, rd, gd, sd, kc, vc, &ks, &vs, &rowd, window ? nullptr : &pages, &rows_part);
        split = 1;
        uint32_t row = 0, bad = 0;
        for (uint32_t i = 0; i < part_reqs.size(); ++i)
          for (uint32_t k = 0; k < part_reqs[i].rows; ++k, ++row)
            bad += parts_differ(own_part[{i, part_reqs[i].rows}], part_reqs[i].rows, k, rows_part, n, row);
        CHECK(bad == 0);
        CHECK(rows_out == expect);
      }
      std::printf("%s decode attention %s: kol_attn's row build at 2..%u rows bitwise the one-request build\n", card,
                  form, total);
    }
    std::printf("%s decode attention %s: _PAGED bitwise the one-request build\n", card, form);
  }
}

// ---- the decode attention's row build at depth -------------------------------------------------------------------
// Two requests' full visits in one row step: three rows from position 34,814 - blocks of 1,088 and 1,152 keys (the
// row past 34,816 keys takes the next stride), 68 and 72 waves each, a page change every 2,048 keys, the run crossing
// page 16 -> 17, its last page the pool's last - and two rows from position 100 beside it. Every row's partials and
// output bitwise the one-request build over its request's contiguous cache; bf16 and int8 cache.
template <bool TP>
void test_attention_deep(Gpu& g) {
  using S = Heads<TP>;
  constexpr uint32_t Q = S::Q, KV = S::KV, KW = S::KW;
  const char* card = TP ? "tp" : "one card";
  constexpr uint32_t kDeepPages = 18, kPool = kDeepPages + 1;   // the table: the deep request's 18 pages, the other's one
  const std::vector<Req> reqs{{0, 34814, 3}, {1, 100, 2}};
  const uint32_t pages_of[2] = {kDeepPages, 1}, base_of[2] = {0, kDeepPages * kPage}, n = 5;
  std::vector<uint32_t> tab(kPool);
  for (uint32_t i = 0; i < kPool; ++i) tab[i] = (5 * i + 9) % kPool;   // scattered; the deep request's page 17 -> 18
  std::vector<runtime::BatchRow> rowt;
  for (const Req& r : reqs)
    for (uint32_t j = 0; j < r.rows; ++j) {
      runtime::BatchRow b;
      b.pos = r.pos + j;
      b.kv_base = base_of[r.slot];
      b.slot = r.slot;
      rowt.push_back(b);
    }
  rowt.resize(32);
  std::vector<float> table(REL * 1024);
  fill(table, 71, .25f);
  auto td = g.up(table), rowd = g.up(rowt), pages = g.up(tab);
  for (const bool kv8 : {false, true}) {
    const size_t row_bytes = kv8 ? KW : KW * 2;
    std::vector<uint8_t> pk(size_t(kPool) * kPage * row_bytes), pv = pk, psk(size_t(kPool) * kPage * KV * 2), psv = psk;
    std::vector<float> qa, ra, ga, sa, part_want[2];
    std::vector<uint16_t> want;
    for (uint32_t i = 0; i < 2; ++i) {
      const Req& r = reqs[i];
      const size_t rows_of = size_t(pages_of[i]) * kPage;
      std::vector<uint8_t> ck(rows_of * row_bytes), cv = ck, sk(rows_of * KV * 2), sv = sk;
      if (kv8) {
        fill_codes(ck, 80 + i);
        fill_codes(cv, 90 + i);
        for (auto* s : {&sk, &sv}) {   // fp16 scales ~1/64, K's and V's apart, not periodic in the position
          auto* h = reinterpret_cast<uint16_t*>(s->data());
          uint32_t x = 0x9E3779B9u * (i + 1) + (s == &sv);
          for (size_t j = 0; j < s->size() / 2; ++j) {
            x = x * 1664525u + 1013904223u;
            h[j] = uint16_t(0x2000 + (x >> 23));
          }
        }
      } else {
        std::vector<uint16_t> k(rows_of * KW), v(k.size());
        fill(k, 80 + i, 1.f);
        fill(v, 90 + i, 1.f);
        std::memcpy(ck.data(), k.data(), ck.size());
        std::memcpy(cv.data(), v.data(), cv.size());
      }
      for (size_t p = 0; p < rows_of; ++p) {   // into the pool at the request's pages
        const size_t row = size_t(tab[base_of[i] / kPage + p / kPage]) * kPage + p % kPage;
        std::memcpy(&pk[row * row_bytes], &ck[p * row_bytes], row_bytes);
        std::memcpy(&pv[row * row_bytes], &cv[p * row_bytes], row_bytes);
        std::memcpy(&psk[row * KV * 2], &sk[p * KV * 2], KV * 2);
        std::memcpy(&psv[row * KV * 2], &sv[p * KV * 2], KV * 2);
      }
      std::vector<float> q(r.rows * S::QN), rel(r.rows * Q * REL), gate(r.rows * S::QN), sinks(r.rows * 64);
      fill(q, 100 + i, .25f); fill(rel, 110 + i, .25f); fill(gate, 120 + i, 1.f); fill(sinks, 130 + i, 1.f);
      for (auto& x : sinks) x += 2.f;
      // the request alone, contiguous
      const std::string v = (TP ? ink::tp_attn(r.rows, false) : ink::attn(r.rows, false)) + (kv8 ? "_KV8" : "");
      auto ctrl = g.control(r.pos, r.rows);
      auto qd = g.up(q), rd = g.up(rel), gd = g.up(gate), sd = g.up(sinks);
      auto kc = g.up(ck), vc = g.up(cv), ks = g.up(sk), vs = g.up(sv);
      auto part = g.up(std::vector<float>(size_t(Q) * kParts * r.rows * (HD + 2)));
      auto out = g.up(std::vector<uint16_t>(size_t(r.rows) * S::QN));
      if (kv8)
        g.run(v, "kol_attn_decode", 128, KV, kParts, 1, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), ks.ptr(), vs.ptr(),
              part.ptr(), rd.ptr(), td.ptr());
      else
        g.run(v, "kol_attn_decode", 128, KV, kParts, 1, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
              td.ptr());
      g.run(v, "kol_attn_reduce", 128, Q, r.rows, 1, ctrl.ptr(), part.ptr(), out.ptr(), sd.ptr(), gd.ptr());
      part_want[i] = g.down<float>(part, size_t(Q) * kParts * r.rows * (HD + 2));
      const auto o = g.down<uint16_t>(out, size_t(r.rows) * S::QN);
      want.insert(want.end(), o.begin(), o.end());
      qa.insert(qa.end(), q.begin(), q.end()); ra.insert(ra.end(), rel.begin(), rel.end());
      ga.insert(ga.end(), gate.begin(), gate.end()); sa.insert(sa.end(), sinks.begin(), sinks.end());
    }
    // the row step: both requests' rows in one launch, a work-group a run and one past the runs
    auto ctrl = g.control(0, n);
    auto qd = g.up(qa), rd = g.up(ra), gd = g.up(ga), sd = g.up(sa);
    auto kc = g.up(pk), vc = g.up(pv), ks = g.up(psk), vs = g.up(psv);
    auto part = g.up(std::vector<float>(size_t(Q) * kParts * n * (HD + 2)));
    auto out = g.up(std::vector<uint16_t>(size_t(n) * S::QN));
    const auto v = TP ? ink::tp_attn_rows(n, false, kv8) : ink::attn_rows(n, false, kv8);
    const uint32_t ring_stride = kRing * KW;
    if (kv8)
      g.run(v, "kol_attn_decode", 128, KV, kParts, 3, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), ks.ptr(), vs.ptr(),
            part.ptr(), rd.ptr(), td.ptr(), rowd.ptr(), ring_stride, pages.ptr());
    else
      g.run(v, "kol_attn_decode", 128, KV, kParts, 3, ctrl.ptr(), qd.ptr(), kc.ptr(), vc.ptr(), part.ptr(), rd.ptr(),
            td.ptr(), rowd.ptr(), ring_stride, pages.ptr());
    g.run(v, "kol_attn_reduce", 128, Q, n, 1, ctrl.ptr(), part.ptr(), out.ptr(), sd.ptr(), gd.ptr(), rowd.ptr());
    const auto got_part = g.down<float>(part, size_t(Q) * kParts * n * (HD + 2));
    uint32_t row = 0, bad = 0;
    for (uint32_t i = 0; i < 2; ++i)
      for (uint32_t k = 0; k < reqs[i].rows; ++k, ++row)
        for (uint32_t h = 0; h < Q; ++h)
          for (uint32_t b = 0; b < kParts; ++b) {
            const float* x = &part_want[i][((size_t(h) * kParts + b) * reqs[i].rows + k) * (HD + 2)];
            const float* y = &got_part[((size_t(h) * kParts + b) * n + row) * (HD + 2)];
            if (std::memcmp(x, y, (HD + 2) * 4) != 0 && bad++ == 0)
              std::printf("%s decode attention at depth%s: row %u, head %u, block %u: the partial differs from the "
                          "one-request build's (max %a / %a, sum %a / %a)\n", card, kv8 ? " int8 cache" : "", row, h, b,
                          x[0], y[0], x[1], y[1]);
          }
    CHECK(bad == 0);
    CHECK(g.down<uint16_t>(out, size_t(n) * S::QN) == want);
    std::printf("%s decode attention at depth%s: the row build at 34,814 keys (68 / 72 waves a block, 17 page changes, "
                "the pool's last page) bitwise the one-request build, partials and outputs\n", card,
                kv8 ? " int8 cache" : "");
  }
}

// ---- the prompt pass: the prep and the bound flash forms into / over a request's pages ---------------------------
template <bool TP>
void test_prompt(Gpu& g) {
  using S = Heads<TP>;
  constexpr uint32_t Q = S::Q, KV = S::KV, KW = S::KW;
  const char* card = TP ? "tp" : "one card";
  const std::string prep(TP ? ink::kTpPrefillPrep : ink::kPrefillPrep);
  constexpr uint32_t pos = 2000, C = 200, depth = pos + C;   // the chunk crosses page 0 -> 1
  constexpr uint32_t slot = 1;
  std::vector<float> qs(S::QN), rs(Q * REL), kt(4 * D::kv_n), vt(4 * D::kv_n), table(REL * 1024), sinks(C * 64);
  fill(qs, 1, .25f); fill(rs, 2, .25f); fill(kt, 3, .1f); fill(vt, 4, .1f); fill(table, 5, .25f); fill(sinks, 6, 1.f);
  for (auto& x : qs) x += 1.f;
  for (auto& x : rs) x += 1.f;
  for (auto& x : sinks) x += 2.f;
  const PrepIn in = prep_in<TP>(C, 77);
  std::vector<float> hk(3 * KW), hv(3 * KW), gate(C * S::QN);
  fill(hk, 8, 1.f); fill(hv, 9, 1.f); fill(gate, 10, 1.f);
  auto qsd = g.up(qs), rsd = g.up(rs), ktd = g.up(kt), vtd = g.up(vt), td = g.up(table), sd = g.up(sinks);
  auto gd = g.up(gate), khd = g.up(hk), vhd = g.up(hv), kd = g.up(in.k), vd = g.up(in.v), kpd = g.up(in.kd),
       vpd = g.up(in.vd);
  const float eps = 1e-6f, clip = 22.6274f, r_clip = 8.f, alpha = .1f;
  const uint32_t floor = 8192;
  for (const bool kv8 : {false, true}) {
    const std::string kv = kv8 ? "_KV8" : "";
    const size_t row_bytes = kv8 ? KW : KW * 2;
    // the earlier keys [0, pos) of the request, contiguous
    std::vector<uint8_t> base(size_t(kCapPages) * kPage * row_bytes), base_s(size_t(kCapPages) * kPage * KV * 2);
    if (kv8) {
      fill_codes(base, 21);
      auto* h = reinterpret_cast<uint16_t*>(base_s.data());
      for (size_t j = 0; j < base_s.size() / 2; ++j) h[j] = uint16_t(0x2000 + (j * 37) % 512);
    } else {
      std::vector<uint16_t> k(base.size() / 2);
      fill(k, 21, 1.f);
      std::memcpy(base.data(), k.data(), base.size());
    }
    std::vector<std::string> flashes{"_PAIR"};
    if (kv8) flashes = {"_KV8_PAIR", "_KV8_I8S_PAIR"};
    // run: the prep then every flash form; returns the caches and each form's output
    const auto pass = [&](bool paged, const std::vector<uint32_t>& tab) {
      std::vector<uint8_t> ck(paged ? size_t(kPoolPages) * kPage * row_bytes : base.size()), cs(ck.size() / row_bytes * KV * 2);
      if (paged) {
        scatter(ck, base, tab, slot, pos, row_bytes);
        scatter(cs, base_s, tab, slot, pos, KV * 2);
      } else {
        std::copy_n(base.begin(), size_t(pos) * row_bytes, ck.begin());
        std::copy_n(base_s.begin(), size_t(pos) * KV * 2, cs.begin());
      }
      auto kc = g.up(ck), vc = g.up(ck), ks = g.up(cs), vs = g.up(cs);
      auto pages = g.up(std::vector<uint32_t>(tab.begin() + slot * kCapPages, tab.end()));
      auto qd = g.up(in.q), rd = g.up(in.rel);
      const std::string pv = prep + kv + (paged ? "_PAGED" : "");
      if (kv8 && paged)
        g.run(pv, "ink_qkv_prep", ink::kPrefillPrepGroup, Q + 2 * KV, C, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(), vd.ptr(),
              khd.ptr(), vhd.ptr(), ktd.ptr(), vtd.ptr(), kpd.ptr(), vpd.ptr(), kc.ptr(), vc.ptr(), ks.ptr(), vs.ptr(),
              pos, 0u, eps, clip, r_clip, floor, alpha, pages.ptr());
      else if (kv8)
        g.run(pv, "ink_qkv_prep", ink::kPrefillPrepGroup, Q + 2 * KV, C, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(), vd.ptr(),
              khd.ptr(), vhd.ptr(), ktd.ptr(), vtd.ptr(), kpd.ptr(), vpd.ptr(), kc.ptr(), vc.ptr(), ks.ptr(), vs.ptr(),
              pos, 0u, eps, clip, r_clip, floor, alpha);
      else if (paged)
        g.run(pv, "ink_qkv_prep", ink::kPrefillPrepGroup, Q + 2 * KV, C, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(), vd.ptr(),
              khd.ptr(), vhd.ptr(), ktd.ptr(), vtd.ptr(), kpd.ptr(), vpd.ptr(), kc.ptr(), vc.ptr(), pos, 0u, eps, clip,
              r_clip, floor, alpha, pages.ptr());
      else
        g.run(pv, "ink_qkv_prep", ink::kPrefillPrepGroup, Q + 2 * KV, C, 1, qd.ptr(), rd.ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(), vd.ptr(),
              khd.ptr(), vhd.ptr(), ktd.ptr(), vtd.ptr(), kpd.ptr(), vpd.ptr(), kc.ptr(), vc.ptr(), pos, 0u, eps, clip,
              r_clip, floor, alpha);
      std::vector<std::vector<uint8_t>> outs;
      std::vector<uint8_t> written = g.down<uint8_t>(kc, ck.size()), written_s = g.down<uint8_t>(ks, cs.size());
      std::vector<uint8_t> rows_k, rows_s;   // the chunk's written rows, in position order
      for (uint32_t p = pos; p < depth; ++p) {
        const size_t r = paged ? pool_row(tab, slot, p) : p;
        rows_k.insert(rows_k.end(), written.begin() + r * row_bytes, written.begin() + (r + 1) * row_bytes);
        rows_s.insert(rows_s.end(), written_s.begin() + r * KV * 2, written_s.begin() + (r + 1) * KV * 2);
      }
      outs.push_back(rows_k);
      if (kv8) outs.push_back(rows_s);
      for (const auto& f : flashes) {
        const std::string fv = (TP ? ink::tp_prefill_attn(false) : ink::prefill_attn(false)) + f + (paged ? "_PAGED" : "");
        auto out = g.up(std::vector<uint16_t>(size_t(C) * S::QN));
        // the prep rewrote q (and KV8: rotated it): the flash reads it
        const void* pg = paged ? pages.ptr() : nullptr;
        if (kv8)
          paged ? g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, (C + 15) / 16, KV, 1, qd.ptr(), kc.ptr(),
                        vc.ptr(), ks.ptr(), vs.ptr(), out.ptr(), pos, C, rd.ptr(), td.ptr(), sd.ptr(), gd.ptr(), pg)
                : g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, (C + 15) / 16, KV, 1, qd.ptr(), kc.ptr(),
                        vc.ptr(), ks.ptr(), vs.ptr(), out.ptr(), pos, C, rd.ptr(), td.ptr(), sd.ptr(), gd.ptr());
        else
          paged ? g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, (C + 15) / 16, KV, 1, qd.ptr(), kc.ptr(),
                        vc.ptr(), out.ptr(), pos, C, rd.ptr(), td.ptr(), sd.ptr(), gd.ptr(), pg)
                : g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, (C + 15) / 16, KV, 1, qd.ptr(), kc.ptr(),
                        vc.ptr(), out.ptr(), pos, C, rd.ptr(), td.ptr(), sd.ptr(), gd.ptr());
        outs.push_back(g.down<uint8_t>(out, size_t(C) * S::QN * 2));
      }
      return outs;
    };
    const auto want = pass(false, page_table(true));
    for (const bool identity : {true, false}) CHECK(pass(true, page_table(identity)) == want);
    std::printf("%s prompt prep%s and its flash forms: _PAGED bitwise the contiguous builds\n", card, kv.c_str());
    // the deep verify (the split flash on Control), 5 rows at depth 6000 crossing page 2 -> 3 (one card's heads)
    if (!TP) {
      constexpr uint32_t vpos = 6142, m = 5;
      std::vector<uint8_t> vk(base.size());
      std::vector<uint8_t> vs_(base_s.size());
      if (kv8) {
        fill_codes(vk, 31);
        auto* h = reinterpret_cast<uint16_t*>(vs_.data());
        for (size_t j = 0; j < vs_.size() / 2; ++j) h[j] = uint16_t(0x2000 + (j * 41) % 512);
      } else {
        std::vector<uint16_t> k(vk.size() / 2);
        fill(k, 31, 1.f);
        std::memcpy(vk.data(), k.data(), vk.size());
      }
      std::vector<float> vq(m * S::QN), vrel(m * Q * REL), vgate(m * S::QN);
      fill(vq, 32, .25f); fill(vrel, 33, .25f); fill(vgate, 34, 1.f);
      auto ctrl = g.control(vpos, m);
      auto qd = g.up(vq), rd = g.up(vrel), gd2 = g.up(vgate);
      const auto verify = [&](bool paged, const std::vector<uint32_t>& tab) {
        std::vector<uint8_t> ck = vk, cs = vs_;
        if (paged) {
          ck.assign(size_t(kPoolPages) * kPage * row_bytes, 0);
          cs.assign(size_t(kPoolPages) * kPage * KV * 2, 0);
          scatter(ck, vk, tab, slot, kCapPages * kPage, row_bytes);
          scatter(cs, vs_, tab, slot, kCapPages * kPage, KV * 2);
        }
        auto kc = g.up(ck), ks = g.up(cs);
        auto pages = g.up(std::vector<uint32_t>(tab.begin() + slot * kCapPages, tab.end()));
        auto out = g.up(std::vector<uint16_t>(size_t(m) * S::QN));
        auto part = g.up(std::vector<float>(size_t(kParts) * 8 * Q * (HD + 2)));
        const std::string fv = ink::prefill_attn(false) + (kv8 ? "_KV8_PAIR_VERIFY" : "_PAIR_VERIFY") + (paged ? "_PAGED" : "");
        const void* pg = pages.ptr();
        if (kv8 && paged)
          g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, 1, KV, kParts, qd.ptr(), kc.ptr(), kc.ptr(), ks.ptr(),
                ks.ptr(), out.ptr(), ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd2.ptr(), part.ptr(), pg);
        else if (kv8)
          g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, 1, KV, kParts, qd.ptr(), kc.ptr(), kc.ptr(), ks.ptr(),
                ks.ptr(), out.ptr(), ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd2.ptr(), part.ptr());
        else if (paged)
          g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, 1, KV, kParts, qd.ptr(), kc.ptr(), kc.ptr(), out.ptr(),
                ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd2.ptr(), part.ptr(), pg);
        else
          g.run(fv, "kol_pf_flash_attn", ink::kPrefillAttnGroup, 1, KV, kParts, qd.ptr(), kc.ptr(), kc.ptr(), out.ptr(),
                ctrl.ptr(), rd.ptr(), td.ptr(), sd.ptr(), gd2.ptr(), part.ptr());
        g.run(fv, "kol_pf_flash_merge", HD, Q, m, 1, part.ptr(), out.ptr(), ctrl.ptr(), kParts, sd.ptr(), gd2.ptr());
        return g.down<uint16_t>(out, size_t(m) * S::QN);
      };
      const auto vwant = verify(false, page_table(true));
      for (const bool identity : {true, false}) CHECK(verify(true, page_table(identity)) == vwant);
      std::printf("deep verify%s: _PAGED bitwise the contiguous build\n", kv.c_str());
    }
  }
}

// ---- the glue: the output convolution, the experts' finish, the histories' commit ------------------------------
void test_glue(Gpu& g, const std::vector<Req>& reqs) {
  const auto rows = row_table(reqs);
  uint32_t m = 0;
  for (const Req& r : reqs) m += r.rows;
  std::vector<float> taps(H * 4);
  fill(taps, 1, .25f);
  auto tapd = g.up(taps), rowd = g.up(rows);
  std::vector<std::vector<float>> hist(3, std::vector<float>(3 * H));
  for (uint32_t s = 0; s < 3; ++s) fill(hist[s], 10 + s, 1.f);
  std::vector<std::vector<float>> input, residual;
  for (uint32_t i = 0; i < reqs.size(); ++i) {
    input.emplace_back(reqs[i].rows * H);
    residual.emplace_back(reqs[i].rows * H);
    fill(input.back(), 20 + i, 1.f);
    fill(residual.back(), 30 + i, 1.f);
  }
  const std::string glue(ink::kGlue);
  // ink_post_conv, one card's glue and a tp card's (after each all-reduce)
  for (const std::string& pglue : {std::string(ink::kGlue), std::string(ink::kTpGlue)}) {
    std::vector<std::vector<float>> want;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      auto in = g.up(input[i]), h = g.up(hist[reqs[i].slot]), res = g.up(residual[i]);
      auto out = g.up(std::vector<float>(input[i].size()));
      g.run(pglue, "ink_post_conv", 128, H / 128, reqs[i].rows, 1, in.ptr(), h.ptr(), tapd.ptr(), res.ptr(), out.ptr(),
            nullptr);
      want.push_back(g.down<float>(out, input[i].size()));
    }
    auto in = g.up(concat(input)), h = g.up(concat(hist)), res = g.up(concat(residual));
    auto out = g.up(std::vector<float>(size_t(m) * H));
    g.run(pglue + "_ROWS", "ink_post_conv", 128, H / 128, m, 1, in.ptr(), h.ptr(), tapd.ptr(), res.ptr(), out.ptr(),
          nullptr, rowd.ptr(), 3 * H);
    CHECK(g.down<float>(out, size_t(m) * H) == concat(want));
    std::printf("ink_post_conv (%s): _ROWS bitwise each request's rows alone\n", pglue.c_str());
  }
  // o_proj with the output convolution in its epilogue (gemm_sm INK_ATTN_POST): the row step's build over the row table
  // against the one-row build row by row, each row's history its request's then its run's earlier raw outputs
  {
    constexpr uint32_t K = D::q_n;
    std::vector<uint8_t> w(size_t(K) * H);
    fill_codes(w, 40);
    std::vector<float> sc(H);
    fill(sc, 41, 1.f / 64);
    std::vector<std::vector<uint16_t>> x;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      x.emplace_back(size_t(reqs[i].rows) * K);
      fill(x.back(), 50 + i, 1.f);
    }
    auto wd = g.up(w), sd = g.up(sc);
    std::vector<std::vector<float>> want_raw, want_next;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      std::vector<float> seq(hist[reqs[i].slot]);   // the request's three rows, then its outputs a row at a time
      for (uint32_t j = 0; j < reqs[i].rows; ++j) {
        auto xd = g.up(std::vector<uint16_t>(x[i].begin() + size_t(j) * K, x[i].begin() + size_t(j + 1) * K));
        auto hd = g.up(std::vector<float>(seq.end() - 3 * H, seq.end()));
        auto res = g.up(std::vector<float>(residual[i].begin() + size_t(j) * H, residual[i].begin() + size_t(j + 1) * H));
        auto raw = g.up(std::vector<float>(H)), nx = g.up(std::vector<float>(H));
        g.run(ink::attn_post(), "gemm_sm_i8w", 256, H / 32, 1, 1, wd.ptr(), sd.ptr(), xd.ptr(), raw.ptr(), hd.ptr(),
              tapd.ptr(), res.ptr(), nx.ptr());
        const auto r = g.down<float>(raw, H), nv = g.down<float>(nx, H);
        want_raw.push_back(r);
        want_next.push_back(nv);
        seq.insert(seq.end(), r.begin(), r.end());
      }
    }
    auto xd = g.up(concat(x)), h = g.up(concat(hist)), res = g.up(concat(residual));
    auto raw = g.up(std::vector<float>(size_t(m) * H)), nx = g.up(std::vector<float>(size_t(m) * H));
    g.run(ink::attn_post_rows(m), "gemm_sm_i8w", 256, H / 32, 1, 1, wd.ptr(), sd.ptr(), xd.ptr(), raw.ptr(), h.ptr(),
          tapd.ptr(), res.ptr(), nx.ptr(), rowd.ptr(), 3 * H);
    CHECK(g.down<float>(raw, size_t(m) * H) == concat(want_raw));
    CHECK(g.down<float>(nx, size_t(m) * H) == concat(want_next));
    std::puts("attn_post: _ROWS bitwise each request's rows in the one-row build");
  }
  // kol_moe_union_finish (one card's finish a row)
  for (const auto fmt : {common::ExpertFpFormat::Nvfp4, common::ExpertFpFormat::Mxfp8}) {
    constexpr uint32_t RW = 32, RWT = 8;
    std::vector<std::vector<float>> want;
    std::vector<std::vector<uint32_t>> routes;
    std::vector<std::vector<float>> experts;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      const uint32_t n = reqs[i].rows;
      std::vector<uint32_t> route(n * RW);
      std::vector<float> w(n * D::top_k);
      fill(w, 40 + i, 1.f);
      for (uint32_t r = 0; r < n; ++r)
        for (uint32_t j = 0; j < D::top_k; ++j) route[r * RW + RWT + j] = std::bit_cast<uint32_t>(w[r * D::top_k + j]);
      std::vector<float> e(size_t(n) * D::top_k * H);
      fill(e, 50 + i, 1.f);
      routes.push_back(route);
      experts.push_back(e);
      auto rd = g.up(route), ed = g.up(e), h = g.up(hist[reqs[i].slot]), res = g.up(residual[i]);
      auto pend = g.up(std::vector<float>(size_t(n) * H));
      const std::string v = ink::moe(n, fmt);
      if (n == 1) {   // the finish a row is the M > 1 builds'; one row's run is checked through a 2-row build's grid
        auto e2 = experts.back();
        e2.resize(size_t(2) * D::top_k * H);
        auto r2 = route;
        r2.resize(2 * RW);
        auto ed2 = g.up(e2), rd2 = g.up(r2);
        auto res2v = residual[i];
        res2v.resize(2 * H);
        auto res2 = g.up(res2v);
        auto pend2 = g.up(std::vector<float>(size_t(2) * H));
        g.run(ink::moe(2, fmt), "kol_moe_union_finish", 128, H / 128, 1, 1, rd2.ptr(), ed2.ptr(), h.ptr(), tapd.ptr(),
              pend2.ptr(), res2.ptr(), nullptr);
        auto got = g.down<float>(res2, H);
        auto gp = g.down<float>(pend2, H);
        got.insert(got.end(), gp.begin(), gp.end());
        want.push_back(got);
        continue;
      }
      g.run(v, "kol_moe_union_finish", 128, H / 128, n, 1, rd.ptr(), ed.ptr(), h.ptr(), tapd.ptr(), pend.ptr(),
            res.ptr(), nullptr);
      auto got = g.down<float>(res, size_t(n) * H);
      auto gp = g.down<float>(pend, size_t(n) * H);
      got.insert(got.end(), gp.begin(), gp.end());
      want.push_back(got);
    }
    auto rd = g.up(concat(routes)), ed = g.up(concat(experts)), h = g.up(concat(hist)), res = g.up(concat(residual));
    auto pend = g.up(std::vector<float>(size_t(m) * H));
    g.run(ink::moe_rows(m, fmt), "kol_moe_union_finish", 128, H / 128, m, 1, rd.ptr(), ed.ptr(), h.ptr(),
          tapd.ptr(), pend.ptr(), res.ptr(), nullptr, rowd.ptr(), 3 * H);
    const auto res_got = g.down<float>(res, size_t(m) * H), pend_got = g.down<float>(pend, size_t(m) * H);
    uint32_t r0 = 0;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      const size_t n = reqs[i].rows * size_t(H);
      CHECK(std::equal(want[i].begin(), want[i].begin() + n, res_got.begin() + size_t(r0) * H));
      CHECK(std::equal(want[i].begin() + n, want[i].end(), pend_got.begin() + size_t(r0) * H));
      r0 += reqs[i].rows;
    }
  }
  std::puts("kol_moe_union_finish: _ROWS bitwise each request's rows alone");
  // ink_commit_conv: every run's accepted rows into its request's histories (two visits), at one card's k / v width
  // and a tp card's (its glue build)
  for (const bool tp : {false, true}) {
    const std::string cglue = std::string(tp ? ink::kTpGlue : ink::kGlue);
    const uint32_t visits = 2, kvw = tp ? D::kv_n / 2 : D::kv_n, width = 2 * (kvw + H);
    std::vector<uint32_t> accepted{2, 1, 1};   // a run's accepted rows (each at least its first)
    std::vector<std::vector<float>> hk(3, std::vector<float>(visits * 3 * kvw)), hv = hk,
        ha(3, std::vector<float>(visits * 3 * H)), hm = ha;
    for (uint32_t s = 0; s < 3; ++s) {
      fill(hk[s], 60 + s, 1.f); fill(hv[s], 70 + s, 1.f); fill(ha[s], 80 + s, 1.f); fill(hm[s], 90 + s, 1.f);
    }
    // each row's pending values: row-major [visit][section][row][width] for the step's m rows
    std::vector<float> pending(size_t(visits) * m * width);
    fill(pending, 99, 1.f);
    std::vector<std::vector<float>> want_k = hk, want_v = hv, want_a = ha, want_m = hm;
    uint32_t r0 = 0;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      const uint32_t n = reqs[i].rows, s = reqs[i].slot;
      // the run's pending rows in the one-request layout (rows = n)
      std::vector<float> own(size_t(visits) * n * width);
      for (uint32_t v = 0; v < visits; ++v)
        for (const auto& [off, w] : {std::pair<uint32_t, uint32_t>{0, kvw}, {kvw, kvw}, {2 * kvw, H}, {2 * kvw + H, H}})
          for (uint32_t r = 0; r < n; ++r)
            std::copy_n(pending.begin() + size_t(m) * (v * width + off) + size_t(r0 + r) * w, w,
                        own.begin() + size_t(n) * (v * width + off) + size_t(r) * w);
      auto pd = g.up(own), kd = g.up(hk[s]), vd = g.up(hv[s]), ad = g.up(ha[s]), md = g.up(hm[s]);
      g.run(cglue, "ink_commit_conv", 128, width / 128, visits, 1, pd.ptr(), kd.ptr(), vd.ptr(), ad.ptr(), md.ptr(), n,
            accepted[i], nullptr);
      want_k[s] = g.down<float>(kd, hk[s].size());
      want_v[s] = g.down<float>(vd, hv[s].size());
      want_a[s] = g.down<float>(ad, ha[s].size());
      want_m[s] = g.down<float>(md, hm[s].size());
      r0 += n;
    }
    auto table = rows;
    r0 = 0;
    for (uint32_t i = 0; i < reqs.size(); ++i) {
      table[r0].pad[0] = accepted[i];   // BROW_ACC on the run's first row
      r0 += reqs[i].rows;
    }
    auto ctrl = g.control(0, m);
    auto td = g.up(table), pd = g.up(pending), kd = g.up(concat(hk)), vd = g.up(concat(hv)), ad = g.up(concat(ha)),
         md = g.up(concat(hm));
    g.run(cglue + "_ROWS", "ink_commit_conv", 128, width / 128, visits, 16, pd.ptr(), kd.ptr(), vd.ptr(), ad.ptr(),
          md.ptr(), ctrl.ptr(), td.ptr(), visits * 3 * kvw, visits * 3 * H);
    CHECK(g.down<float>(kd, 3 * hk[0].size()) == concat(want_k));
    CHECK(g.down<float>(vd, 3 * hv[0].size()) == concat(want_v));
    CHECK(g.down<float>(ad, 3 * ha[0].size()) == concat(want_a));
    CHECK(g.down<float>(md, 3 * hm[0].size()) == concat(want_m));
    std::printf("ink_commit_conv (%s): _ROWS bitwise each request's commit alone\n", tp ? "tp" : "one card");
  }
}

}  // namespace

// ---- --prep-against: the prompt prep against another tree's binaries ----------------------------------------------
template <bool TP>
int prep_against(Gpu& g, const std::string& dir) {
  using S = Heads<TP>;
  constexpr uint32_t Q = S::Q, KV = S::KV, KW = S::KW, C = 4096;
  const char* card = TP ? "tp" : "one card";
  const std::string prep(TP ? ink::kTpPrefillPrep : ink::kPrefillPrep);
  std::vector<float> qs(S::QN), rs(Q * REL), kt(4 * D::kv_n), vt(4 * D::kv_n), hk(3 * KW), hv(3 * KW);
  fill(qs, 1, .25f); fill(rs, 2, .25f); fill(kt, 3, .1f); fill(vt, 4, .1f); fill(hk, 8, 1.f); fill(hv, 9, 1.f);
  for (auto& x : qs) x += 1.f;
  for (auto& x : rs) x += 1.f;
  const PrepIn in = prep_in<TP>(C, 77);
  auto qsd = g.up(qs), rsd = g.up(rs), ktd = g.up(kt), vtd = g.up(vt), khd = g.up(hk), vhd = g.up(hv), kd = g.up(in.k),
       vd = g.up(in.v), kpd = g.up(in.kd), vpd = g.up(in.vd);
  auto pages = g.up(std::vector<uint32_t>{1, 0});   // C rows in two pages, swapped
  const float eps = 1e-6f, clip = 22.6274f, r_clip = 8.f, alpha = .1f;
  const uint32_t floor = 8192;
  l0::Queue queue(g.ctx);
  l0::Fence fence(queue);
  int ran = 0;
  struct Form {
    const char* suffix;
    bool kv8, paged, window;
  };
  for (const Form f : {Form{"", false, false, false}, Form{"_KV8", true, false, false}, Form{"_PAGED", false, true, false},
                       Form{"_KV8_PAGED", true, true, false}, Form{"", false, false, true}}) {
    const std::string v = prep + f.suffix;
    if (!std::ifstream(kernels::path(v)) || !std::ifstream(dir + "/" + v + ".bin")) {
      std::printf("%s: not built here or there, skipped\n", v.c_str());
      continue;
    }
    ++ran;
    const uint32_t ring = f.window ? kRing : 0, rows = f.window ? kRing : C;
    const size_t row_bytes = f.kv8 ? KW : KW * 2;
    // an arm's outputs: q, relative (both rewritten in place), K and V rows, their scales
    std::vector<l0::Mem> o;
    for (int a = 0; a < 2; ++a) {
      o.push_back(g.up(in.q));
      o.push_back(g.up(in.rel));
      for (size_t n : {size_t(rows) * row_bytes, size_t(rows) * row_bytes, size_t(rows) * KV * 2, size_t(rows) * KV * 2})
        o.push_back(g.up(std::vector<uint8_t>(n)));
    }
    l0::Module ma(g.ctx, dir + "/" + v + ".bin"), mb(g.ctx, kernels::path(v));
    std::vector<l0::Kernel> ks;
    for (int a = 0; a < 2; ++a) {
      l0::Kernel k = (a == 0 ? ma : mb).kernel("ink_qkv_prep");
      ze_kernel_properties_t p{};
      p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      CHECK(zeKernelGetProperties(k.handle(), &p) == ZE_RESULT_SUCCESS && p.requiredGroupSizeX > 0);
      k.group_size(p.requiredGroupSizeX);   // each tree's own
      const l0::Mem* x = &o[size_t(a) * 6];
      const void* kp = f.window ? nullptr : kpd.ptr();
      const void* vp = f.window ? nullptr : vpd.ptr();
      if (f.kv8)
        args(k, x[0].ptr(), x[1].ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), ktd.ptr(), vtd.ptr(),
             kp, vp, x[2].ptr(), x[3].ptr(), x[4].ptr(), x[5].ptr(), 0u, ring, eps, clip, r_clip, floor, alpha);
      else
        args(k, x[0].ptr(), x[1].ptr(), qsd.ptr(), rsd.ptr(), kd.ptr(), vd.ptr(), khd.ptr(), vhd.ptr(), ktd.ptr(), vtd.ptr(),
             kp, vp, x[2].ptr(), x[3].ptr(), 0u, ring, eps, clip, r_clip, floor, alpha);
      if (f.paged) k.arg_ptr(f.kv8 ? 23 : 21, pages.ptr());
      ks.push_back(std::move(k));
    }
    const auto timed = [&](l0::Kernel& k, uint32_t reps) {
      l0::CmdList list = l0::CmdList::regular(g.ctx);
      for (uint32_t r = 0; r < reps; ++r) list.launch(k, Q + 2 * KV, C, 1);
      list.close();
      const auto t0 = std::chrono::steady_clock::now();
      queue.execute(list, &fence);
      fence.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    for (int a = 0; a < 2; ++a) timed(ks[size_t(a)], 1);
    size_t differ = 0;
    for (size_t i = 0; i < 6; ++i) {
      const size_t n = o[i].size();
      const auto x = g.down<uint8_t>(o[i], n), y = g.down<uint8_t>(o[6 + i], n);
      for (size_t b = 0; b < n; ++b) differ += x[b] != y[b];
    }
    CHECK(differ == 0);
    timed(ks[0], 20);
    timed(ks[1], 20);
    std::vector<double> ta, tb;
    for (int r = 0; r < 3; ++r) {
      ta.push_back(timed(ks[0], 20));
      tb.push_back(timed(ks[1], 20));
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    std::printf("%s %s%s, %u rows: %zu bytes differ; against %.1f us, this build %.1f us (%.3fx)\n", card, v.c_str(),
                f.window ? " (window ring)" : "", C, differ, ta[1], tb[1], tb[1] / ta[1]);
  }
  return ran;
}

int main(int argc, char** argv) {
  Gpu g;
  if (argc > 2 && std::string(argv[1]) == "--prep-against") {
    if (prep_against<false>(g, argv[2]) + prep_against<true>(g, argv[2]) == 0) {
      std::puts("SKIP: no prompt prep built in both trees");
      return 77;
    }
    return 0;
  }
  for (const auto* reqs : {&kReqs, &kReqs16, &kReqs12}) {   // row steps of 6, 16 and 12 rows
    test_prep<false>(g, *reqs);
    test_attention<false>(g, *reqs);
    test_prep<true>(g, *reqs);
    test_attention<true>(g, *reqs);
    test_glue(g, *reqs);
  }
  test_attention_deep<false>(g);
  test_attention_deep<true>(g);
  test_prompt<false>(g);
  test_prompt<true>(g);
  std::puts("inkling2_pool_kernels_test OK");
  return 0;
}
