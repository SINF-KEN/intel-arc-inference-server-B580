// probe_fn_tp_moe - Qwen3.8-Flash-Next's tensor-parallel prompt pass: one card's expert GEMMs (gate||up 2560 x 640
// with the SiLU epilogue and the shared expert's rows read from x, the down 320 x 2560 into bf16 rows) on REAL routes
// (qwen4exp_prefill_test dump-routes:<file>), at chunks of C rows. Random int4 weights (two copies, alternated by
// layer-chunk, so no launch finds the last one's weights in L2) and random bf16 rows; the routes - so the tiles, the
// expert row counts and the work items - are the dump's.
//
//   prod      the production binaries (kernels::qwen4exp::tp_pf_moe_gu_variant / tp_pf_moe_dn_variant, direct)
//   <tag>     pf_moe_q4gemm.cl built with other register / work-group defines (tools/probe/CMakeLists.txt PFT_ARMS),
//             work items of its own rows (MI) built on the host from the dump's tiles as pf_moe_sort_mw builds them
//
// Gate before any time: every arm's h and y equal prod's over every used row as raw 32-bit words. An arm that
// differs is reported and not timed. Timing: each sample is one arm's walk (gate||up or down) over every layer-chunk
// between two global timestamps, after a warm-up of every arm; `rounds` rounds with the arms in a rotating order.
// Medians, divided by the layer-chunks: ms a layer and chunk; TFLOP/s counts the routed pairs and the shared expert's C.
//
//   probe_fn_tp_moe --routes <file> [--C 4096,8192] [--rounds 7] [--check 2] [--arms prod,<tag>,...]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace {

using runtime::prefill::arg_val;
using runtime::prefill::PtrArg;
constexpr uint32_t E = 512, TK = 10, H = 2560, I = 320, NG = 2 * I, kTm = 32, kNone = 0xFFFFFFFFu, kTileU32 = 136;
constexpr size_t kGuU32 = size_t(NG / 16) * (H / 64) * kTileU32, kDnU32 = size_t(H / 16) * (I / 64) * kTileU32;

// One arm: its binaries' tag (pft_<tag>_GU / pft_<tag>_DN; "prod" the production ones), rows a work item, columns a
// work-group of each GEMM. The list matches tools/probe/CMakeLists.txt's PFT_ARMS.
struct Arm {
  const char* tag;
  uint32_t mi, gu_cols, dn_cols;
};
const Arm kArms[] = {
    {"prod", 64, 128, 256},
    // the work-group's columns
    {"w2", 64, 64, 128}, {"w5", 64, 160, 320}, {"w10", 64, 320, 512},
};

uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
uint16_t f32_to_f16(float f) {   // positive normal values only (the scales)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const int e = int((u >> 23) & 0xFF) - 127 + 15;
  return uint16_t((e << 10) | ((u >> 13) & 0x3FF));
}
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
  return v;
}
void upload(l0::Context& ctx, void* dst, const void* src, size_t bytes) {
  l0::CmdList c = l0::CmdList::immediate(ctx);
  c.copy(dst, src, bytes);
}
void download(l0::Context& ctx, void* dst, const void* src, size_t bytes) {
  constexpr size_t kChunk = 64ul << 20;
  for (size_t off = 0; off < bytes; off += kChunk) {
    l0::CmdList c = l0::CmdList::immediate(ctx);
    c.copy(static_cast<char*>(dst) + off, static_cast<const char*>(src) + off, std::min(kChunk, bytes - off));
  }
}

struct Routes {
  uint32_t layers = 0, n = 0;
  std::vector<uint32_t> rows;   // [layers][n][32]
};
Routes read_routes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  uint32_t h[4];
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(h), sizeof h);
  if (!f || std::memcmp(magic, "B70ROUTE", 8) != 0 || h[0] != 1 || h[3] != 32)
    throw std::runtime_error(path + ": not a version-1 route dump");
  Routes r;
  r.layers = h[1];
  r.n = h[2];
  r.rows.resize(size_t(r.layers) * r.n * 32);
  f.read(reinterpret_cast<char*>(r.rows.data()), std::streamsize(r.rows.size() * 4));
  if (!f) throw std::runtime_error(path + ": short read");
  return r;
}

uint32_t tmax_of(uint32_t C) { return (C * TK + E * (kTm - 1)) / kTm + (C + kTm - 1) / kTm; }
uint32_t items_bound(uint32_t C, uint32_t mi) { return (C * TK + E * (mi - 1)) / mi + (C + mi - 1) / mi; }
// pf_moe_sort_mw's work items at `mi` rows: each block's tiles taken mi rows at a time, NONE to the bound.
std::vector<uint32_t> make_items(const std::vector<uint32_t>& tiles, uint32_t ntiles, uint32_t mi, uint32_t bound) {
  std::vector<uint32_t> it;
  for (uint32_t t = 0; t < ntiles;) {
    const uint32_t e = tiles[2 * t], r0 = tiles[2 * t + 1];
    uint32_t n = 1;
    while (t + n < ntiles && n * kTm < mi && tiles[2 * (t + n)] == e) ++n;
    it.insert(it.end(), {e, r0, n * kTm, 0});
    t += n;
  }
  if (it.size() / 4 > bound) throw std::runtime_error("work items exceed their bound");
  while (it.size() / 4 < bound) it.insert(it.end(), {kNone, 0, 0, 0});
  return it;
}

struct LayerChunk {
  std::vector<uint32_t> hdr, tiles;
  l0::Mem* hdr_d = nullptr;
  std::map<uint32_t, l0::Mem*> items;   // mi -> device items
  double gu_flop = 0, dn_flop = 0;
};

int run(const Routes& rt, uint32_t C, int rounds, uint32_t check_lc, const std::vector<std::string>& want) {
  l0::Context ctx(0);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  const uint32_t T = tmax_of(C), rows = T * kTm;
  if (rt.n % C) throw std::runtime_error("the dump's tokens are not whole chunks of C");
  const uint32_t nlc = rt.layers * (rt.n / C);
  std::printf("# probe_fn_tp_moe: tp card gate||up %u x %u, down %u x %u, C %u, %u layer-chunks, tmax %u, device %s\n",
              H, NG, I, H, C, nlc, T, ctx.name().c_str());

  std::mt19937 rng(11);
  auto fill_blocks = [&](std::vector<uint32_t>& w) {
    std::uniform_real_distribution<float> u(0.005f, 0.02f);
    for (size_t t = 0; t < w.size() / kTileU32; ++t) {
      for (uint32_t j = 0; j < 128; ++j) w[t * kTileU32 + j] = rng();
      for (uint32_t j = 0; j < 8; ++j)
        w[t * kTileU32 + 128 + j] = uint32_t(f32_to_f16(u(rng))) | (uint32_t(f32_to_f16(u(rng))) << 16);
    }
  };
  std::vector<std::unique_ptr<l0::Mem>> dgu, ddn, dsgu, dsdn;
  for (int c = 0; c < 2; ++c) {
    std::vector<uint32_t> wgu(kGuU32 * E), wdn(kDnU32 * E), sgu(kGuU32), sdn(kDnU32);
    fill_blocks(wgu), fill_blocks(wdn), fill_blocks(sgu), fill_blocks(sdn);
    auto put = [&](std::vector<std::unique_ptr<l0::Mem>>& v, const std::vector<uint32_t>& w) {
      v.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, w.size() * 4));
      upload(ctx, v.back()->ptr(), w.data(), w.size() * 4);
    };
    put(dgu, wgu), put(ddn, wdn), put(dsgu, sgu), put(dsdn, sdn);
  }
  auto rand_bf16 = [&](size_t n) {
    std::vector<uint16_t> v(n);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint16_t& x : v) x = f32_to_bf16(nd(rng));
    return v;
  };
  l0::Mem dx(ctx, l0::MemKind::Device, size_t(C) * H * 2), A(ctx, l0::MemKind::Device, size_t(rows) * H * 2),
      h_c(ctx, l0::MemKind::Device, size_t(rows) * I * 2), h_f(ctx, l0::MemKind::Device, size_t(rows) * I * 2),
      y_f(ctx, l0::MemKind::Device, size_t(rows) * H * 2);
  {
    const auto x = rand_bf16(size_t(C) * H), a = rand_bf16(size_t(rows) * H), h = rand_bf16(size_t(rows) * I);
    upload(ctx, dx.ptr(), x.data(), x.size() * 2);
    upload(ctx, A.ptr(), a.data(), a.size() * 2);
    upload(ctx, h_c.ptr(), h.data(), h.size() * 2);
  }
  l0::Mem droute(ctx, l0::MemKind::Device, rt.rows.size() * 4);
  upload(ctx, droute.ptr(), rt.rows.data(), rt.rows.size() * 4);
  const uint32_t hw = kernels::pf_moe::hdr_words(E), ib64 = items_bound(C, kernels::pf_moe::kItemM);
  l0::Mem hdr(ctx, l0::MemKind::Device, hw * 4), tiles(ctx, l0::MemKind::Device, size_t(T) * 8),
      row_tok(ctx, l0::MemKind::Device, size_t(rows) * 4), pair_row(ctx, l0::MemKind::Device, size_t(C) * TK * 4),
      cnt(ctx, l0::MemKind::Device, size_t((C + 63) / 64) * E * 4), ditems(ctx, l0::MemKind::Device, size_t(ib64) * 16);
  l0::Mem ts(ctx, l0::MemKind::Host, 64);
  uint64_t* stamp = ts.as<uint64_t>();

  // ---- the arms this build has ----
  struct Built {
    Arm a;
    l0::Kernel *gu, *dn;
  };
  std::vector<Built> arms;
  for (const Arm& a : kArms) {
    const std::string t = a.tag;
    if (!want.empty() && std::find(want.begin(), want.end(), t) == want.end() && t != "prod") continue;
    try {
      if (t == "prod")
        arms.push_back({a, &kc(kernels::qwen4exp::tp_pf_moe_gu_variant(false), "pf_moe_q4gemm"),
                        &kc(kernels::qwen4exp::tp_pf_moe_dn_variant(false), "pf_moe_q4gemm")});
      else
        arms.push_back({a, &kc("pft_" + t + "_GU", "pf_moe_q4gemm"), &kc("pft_" + t + "_DN", "pf_moe_q4gemm")});
    } catch (const std::exception& e) {
      std::printf("# %s: not built (%s), skipped\n", a.tag, e.what());
    }
  }
  if (arms.empty() || std::string(arms[0].a.tag) != "prod") throw std::runtime_error("the production binaries are missing");
  std::map<uint32_t, uint32_t> bound;
  for (const Built& b : arms) bound[b.a.mi] = items_bound(C, b.a.mi);

  const std::string sv = kernels::pf_moe_sort_mw_variant(E, TK);
  l0::Kernel& k_hist = kc(sv, "pf_moe_hist");
  l0::Kernel& k_scan = kc(sv, "pf_moe_scan");
  l0::Kernel& k_scat = kc(sv, "pf_moe_scatter");
  const uint32_t nblk = (C + 63) / 64;
  std::vector<LayerChunk> lcs(nlc);
  std::vector<std::unique_ptr<l0::Mem>> keep;
  for (uint32_t lc = 0; lc < nlc; ++lc) {
    const uint32_t layer = lc / (rt.n / C), c0 = (lc % (rt.n / C)) * C;
    const uint32_t* route = droute.as<uint32_t>() + (size_t(layer) * rt.n + c0) * 32;
    cx.launch(k_hist, nblk, 1, 1, {PtrArg(route), PtrArg(cnt.ptr()), arg_val(C)});
    cx.launch(k_scan, 1, 1, 1, {PtrArg(cnt.ptr()), PtrArg(hdr.ptr()), PtrArg(tiles.ptr()), PtrArg(row_tok.ptr()),
                                PtrArg(ditems.ptr()), arg_val(C), arg_val(T), arg_val(ib64)});
    cx.launch(k_scat, nblk, 1, 1, {PtrArg(route), PtrArg(cnt.ptr()), PtrArg(row_tok.ptr()), PtrArg(pair_row.ptr()),
                                   arg_val(C)});
    cx.wait();
    LayerChunk& L = lcs[lc];
    L.hdr.resize(hw);
    L.tiles.resize(size_t(T) * 2);
    download(ctx, L.hdr.data(), hdr.ptr(), hw * 4);
    download(ctx, L.tiles.data(), tiles.ptr(), L.tiles.size() * 4);
    std::vector<uint32_t> its(size_t(ib64) * 4);
    download(ctx, its.data(), ditems.ptr(), its.size() * 4);
    if (its != make_items(L.tiles, L.hdr[0], kernels::pf_moe::kItemM, ib64))
      throw std::runtime_error("layer-chunk " + std::to_string(lc) + ": the host's items are not the sort's");
    keep.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, hw * 4));
    upload(ctx, keep.back()->ptr(), L.hdr.data(), hw * 4);
    L.hdr_d = keep.back().get();
    for (const auto& [mi, bd] : bound) {
      const std::vector<uint32_t> it = make_items(L.tiles, L.hdr[0], mi, bd);
      keep.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, it.size() * 4));
      upload(ctx, keep.back()->ptr(), it.data(), it.size() * 4);
      L.items[mi] = keep.back().get();
    }
    for (uint32_t e = 0; e < E; ++e) L.gu_flop += 2.0 * L.hdr[4 + e] * H * NG, L.dn_flop += 2.0 * L.hdr[4 + e] * I * H;
    L.gu_flop += 2.0 * C * H * NG;
    L.dn_flop += 2.0 * C * I * H;
  }
  {   // the expert rows a chunk: mean and spread over the layer-chunks
    double sum = 0, n = 0;
    uint32_t mx = 0;
    for (const LayerChunk& L : lcs)
      for (uint32_t e = 0; e < E; ++e) sum += L.hdr[4 + e], n += L.hdr[4 + e] > 0, mx = std::max(mx, L.hdr[4 + e]);
    std::printf("# routed rows an expert with rows: mean %.1f, max %u; experts with rows %.1f of %u a layer-chunk\n",
                sum / n, mx, n / nlc, E);
  }

  const uint16_t* sig = kc.silu_table(cx);   // every arm's SiLU table (SILU_SIG)
  auto gu = [&](const Built& b, const LayerChunk& L, int copy, const void* a, void* hout) {
    cx.launch(*b.gu, NG / b.a.gu_cols, bound[b.a.mi], 1,
              {PtrArg(L.items.at(b.a.mi)->ptr()), PtrArg(a), PtrArg(dgu[copy]->ptr()), PtrArg(dsgu[copy]->ptr()),
               PtrArg(hout), PtrArg(dx.ptr()), PtrArg(L.hdr_d->ptr()), PtrArg(sig)});
  };
  auto dn = [&](const Built& b, const LayerChunk& L, int copy, const void* hin, void* yout) {
    cx.launch(*b.dn, H / b.a.dn_cols, bound[b.a.mi], 1,
              {PtrArg(L.items.at(b.a.mi)->ptr()), PtrArg(hin), PtrArg(ddn[copy]->ptr()), PtrArg(dsdn[copy]->ptr()),
               PtrArg(yout)});
  };

  // ---- the gate: every arm against prod, bitwise, on the first check_lc layer-chunks ----
  std::set<std::string> failed;
  for (uint32_t lc = 0; lc < std::min(check_lc, nlc); ++lc) {
    const LayerChunk& L = lcs[lc];
    const int copy = int(lc % 2);
    const uint32_t used = L.hdr[2];
    std::vector<uint32_t> h0(size_t(used) * I / 2), y0(size_t(used) * H / 2), h1(h0.size()), y1(y0.size());
    for (size_t i = 0; i < arms.size(); ++i) {
      const Built& b = arms[i];
      std::vector<uint8_t> poison(y0.size() * 4, 0xA5);
      upload(ctx, h_f.ptr(), poison.data(), h0.size() * 4);
      upload(ctx, y_f.ptr(), poison.data(), y0.size() * 4);
      gu(b, L, copy, A.ptr(), h_f.ptr());
      dn(b, L, copy, h_c.ptr(), y_f.ptr());
      cx.wait();
      download(ctx, (i ? h1 : h0).data(), h_f.ptr(), h0.size() * 4);
      download(ctx, (i ? y1 : y0).data(), y_f.ptr(), y0.size() * 4);
      if (!i) continue;
      size_t dh = 0, dy = 0;
      for (size_t j = 0; j < h0.size(); ++j) dh += h0[j] != h1[j];
      for (size_t j = 0; j < y0.size(); ++j) dy += y0[j] != y1[j];
      std::printf("| check | lc %u | %s | h %zu of %zu words differ, y %zu of %zu |\n", lc, b.a.tag, dh, h0.size(), dy,
                  y0.size());
      if (dh || dy) failed.insert(b.a.tag);
    }
  }
  for (const std::string& f : failed) std::printf("# FAILED (not timed): %s\n", f.c_str());


  // ---- timing ----
  struct Timed {
    std::string name;
    std::function<void()> run;
    double flop;
  };
  double gu_flop = 0, dn_flop = 0;
  for (const LayerChunk& L : lcs) gu_flop += L.gu_flop, dn_flop += L.dn_flop;
  std::vector<Timed> tw;
  for (const Built& b : arms) {
    if (failed.count(b.a.tag)) continue;
    tw.push_back({std::string(b.a.tag) + ".gu", [&, b] {
      for (uint32_t lc = 0; lc < nlc; ++lc) gu(b, lcs[lc], int(lc % 2), A.ptr(), h_f.ptr());
    }, gu_flop});
    tw.push_back({std::string(b.a.tag) + ".dn", [&, b] {
      for (uint32_t lc = 0; lc < nlc; ++lc) dn(b, lcs[lc], int(lc % 2), h_c.ptr(), y_f.ptr());
    }, dn_flop});
  }
  auto timed = [&](const std::function<void()>& f) {
    cx.timestamp(stamp);
    f();
    cx.timestamp(stamp + 1);
    cx.wait();
    return cx.timestamp_ms(stamp[0], stamp[1]);
  };
  for (Timed& t : tw) t.run();   // warm-up
  cx.wait();
  std::vector<std::vector<double>> ms(tw.size());
  for (int r = 0; r < rounds; ++r)
    for (size_t j = 0; j < tw.size(); ++j) {
      const size_t i = (j + size_t(r) * 5) % tw.size();
      ms[i].push_back(timed(tw[i].run));
    }
  std::printf("\n## tp card C %u: ms a layer and chunk (median of %d interleaved rounds over %u layer-chunks)\n\n", C,
              rounds, nlc);
  std::printf("| arm | ms / layer-chunk | TFLOP/s (useful) | x prod |\n|---|---:|---:|---:|\n");
  std::map<std::string, double> per;
  for (size_t i = 0; i < tw.size(); ++i) per[tw[i].name] = median(ms[i]) / nlc;
  for (size_t i = 0; i < tw.size(); ++i) {
    const double w = per[tw[i].name];
    const std::string base = tw[i].name.substr(tw[i].name.size() - 3);   // ".gu" / ".dn"
    std::printf("| %s | %.4f | %.1f | %.3f |\n", tw[i].name.c_str(), w, tw[i].flop / nlc / (w * 1e-3) / 1e12,
                w / per["prod" + base]);
  }
  for (const Built& b : arms) {
    const std::string t = b.a.tag;
    if (!per.count(t + ".gu")) continue;
    const double tot = per[t + ".gu"] + per[t + ".dn"];
    std::printf("RESULT {\"C\":%u,\"arm\":\"%s\",\"gu_ms\":%.4f,\"dn_ms\":%.4f,\"ms\":%.4f,\"x_prod\":%.3f}\n", C,
                t.c_str(), per[t + ".gu"], per[t + ".dn"], tot, tot / (per["prod.gu"] + per["prod.dn"]));
  }
  std::fflush(stdout);
  return failed.empty() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string routes, cs = "4096,8192", arms_s = "all";
    int rounds = 7;
    uint32_t check = 2;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--routes" && i + 1 < argc) routes = argv[++i];
      else if (a == "--C" && i + 1 < argc) cs = argv[++i];
      else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
      else if (a == "--check" && i + 1 < argc) check = uint32_t(std::atoi(argv[++i]));
      else if (a == "--arms" && i + 1 < argc) arms_s = argv[++i];
      else {
        std::fprintf(stderr, "usage: probe_fn_tp_moe --routes <file> [--C 4096,8192] [--rounds 7] [--check 2] "
                             "[--arms all|<tag>,...]\n");
        return 2;
      }
    }
    if (routes.empty()) throw std::runtime_error("--routes <file> is required");
    const Routes rt = read_routes(routes);
    const std::vector<std::string> want = arms_s == "all" ? std::vector<std::string>{} : split(arms_s);
    int rc = 0;
    for (const std::string& c : split(cs)) rc |= run(rt, uint32_t(std::stoul(c)), rounds, check, want);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "probe_fn_tp_moe FAILED: %s\n", e.what());
    return 2;
  }
}
