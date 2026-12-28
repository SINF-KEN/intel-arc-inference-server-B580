// probe_mtp_steps - the production MTP lists' wall time per call.
//
//   probe_mtp_steps <snapshot> [depth = 4096] [calls = 32] [rounds = 3] [lm_head = bf16]
//                   [max_len = 16384] [max_m = 4] [mode = default]
//
// `mode` vattn (max_m 8, int8 head): per M = 2..8 the verify list over the 8-slot
// MtpBuffers built three times - forced to v2, by the capture's rule and forced to DPAS (runtime::CaptureOptions::
// force_attn; no environment variable) - timed as interleaved chunks -
// the in-list check of the verify-attention table and verify(8)'s attention saving; nothing else runs.
//
// `mode` wide16 (max_m 4, int8 head): the engine's built 16-row list in place (and the
// 32- and 64-row ones, where built) - Engine::verify(k) with k file ids in Control::wide_cur / deep_cur, then commit(0) or
// commit(k) (the next launch replays 1 or k + 1 rows, as in a run) - as interleaved pairs against verify(0) + commit(0), pos rewound to `depth` before every
// chunk, the pair's order alternating by round, after a warm-up; median over rounds with the range.
//
// `lm_head`: bf16 (the checkpoint's) or int8; the draft list reads it too.
//
// `max_len`: the engine's length (default 16384);
// the cost table at depth runs e.g. `... 32768 32 3 int8 65536` and `... 120000 32 3 int8 131072`. It must leave room for the drift below (depth + 1024 <= max_len).
//
// One engine with the head, `depth` ids of tests/golden/prompts/long32k.ids prefilled
// (the file repeated past its end; cwd = the source tree). Arms, timed as the engine API runs them (host writes, submit,
// fence wait - what the MTP loop pays): verify(k) + commit(0) for k = 0..3, i.e. the verify
// list at M = k + 1, and draft(k) for k = 1..3. Each round runs every arm `calls` times,
// arms in a rotated order, after a warm-up pass; the median over rounds of each arm's
// mean ms/call is printed. commit(0) advances pos by one per call, so a round moves the
// depth by 4 x calls positions (0.8% of 4096 at the defaults) - the same drift for every
// arm, as the order rotates.
//
// `max_m` (DFlash's verify cost): 4 is everything above,
// unchanged. 5..8 adds verify arms at M = 5..max_m - Qwen3.8 with the int8 head only, a
// build with B70_VERIFY_M8 (the default). The engine's own verify lists stay M = 1..4 over
// its 4 GDN slots; the M = 5..8 lists are runtime::build_verify over a SECOND, probe-owned
// MtpBuffers with 8 slots (+7 gdn_state copies, 1.06 GB on Qwen3.8), driven exactly as
// Engine::verify(k) + commit(0) drive theirs: the head's control (that buffer's hctl) at
// pos - 1 with the M ids, submit, fence, then the commit's 10 KB hidden copy and pos + 1.
// gdn_live stays 0 throughout (commit(0) never moves it), so every list reads and writes
// slot 0 as its row 0 - the same state as the engine's. Draft rows are ids of the file
// past `depth` (the cost does not depend on them). In this mode pos is REWOUND to `depth`
// before every arm's calls, so every arm runs at depth .. depth + calls (the default mode's
// drift would move 4k by two thirds over the larger arm set), and a second table times
// INTERLEAVED PAIRS - verify M = 1 then verify M, the pair's order alternating by round,
// after the warm-up - and prints the median over rounds of each pair's ratio (sequential
// arms mis-state ratios by up to 35% when the clock moves between them).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/queue.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "runtime/buffers.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/engine.h"

namespace {
std::vector<uint32_t> read_ids(const std::string& p) {
  std::vector<uint32_t> v;
  FILE* f = std::fopen(p.c_str(), "r");
  if (!f) return v;
  unsigned x;
  while (std::fscanf(f, "%u", &x) == 1) v.push_back(x);
  std::fclose(f);
  return v;
}
double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: %s <snapshot> [depth] [calls] [rounds] [bf16|int8]"
                 " [max_len] [max_m 4..8] [default|vattn|wide16]\n",
                 argv[0]);
    return 2;
  }
  const uint32_t depth = argc > 2 ? std::stoul(argv[2]) : 4096;
  const uint32_t calls = argc > 3 ? std::stoul(argv[3]) : 32;
  const uint32_t rounds = argc > 4 ? std::stoul(argv[4]) : 3;
  const uint32_t max_len = argc > 6 ? std::stoul(argv[6]) : 16384;
  const uint32_t max_m = argc > 7 ? std::stoul(argv[7]) : 4;
  if (max_m < 4 || max_m > runtime::MtpDims::kMaxSlots) {
    std::fprintf(stderr, "max_m %u is outside [4, %u]\n", max_m, runtime::MtpDims::kMaxSlots);
    return 2;
  }
  const bool wide = max_m > 4;   // the M = 5..8 arms
  // an 8th positional `mode` - default | vattn.
  const std::string mode = argc > 8 ? argv[8] : "default";
  if (mode != "default" && mode != "vattn" && mode != "wide16" && mode != "wideprof") {
    std::fprintf(stderr, "mode %s: default, vattn, wide16 or wideprof\n", mode.c_str());
    return 2;
  }
  const bool vattn = mode == "vattn";
  if (vattn && max_m != 8) {
    std::fprintf(stderr, "vattn needs max_m 8 (the verify lists at M = 2..8 over the 8-slot buffers)\n");
    return 2;
  }
  std::vector<uint32_t> ids = read_ids("tests/golden/prompts/long32k.ids");
  if (ids.empty()) return 2;
  const std::vector<uint32_t> file = ids;
  while (ids.size() < depth) ids.insert(ids.end(), file.begin(), file.end());
  ids.resize(depth);
  if (size_t(depth) + 1024 > max_len) {
    std::fprintf(stderr, "depth %u leaves no room for the arms at max_len %u\n", depth, max_len);
    return 2;
  }
  l0::Context ctx(0);
  loader::LmHeadForm lm_head = loader::LmHeadForm::Checkpoint;
  if (argc > 5 && !loader::parse_lm_head_form(argv[5], lm_head)) return 2;
  if (wide && lm_head != loader::LmHeadForm::Int8) {
    std::fprintf(stderr, "max_m %u: the verify lists at M = 5..8 are built for the int8 head only"
                         " (B70_VERIFY_M8, src/kernels/CMakeLists.txt) - pass int8\n", max_m);
    return 2;
  }
  std::printf("lm_head: %s\n", loader::lm_head_form_name(lm_head));
  if (max_len != 16384) std::printf("max_len: %u\n", max_len);
  runtime::Engine e(ctx, loader::load(ctx, argv[1], max_len, /*mtp=*/true, lm_head), max_len);
  e.prefill(ids);
  using Clock = std::chrono::steady_clock;

  // the M = 5..max_m verify lists over a probe-owned 8-slot MtpBuffers.
  std::unique_ptr<runtime::MtpBuffers> mtp8;
  std::vector<runtime::CapturedStep> wide_lists;   // [M - 5]
  std::unique_ptr<l0::Queue> wq;
  std::unique_ptr<l0::Fence> wfence;
  std::unique_ptr<l0::CmdList> wimm;
  runtime::Control* ctl = e.buffers().control.as<runtime::Control>();
  if (wide) {
    mtp8 = std::make_unique<runtime::MtpBuffers>(ctx, max_len, *e.model().desc,
                                                 e.kv_cache(), runtime::MtpDims::kMaxSlots);
    for (uint32_t M = 5; M <= max_m; ++M)
      wide_lists.push_back(runtime::build_verify(ctx, e.model(), e.buffers(), *mtp8, M));
    wq = std::make_unique<l0::Queue>(ctx);
    wfence = std::make_unique<l0::Fence>(*wq);
    wimm = std::make_unique<l0::CmdList>(l0::CmdList::immediate(ctx));
    std::printf("verify M = 5..%u: probe-owned MtpBuffers, %u GDN slots, %.2f GB; %zu launches"
                " per list (engine's M = 1..4: %zu)\n",
                max_m, mtp8->slots, mtp8->bytes() / 1e9, wide_lists.front().kernel_count,
                e.verify_step(1).kernel_count);
    if (ctl->gdn_live != 0) {
      std::fprintf(stderr, "gdn_live is %u after the prefill, not 0\n", ctl->gdn_live);
      return 1;
    }
  }
  const size_t hid = size_t(e.model().desc->hidden) * 2;
  // One M >= 5 verify + commit(0): Engine::verify(k) + commit(0, verify_ids()[0]) on the
  // probe's lists (engine.cc), the head's control in mtp8's hctl.
  auto wide_call = [&](uint32_t M) {
    runtime::Control* h = mtp8->hctl.as<runtime::Control>();
    const uint32_t pos = ctl->pos;
    for (uint32_t r = 1; r < M; ++r) ctl->cur_token[r] = file[(depth + r) % file.size()];
    ctl->n_active = M;
    h->pos = pos - 1;
    h->n_active = M;
    for (uint32_t r = 0; r < M; ++r) h->cur_token[r] = ctl->cur_token[r];
    wq->execute(wide_lists[M - 5].list, wfence.get());
    wfence->wait();
    wimm->copy(mtp8->hh.ptr(), mtp8->hh.as<uint8_t>() + hid, hid);
    ctl->pos = pos + 1;
    ctl->n_active = 1;
    ctl->cur_token[0] = ctl->out_token[0];
  };

  if (vattn) {
    // per M = 2..8 the verify list built three times over the probe's 8-slot MtpBuffers -
    // force_attn V2, Auto (the rule) and Dpas (runtime::CaptureOptions, given to each build_verify). Pos rewound
    // to `depth` before each chunk; interleaved pairs (v2, rule) and (v2, dpas), the pair's order alternating by
    // round, after a warm-up; median over rounds with the range.
    struct VL {
      uint32_t M;
      runtime::CapturedStep v2, rule, dpas;
    };
    std::vector<VL> vl;
    for (uint32_t M = 2; M <= 8; ++M) {
      const runtime::CaptureOptions fv2 = runtime::attn_forced(runtime::VerifyAttnForce::V2),
                                    fdpas = runtime::attn_forced(runtime::VerifyAttnForce::Dpas);
      runtime::CapturedStep a = runtime::build_verify(ctx, e.model(), e.buffers(), *mtp8, M, nullptr, fv2);
      // The rule's list at this depth: what Engine::verify submits at row 0's keys depth + 1 (the deep list - DPAS
      // forced - from the table's dpas_from on, the list captured by the rule before it).
      const model::ModelDesc& md = *e.model().desc;
      const bool deep = runtime::verify_attn_kind(M, depth + 1, e.kv_cache() == runtime::KvCache::Int8, md.fa_q_heads,
                                                  md.fa_kv_heads) == runtime::VerifyAttn::Dpas;
      runtime::CapturedStep b =
          runtime::build_verify(ctx, e.model(), e.buffers(), *mtp8, M, nullptr, deep ? fdpas : runtime::CaptureOptions{});
      runtime::CapturedStep c = runtime::build_verify(ctx, e.model(), e.buffers(), *mtp8, M, nullptr, fdpas);
      vl.push_back({M, std::move(a), std::move(b), std::move(c)});
    }
    auto call = [&](runtime::CapturedStep& s, uint32_t M) {
      runtime::Control* h = mtp8->hctl.as<runtime::Control>();
      const uint32_t pos = ctl->pos;
      for (uint32_t r = 1; r < M; ++r) ctl->cur_token[r] = file[(depth + r) % file.size()];
      ctl->n_active = M;
      h->pos = pos - 1;
      h->n_active = M;
      for (uint32_t r = 0; r < M; ++r) h->cur_token[r] = ctl->cur_token[r];
      wq->execute(s.list, wfence.get());
      wfence->wait();
      wimm->copy(mtp8->hh.ptr(), mtp8->hh.as<uint8_t>() + hid, hid);
      ctl->pos = pos + 1;
      ctl->n_active = 1;
      ctl->cur_token[0] = ctl->out_token[0];
    };
    auto chunk = [&](runtime::CapturedStep& s, uint32_t M, uint32_t n) {
      ctl->pos = depth;
      const auto t0 = Clock::now();
      for (uint32_t i = 0; i < n; ++i) call(s, M);
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / n;
    };
    std::printf("vattn: depth %u (rewound before every chunk), %u calls x %u rounds; verify lists v2 / rule / dpas\n",
                depth, calls, rounds);
    std::printf("| M | v2 ms | rule ms | dpas ms | v2 / rule [range] | v2 / dpas [range] |\n|---|---|---|---|---|---|\n");
    for (VL& x : vl) {
      chunk(x.v2, x.M, 4);
      chunk(x.rule, x.M, 4);
      chunk(x.dpas, x.M, 4);
      std::vector<double> t2, tr, td, rr, rd;
      for (uint32_t r = 0; r < rounds; ++r) {
        double a, b, c;
        if (r % 2 == 0) {
          a = chunk(x.v2, x.M, calls);
          b = chunk(x.rule, x.M, calls);
          c = chunk(x.dpas, x.M, calls);
        } else {
          c = chunk(x.dpas, x.M, calls);
          b = chunk(x.rule, x.M, calls);
          a = chunk(x.v2, x.M, calls);
        }
        t2.push_back(a);
        tr.push_back(b);
        td.push_back(c);
        rr.push_back(a / b);
        rd.push_back(a / c);
      }
      std::vector<double> sr = rr, sd = rd;
      std::sort(sr.begin(), sr.end());
      std::sort(sd.begin(), sd.end());
      std::printf("| %u | %.3f | %.3f | %.3f | %.4f [%.4f-%.4f] | %.4f [%.4f-%.4f] |\n", x.M, median_of(t2),
                  median_of(tr), median_of(td), median_of(rr), sr.front(), sr.back(), median_of(rd), sd.front(),
                  sd.back());
      std::printf("VATTN depth=%u M=%u v2=%.3f rule=%.3f dpas=%.3f r_rule=%.4f r_rule_lo=%.4f r_dpas=%.4f "
                  "r_dpas_lo=%.4f\n",
                  depth, x.M, median_of(t2), median_of(tr), median_of(td), median_of(rr), sr.front(), median_of(rd),
                  sd.front());
      std::fflush(stdout);
    }
    return 0;
  }

  if (mode == "wide16") {
    // the built 16-row list (and the 32- / 64-row ones where built) against the plain step,
    // interleaved pairs; commit(0) and the full commit (the next launch replays every row).
    if (!e.wide_built()) {
      std::fprintf(stderr, "wide16: the engine built no 16-row list (int8 head, bf16 KV, one slot)\n");
      return 1;
    }
    auto chunk = [&](uint32_t K, uint32_t j, uint32_t n) {   // K 0: the plain step
      ctl->pos = depth;
      const auto t0 = Clock::now();
      for (uint32_t i = 0; i < n; ++i) {
        uint32_t* cur = K == runtime::Engine::kWideK ? ctl->wide_cur : ctl->deep_cur;
        for (uint32_t r = 1; r <= K; ++r) cur[r] = file[(depth + r) % file.size()];
        e.verify(K);
        e.commit(j, e.verify_ids()[j]);
      }
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / n;
    };
    std::vector<uint32_t> ks{runtime::Engine::kWideK};
    for (const uint32_t k : {runtime::Engine::kDeepK32, runtime::Engine::kDeepK64})
      if (e.deep_built(k)) ks.push_back(k);
    chunk(0, 0, 8);
    for (uint32_t K : ks) {
      chunk(K, 0, 8);
      chunk(K, K, 8);
    }
    std::printf("wide16: depth %u (rewound before every chunk), %u calls x %u rounds, interleaved pairs\n", depth,
                calls, rounds);
    std::printf("| arm | ms | plain ms | x plain [range] |\n|---|---|---|---|\n");
    for (uint32_t K : ks)
      for (uint32_t j : {0u, K}) {
        std::vector<double> t1, tw, ratio;
        for (uint32_t r = 0; r < rounds; ++r) {
          double a, b;
          if (r % 2 == 0) {
            a = chunk(0, 0, calls);
            b = chunk(K, j, calls);
          } else {
            b = chunk(K, j, calls);
            a = chunk(0, 0, calls);
          }
          t1.push_back(a);
          tw.push_back(b);
          ratio.push_back(b / a);
        }
        std::vector<double> rs = ratio;
        std::sort(rs.begin(), rs.end());
        std::printf("| verify %u rows, commit(%u) | %.3f | %.3f | %.4f [%.4f-%.4f] |\n", K + 1, j, median_of(tw),
                    median_of(t1), median_of(ratio), rs.front(), rs.back());
        std::printf("WIDE%u depth=%u commit=%u wide=%.3f plain=%.3f ratio=%.4f lo=%.4f hi=%.4f\n", K + 1, depth, j,
                    median_of(tw), median_of(t1), median_of(ratio), rs.front(), rs.back());
        std::fflush(stdout);
      }
    return 0;
  }

  if (mode == "wideprof") {
    // the 16-, 32- and 64-row lists with per-launch events (CaptureOptions::profile at profile_m rows,
    // recaptured per width), summed by kernel family; every round runs the three widths in turn after a warm-up, pos
    // rewound to `depth`, verify(k) + commit(0); median over rounds. Instrumented lists price shares, not the step.
    if (!e.deep_built(runtime::Engine::kDeepK64)) {
      std::fprintf(stderr, "wideprof: the engine built no 64-row list\n");
      return 1;
    }
    const std::string head_layer = "L" + std::to_string(e.model().desc->layers) + " ";   // the MTP head's KV fill
    const auto family = [&](const std::string& label) {
      const auto a = label.find(' ') + 1, b = label.find(' ', a);
      const std::string entry = label.substr(a, b - a), variant = label.substr(b + 1);
      const bool top = label.rfind("-- ", 0) == 0, mtp = label.rfind(head_layer, 0) == 0;
      if (mtp && entry.rfind("gemm_sm", 0) != 0 && entry.rfind("gemv", 0) != 0) return "mtp head " + entry;
      if (entry.rfind("gemm_sm", 0) == 0 || entry.rfind("gemv", 0) == 0) {
        if (top) return std::string("head (lm_head)");
        if (variant.rfind("gemv_bf16", 0) == 0) return std::string(mtp ? "mtp head bf16 linears" : "a||b (gemv_bf16)");
        return std::string(mtp ? "mtp head linears" : "int4 linears (gemm_sm / gemm_sm_wide)");
      }
      if (entry == "gdn_step") return std::string("delta-net link ") + (variant.find("_R") != std::string::npos
                                                                            ? variant.substr(variant.find("_R") + 1) : "R0");
      if (entry.rfind("attn_verify", 0) == 0 || entry == "attn_decode_v2") return std::string("attention");
      return entry;
    };
    std::map<uint32_t, std::map<std::string, std::vector<double>>> fam;
    std::map<uint32_t, std::vector<double>> device, wall;
    const std::vector<uint32_t> ks{runtime::Engine::kWideK, runtime::Engine::kDeepK32, runtime::Engine::kDeepK64};
    for (uint32_t r = 0; r <= rounds; ++r)
      for (uint32_t K : ks) {
        runtime::ProfileEvents vp(ctx);
        runtime::CaptureOptions opt;
        opt.profile = &vp;
        opt.profile_m = K + 1;
        e.recapture_verify(opt);
        const runtime::CapturedStep& step = *e.wide_step(K);
        if (vp.events.size() != step.kernel_count) throw std::runtime_error("wideprof: the profiled list is not verify's");
        std::map<std::string, double> sums;
        double dev = 0, w = 0;
        for (uint32_t c = 0; c < 4 + calls; ++c) {
          ctl->pos = depth;
          uint32_t* cur = K == runtime::Engine::kWideK ? ctl->wide_cur : ctl->deep_cur;
          for (uint32_t i = 1; i <= K; ++i) cur[i] = file[(depth + i) % file.size()];
          for (auto& ev : vp.events) ev.reset();
          const auto t0 = Clock::now();
          e.verify(K);
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
          if (c >= 4) {
            w += ms;
            for (size_t i = 0; i < vp.events.size(); ++i) {
              const double d = vp.events[i].duration_us() / 1000.0;
              sums[family(step.labels[i])] += d;
              dev += d;
            }
          }
          e.commit(0, e.verify_ids()[0]);
        }
        e.recapture_verify({});   // release vp's events before it dies
        if (r == 0) continue;     // round 0 is the warm-up
        for (const auto& [f, ms] : sums) fam[K + 1][f].push_back(ms / calls);
        device[K + 1].push_back(dev / calls);
        wall[K + 1].push_back(w / calls);
      }
    std::printf("wideprof: depth %u, %u calls x %u rounds (+1 warm-up round), ms a verify, median over rounds\n", depth,
                calls, rounds);
    std::printf("| family | 16 rows | 32 rows | 64 rows |\n|---|---:|---:|---:|\n");
    std::map<std::string, int> names;
    for (const uint32_t w : {16u, 32u, 64u})
      for (const auto& [f, v] : fam[w]) names[f] = 1;
    for (const auto& [f, one] : names) {
      std::printf("| %s |", f.c_str());
      for (const uint32_t w : {16u, 32u, 64u}) std::printf(" %.3f |", fam[w].count(f) ? median_of(fam[w][f]) : 0.0);
      std::printf("\n");
    }
    std::printf("| kernels, summed | %.3f | %.3f | %.3f |\n", median_of(device[16]), median_of(device[32]),
                median_of(device[64]));
    std::printf("| wall (instrumented) | %.3f | %.3f | %.3f |\n", median_of(wall[16]), median_of(wall[32]),
                median_of(wall[64]));
    return 0;
  }

  struct Arm {
    std::string name;
    uint32_t k;
    bool draft;
    std::vector<double> ms;
  };
  std::vector<Arm> arms;
  for (uint32_t k = 0; k + 1 <= max_m; ++k)
    arms.push_back({"verify M=" + std::to_string(k + 1), k, false, {}});
  for (uint32_t k = 1; k <= 3; ++k) arms.push_back({"draft k=" + std::to_string(k), k, true, {}});
  auto run = [&](Arm& a, uint32_t n) {
    if (wide) ctl->pos = depth;   // mode: every arm at the same depth
    const auto t0 = Clock::now();
    for (uint32_t i = 0; i < n; ++i) {
      if (a.draft) {
        e.draft(a.k);
      } else if (a.k + 1 > 4) {
        wide_call(a.k + 1);
      } else {
        e.verify(a.k);
        e.commit(0, e.verify_ids()[0]);
      }
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / n;
  };
  for (Arm& a : arms) run(a, 8);   // warm-up
  for (uint32_t r = 0; r < rounds; ++r)
    for (size_t i = 0; i < arms.size(); ++i) {
      Arm& a = arms[(i + r) % arms.size()];
      a.ms.push_back(run(a, calls));
    }
  if (wide)
    std::printf("probe_mtp_steps: depth %u (rewound before every arm; up to +%u), %u calls x %u"
                " rounds, verify M = 1..%u\n",
                depth, calls, calls, rounds, max_m);
  else
    std::printf("probe_mtp_steps: depth %u..%u, %u calls x %u rounds\n", depth, e.pos(), calls,
                rounds);
  const double base = [&] {
    std::vector<double> v = arms[0].ms;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  }();
  for (Arm& a : arms) {
    std::vector<double> v = a.ms;
    std::sort(v.begin(), v.end());
    const double med = v[v.size() / 2];
    std::printf("| %-12s | %8.3f ms | x M=1 verify %.3f | range %.3f-%.3f |\n", a.name.c_str(), med,
                med / base, v.front(), v.back());
  }

  if (wide) {
    // Interleaved pairs: verify M = 1 and verify M back to back, the order
    // alternating by round, `calls` each; the ratio of the pair; median over rounds.
    std::printf("interleaved pairs (verify M=1 and verify M back to back, order alternating by"
                " round, %u calls each, median of %u):\n", calls, rounds);
    Arm& one = arms[0];
    for (uint32_t M = 2; M <= max_m; ++M) {
      Arm& cand = arms[M - 1];
      std::vector<double> ratio, ms1, msm;
      for (uint32_t r = 0; r < rounds; ++r) {
        double t1, tm;
        if ((r + M) % 2 == 0) {
          t1 = run(one, calls);
          tm = run(cand, calls);
        } else {
          tm = run(cand, calls);
          t1 = run(one, calls);
        }
        ratio.push_back(tm / t1);
        ms1.push_back(t1);
        msm.push_back(tm);
      }
      std::vector<double> rs = ratio;
      std::sort(rs.begin(), rs.end());
      std::printf("| pair M=%u     | %8.3f ms | x M=1 verify %.3f | range %.3f-%.3f | M=1 %.3f ms |\n",
                  M, median_of(msm), median_of(ratio), rs.front(), rs.back(), median_of(ms1));
    }
  }
  return 0;
}
