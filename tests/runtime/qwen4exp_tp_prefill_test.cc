// Qwen3.8-Flash-Next's prefill on `--parallel tp` against one card's (GPU only; label
// checkpoint;qwen4exp;tp). One engine a process (each pins the 51.8 GB PLE table), so a comparison is two runs:
//   qwen4exp_tp_prefill_test <checkpoint> <ids> one|tp|onedump|tpdump <rows file> [layers 18] [n 4500] [bench 0]
// The prompt is <ids> cycled to n positions (4500: three chunks - all dense, straddling the dense range, a 404-row
// tail); --layers N with every expert resident, the whole model with each engine's tier as the CLI plans it.
//   one  one card's prefill (card 0); writes the last logits, the first id, the last chunk's route rows and the control (its prefill's
//       last logits' cosine against its decode fill) to <rows file>
//       An export with int3 experts runs on two cards only: `one` skips (77) and removes <rows file>, and `tp` without that file
//       leaves (3) out and holds (4) on a truncated model against the int4 export's control, kOneCardControl
//   tp  (1) the walk: each chunk's launches are 2 x prefill_device_launches at the card's shapes, the head's 2 x
//           kPrefillHeadLaunches; both cards' Controls agree after the merge
//       (2) determinism: two prefills (reset between) leave the same last logits, first id and both cards' H, bitwise;
//           those logits, the first id, the last chunk's routes and H -> <rows file>.tp
//       (3) against one card's prefill: the last logits' cosine, the first id equal or inside its two-bf16-ulp window
//           (gated); the last chunk's routes - (row, layer) pairs with its expert set, the rest split by its p10 - p11
//           gap (near-ties within kTieTol) - printed
//       (4) against tp's own decode fill (ingest, one id a replay): the last logits' cosine beside one card's own
//           prefill's against its decode fill (the control one writes) and the first id - printed; 32 greedy ids from each and
//           the row where they part (both ids' logits on each side); on l0 the whole model gates the 32 ids equal, a
//           truncated one (--layers N below the checkpoint's) the last logits within 2x the control's distance
//   onedump  one card's prefill (on any backend), then its last logits, first id, the last chunk's route rows and its last
//       QSA layer's block scores to <rows file> (no decode fill)
//   tpdump  tp's (1) and (2) and its <rows file>.tp, then stops (no one-card rows, no decode fill); n a comma list:
//       each length in one load (reset between), <rows file>-<len>.tp each
//   tpnear:<bar>  tp's (1) and (2), then the last logits' relative distance from <rows file> - onedump's at the same
//       layers, n, backend and scratch - at most <bar>. For a truncated model on l0-int8, whose ids against one card
//       are printed, not gated: rows computed with the other card's heads' weights show here
//   tphook  the prefix cache's walk, each length of n (a comma list; <rows file> unused): (a) the prompt without a
//       block hook (the bench's walk) and with one that saves the state and the KV [0, end) at every snapshot point -
//       the mid-prompt saves made beside the cards' next set (save_state from the walk's shadow, save_kv on the copy
//       engine): last logits, first id and H bitwise where the hook's chunks are the bench's (the prompt's last block
//       end on the chunk grid; gated); (b) from each mid-prompt save: reset, load_kv, load_state, the rest of the prompt
//       with the hook - bitwise the hooked prefill from the last block end below the prompt's end (a follow-up turn's
//       restart) and from the grid point, the last multiple of 64 (a longer prompt's prompt hit; gated), the others
//       printed (a shorter rest walks narrower chunks); (c) a hook that stops the pass at the first mid-prompt point, as
//       a cancelled request's: the KV it saved there is the hooked prefill's as the prefill throws, and still after a
//       reset, which zeroes the cards' KV (gated). Both hook modes load the hyper-connection slabs b70-serve makes.
//   onehook  tphook's checks on one card (the whole
//       model's tier needs host memory for 44 GB of experts - a --layers N run with B70_Q4_RESIDENT=random:<f>:<seed>
//       reads the misses through the read ahead as the whole model does): last logits, first id and the state
//       (save_state's bytes: the GDN states and the open blocks' keys, which the walk's H feeds)
//   tpwidths <widths>: one tp load whose scratch is the widest of the comma list (2048,4096,8192), then a
//       prefill at each width as the chunk (reset between): each one's launches, and against the first width's the
//       first id and 32 greedy ids (gated) and its last logits and both cards' H (printed: two widths' H differ in the
//       last bits)
//   bench > 0: only the timing - a 2048-id warm-up prefill, then `bench` prefills of each length in n (a comma list,
//   one load), each one's t/s; under B70_PREFILL_PROFILE=1 each one's phases (runtime/prefill/profile.h)
//   [backend l0 | l0-int8 | l0-against]: the engine under test prefills on that backend
//   (Qwen4ExpDesc::pf_int8; l0-against: l0, for a build's change against an earlier build's rows). one with l0-int8 or
//   l0-against reads one card's l0 rows file instead of writing it: (1) the walk's launches, (2) determinism (last logits,
//   first id, routes bitwise), then against l0's prefill the last logits' cosine (l0-against gated within 2x the distance
//   of l0's prefill from its decode fill, the control l0's run wrote; l0-int8 printed - lossy, the served f32 judge
//   decides), the first id equal or inside l0's two-bf16-ulp window
//   (gated) and the last chunk's routes (printed). tp with l0-int8: the tp checks above against one card's l0 rows, (4)'s
//   greedy ids printed.
//   [scratch rows]: the prefill scratch (2048 default; 4096, 8192), its prompt walked at the engine's own chunk rows
//   (Qwen4ExpTpEngine::prefill_chunk, Qwen4ExpEngine::prefill_chunk) - a dump's rows of one build against another's.
//   [kv8]: the KV cache int8 (--kv-cache int8).
// Exit 77 (SKIP) with one GPU or without the checkpoint.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill_chunks.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
namespace kq = kernels::qwen4exp;
using Clock = std::chrono::steady_clock;
constexpr float kOneCardControl = 0.97201f;   // `one`'s control on Qwen3.8-Flash-Next's int4 export, 18 layers, 4500 ids
constexpr float kTieTol = 1e-3f;   // qwen4exp_prefill_test's near-tie window on the router's p10 - p11

float bf16_ulp(float v) {
  int e = 0;
  std::frexp(std::fabs(v), &e);
  return std::ldexp(1.0f, e - 8);
}
double cosine(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  double dot = 0, na = 0, nb = 0;
  for (uint32_t v = 0; v < used; ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return dot / std::sqrt(na * nb);
}
float bits(uint32_t w) {
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: qwen4exp_tp_prefill_test <checkpoint> <ids> one|tp|onedump|tpdump <rows file> [layers] [n] [bench]\n");
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const uint32_t layers = argc > 5 ? uint32_t(std::atoi(argv[5])) : 18;
  // n, or (bench) a comma list of lengths timed in one load - the prompt is the longest
  std::vector<uint32_t> lens;
  for (const char* p = argc > 6 ? argv[6] : "4500"; *p;) {
    lens.push_back(uint32_t(std::strtoul(p, const_cast<char**>(&p), 10)));
    if (*p == ',') ++p;
  }
  const uint32_t n = *std::max_element(lens.begin(), lens.end());
  const uint32_t bench = argc > 7 ? uint32_t(std::atoi(argv[7])) : 0;
  const bool i8 = argc > 8 && std::string(argv[8]) == "l0-int8";
  const bool against = i8 || (argc > 8 && std::string(argv[8]) == "l0-against");   // one: read the rows file, not write it
  CHECK(argc <= 8 || against || std::string(argv[8]) == "l0");
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::open(rig, 1);
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: one GPU\n");
    return 77;
  }
  qwen4exp_rig::open(rig, 2);
  const uint32_t max_len = std::max<uint32_t>(16384, (n + 64 + 1023) / 1024 * 1024);
  const bool kv8 = argc > 10 && std::string(argv[10]) == "kv8";   // [kv8]: the KV cache int8
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, layers, kv8, i8);
  if (d.forms.any_int3() && std::string(argv[3]).rfind("one", 0) == 0) {
    std::remove(argv[4]);   // an earlier export's rows are not this one's
    std::printf("SKIP: %s has int3 experts, which run on two cards only: no one-card rows\n", argv[1]);
    return 77;
  }
  const std::vector<uint32_t> src = qwen4exp_rig::read_ids(argv[2], d.vocab);
  CHECK(!src.empty() && n >= 1);
  std::vector<uint32_t> prompt(n);
  for (uint32_t i = 0; i < n; ++i) prompt[i] = src[i % src.size()];
  const bool dump = std::string(argv[3]) == "tpdump" || std::string(argv[3]) == "onedump";
  const bool widths = std::string(argv[3]) == "tpwidths";
  const double near = std::string(argv[3]).rfind("tpnear:", 0) == 0 ? std::atof(argv[3] + 7) : 0;
  const bool hooks = std::string(argv[3]) == "tphook" || std::string(argv[3]) == "onehook";
  const std::string mode = std::string(argv[3]).rfind("one", 0) == 0 ? "one" : dump || near > 0 || widths || hooks ? "tp" : argv[3];
  const std::string rows_path = argv[4];
  std::vector<uint32_t> ws;   // tpwidths: the chunk widths, the scratch the widest
  for (const char* p = widths ? argv[4] : ""; *p;) {
    ws.push_back(uint32_t(std::strtoul(p, const_cast<char**>(&p), 10)));
    if (*p == ',') ++p;
  }
  const uint32_t pf_rows = !ws.empty() ? rq::pf_wide_rows(*std::max_element(ws.begin(), ws.end()))
                           : argc > 9      ? rq::pf_wide_rows(uint32_t(std::atoi(argv[9])))
                                           : rq::kPfC;
  CHECK(mode == "one" || mode == "tp");
  const uint32_t V = d.vocab;
  const bool whole = layers == loader::qwen4exp_checkpoint_desc(snap).layers;
  // as users load it: the n-gram table read from the snapshot on demand (--n-gram-location ssd, not 21-52 GB read into
  // RAM), and the repacked layers from $B70_DATA/cache/weights when B70_DATA is set (--weights-cache: 42 s against 67 s
  // a Flash-Next load)
  const char* data = std::getenv("B70_DATA");
  const std::string wcache = data ? std::string(data) + "/cache/weights" : "";
  const std::array<size_t, model::kTpSize> caps = {rig.c0->memory_bytes(), rig.c1->memory_bytes()};
  // the hook walks with the hyper-connection slabs b70-serve makes at load (bf16, under l0-int8 also the up linear's
  // int8 weights), reserved before the experts' tier
  const auto hc_slabs = [&](const model::Qwen4ExpDesc& c) { return hooks ? rq::hc_slab_plan(c, 0, c.layers).bytes : 0; };
  const auto set_hc_slabs = [&](loader::Q4LoadedModel& m) {
    for (const loader::Q4DevicePart& part : m.parts) m.hc_slab_bytes[part.device] = hc_slabs(m.desc);
  };
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9) + hc_slabs(d);
  const std::vector<uint32_t> prof = whole ? loader::load_q4_profile(snap, d) : std::vector<uint32_t>{};
  const std::vector<uint32_t>* pc = prof.empty() ? nullptr : &prof;
  std::unique_ptr<rq::Qwen4ExpEngine> one;
  std::unique_ptr<rq::Qwen4ExpTpEngine> tp;
  if (mode == "one") {
    const model::Q4Placement pl = model::Q4Placement::one(d);
    std::optional<rq::ExpertTier> t;
    if (whole) t = rq::fill_tier(d, rq::expert_budget(d, pl, max_len, true, false, true, caps, reserve, pf_rows), pc);
    const std::vector<l0::Context*> ctx{rig.ctx[0]};
    loader::Q4LoadedModel m = loader::load_qwen4exp(ctx, snap, max_len, pl, loader::LmHeadForm::Int8, layers, false,
                                                    t ? &*t : nullptr, nullptr, pf_rows, kv8, true, i8, wcache);
    set_hc_slabs(m);
    one = std::make_unique<rq::Qwen4ExpEngine>(*rig.ctx[0], std::move(m), max_len);
    one->prepare_prefill();
  } else {
    const model::Q4Placement pl = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
    std::optional<rq::ExpertTier> t0, t1;
    if (whole) {
      const rq::ExpertBudget b = rq::tp_expert_budget(d, pl, max_len, true, false, true, caps, reserve, pf_rows);
      t0 = rq::tp_fill_tier(d, b, 0, pc);
      t1 = rq::tp_fill_tier(d, b, 1, pc);
      std::printf("tp-prefill: the whole model: f %.4f / %.4f a card\n", rq::tp_card_f(b, 0), rq::tp_card_f(b, 1));
    }
    loader::Q4LoadedModel m = loader::load_qwen4exp(rig.ctx, snap, max_len, pl, loader::LmHeadForm::Int8, layers, false,
                                                    t0 ? &*t0 : nullptr, t1 ? &*t1 : nullptr, pf_rows, kv8, true, i8,
                                                    wcache);
    set_hc_slabs(m);
    tp = std::make_unique<rq::Qwen4ExpTpEngine>(*rig.c0, *rig.c1, std::move(m), max_len);
    tp->prepare_prefill();
  }
  const auto reset = [&] { one ? one->reset() : tp->reset(); };
  const auto prefill = [&](const std::vector<uint32_t>& ids) { one ? one->prefill(ids) : tp->prefill(ids); };
  const auto logits = [&] { return one ? one->read_logits() : tp->read_logits(); };
  const auto pending = [&] { return one ? one->pending() : tp->pending(); };
  std::printf("tp-prefill: %s, %u layers, max_len %u, prompt %u ids, prefill backend %s\n", mode.c_str(), layers, max_len,
              n, i8 ? "l0-int8" : "l0");

  if (bench > 0) {
    reset();
    prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + std::min<uint32_t>(n, rq::kPfC)));   // warm-up
    for (uint32_t len : lens)
      for (uint32_t i = 0; i < bench; ++i) {
        reset();
        if (runtime::prefill::profile_enabled()) runtime::prefill::profile_reset();
        const Clock::time_point t0 = Clock::now();
        prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + len));
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (runtime::prefill::profile_enabled())   // B70_PREFILL_PROFILE=1: the phases, both cards' lists summed
          runtime::prefill::profile_report((mode + " " + std::to_string(len)).c_str(), ms);
        std::printf("tp-prefill: %s bench %u: %u ids in %.1f ms = %.1f t/s\n", mode.c_str(), i, len, ms,
                    len * 1000.0 / ms);
      }
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  if (hooks) {   // tphook / onehook
    struct Piece {
      uint32_t begin, end;
      std::vector<uint8_t> kv;   // save_kv's [begin, end)
    };
    struct Saved {
      std::vector<uint8_t> state;                   // the state at the point
      std::vector<std::shared_ptr<Piece>> pieces;   // the KV [0, point), a hook's rows each
    };
    constexpr uint32_t kBlock = rq::Qwen4ExpTpEngine::kBlock;
    static_assert(kBlock == rq::Qwen4ExpEngine::kBlock);
    const auto set_hook = [&](auto h) { one ? one->set_block_hook(h) : tp->set_block_hook(h); };
    // A hook saves the KV rows since the previous point (or the restored run's start, `from`), as the server's prefix
    // cache copies blocks: the hook's copies share the copy engine with the next pair's read ahead, and the whole
    // [0, point) a hook (1.42 GB of bf16 KV at 57,344 positions, 24,792 B a position, into pageable memory) holds a
    // device's walk past the driver's 5 s job timeout, which resets the engine.
    const auto saver = [&](std::map<uint32_t, Saved>& into, const Saved* from, uint32_t from_end) {
      return [&into, from, from_end, &one, &tp](uint32_t end, bool) {
        const auto next = into.lower_bound(end);
        const Saved* p = next != into.begin() ? &std::prev(next)->second : from;
        const uint32_t begin = next != into.begin() ? std::prev(next)->first : from ? from_end : 0;
        Saved& s = into[end];
        s.state.resize(one ? one->state_bytes() : tp->state_bytes());
        one ? one->save_state(s.state.data()) : tp->save_state(s.state.data());
        if (p) s.pieces = p->pieces;
        auto k = std::make_shared<Piece>(Piece{begin, end, {}});
        k->kv.resize((one ? one->kv_bytes(end) : tp->kv_bytes(end)) - (one ? one->kv_bytes(begin) : tp->kv_bytes(begin)));
        one ? one->save_kv(begin, end, k->kv.data()) : tp->save_kv(begin, end, k->kv.data());
        s.pieces.push_back(std::move(k));
      };
    };
    // tp: H (both cards' equal); one card: the state save_state copies
    const auto H = [&] {
      if (tp) return tp->read_H(0);
      std::vector<uint16_t> s((one->state_bytes() + 1) / 2);
      one->save_state(s.data());
      return s;
    };
    const char* what = one ? "one card" : "tp";
    bool ok = true;
    for (uint32_t len : lens) {
      const std::vector<uint32_t> p(prompt.begin(), prompt.begin() + len);
      const uint32_t cw = one ? one->prefill_chunk(len) : tp->prefill_chunk(len), last = (len - 1) / kBlock * kBlock;
      set_hook(rq::Qwen4ExpEngine::BlockHook{});
      reset();
      prefill(p);
      const std::vector<float> lg0 = logits();
      const uint32_t first0 = pending();
      const std::vector<uint16_t> h0 = H();
      std::map<uint32_t, Saved> saves;
      set_hook(saver(saves, nullptr, 0));
      reset();
      prefill(p);
      const std::vector<float> lg = logits();
      const uint32_t first = pending();
      const std::vector<uint16_t> h = H();
      if (tp) CHECK(h == tp->read_H(1));
      const bool grid = last % cw == 0, same = lg == lg0 && first == first0 && h == h0;
      std::string at;
      for (const auto& [e, s] : saves) at += " " + std::to_string(e);
      std::printf("tp-prefill: %s hook %u ids (chunk %u): snapshot points%s; last logits, first id %u%s %s the walk "
                  "without the hook%s\n", what, len, cw, at.c_str(), first, tp ? ", H" : ", state",
                  same ? "bitwise" : "DIFFER from", grid ? "" : " (printed: its chunks are not the hook's)");
      ok = ok && (!grid || same);
      for (const auto& [e, s] : saves) {
        if (e >= len) continue;
        std::map<uint32_t, Saved> again;   // the restored run's own saves (its hook as the server sets it)
        set_hook(saver(again, &s, e));
        reset();
        for (const auto& k : s.pieces)
          one ? one->load_kv(k->begin, k->end, k->kv.data()) : tp->load_kv(k->begin, k->end, k->kv.data());
        one ? one->load_state(s.state.data(), e) : tp->load_state(s.state.data(), e);
        prefill(std::vector<uint32_t>(p.begin() + e, p.end()));
        const bool r_same = logits() == lg && pending() == first && H() == h;
        const bool gated = e == last || e == uint32_t(runtime::prefill_grid_point(len));
        std::printf("tp-prefill: %s hook %u ids: restored at %u, the rest prefilled: last logits, first id %u%s %s the "
                    "hooked prefill%s\n", what, len, e, pending(), tp ? ", H" : ", state", r_same ? "bitwise" : "DIFFER from",
                    gated ? "" : " (printed)");
        ok = ok && (!gated || r_same);
      }
      if (const uint32_t at = saves.begin()->first; at < len) {   // (c)
        struct Stop {};
        std::map<uint32_t, Saved> cut;
        const auto save = saver(cut, nullptr, 0);
        set_hook([&](uint32_t end, bool block_end) {
          save(end, block_end);
          throw Stop{};
        });
        reset();
        bool stopped = false;
        try {
          prefill(p);
        } catch (const Stop&) {
          stopped = true;
        }
        CHECK(stopped && cut.size() == 1 && cut.begin()->first == at);
        const std::vector<uint8_t>& kv = cut.begin()->second.pieces[0]->kv;
        const std::vector<uint8_t>& want = saves.begin()->second.pieces[0]->kv;
        const bool landed = std::equal(kv.rbegin(), kv.rend(), want.rbegin(), want.rend());   // the last copied first
        reset();
        const bool kept = kv == want;
        std::printf("tp-prefill: %s hook %u ids: stopped at %u: the KV saved there %s the hooked prefill's as the prefill "
                    "throws, %s after a reset\n", what, len, at, landed ? "is" : "IS NOT", kept ? "is" : "IS NOT");
        ok = ok && landed && kept;
      }
      CHECK(saves.count(last) || last == 0);
      CHECK(saves.count(uint32_t(runtime::prefill_grid_point(len))) || uint32_t(runtime::prefill_grid_point(len)) == 0);
    }
    set_hook(rq::Qwen4ExpEngine::BlockHook{});
    CHECK(ok);
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  if (widths) {
    const model::Qwen4ExpDesc c0 = model::q4_tp_card(d, 0);
    std::vector<float> lg0;
    std::vector<uint16_t> h00;
    std::vector<uint32_t> g0;
    uint32_t first0 = 0;
    bool ok = true;
    for (uint32_t w : ws) {
      CHECK(w >= 1 && w <= pf_rows);
      reset();
      const size_t l0 = tp->prefill_launches();
      const Clock::time_point t0 = Clock::now();
      tp->prefill(prompt, w);
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      size_t want = 2 * rq::kPrefillHeadLaunches;
      for (uint32_t p = 0; p < n; p += w) {
        const uint32_t C = std::min(w, n - p);
        want += 2 * (rq::prefill_device_launches(c0, model::Q4Placement::one(c0), 0, p, C, false, false, false) +
                     rq::tp_packed_launches(c0, p, C) + rq::tp_i8_sum_launches(c0, C));
      }
      CHECK_EQ(tp->prefill_launches() - l0, want);
      const std::vector<float> lg = logits();
      const uint32_t first = pending();
      const std::vector<uint16_t> h0 = tp->read_H(0);
      CHECK(h0 == tp->read_H(1));
      std::vector<uint32_t> g;
      tp->generate(32, [&](uint32_t id) { g.push_back(id); });
      if (lg0.empty()) {
        lg0 = lg;
        h00 = h0;
        g0 = g;
        first0 = first;
      }
      const bool same = lg == lg0 && first == first0 && h0 == h00 && g == g0;
      uint32_t agree = 0, hd = 0;
      while (agree < 32 && g[agree] == g0[agree]) ++agree;
      for (size_t i = 0; i < h0.size(); ++i) hd += h0[i] != h00[i];
      std::printf("tp-prefill: chunk %u on the %u-row scratch: %zu launches, %.1f ms; last logits, first id %u, H and 32 "
                  "greedy ids %s the first width's%s\n", w, pf_rows, want, ms, first, same ? "bitwise" : "DIFFER from",
                  same ? "" : (" (logits cosine " + std::to_string(cosine(lg, lg0, d.vocab_used)) + ", H words differing " +
                               std::to_string(hd) + " of " + std::to_string(h0.size()) + ", greedy ids agree for " +
                               std::to_string(agree) + ")").c_str());
      ok = ok && first == first0 && g == g0;
    }
    CHECK(ok);
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  const uint32_t lastC = n - ((n - 1) / rq::kPfC) * rq::kPfC;
  // The last chunk's routes of two runs: (row, layer) pairs with the same expert set, the rest split by a's p10 - p11 gap.
  const auto route_line = [&](const std::vector<uint32_t>& ra, const std::vector<uint32_t>& rb) {
    uint64_t rows = 0, exact = 0, near = 0, beyond = 0;
    for (uint32_t l = 0; l < d.layers; ++l)
      for (uint32_t r = 0; r < lastC; ++r) {
        const uint32_t* x = ra.data() + rq::pf_route_at(l) / 4 + size_t(r) * rq::kRouteWords;
        const uint32_t* y = rb.data() + rq::pf_route_at(l) / 4 + size_t(r) * rq::kRouteWords;
        std::vector<uint32_t> g(x, x + kq::kTopK), w(y, y + kq::kTopK);
        std::sort(g.begin(), g.end());
        std::sort(w.begin(), w.end());
        ++rows;
        if (g == w) {
          ++exact;
          continue;
        }
        const float pg = bits(x[kq::route::kP10]) - bits(x[kq::route::kP11]);
        (pg <= kTieTol ? near : beyond) += 1;
      }
    return std::to_string(rows) + " (row, layer) - " + std::to_string(exact) + " the same set, " + std::to_string(near) +
           " near-ties, " + std::to_string(beyond) + " beyond";
  };
  if (one && against && !dump) {   // l0-int8 (or this build's l0) against one card's l0 rows
    const size_t l0n = one->prefill_launches();
    reset();
    prefill(prompt);
    size_t want = rq::kPrefillHeadLaunches;
    for (uint32_t p = 0; p < n; p += rq::kPfC)
      want += rq::prefill_chunk_launches(d, one->model().placement, p, std::min(rq::kPfC, n - p));
    CHECK_EQ(one->prefill_launches() - l0n, want);
    const std::vector<float> a = logits();
    const uint32_t a_first = pending();
    const std::vector<uint32_t> ar = one->read_prefill_routes();
    reset();
    prefill(prompt);
    const bool same = logits() == a && pending() == a_first && one->read_prefill_routes() == ar;
    std::printf("tp-prefill: (1) walk: %zu launches for %u ids; (2) two prefills: last logits, first id, routes %s\n", want,
                n, same ? "bitwise" : "DIFFER");
    CHECK(same);
    std::vector<float> pl(V);
    uint32_t p_first = 0;
    float ctl = 0;
    std::vector<uint32_t> prt(size_t(d.layers) * rq::kPfC * rq::kRouteWords);
    FILE* f = std::fopen(rows_path.c_str(), "rb");
    CHECK(f && std::fread(pl.data(), 4, V, f) == V && std::fread(&p_first, 4, 1, f) == 1 &&
          std::fread(prt.data(), 4, prt.size(), f) == prt.size() && std::fread(&ctl, 4, 1, f) == 1);
    std::fclose(f);
    const double cs = cosine(pl, a, d.vocab_used);
    const float gap = pl[p_first] - pl[a_first];
    const bool tok_ok = a_first == p_first || gap <= 2 * bf16_ulp(pl[p_first]);
    std::printf("tp-prefill: (3) against the l0 rows: last logits cosine %.7f (their prefill against its decode fill %.7f; "
                "bar: within 2x its distance), first id here %u / there %u%s; the last chunk's routes: %s\n", cs,
                double(ctl), a_first, p_first, a_first == p_first ? "" : (" (l0's gap " + std::to_string(gap) + ")").c_str(),
                route_line(prt, ar).c_str());
    CHECK(tok_ok);
    if (!i8) CHECK(1 - cs <= 2 * (1 - double(ctl)) + 1e-9);   // l0-int8's distance is lossy: printed, judged by f32
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }
  if (one) {
    reset();
    prefill(prompt);
    const std::vector<float> lg = logits();
    const std::vector<uint32_t> rt = one->read_prefill_routes();
    const uint32_t first = pending();
    if (dump) {
      std::vector<float> sc = one->read_prefill_last_qsa_scores();
      const uint32_t stride = max_len / 4, p0 = n - lastC;
      for (uint32_t m = 0; m < rq::kPfC; ++m)   // only the rows' complete blocks are scores (the rest is stale)
        std::fill(sc.begin() + size_t(m) * stride + (m < lastC ? (p0 + m + 1) / 4 : 0),
                  sc.begin() + size_t(m + 1) * stride, 0.0f);
      FILE* f = std::fopen(rows_path.c_str(), "wb");
      CHECK(f && std::fwrite(lg.data(), 4, lg.size(), f) == lg.size() && std::fwrite(&first, 4, 1, f) == 1 &&
            std::fwrite(rt.data(), 4, rt.size(), f) == rt.size() && std::fwrite(sc.data(), 4, sc.size(), f) == sc.size());
      std::fclose(f);
      std::printf("tp-prefill: one card's last logits, first id, routes and last QSA layer's scores -> %s\n", rows_path.c_str());
      std::printf("qwen4exp_tp_prefill_test OK\n");
      return 0;
    }
    reset();   // the control: one card's own prefill against its decode fill
    one->ingest(prompt);
    const float ctl = float(cosine(lg, logits(), d.vocab_used));
    FILE* f = std::fopen(rows_path.c_str(), "wb");
    CHECK(f && std::fwrite(lg.data(), 4, lg.size(), f) == lg.size() && std::fwrite(&first, 4, 1, f) == 1 &&
          std::fwrite(rt.data(), 4, rt.size(), f) == rt.size() && std::fwrite(&ctl, 4, 1, f) == 1);
    std::fclose(f);
    std::printf("tp-prefill: one card's prefill: first id %u, last logits cosine against its decode fill %.7f (the control); "
                "the last logits and the last chunk's routes -> %s\n", first, double(ctl), rows_path.c_str());
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }

  // (1) the walk and (2) determinism at `len` ids (the prompt's first `len`), tp's rows to `out`
  const auto walk = [&](uint32_t len, const std::string& out, std::vector<float>& a, uint32_t& a_first,
                        std::vector<uint32_t>& tr) {
    const std::vector<uint32_t> ids(prompt.begin(), prompt.begin() + len);
    const size_t l0 = tp->prefill_launches();
    reset();
    prefill(ids);
    size_t want = 2 * rq::kPrefillHeadLaunches;
    const model::Qwen4ExpDesc c0 = model::q4_tp_card(d, 0);
    const uint32_t cw = tp->prefill_chunk(len);
    for (uint32_t p = 0; p < len; p += cw) {
      const uint32_t C = std::min(cw, len - p);
      want += 2 * (rq::prefill_device_launches(c0, model::Q4Placement::one(c0), 0, p, C, false, false, false) +
                   rq::tp_packed_launches(c0, p, C) + rq::tp_i8_sum_launches(c0, C));
    }
    // a set of chunks in flight together may run the int3 layers' MoE blocks in two parts, the rotation launched once more a
    // layer, chunk and card (prefill_pair_tp picks the sets; each chunk's walk holds its own count)
    size_t int3 = 0;
    for (uint32_t l = 0; l < d.layers; ++l) int3 += d.forms.int3(l) ? 1 : 0;
    const size_t more = tp->prefill_launches() - l0 - want, chunks = (len + cw - 1) / cw;
    CHECK(int3 ? more % (2 * int3) == 0 && more <= 2 * int3 * chunks : more == 0);
    want += more;
    CHECK_EQ(tp->pos(), len);
    a = logits();
    a_first = pending();
    const std::vector<uint16_t> h0 = tp->read_H(0);
    CHECK(h0 == tp->read_H(1));
    std::printf("tp-prefill: (1) walk: %zu launches for %u ids on both cards; pos %u; both cards' H bitwise\n", want, len,
                tp->pos());
    reset();
    prefill(ids);
    const bool same = logits() == a && pending() == a_first && tp->read_H(0) == h0 && tp->read_H(1) == h0;
    std::printf("tp-prefill: (2) two prefills: last logits, first id, H %s\n", same ? "bitwise" : "DIFFER");
    CHECK(same);
    tr = tp->read_prefill_routes();
    // tp's own rows beside one card's file, for a bitwise before / after of a prefill change
    FILE* f = std::fopen(out.c_str(), "wb");
    CHECK(f && std::fwrite(a.data(), 4, a.size(), f) == a.size() && std::fwrite(&a_first, 4, 1, f) == 1 &&
          std::fwrite(tr.data(), 4, tr.size(), f) == tr.size() && std::fwrite(h0.data(), 2, h0.size(), f) == h0.size());
    std::fclose(f);
  };
  std::vector<float> a;
  uint32_t a_first = 0;
  std::vector<uint32_t> tr;
  if (dump) {   // each length of n in this load (reset between): <rows file>.tp, or <rows file>-<len>.tp for a list
    for (uint32_t len : lens) {
      const std::string out = rows_path + (lens.size() > 1 ? "-" + std::to_string(len) : "") + ".tp";
      walk(len, out, a, a_first, tr);
      std::printf("tp-prefill: tp's last logits, first id, routes and H at %u ids -> %s\n", len, out.c_str());
    }
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }
  walk(n, rows_path + ".tp", a, a_first, tr);
  if (near > 0) {
    std::vector<float> o(V);
    FILE* f = std::fopen(rows_path.c_str(), "rb");
    CHECK(f && std::fread(o.data(), 4, V, f) == V);
    std::fclose(f);
    double num = 0, den = 0;
    for (uint32_t i = 0; i < V; ++i) {
      num += std::pow(double(a[i]) - o[i], 2);
      den += std::pow(double(o[i]), 2);
    }
    const double rel = std::sqrt(num / den);
    std::printf("tp-prefill: the last logits' relative distance from one card's: %.4f (at most %.4f)\n", rel, near);
    CHECK(rel <= near);
    std::printf("qwen4exp_tp_prefill_test OK\n");
    return 0;
  }
  // (3) against one card's prefill
  float ctl = kOneCardControl;
  bool tok_ok = true;
  if (FILE* f = std::fopen(rows_path.c_str(), "rb")) {
    std::vector<float> pl(V);
    uint32_t p_first = 0;
    std::vector<uint32_t> prt(size_t(d.layers) * rq::kPfC * rq::kRouteWords);
    CHECK(std::fread(pl.data(), 4, V, f) == V && std::fread(&p_first, 4, 1, f) == 1 &&
          std::fread(prt.data(), 4, prt.size(), f) == prt.size() && std::fread(&ctl, 4, 1, f) == 1);
    std::fclose(f);
    const double cs = cosine(pl, a, d.vocab_used);
    const float gap = pl[p_first] - pl[a_first];
    tok_ok = a_first == p_first || gap <= 2 * bf16_ulp(pl[p_first]);
    std::printf("tp-prefill: (3) against one card's prefill: last logits cosine %.7f, first id tp %u / one card %u%s; the last chunk's "
                "routes: %s\n", cs, a_first, p_first,
                a_first == p_first ? "" : (" (one card's gap " + std::to_string(gap) + ")").c_str(), route_line(prt, tr).c_str());
  } else {
    CHECK(d.forms.any_int3());   // every other export has its `one` run
    std::printf("tp-prefill: (3) no one-card rows: int3 experts run on two cards only\n");
  }
  // (4) against tp's decode fill; each side's 32 greedy ids with the logits that chose them
  const auto greedy = [&](std::vector<uint32_t>& ids, std::vector<std::vector<float>>& lg) {
    for (uint32_t i = 0; i < 32; ++i) {
      lg.push_back(logits());
      tp->generate(1, [&](uint32_t id) { ids.push_back(id); });
    }
  };
  std::vector<uint32_t> g_pf, g_dec;
  std::vector<std::vector<float>> l_pf, l_dec;
  greedy(g_pf, l_pf);
  reset();
  tp->ingest(prompt);
  const std::vector<float> dl = logits();
  const uint32_t d_first = pending();
  greedy(g_dec, l_dec);
  uint32_t agree = 0;
  while (agree < 32 && g_pf[agree] == g_dec[agree]) ++agree;
  std::string part;
  if (agree < 32) {   // the parting row: both ids' logits on each side, in bf16 ulps of the decode side's top
    const uint32_t k = agree, x = g_pf[k], y = g_dec[k];
    const float u = bf16_ulp(l_dec[k][y]);
    char b[256];
    std::snprintf(b, sizeof b, " (id %u: prefill %u / decode %u; decode's gap %.1f ulp, prefill's %.1f ulp, the row's "
                  "logits cosine %.7f)", k, x, y, (l_dec[k][y] - l_dec[k][x]) / u, (l_pf[k][x] - l_pf[k][y]) / u,
                  cosine(l_pf[k], l_dec[k], d.vocab_used));
    part = b;
  }
  const double cd = cosine(dl, a, d.vocab_used);
  std::printf("tp-prefill: (4) against tp's decode fill: last logits cosine %.7f (one card's control %.7f), first id prefill "
              "%u / decode %u; 32 greedy ids agree for the first %u%s\n", cd, double(ctl), a_first, d_first, agree,
              part.c_str());
  CHECK(tok_ok);
  // A truncated model (--layers below the checkpoint's) has near-flat logits: one card's own prefill parts from its
  // decode fill within a few ids there too (qwen4exp_prefill_test prints its tokens), so it gates the last logits within
  // 2x one card's control distance, as qwen4exp_prefill_test does (Flash-Next 18 layers: 0.99695 against the control's
  // 0.97201; the ids part at id 2, where decode's top two lie 2.6 bf16 ulps apart). The whole model gates its 32 greedy
  // ids: its cosines swing with the length, the model routing on near-ties (Qwen4-35B-A3B tp l0 against its decode fill
  // 0.98800 at 4500 ids, pp's control 0.99797; against pp l0 0.996 / 0.986 / 0.981 / 0.999 at 3000 / 4000 / 5000 / 6000
  // ids, pp l0-int8 0.996 / 0.987 / 0.977 / 0.999). l0-int8: printed (the f32 judge decides).
  if (!i8 && layers < loader::qwen4exp_checkpoint_desc(snap).layers)
    CHECK(1 - cd <= 2 * (1 - double(ctl)) + 1e-9);
  else if (!i8)
    CHECK(agree == 32);
  std::printf("qwen4exp_tp_prefill_test OK\n");
  return 0;
}
