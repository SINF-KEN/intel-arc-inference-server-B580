// End-to-end prompt, snapshot and speculative equivalence on one checkpoint load.
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <print>
#include <stdexcept>

#include "loader/snapshot.h"
#include "runtime/mistral5/mistral5_engine.h"
#include "tokenizer/tokenizer.h"

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

void check(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}
}  // namespace

int main(int argc, char** argv) {
  const auto* data = std::getenv("B70_DATA");
  const auto path = argc > 1 ? std::string(argv[1]) : std::string(data ? data : ".") + "/NemoChonk-Nano-95B-A7B-Preview";
  if (!std::filesystem::exists(path + "/params.json")) return 77;
  const auto snap = loader::resolve_snapshot(path, "params.json");
  tok::Tokenizer tokenizer(snap + "tekken.json");
  auto ids = tokenizer.encode("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS]"
                              "[INST]Write a concise Python implementation of quicksort and explain its time complexity."
                              " Include an example of a list with repeated values and show the sorted result.[/INST]",
                              false, true);
  l0::Context ctx(0);
  model::M5Options opt;
  opt.drafts = 3;
  opt.dpas = argc > 2 && std::string(argv[2]) == "l0-int8";
  opt.int8_gate = opt.int4_head = opt.dpas;
  opt.prefix_bytes = 1ULL << 30;
  // Static VRAM residency is required for the strict bitwise serial==chunked==MTP equivalence checks below.
  opt.dynamic_vram = false;
  constexpr uint32_t len = 8192;
  std::vector<uint32_t> plain;
  constexpr uint32_t count = 24;
  const std::vector<uint32_t> prompt_ids = ids;
  {
  auto model = loader::load_mistral5(ctx, snap, len, model::M5DenseWeights::Int4, 0, 0, snap + "m5_profile.bin", opt);
  runtime::mistral5::Mistral5Engine eng(ctx, std::move(model), len);
  std::vector<float> logits(eng.vocab()), restored(eng.vocab());
  const size_t logit_bytes = logits.size() * sizeof(float);
  auto start = Clock::now();
  for (auto id : ids) eng.step(id);
  const double serial = elapsed(start);
  eng.read_logits_into(logits.data());
  const auto next = eng.pending();
  eng.reset();
  start = Clock::now();
  uint32_t hook = 0;
  eng.ingest(ids, [&](uint32_t pos, bool) { hook = pos; });
  const double batch = elapsed(start);
  eng.read_logits_into(restored.data());
  check(hook == ids.size() && eng.pos() == ids.size(), "wrong prompt boundary");
  check(std::all_of(restored.begin(), restored.end(), [](float v) { return std::isfinite(v); }), "non-finite logits");
  std::print(stderr, "prompt {} rows, serial {:.1f} ms, chunked {:.1f} ms ({:.2f} tok/s), first {} vs {}\n",
             ids.size(), serial, batch, 1000 * ids.size() / batch, next, eng.pending());
  if (!opt.dpas) check(std::memcmp(logits.data(), restored.data(), logit_bytes) == 0, "chunking changed prompt logits");
  else check(eng.pending() == next, "XMX changed the first greedy ID on this prompt");

  l0::Mem state(ctx, l0::MemKind::Host, eng.state_bytes());
  l0::Mem kv(ctx, l0::MemKind::Host, eng.kv_bytes(ids.size()));
  l0::Mem head(ctx, l0::MemKind::Host, eng.head_bytes());
  eng.save_state(state.ptr());
  eng.save_kv(0, ids.size(), kv.ptr());
  eng.save_head(head.ptr());
  eng.reset_stats();
  start = Clock::now();
  for (uint32_t i = 0; i < count; ++i) {
    plain.push_back(eng.pending());
    eng.step(plain.back());
  }
  const double decode = elapsed(start);
  eng.read_logits_into(logits.data());
  eng.reset();
  start = Clock::now();
  eng.load_state(state.ptr(), ids.size());
  eng.load_kv(0, ids.size(), kv.ptr());
  eng.load_head(head.ptr());
  const double restore = elapsed(start);
  std::vector<float> cached(eng.vocab());
  eng.read_logits_into(cached.data());
  check(std::memcmp(cached.data(), restored.data(), logit_bytes) == 0 && eng.pending() == plain.front(),
        "whole prompt restore changed the head");
  eng.reset_stats();
  start = Clock::now();
  std::vector<uint32_t> burst;
  uint32_t drafted = 0, rounds = 0;
  while (burst.size() < count) {
    const uint32_t limit = std::min<size_t>(3, count - burst.size() - 1);
    auto part = eng.step_many(limit);
    check(eng.drafted() <= limit && part.size() <= eng.drafted() + 1, "invalid draft count");
    drafted += eng.drafted();
    ++rounds;
    burst.insert(burst.end(), part.begin(), part.end());
  }
  const double spec = elapsed(start);
  const auto st = eng.stats();
  check(st.drafted == drafted && st.accepted == count - rounds, "wrong speculative totals");
  std::print(stderr, "restore {:.2f} ms, plain {:.2f} tok/s, MTP {:.2f} tok/s, accepted {}/{}\n",
             restore, count * 1000 / decode, count * 1000 / spec, st.accepted, st.drafted);
  check(plain == burst && eng.pos() == ids.size() + count, "speculative IDs or position differ");
  eng.read_logits_into(restored.data());
  check(std::memcmp(logits.data(), restored.data(), logit_bytes) == 0,
        "speculative suffix changed target logits");

  // Verify external lookup drafts (step_verify: full accept + partial reject) followed by step_many
  // match plain decode bitwise and leave draft KV/hidden state identical.
  {
    eng.reset();
    eng.load_state(state.ptr(), ids.size());
    eng.load_kv(0, ids.size(), kv.ptr());
    eng.load_head(head.ptr());
    std::vector<uint32_t> vburst;
    // 1. Exact 3-draft match via step_verify
    std::array<uint32_t, 3> exact3{plain[1], plain[2], plain[3]};
    auto p1 = eng.step_verify(eng.pending(), exact3);
    check(p1.size() == 4 && eng.drafted() == 3, "step_verify full accept mismatch");
    vburst.insert(vburst.end(), p1.begin(), p1.end());
    // 2. Partial accept (1 match, 2nd draft wrong) via step_verify
    std::array<uint32_t, 3> partial{plain[5], (plain[6] + 1u) % eng.vocab(), plain[7]};
    auto p2 = eng.step_verify(eng.pending(), partial);
    check(p2.size() == 2 && eng.drafted() == 3, "step_verify partial reject mismatch");
    vburst.insert(vburst.end(), p2.begin(), p2.end());
    // 3. Seamless transition back to MTP step_many for the rest
    while (vburst.size() < count) {
      const uint32_t limit = std::min<size_t>(3, count - vburst.size() - 1);
      auto part = eng.step_many(limit);
      vburst.insert(vburst.end(), part.begin(), part.end());
    }
    check(vburst == plain && eng.pos() == ids.size() + count, "step_verify sequence or pos mismatch");
    eng.read_logits_into(restored.data());
    check(std::memcmp(logits.data(), restored.data(), logit_bytes) == 0,
          "step_verify changed target logits");
    std::print(stderr, "PASS step_verify bitwise match (full accept + partial reject -> step_many)\n");
  }

  // Each prompt backend supplies its own single-row reference. Compare
  // the full vocabulary at every boundary of the same token sequence.
  constexpr std::array widths{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u};
  ids.insert(ids.end(), plain.begin(), plain.end());
  std::vector<float> single(widths.size() * eng.vocab());
  eng.reset();
  for (size_t i = 0; i < widths.size(); ++i) {
    for (uint32_t j = 0; j < widths[i]; ++j) eng.ingest({ids.at(eng.pos())});
    eng.read_logits_into(single.data() + i * eng.vocab());
  }
  eng.reset();
  for (size_t i = 0; i < widths.size(); ++i) {
    const auto begin = ids.begin() + eng.pos();
    eng.ingest({begin, begin + widths[i]});
    eng.read_logits_into(restored.data());
    if (std::memcmp(single.data() + i * eng.vocab(), restored.data(), logit_bytes) != 0)
      throw std::runtime_error("prompt logits changed at width " + std::to_string(widths[i]));
  }
  std::print(stderr, "Bitwise prompt logits match at widths 1 through 8 and 16\n");
  }

  // Also verify online dynamic VRAM caching (full-duplex VRAM<->RAM swap via copy_cl_) end-to-end.
  {
    model::M5Options dopt = opt;
    dopt.dynamic_vram = true;
    auto dmodel = loader::load_mistral5(ctx, snap, len, model::M5DenseWeights::Int4, 0, 0, snap + "m5_profile.bin", dopt);
    runtime::mistral5::Mistral5Engine deng(ctx, std::move(dmodel), len);
    std::vector<float> dlogits(deng.vocab());
    deng.ingest(prompt_ids);
    deng.reset_stats();
    std::vector<uint32_t> dtoks;
    while (dtoks.size() < count) {
      auto part = deng.step_many(std::min<size_t>(3, count - dtoks.size() - 1));
      dtoks.insert(dtoks.end(), part.begin(), part.end());
    }
    deng.read_logits_into(dlogits.data());
    check(std::all_of(dlogits.begin(), dlogits.end(), [](float v) { return std::isfinite(v); }),
          "dynamic VRAM produced non-finite logits");
    const auto dst = deng.stats();
    check(dst.vram_promotions > 0, "dynamic VRAM performed zero promotions");
    // Verify reset() cleanly drains in-flight swaps without leaking pins or hanging.
    deng.reset();
    std::print(stderr, "PASS dynamic VRAM e2e (promos={}, VRAM hits={:.1f}%, first={} vs {})\n",
               dst.vram_promotions,
               100.0 * double(dst.vram_expert_hits) / double(dst.vram_expert_hits + dst.host_expert_evals),
               dtoks.front(), plain.front());
  }
  std::print("PASS mistral5 inference: {}\n", tokenizer.decode(plain, false));
}
