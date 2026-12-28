// How far the int8 prompt pass moves the next-token distribution from the bf16 pass on two cards (`--parallel tp`), with
// the partial sums crossing as bf16 rows and as int8 rows (runtime/prefill/tp_i8_sums.h). probe_int8_kl's measure, on
// the Qwen4 family, Qwen3.8-27B and Inkling 2 Mini.
//   probe_tp_kl <model> <G> <ids file>[:<len>]... [--max-len N] [--rows N] [--tail N]
// Per prompt the bf16 pass (bf16 KV cache) reads it and decodes G greedy ids, keeping the logits row before each and
// after the last; then the int8 pass (int8 KV cache), once with each form of the sums, reads the prompt and is fed the
// same ids. An engine an arm, one after the other. Decode is the same code in every arm, so a difference is what the
// prompt pass wrote and decode over the int8 cache. --tail N: each prompt is also read cut by 1 .. N x 97 ids, for the
// row after it alone: more rows straight from the prompt pass.
// Per prompt and in total: rows with the same most likely id, KL(bf16 || int8) in nats, mean, median and worst.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/context.h"
#include "loader/inkling2_loader.h"
#include "loader/loader.h"
#include "loader/qwen4exp_loader.h"
#include "loader/snapshot.h"
#include "model/qwen35.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/tp_engine.h"

namespace {
using Ids = std::vector<uint32_t>;
using Row = std::vector<float>;

struct Tp {   // one loaded engine: the row after the prompt, the row after one more id
  std::function<Row(const Ids&)> prompt;
  std::function<Row(uint32_t)> step;
};

uint32_t top1(const Row& r) { return uint32_t(std::max_element(r.begin(), r.end()) - r.begin()); }
double kl(const Row& a, const Row& b) {
  const double ma = *std::max_element(a.begin(), a.end()), mb = *std::max_element(b.begin(), b.end());
  double za = 0, zb = 0, s = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    za += std::exp(double(a[i]) - ma);
    zb += std::exp(double(b[i]) - mb);
  }
  const double la = std::log(za), lb = std::log(zb);
  for (size_t i = 0; i < a.size(); ++i) {
    const double pa = double(a[i]) - ma - la;
    s += std::exp(pa) * (pa - (double(b[i]) - mb - lb));
  }
  return s;
}

Tp qwen4(l0::Context& c0, l0::Context& c1, const std::string& snap, uint32_t max_len, uint32_t rows, bool int8) {
  namespace rq = runtime::qwen4exp;
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, 0, int8, int8);
  const model::Q4Placement pl = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
  const uint32_t pf = rq::pf_wide_rows(rows);
  const std::array<size_t, model::kTpSize> caps{c0.memory_bytes(), c1.memory_bytes()};
  const std::vector<uint32_t> prof = loader::load_q4_profile(snap, d);
  const rq::ExpertBudget b = rq::tp_expert_budget(d, pl, max_len, true, false, true, caps,
                                                  size_t(runtime::kDefaultReserveGb * 1e9), pf);
  const rq::ExpertTier t0 = rq::tp_fill_tier(d, b, 0, prof.empty() ? nullptr : &prof),
                       t1 = rq::tp_fill_tier(d, b, 1, prof.empty() ? nullptr : &prof);
  const char* data = std::getenv("B70_DATA");
  loader::Q4LoadedModel m =
      loader::load_qwen4exp({&c0, &c1}, snap, max_len, pl, loader::LmHeadForm::Int8, 0, false, &t0, &t1, pf, int8, true,
                            int8, data ? std::string(data) + "/cache/weights" : "");
  auto e = std::make_shared<rq::Qwen4ExpTpEngine>(c0, c1, std::move(m), max_len);
  e->prepare_prefill();
  const uint32_t V = d.vocab_used;
  const auto row = [e, V] {
    Row r = e->read_logits();
    r.resize(V);
    return r;
  };
  return {[e, row](const Ids& p) { e->reset(); e->prefill(p); return row(); },
          [e, row](uint32_t id) { e->ingest({id}); return row(); }};
}

Tp qwen38(l0::Context& c0, l0::Context& c1, const std::string& snap, uint32_t max_len, uint32_t rows, bool int8) {
  constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;
  auto e = std::shared_ptr<runtime::TpEngine>(new runtime::TpEngine(
      c0, c1,
      {loader::load_tp(c0, snap, {0, runtime::kTpDefaultCrossing}, max_len, kHead),
       loader::load_tp(c1, snap, {1, runtime::kTpDefaultCrossing}, max_len, kHead)},
      max_len, {}, int8 ? runtime::KvCache::Int8 : runtime::KvCache::Bf16));
  e->set_prefill_backend(int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0);
  e->set_prefill_chunk_cap(std::min(rows, 4096u));
  e->prepare_prefill();
  const auto row = [e] {
    Row r = e->read_logits();
    r.resize(model::Qwen35::kVocabUsed);
    return r;
  };
  return {[e, row](const Ids& p) { e->reset(); e->prefill(p); return row(); },
          [e, row](uint32_t id) { e->ingest({id}); return row(); }};
}

Tp inkling(l0::Context& c0, l0::Context& c1, const loader::Inkling2Checkpoint& ck, uint32_t max_len, uint32_t rows,
           bool int8) {
  namespace ink = runtime::inkling2;
  const uint32_t r = std::min(rows, 4096u);
  auto e = std::make_shared<ink::TpEngine>(c0, c1, ck, max_len, false, r, int8, int8);
  return {[e, r](const Ids& p) {
            e->reset();
            e->prefill(p, r);
            Row l(model::Inkling2Desc::vocab_used);
            e->read_prefill_logits(l);
            return l;
          },
          [e](uint32_t id) {
            e->verify(std::span<const uint32_t>(&id, 1));
            Row l(model::Inkling2Desc::vocab_used);
            e->read_logits(0, l);
            e->commit(1);
            return l;
          }};
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: probe_tp_kl <model> <G> <ids file>[:<len>]... [--max-len N] [--rows N] [--tail N]\n");
    return 2;
  }
  const uint32_t G = uint32_t(std::stoul(argv[2]));
  uint32_t max_len = 66560, rows = 8192, tail = 0;
  std::vector<std::pair<std::string, Ids>> prompts;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    const auto num = [&] { return uint32_t(std::stoul(argv[++i])); };
    if (a == "--max-len" && i + 1 < argc) max_len = num();
    else if (a == "--rows" && i + 1 < argc) rows = num();
    else if (a == "--tail" && i + 1 < argc) tail = num();
    else {
      const size_t c = a.rfind(':');
      std::ifstream in(a.substr(0, c));
      Ids ids;
      for (uint32_t x; in >> x;) ids.push_back(x);
      if (c != std::string::npos) ids.resize(std::min(ids.size(), size_t(std::stoul(a.substr(c + 1)))));
      if (ids.empty() || ids.size() + G > max_len) throw std::runtime_error("probe_tp_kl: " + a + ": no ids, or past --max-len");
      prompts.emplace_back(a.substr(a.rfind('/') + 1), std::move(ids));
    }
  }
  l0::Context c0(0u), c1(c0, 1u);
  const std::string snap = loader::resolve_snapshot(argv[1]);
  std::optional<loader::Inkling2Checkpoint> ink;
  const bool q4 = loader::is_qwen4exp_checkpoint(snap);
  if (!q4 && snap.find("nkling") != std::string::npos) ink.emplace(snap, "");
  const auto load = [&](bool int8) {
    return q4 ? qwen4(c0, c1, snap, max_len, rows, int8)
           : ink ? inkling(c0, c1, *ink, max_len, rows, int8)
                 : qwen38(c0, c1, snap, max_len, rows, int8);
  };
  // every row of an arm: a prompt's G + 1, then its cuts'
  std::vector<Ids> forced(prompts.size());
  const auto arm = [&](const Tp& e, bool greedy) {
    std::vector<std::vector<Row>> out(prompts.size());
    for (size_t p = 0; p < prompts.size(); ++p) {
      const Ids& ids = prompts[p].second;
      out[p].push_back(e.prompt(ids));
      for (uint32_t g = 0; g < G; ++g) {
        if (greedy) forced[p].push_back(top1(out[p].back()));
        out[p].push_back(e.step(forced[p][g]));
      }
      for (uint32_t t = 1; t <= tail && size_t(t) * 97 < ids.size(); ++t)
        out[p].push_back(e.prompt(Ids(ids.begin(), ids.end() - size_t(t) * 97)));
    }
    return out;
  };
  const std::vector<std::vector<Row>> ref = arm(load(false), true);
  for (const int sums : {0, 1}) {
    runtime::prefill::testing::set_tp_i8_sums(sums);
    const std::vector<std::vector<Row>> got = arm(load(true), false);
    std::vector<double> all;
    uint32_t same = 0;
    const auto line = [&](const std::string& name, std::vector<double> k, uint32_t agree) {
      std::sort(k.begin(), k.end());
      double sum = 0;
      for (double v : k) sum += v;
      std::printf("KL %s sums | %-28s | top-1 %u/%zu | mean %.3e | median %.3e | worst %.3e\n", sums ? "int8" : "bf16",
                  name.c_str(), agree, k.size(), sum / double(k.size()), k[k.size() / 2], k.back());
    };
    for (size_t p = 0; p < prompts.size(); ++p) {
      std::vector<double> k;
      uint32_t agree = 0;
      for (size_t r = 0; r < ref[p].size(); ++r) {
        k.push_back(kl(ref[p][r], got[p][r]));
        agree += top1(ref[p][r]) == top1(got[p][r]);
      }
      line(prompts[p].first, k, agree);
      all.insert(all.end(), k.begin(), k.end());
      same += agree;
    }
    line("total", all, same);
  }
  return 0;
}
