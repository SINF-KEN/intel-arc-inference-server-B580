// Structured output's mask on a real vocabulary (Qwen4-35B-A3B's tokenizer, 248,077 ids; exit 77 without it in the HF
// cache): the byte-level token table against the tokenizer's own decode, and the cost of a row's grammar - the whole
// mask cold (the request's first visit of a state) and warm, the 64 candidates' check, and filter_probs over a whole
// row with and without the grammar.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "loader/snapshot.h"
#include "server/grammar.h"
#include "server/spec_accept.h"
#include "server/structured_output.h"
#include "tokenizer/tokenizer.h"

namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string snap;
  try {
    snap = loader::resolve_snapshot(argc > 1 ? argv[1] : "urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ",
                                    "tokenizer.json");
  } catch (const std::exception& e) {
    std::printf("grammar_mask_test: skipped (%s)\n", e.what());
    return 77;
  }
  tok::Tokenizer t(snap + "tokenizer.json");
  std::ifstream in(snap + "tokenizer.json");
  const nlohmann::json tj = nlohmann::json::parse(in);
  const uint32_t vocab = t.vocab_size();
  auto t0 = std::chrono::steady_clock::now();
  const auto table = server::grammar::TokenTable::byte_level(tj, vocab, [&](uint32_t id) { return t.id_to_token(id); });
  std::printf("token table: %u ids (%zu markers) in %.1f ms\n", vocab, table->markers.size(), ms_since(t0));
  CHECK(table != nullptr);
  // every id's bytes, decoded together, are the tokenizer's decode of them
  std::mt19937 rng(1);
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<uint32_t> ids;
    std::string bytes;
    for (int i = 0; i < 12; ++i) {
      const uint32_t id = rng() % 248044;   // below the added tokens
      ids.push_back(id);
      bytes += table->bytes[id];
    }
    const std::string text = t.decode(ids);
    if (text.find("\xEF\xBF\xBD") == std::string::npos) CHECK_EQ(bytes, text);   // no partial UTF-8 at the ends
  }
  const std::vector<uint32_t> think_close = t.encode("</think>");
  CHECK_EQ(think_close.size(), size_t(1));
  CHECK(table->marker[think_close[0]] == 1);

  // the served check's schema: a nested object, an enum, an array and a number
  server::OutputSpec spec;
  spec.out.json = true;
  spec.out.strict = true;
  spec.out.schema = nlohmann::ordered_json::parse(R"({"type":"object","properties":{
      "name":{"type":"string"},"kind":{"enum":["city","town","village"]},
      "tags":{"type":"array","items":{"type":"string"}},"population":{"type":"number"},
      "location":{"type":"object","properties":{"lat":{"type":"number"},"lon":{"type":"number"}},
                  "required":["lat","lon"],"additionalProperties":false}},
      "required":["name","kind","tags","population","location"],"additionalProperties":false})");
  spec.markers.eos = {248046, 248044};
  t0 = std::chrono::steady_clock::now();
  const auto g = server::output_grammar(spec);
  std::printf("grammar: %zu rules in %.2f ms\n", g->rules(), ms_since(t0));

  struct Place {
    const char* name;
    std::string prefix;
  };
  const Place places[] = {{"start", ""},
                          {"a key", "{\"name\": \"Paris\", "},
                          {"in a string", "{\"name\": \"Par"},
                          {"an enum", "{\"name\": \"Paris\", \"kind\": "},
                          {"a number", "{\"name\": \"Paris\", \"kind\": \"city\", \"tags\": [], \"population\": 21"},
                          {"forced key", "{\"name\": \"Paris\", \"ki"}};
  for (const Place& p : places) {
    server::grammar::Constraint c(g, table);
    for (const uint32_t id : t.encode(p.prefix)) c.advance(id);
    CHECK(!c.off());
    t0 = std::chrono::steady_clock::now();
    const server::grammar::Row cold = c.row();
    const std::vector<uint64_t>& bits = cold.bits();
    const double cold_ms = ms_since(t0);
    size_t allowed = 0;
    for (const uint64_t w : bits) allowed += static_cast<size_t>(__builtin_popcountll(w));
    t0 = std::chrono::steady_clock::now();
    const server::grammar::Row warm = c.row();
    (void)warm.bits();
    const double warm_ms = ms_since(t0);
    // the candidates' check: 64 ids
    std::vector<uint32_t> cand(64);
    for (uint32_t& id : cand) id = rng() % vocab;
    t0 = std::chrono::steady_clock::now();
    size_t ok = 0;
    for (int rep = 0; rep < 100; ++rep)
      for (const uint32_t id : cand) ok += warm.allows(id);
    const double cand_us = ms_since(t0) * 1000.0 / 100;
    // a whole row through filter_probs (top-k 20 sampled, top-k 1 greedy-on-host), with and without the grammar
    std::vector<float> row(vocab);
    std::normal_distribution<float> n(0.0f, 3.0f);
    for (float& x : row) x = n(rng);
    server::Sampling s;
    s.greedy = false;
    s.temperature = 0.7f;
    s.top_k = 20;
    t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 20; ++rep) (void)server::filter_probs(row.data(), vocab, s);
    const double plain_ms = ms_since(t0) / 20;
    s.constrain(c);
    t0 = std::chrono::steady_clock::now();
    server::FilteredProbs f;
    for (int rep = 0; rep < 20; ++rep) f = server::filter_probs(row.data(), vocab, s);
    const double masked_ms = ms_since(t0) / 20;
    for (const uint32_t id : f.ids) CHECK(warm.allows(id));
    std::printf("%-12s allowed %7zu of %u ids; whole mask cold %.2f ms, warm %.2f ms; 64 candidates %.1f us; "
                "filter_probs top-k 20 %.2f ms plain, %.2f ms with the grammar\n",
                p.name, allowed, vocab, cold_ms, warm_ms, cand_us, plain_ms, masked_ms);
    (void)ok;
  }
  std::printf("grammar_mask_test: ok\n");
  return 0;
}
