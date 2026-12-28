// Muse Glimmer 1.5 tokenizer and template parity (tok::Tokenizer + chat::Template against Python tokenizers and
// transformers Jinja2, dumped by tools/tokenizer/dump_muse15.py into tests/tokenizer/muse15_tokenizer.json):
//   muse15_tokenizer_test <tests/tokenizer> <template dir> <tokenizer.json>
// Without tokenizer.json (or B70_MUSE15_TOKENIZER_JSON): SKIP (77).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/streamer.h"
#include "tokenizer/tokenizer.h"

namespace {

using json = nlohmann::json;

bool exists(const std::string& path) { return std::ifstream(path).good(); }

std::string slurp(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file.good());
  std::stringstream contents;
  contents << file.rdbuf();
  return contents.str();
}

std::vector<uint32_t> ids_of(const json& array) { return array.get<std::vector<uint32_t>>(); }

uint64_t fnv1a64(const uint8_t* data, size_t n, uint64_t h) {
  for (size_t i = 0; i < n; ++i) h = (h ^ data[i]) * 0x100000001b3ull;
  return h;
}

std::string hex64(uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

std::string streamed(const tok::Tokenizer& t, const std::vector<uint32_t>& ids) {
  tok::Streamer s(t);
  std::string out;
  for (uint32_t id : ids) out += s.push(id);
  return out + s.flush();
}

std::vector<std::string> corpus_lines(const std::string& path) {
  const std::string all = slurp(path);
  std::vector<std::string> out;
  size_t b = 0;
  for (size_t i = 0; i < all.size(); ++i) {
    if (all[i] == '\n') {
      out.emplace_back(all, b, i - b);
      b = i + 1;
    }
  }
  if (b < all.size()) out.emplace_back(all, b);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: muse15_tokenizer_test <tests/tokenizer> <template dir> <tokenizer.json>\n");
    return 2;
  }
  const std::string dir = argv[1], tmpl_dir = argv[2];
  const char* env = std::getenv("B70_MUSE15_TOKENIZER_JSON");
  const std::string path = env != nullptr && *env != '\0' ? env : argv[3];
  if (!exists(path)) {
    std::printf("muse15_tokenizer_test: SKIP (no %s; set B70_MUSE15_TOKENIZER_JSON)\n", path.c_str());
    return 77;
  }
  const json facts = json::parse(slurp(dir + "/muse15_tokenizer.json"));
  const tok::Tokenizer t(path);
  CHECK_EQ(t.vocab_size(), facts.at("vocab_size_with_added").get<uint32_t>());
  CHECK_EQ(t.vocab_size(), 202048u);
  for (const auto& [tag, id] : facts.at("tag_ids").items()) {
    CHECK(t.encode(tag, false) == std::vector<uint32_t>{id.get<uint32_t>()});
    CHECK_EQ(t.decode({id.get<uint32_t>()}, false), tag);
  }

  int bad = 0;
  for (const json& c : facts.at("cases")) {
    const std::string text = c.at("text");
    const std::vector<uint32_t> want = ids_of(c.at("ids"));
    const bool enc = t.encode(text, false) == want;
    const bool enc_sp = t.encode(text, true) == ids_of(c.at("ids_special"));
    const std::string dec = t.decode(want, false);
    const bool dec_ok = dec == c.at("decoded").get<std::string>();
    const bool dec_skip_ok = t.decode(want, true) == c.at("decoded_skip").get<std::string>();
    const bool stream_ok = streamed(t, want) == dec;
    if (!(enc && enc_sp && dec_ok && dec_skip_ok && stream_ok)) {
      std::fprintf(stderr, "case mismatch: enc=%d enc_sp=%d dec=%d dec_skip=%d stream=%d\n", enc, enc_sp, dec_ok,
                   dec_skip_ok, stream_ok);
      ++bad;
    }
  }
  std::printf("text set: %zu cases, %d mismatches\n", facts.at("cases").size(), bad);

  const std::vector<std::string> lines = corpus_lines(dir + "/corpus.txt");
  int cbad = 0;
  for (const json& chunk : facts.at("corpus_chunks")) {
    const size_t first = chunk.at("first"), n = chunk.at("lines");
    uint64_t he = 0xcbf29ce484222325ull, hd = 0xcbf29ce484222325ull;
    size_t ids = 0;
    for (size_t i = first; i < first + n; ++i) {
      const std::vector<uint32_t> got = t.encode(lines[i], false);
      ids += got.size();
      std::vector<uint8_t> le;
      for (uint32_t id : got)
        for (int s = 0; s < 32; s += 8) le.push_back(static_cast<uint8_t>(id >> s));
      for (int k = 0; k < 4; ++k) le.push_back(0xFF);
      he = fnv1a64(le.data(), le.size(), he);
      std::string text = t.decode(got, false);
      text.push_back('\0');
      hd = fnv1a64(reinterpret_cast<const uint8_t*>(text.data()), text.size(), hd);
    }
    if (ids != chunk.at("ids").get<size_t>() || hex64(he) != chunk.at("encode_fnv1a64").get<std::string>() ||
        hex64(hd) != chunk.at("decode_fnv1a64").get<std::string>()) {
      ++cbad;
    }
  }
  std::printf("corpus: %zu lines, %d chunk mismatches\n", lines.size(), cbad);
  bad += cbad;

  const chat::Template tmpl(tmpl_dir);
  const json spec = json::parse(slurp(dir + "/muse15_template_cases.json"));
  int rbad = 0;
  for (const json& r : facts.at("renders")) {
    const std::string name = r.at("case");
    const json* found = nullptr;
    for (const json& c : spec.at("cases"))
      if (c.at("name") == name) found = &c;
    CHECK(found != nullptr);
    json tools = found->at("tools");
    if (tools.is_array()) {
      json named = json::array();
      for (const json& n : tools) named.push_back(spec.at("tools").at(n.get<std::string>()));
      tools = named;
    }
    const std::vector<uint32_t> got =
        t.encode(tmpl.render(found->at("messages"), tools, true, found->at("kwargs")), false);
    if (got != ids_of(r.at("ids"))) {
      std::fprintf(stderr, "render %s: %zu ids (want %zu)\n", name.c_str(), got.size(), r.at("ids").size());
      ++rbad;
    }
  }
  std::printf("renders: %zu, %d mismatches\n", facts.at("renders").size(), rbad);
  bad += rbad;
  CHECK_EQ(bad, 0);
  std::printf("muse15_tokenizer_test OK\n");
  return 0;
}
