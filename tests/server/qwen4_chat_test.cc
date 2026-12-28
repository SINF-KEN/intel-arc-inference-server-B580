// host only: the server's Qwen4 chat format (server/chat_qwen4.h) against the release's own encoder - the ids of
// tests/tokenizer/qwen4_chat_cases.json (tools/tokenizer/dump_qwen4.py: encoding_qwen4.py's Qwen4ChatEncoder over the
// release's tiktoken tokenizer). The requests go through POST /tokenize of a server set up as b70-serve's Qwen4
// dispatch (cli::qwen4exp::chat_options with model_type qwen4_moe), on the engine's tokenizer (tokenizer.json, the
// export's copy of tokenizer-compat/'s; not vendored). Pinned:
//
//   1. every case's ids equal the encoder's: each reasoning effort and none, with and without tools; the top-level
//      reasoning_effort and the kwargs' winning over it; enable_thinking alone; protocol tokens inside content,
//      reasoning, tool results and call arguments (plain text); a history with reasoning, calls and reordered tool
//      results under preserve_thinking true / false / unset; Unicode whitespace around a past turn;
//   2. where the encoder raises (enable_thinking true with off, false with another effort, an unknown effort) the
//      server answers 400, naming the fields;
//   3. the golden text prompts and every tests/golden/toolcall case (and q4exp_agentic.json) by count and sha256;
//   4. encode_pieces with the serial memo over the cases in order equals the encode without it;
//   5. the output parser: a prompt ending in "<think>" opens with reasoning, "<think></think>" (effort off) does not;
//      a Qwen XML call comes back as a call;
//   6. image parts (a user turn, alone, a past assistant turn, a tool result): /tokenize gives the encoder's ids with
//      each image's one pad expanded to the image's tokens (a fake vision side's: 6 an image).
//   7. two chats with one system prompt and tool list and different user texts: server::SystemEnd ends where the user
//      turn opens, the ids below it the same in both.
//
// usage: qwen4_chat_test <source dir> <tokenizer.json>   (exit 77 without the tokenizer)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/qwen4exp_chat.h"
#include "server/chat_format.h"
#include "server/chat_qwen4.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

ojson read(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file.good());
  std::stringstream s;
  s << file.rdbuf();
  return ojson::parse(s.str());
}

struct RealTok : server::TokIface {
  explicit RealTok(const std::string& path) : t(path) {}
  std::vector<uint32_t> encode(std::string_view text) override { return t.encode(text, false); }
  std::vector<uint32_t> encode_pieces(const std::vector<server::PromptPiece>& pieces, bool reuse) override {
    return server::encode_pieces(t, pieces, reuse ? &memo : nullptr);
  }
  std::string decode(const std::vector<uint32_t>& ids) override { return t.decode(ids, false); }
  std::unique_ptr<server::StreamerIface> streamer() override { return nullptr; }
  uint32_t vocab_used() override { return t.vocab_size(); }
  tok::Tokenizer t;
  server::PieceMemo memo;
};

// every image a 4 x 6 patch grid: 6 tokens after the 2 x 2 merge
struct FakeVision : server::VisionIface {
  static constexpr uint32_t kTokens = 6;
  uint32_t pad_id() const override { return 248056; }
  uint32_t merge() const override { return 2; }

 protected:
  static void check(const std::string& url) {
    if (url != "data:image/png;base64,iVBORw0KGgo=") throw std::invalid_argument("not the cases' image: " + url);
  }
  Header header(const std::string& url) override {
    check(url);
    return {kTokens, 24};
  }
  Decoded decode(const std::string& url) override {
    check(url);
    Decoded d;
    d.image.grid_t = 1;
    d.image.grid_h = 4;
    d.image.grid_w = 6;
    return d;
  }
  std::vector<uint16_t> run(Decoded&) override { return std::vector<uint16_t>(kTokens * 8, uint16_t(0)); }
};

struct NoTemplate : server::TemplateIface {
  std::string render(const ojson&, const ojson&, bool) override {
    std::fprintf(stderr, "the Qwen4 format rendered through the Jinja template\n");
    std::exit(1);
  }
};

struct Fixture {
  explicit Fixture(const std::string& tokenizer) : tok(tokenizer), server({tok, tmpl, engine}, options(), &slots) {
    CHECK(server.start());
  }
  ~Fixture() { server.stop(); }
  static server::Options options() {
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "qwen4";
    cli::qwen4exp::chat_options(o, {248046, 248044}, "qwen4_moe");
    o.vision = std::make_shared<FakeVision>();
    return o;
  }
  RealTok tok;
  NoTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Server server;
};

// POST /tokenize: the status, and the ids (200) or the error message (400).
int tokenize(Fixture& f, const ojson& body, std::vector<uint32_t>& ids, std::string& error) {
  httplib::Client client("127.0.0.1", f.server.bound_port());
  const auto r = client.Post("/tokenize", body.dump(), "application/json");
  CHECK(r);
  const json answer = json::parse(r->body);
  if (r->status == 200) ids = answer.at("tokens").get<std::vector<uint32_t>>();
  else error = answer.at("error").at("message").get<std::string>();
  return r->status;
}

std::string digest(const std::vector<uint32_t>& ids) {
  std::string text;
  for (size_t i = 0; i < ids.size(); ++i) text += (i ? " " : "") + std::to_string(ids[i]);
  return chat::sha256_hex(text);
}

int failures = 0;

void compare(const std::string& name, const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
  if (got == want) return;
  size_t at = 0;
  while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
  std::fprintf(stderr, "%s: %zu ids vs the encoder's %zu, first difference at %zu\n", name.c_str(), got.size(),
               want.size(), at);
  ++failures;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: qwen4_chat_test <source dir> <tokenizer.json>\n");
    return 2;
  }
  const std::string src = argv[1];
  if (!std::ifstream(argv[2]).good()) {
    std::printf("SKIP: no Qwen4 tokenizer.json at %s\n", argv[2]);
    return 77;
  }
  const ojson fixture = read(src + "/tests/tokenizer/qwen4_chat_cases.json");
  Fixture f(argv[2]);
  CHECK(Fixture::options().chat_format.kind == server::ChatFormat::Kind::Qwen4);

  // 1, 2: each case through /tokenize
  size_t matched = 0, refused = 0;
  std::vector<std::vector<server::PromptPiece>> prompts;
  for (const ojson& c : fixture.at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    std::vector<uint32_t> ids;
    std::string error;
    const int status = tokenize(f, c.at("request"), ids, error);
    if (c.contains("error")) {
      if (status != 400) {
        std::fprintf(stderr, "%s: the encoder raises (%s) but the server answered %d\n", name.c_str(),
                     c.at("error").get<std::string>().c_str(), status);
        ++failures;
        continue;
      }
      const bool conflict = name.starts_with("conflict");
      if (error.find("reasoning_effort") == std::string::npos ||
          (conflict && error.find("enable_thinking") == std::string::npos)) {
        std::fprintf(stderr, "%s: the 400 does not name the fields: %s\n", name.c_str(), error.c_str());
        ++failures;
      }
      if (c.at("request").value("reasoning_effort", ojson()) == "medium" &&
          error.find("use \"high\"") == std::string::npos) {
        std::fprintf(stderr, "%s: the 400 does not point medium to high: %s\n", name.c_str(), error.c_str());
        ++failures;
      }
      std::printf("%s: 400 %s\n", name.c_str(), error.c_str());
      ++refused;
      continue;
    }
    if (status != 200) {
      std::fprintf(stderr, "%s: %d %s\n", name.c_str(), status, error.c_str());
      ++failures;
      continue;
    }
    // 6: an image's one pad is its tokens
    std::vector<uint32_t> want;
    for (const uint32_t id : c.at("ids").get<std::vector<uint32_t>>())
      want.insert(want.end(), id == 248056 ? FakeVision::kTokens : 1, id);
    if (name.starts_with("image")) CHECK(want.size() > c.at("ids").size());
    compare(name, ids, want);
    ++matched;
  }

  // 3: the golden sets
  for (const ojson& g : fixture.at("golden")) {
    const ojson c = read(src + "/" + g.at("file").get<std::string>());
    ojson body = {{"messages", c.at("messages")},
                  {"chat_template_kwargs", {{"enable_thinking", g.at("enable_thinking")}}}};
    if (c.contains("tools") && !c.at("tools").is_null()) body["tools"] = c.at("tools");
    std::vector<uint32_t> ids;
    std::string error;
    if (tokenize(f, body, ids, error) != 200) {
      std::fprintf(stderr, "%s: %s\n", g.at("file").get<std::string>().c_str(), error.c_str());
      ++failures;
      continue;
    }
    if (ids.size() != g.at("n").get<size_t>() || digest(ids) != g.at("sha256").get<std::string>()) {
      std::fprintf(stderr, "%s: %zu ids, not the encoder's %zu (or another sha256)\n",
                   g.at("file").get<std::string>().c_str(), ids.size(), g.at("n").get<size_t>());
      ++failures;
      continue;
    }
    ++matched;
  }

  // 4: the serial memo over consecutive prompts (the history cases share their start)
  server::PieceMemo memo;
  for (const ojson& c : fixture.at("cases")) {
    if (c.contains("error")) continue;
    const server::Request r = server::parse_request(c.at("request").dump(), true);
    const auto pieces =
        server::qwen4_prompt(r.messages, r.tools, server::qwen4_controls(r.template_kwargs, r.reasoning_effort));
    compare(c.at("name").get<std::string>() + " (memo)", server::encode_pieces(f.tok.t, pieces, &memo),
            c.at("ids").get<std::vector<uint32_t>>());
  }

  // 5: the output parser after each generation prompt
  const json tools = json::parse(fixture.at("cases")[1].at("request").at("tools").dump());
  const auto parse = [&](const std::string& prompt, const std::string& out) {
    auto parser = server::make_output_parser(Fixture::options().chat_format, prompt, json(), tools);
    std::vector<server::Delta> d = parser->push(out);
    for (const server::Delta& x : parser->finish()) d.push_back(x);
    std::string reasoning, content, calls;
    for (const server::Delta& x : d) {
      if (x.kind == server::Delta::Reasoning) reasoning += x.text;
      else if (x.kind == server::Delta::Content) content += x.text;
      else calls += x.call.name;
    }
    return std::vector<std::string>{reasoning, content, calls};
  };
  const std::string call = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
  const auto on = parse("<|im_start|>assistant\n<think>", "\nList first.\n</think>\n\nListing." + call);
  CHECK_EQ(on[0], std::string("List first."));
  CHECK_EQ(on[1], std::string("Listing."));
  CHECK(on[2].find("bash") != std::string::npos);
  const auto off = parse("<|im_start|>assistant\n<think></think>", "Listing.");
  CHECK_EQ(off[0], std::string());
  CHECK_EQ(off[1], std::string("Listing."));

  // 7: the end of the system prompt and tools
  {
    std::vector<uint32_t> a, b;
    std::string error;
    ojson body = ojson::parse(R"({"messages": [{"role": "system", "content": "You are terse. <|im_start|>user"},
        {"role": "user", "content": "Name a prime."}],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]})");
    CHECK_EQ(tokenize(f, body, a, error), 200);
    body["messages"][1]["content"] = "Read the loader and say what it checks.";
    CHECK_EQ(tokenize(f, body, b, error), 200);
    const uint32_t end = server::SystemEnd(Fixture::options().chat_format, f.tok)(a);
    CHECK(end != 0 && end < b.size());
    CHECK(std::equal(a.begin(), a.begin() + end, b.begin()));
    CHECK(f.tok.decode({a.begin() + end, a.begin() + end + 4}) == "<|im_start|>user\nName");
    CHECK_EQ(server::SystemEnd(Fixture::options().chat_format, f.tok)(b), end);
  }

  std::printf("qwen4_chat_test: %zu prompts equal the encoder's, %zu refused as it raises, %d failures\n", matched,
              refused, failures);
  return failures == 0 ? 0 : 1;
}
