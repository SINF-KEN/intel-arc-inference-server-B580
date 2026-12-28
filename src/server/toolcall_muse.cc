#include "server/toolcall_muse.h"

#include <algorithm>
#include <tuple>
#include <utility>

namespace server {
namespace {

using muse_mark::kEnd;
using muse_mark::kEom;
using muse_mark::kEot;
using muse_mark::kLead;
using muse_mark::kMessage;
using muse_mark::kStart;

const std::string kBlock = "<atem:function_calls>", kBlockEnd = "</atem:function_calls>",
                  kInvoke = "<atem:invoke name=\"", kInvokeEnd = "</atem:invoke>",
                  kParam = "<atem:parameter name=\"", kParamEnd = "</atem:parameter>";
const char* const kSpace = " \t\r\n";

// The first marker code of `s` from `at` on: its position (npos: none) and the code (a copy: the callers erase).
std::pair<size_t, std::string> first_mark(const std::string& s, size_t at = 0) {
  const size_t p = s.find(kLead, at);
  if (p == std::string::npos || p + 1 >= s.size()) return {std::string::npos, {}};
  return {p, s.substr(p, 2)};
}

std::string trim(const std::string& s) {
  const size_t a = s.find_first_not_of(kSpace), b = s.find_last_not_of(kSpace);
  return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// A name as the model wrote it in an attribute: the template's esc_attr entities read back.
std::string unescape_attr(const std::string& s) {
  static const std::pair<const char*, char> kEntities[] = {
      {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}, {"&amp;", '&'}};
  std::string out;
  for (size_t i = 0; i < s.size();) {
    bool hit = false;
    for (const auto& [entity, ch] : kEntities) {
      if (s.compare(i, std::char_traits<char>::length(entity), entity) != 0) continue;
      out += ch;
      i += std::char_traits<char>::length(entity);
      hit = true;
      break;
    }
    if (!hit) out += s[i++];
  }
  return out;
}

// The request's tool named `name` (null: none).
const nlohmann::json* tool_of(const std::string& name, const nlohmann::json& tools) {
  if (!tools.is_array()) return nullptr;
  for (const nlohmann::json& tool : tools) {
    if (!tool.is_object()) continue;
    const nlohmann::json& fn = tool.contains("function") ? tool.at("function") : tool;
    if (fn.is_object() && fn.contains("name") && fn.at("name") == name) return &fn;
  }
  return nullptr;
}

// The request's tool that `name` means: itself, or - when no tool has that name and one has the name after its last
// dot ("functions.grep", "grep.grep") - that tool.
std::string tool_name(const std::string& name, const nlohmann::json& tools) {
  const size_t dot = name.rfind('.');
  if (dot == std::string::npos || tool_of(name, tools) || !tool_of(name.substr(dot + 1), tools)) return name;
  return name.substr(dot + 1);
}

// A call message's body read from its first byte to its last (toolcall_muse.h). A value's end is tried at each of
// its close tags: first those that leave the value's own markup balanced, in their order, then the others, so the
// first reading that reaches the body's end is taken.
class BlockReader {
 public:
  struct Call {
    std::string name;
    std::vector<std::pair<std::string, std::string>> args;   // as written, in order
  };
  BlockReader(const std::string& body, const nlohmann::json& tools) : b_(body), tools_(tools) {}
  bool read() { return invokes(kBlock.size()); }
  std::vector<Call> calls;

 private:
  // The markup a value holds up to some point: the opens its closes have not met, per tag, and whether a close came
  // with no open before it. Balanced: every open closed inside the value and no such close.
  struct Markup {
    uint32_t params = 0, invokes = 0;
    bool loose = false;
    bool balanced() const { return !loose && params == 0 && invokes == 0; }
  };
  bool at(size_t p, const std::string& tag) const { return b_.compare(p, tag.size(), tag) == 0; }
  // `m` over [from, to), which ends before a parameter's close tag or at the body's end
  void scan(Markup& m, size_t from, size_t to) const {
    for (size_t p = b_.find('<', from); p < to; p = b_.find('<', p + 1)) {
      if (at(p, kParam)) ++m.params;
      else if (at(p, kInvoke)) ++m.invokes;
      else if (at(p, kInvokeEnd) && m.invokes) --m.invokes;
      else if (at(p, kInvokeEnd)) m.loose = true;
    }
  }
  // from `p`: invokes, then the block's close or the body's end
  bool invokes(size_t p) {
    p = b_.find_first_not_of(kSpace, p);
    if (p == std::string::npos) return !calls.empty();
    if (at(p, kBlockEnd))
      return !calls.empty() && b_.find_first_not_of(kSpace, p + kBlockEnd.size()) == std::string::npos;
    if (!at(p, kInvoke)) return false;
    const size_t q = b_.find("\">", p + kInvoke.size());
    if (q == std::string::npos) return false;
    std::string name = unescape_attr(b_.substr(p + kInvoke.size(), q - p - kInvoke.size()));
    if (name.empty() || name.find_first_of(" \t\r\n\"<>") != std::string::npos) return false;
    calls.push_back({tool_name(name, tools_), {}});
    if (params(q + 2)) return true;
    calls.pop_back();
    return false;
  }
  // from `p` inside the last call's invoke: parameters, then its close and what follows
  bool params(size_t p) {
    p = b_.find_first_not_of(kSpace, p);
    if (p == std::string::npos) return false;
    if (at(p, kInvokeEnd)) return invokes(p + kInvokeEnd.size());
    if (!at(p, kParam)) return false;
    const size_t ke = b_.find("\">", p + kParam.size());
    if (ke == std::string::npos) return false;
    const std::string key = unescape_attr(b_.substr(p + kParam.size(), ke - p - kParam.size()));
    const size_t mine = calls.size() - 1;
    for (const bool balanced : {true, false}) {
      Markup m;
      for (size_t from = ke + 2, ve;; from = ve + kParamEnd.size()) {
        ve = b_.find(kParamEnd, from);
        if (ve == std::string::npos) break;
        scan(m, from, ve);
        const size_t next = b_.find_first_not_of(kSpace, ve + kParamEnd.size());
        if (m.balanced() == balanced && next != std::string::npos && (at(next, kParam) || at(next, kInvokeEnd))) {
          if (++steps_ > kSteps) return false;
          calls[mine].args.emplace_back(key, b_.substr(ke + 2, ve - ke - 2));
          if (params(ve + kParamEnd.size())) return true;
          calls.resize(mine + 1);
          calls[mine].args.pop_back();
          if (steps_ > kSteps) return false;
        }
        // this close is the value's text from here on
        if (m.params) --m.params;
        else if (balanced) break;   // no later end leaves it balanced
        else m.loose = true;
      }
    }
    return false;
  }

  static constexpr uint32_t kSteps = 20000;   // the value ends tried; past it the body is not read as calls
  const std::string& b_;
  const nlohmann::json& tools_;
  uint32_t steps_ = 0;
};

// `body` as calls, typed by the tools' schemas; false when it does not read as calls to its end.
bool parse_atem(const std::string& body, const nlohmann::json& tools, std::vector<ToolCall>& calls) {
  const std::string b = trim(body);
  if (!b.starts_with(kBlock)) return false;
  BlockReader reader(b, tools);
  if (!reader.read()) return false;
  for (const BlockReader::Call& c : reader.calls) {
    ToolCall call;
    call.name = c.name;
    call.arguments = nlohmann::ordered_json::object();
    for (const auto& [key, value] : c.args) call.arguments[key] = convert_value(value, c.name, key, tools);
    calls.push_back(std::move(call));
  }
  return true;
}

// The body so far may still open a call block: it is white space and a prefix of the block's open tag, or begins
// with the tag.
bool may_call(const std::string& body) {
  const size_t a = body.find_first_not_of(kSpace);
  if (a == std::string::npos) return true;
  const std::string_view text = std::string_view(body).substr(a);
  return text.size() < kBlock.size() ? kBlock.starts_with(text) : text.starts_with(kBlock);
}

}  // namespace

std::string muse_marked(std::string_view text) {
  static const std::pair<std::string_view, std::string_view> kMarkers[] = {
      {"<|start|>", kStart}, {"<|message|>", kMessage}, {"<|eom|>", kEom}, {"<|eot|>", kEot}, {"<|end_of_text|>", kEnd}};
  std::string out;
  for (size_t i = 0; i < text.size();) {
    bool hit = false;
    for (const auto& [marker, code] : kMarkers) {
      if (text.substr(i, marker.size()) != marker) continue;
      out += code;
      i += marker.size();
      hit = true;
      break;
    }
    if (!hit) out += text[i++];
  }
  return out;
}

MuseOutputStream::MuseOutputStream(nlohmann::json tools, bool in_content)
    : state_(in_content ? State::Body : State::Header),
      kind_(Kind::Content),
      tools_(std::move(tools)),
      seed_(new_call_seed()) {}

std::vector<Delta> MuseOutputStream::push(const std::string& piece) {
  buf_ += piece;
  std::vector<Delta> out;
  run(out, false, false);
  return out;
}

OutputParser::Run MuseOutputStream::read_run(const std::string&, size_t) const {
  Run run;
  run.kind = Run::Dead;
  return run;
}

std::vector<Delta> MuseOutputStream::finish(bool eos) {
  std::vector<Delta> out;
  run(out, true, eos);
  return out;
}

// `message`: the text is a message's (not text outside one), so an empty line parts it from an earlier message's.
void MuseOutputStream::emit(std::vector<Delta>& out, Delta::Kind kind, std::string text, bool message) {
  for (size_t p; (p = text.find(kLead)) != std::string::npos;) text.erase(p, 2);   // a marker's code is never text
  if (text.empty()) return;
  if (kind == Delta::Content && message) {
    if (fresh_ && said_) text.insert(0, "\n\n");
    fresh_ = false;
  }
  if (!out.empty() && out.back().kind == kind && kind != Delta::Call) {
    out.back().text += text;
    return;
  }
  Delta d;
  d.kind = kind;
  d.text = std::move(text);
  out.push_back(std::move(d));
}

void MuseOutputStream::end_message() {
  if (!fresh_) said_ = true;
  fresh_ = true;
}

// `cut`: the length ended the message, which then gives nothing.
void MuseOutputStream::close_call(std::vector<Delta>& out, bool cut) {
  std::vector<ToolCall> calls;
  if (!cut && parse_atem(call_, tools_, calls)) {
    for (ToolCall& call : calls) {
      Delta d;
      d.kind = Delta::Call;
      d.call = std::move(call);
      d.call.id = make_call_id(seed_, calls_);
      d.index = calls_++;
      out.push_back(std::move(d));
    }
  } else if (!cut) {
    emit(out, Delta::Content, call_);
  }
  call_.clear();
}

void MuseOutputStream::run(std::vector<Delta>& out, bool final, bool eos) {
  for (;;) {
    if (state_ == State::Between) {
      // text outside a message is content from its first byte that is not white space, up to the next marker
      const auto [p, mark] = first_mark(buf_);
      std::string text = buf_.substr(0, p);
      if (!drift_) {
        text.erase(0, std::min(text.find_first_not_of(kSpace), text.size()));
        drift_ = !text.empty();
      }
      if (drift_) emit(out, Delta::Content, text, /*message=*/false);
      if (p == std::string::npos) {
        buf_.clear();
        return;
      }
      buf_.erase(0, p + 2);
      if (mark == kStart) {
        header_.clear();
        drift_ = false;
        state_ = State::Header;
      }
      continue;
    }
    if (state_ == State::Header) {
      const auto [p, mark] = first_mark(buf_);
      header_ += buf_.substr(0, p);
      buf_.erase(0, std::min(p, buf_.size()));
      if (header_.size() > kHeaderMax || header_.find('\n') != std::string::npos) {
        // no header: text, as written, to the message's end
        kind_ = Kind::Content;
        emit(out, Delta::Content, header_);
        header_.clear();
        state_ = State::Body;
        continue;
      }
      if (p == std::string::npos) return;   // also a header the end of generation cut: nothing of it is an answer
      const bool message = mark == kMessage, start = mark == kStart;
      buf_.erase(0, 2);
      if (!message) {   // the header ended with no message
        header_.clear();
        if (!start) state_ = State::Between;
        continue;
      }
      const size_t to = header_.find("to=");
      const std::string recipient = to == std::string::npos ? std::string() : trim(header_.substr(to + 3));
      // a message to a tool is a call; so is one that names no recipient and opens a call block
      kind_ = recipient == "self" ? Kind::Reasoning
              : recipient == "user" || recipient == "commentary" || !parse_calls_ ? Kind::Content
                                                                                  : Kind::Call;
      state_ = State::Body;
      continue;
    }
    // Body: to the first marker that is no message marker
    auto [p, mark] = first_mark(buf_);
    while (p != std::string::npos && mark == kMessage) std::tie(p, mark) = first_mark(buf_, p + 2);
    const bool start = mark == kStart;
    const std::string text = buf_.substr(0, p);
    buf_.erase(0, std::min(p, buf_.size()));
    if (kind_ == Kind::Call) {
      call_ += text;
      if (!may_call(call_)) {   // no call block: the message is content from its first byte
        emit(out, Delta::Content, call_);
        call_.clear();
        kind_ = Kind::Content;
      }
    } else {
      emit(out, kind_ == Kind::Reasoning ? Delta::Reasoning : Delta::Content, text);
    }
    if (p == std::string::npos) {
      // the end of generation inside a call: an EOS (<|eot|>, which the parser never sees) closed the message; the
      // length cut it
      if (final && kind_ == Kind::Call) close_call(out, !eos);
      return;
    }
    if (!start) buf_.erase(0, 2);   // a start marker ends the body and opens the next header
    if (kind_ == Kind::Call) close_call(out, false);
    end_message();
    state_ = State::Between;
  }
}

ParsedOutput parse_output_muse(const std::string& text, const nlohmann::json& tools, bool in_content) {
  MuseOutputStream stream(tools, in_content);
  ParsedOutput out;
  auto apply = [&](const std::vector<Delta>& ds) {
    for (const Delta& d : ds) {
      if (d.kind == Delta::Reasoning)
        out.reasoning += d.text;
      else if (d.kind == Delta::Content)
        out.content += d.text;
      else
        out.tool_calls.push_back(d.call);
    }
  };
  apply(stream.push(muse_marked(text)));
  apply(stream.finish());
  return out;
}

}  // namespace server
