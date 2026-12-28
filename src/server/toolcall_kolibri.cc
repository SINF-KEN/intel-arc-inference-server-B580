#include "server/toolcall_kolibri.h"

#include <algorithm>
#include <iterator>
#include <utility>

namespace server {
namespace {

using json = nlohmann::json;

bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

size_t rtrim_end(const std::string& s) {
  size_t e = s.size();
  while (e > 0 && is_ws(s[e - 1])) --e;
  return e;
}

bool starts_at(const std::string& s, size_t at, const std::string& tag) {
  return s.compare(at, tag.size(), tag) == 0;
}

// The text from `at` to the end is a proper prefix of `tag`.
bool prefix_of(const std::string& s, size_t at, const std::string& tag) {
  const size_t n = s.size() - at;
  return n < tag.size() && tag.compare(0, n, s, at, n) == 0;
}

}  // namespace

KolibriOutputStream::KolibriOutputStream(json tools, std::string think_open, std::string think_close,
                                         std::string call_open, std::string call_close)
    : tools_(std::move(tools)),
      think_open_(std::move(think_open)),
      think_close_(std::move(think_close)),
      call_open_(std::move(call_open)),
      call_close_(std::move(call_close)),
      seed_(new_call_seed()) {}

void KolibriOutputStream::emit(std::vector<Delta>& out, Delta::Kind kind, std::string text) {
  if (text.empty()) return;
  Delta d;
  d.kind = kind;
  d.text = std::move(text);
  out.push_back(std::move(d));
}

// Body text: whitespace after a call skipped, trailing whitespace held (dropped if a call follows,
// emitted with the next non-whitespace byte, or at the end once content was seen). Any split of the
// same text into calls emits the same bytes.
void KolibriOutputStream::content(std::vector<Delta>& out, const std::string& input) {
  std::string text = input;
  if (skip_ws_) {
    size_t b = 0;
    while (b < text.size() && is_ws(text[b])) ++b;
    text.erase(0, b);
    if (text.empty()) return;
    skip_ws_ = false;
  }
  const size_t e = rtrim_end(text);
  if (e == 0) {
    held_ += text;
    return;
  }
  emit(out, Delta::Content, held_ + text.substr(0, e));
  held_ = text.substr(e);
  content_seen_ = true;
}

OutputParser::Run KolibriOutputStream::read_run(const std::string& s, size_t at) const {
  Run run;
  const auto dead = [&run] {
    run.kind = Run::Dead;
    return run;
  };
  for (size_t p = at;;) {
    while (p < s.size() && is_ws(s[p])) ++p;
    if (p == s.size()) {
      if (!run.calls.empty()) run.kind = Run::Calls;
      return run;
    }
    if (prefix_of(s, p, call_open_)) return run;
    if (!starts_at(s, p, call_open_)) return dead();
    p += call_open_.size();
    size_t b = p;
    while (b < s.size() && is_ws(s[b])) ++b;
    if (b < s.size() && s[b] != '{') return dead();
    const size_t j = s.find(call_close_, p);
    if (j == std::string::npos) return run;
    ToolCall c;
    if (!parse_json_call(s.substr(p, j - p), tools_, c) || !names_tool(tools_, c.name)) return dead();
    run.calls.push_back(std::move(c));
    p = j + call_close_.size();
  }
}

void KolibriOutputStream::run(std::vector<Delta>& out, bool final, bool eos) {
  for (;;) {
    switch (state_) {
      case State::Start: {
        // Optional whitespace, then <think> (the model opens its reasoning) or anything else (body).
        size_t i = 0;
        while (i < buf_.size() && is_ws(buf_[i])) ++i;
        if (i == buf_.size()) {
          if (!final) return;
          state_ = State::Body;
          continue;
        }
        if (starts_at(buf_, i, think_open_)) {
          buf_.erase(0, i + think_open_.size());
          state_ = State::ReasoningStart;
          continue;
        }
        if (!final && prefix_of(buf_, i, think_open_)) return;
        state_ = State::Body;
        continue;
      }
      case State::ReasoningStart:
        if (buf_.empty()) {
          if (!final) return;
          state_ = State::Reasoning;
          continue;
        }
        if (buf_.front() == '\n') buf_.erase(0, 1);
        state_ = State::Reasoning;
        continue;
      case State::Reasoning: {
        const size_t i = buf_.find(think_close_);
        if (i != std::string::npos) {
          const std::string part = buf_.substr(0, i);
          const size_t e = rtrim_end(part);
          if (e > 0) emit(out, Delta::Reasoning, held_ + part.substr(0, e));
          held_.clear();
          buf_.erase(0, i + think_close_.size());
          state_ = State::Body;
          skip_ws_ = true;
          continue;
        }
        Run calls;
        const size_t m = find_run(buf_, call_open_, buf_.size(), calls);
        if (final && eos && m != std::string::npos && calls.kind == Run::Calls) {
          const size_t e = rtrim_end(buf_.substr(0, m));
          if (e > 0) emit(out, Delta::Reasoning, held_ + buf_.substr(0, e));
          held_.clear();
          emit_run(out, calls, seed_, calls_, buf_.size() - m);
          buf_.clear();
          state_ = State::Body;
          return;
        }
        if (final) {
          const size_t e = rtrim_end(buf_);
          if (e > 0) emit(out, Delta::Reasoning, held_ + buf_.substr(0, e));
          held_.clear();
          buf_.clear();
          return;
        }
        const size_t keep = m != std::string::npos ? buf_.size() - m
                                                   : std::max(tag_prefix_suffix(buf_, think_close_),
                                                              reads_open_calls() ? tag_prefix_suffix(buf_, call_open_) : 0);
        const std::string safe = buf_.substr(0, buf_.size() - keep);
        buf_.erase(0, safe.size());
        const size_t e = rtrim_end(safe);
        if (e == 0) {
          held_ += safe;
        } else {
          emit(out, Delta::Reasoning, held_ + safe.substr(0, e));
          held_ = safe.substr(e);
        }
        return;
      }
      case State::Body: {
        const size_t i = (parse_calls_ && !call_open_.empty()) ? buf_.find(call_open_) : std::string::npos;
        if (i != std::string::npos) {
          // The whitespace before the call stays held: dropped if the call parses, content if not.
          content(out, buf_.substr(0, i));
          buf_.erase(0, i + call_open_.size());
          state_ = State::Call;
          continue;
        }
        if (final) {
          content(out, buf_);
          buf_.clear();
          if (content_seen_) emit(out, Delta::Content, held_);
          held_.clear();
          return;
        }
        const size_t keep = (parse_calls_ && !call_open_.empty()) ? tag_prefix_suffix(buf_, call_open_) : 0;
        content(out, buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return;
      }
      case State::Call: {
        const size_t j = !call_close_.empty() ? buf_.find(call_close_) : std::string::npos;
        if (j != std::string::npos) {
          const std::string body = buf_.substr(0, j);
          buf_.erase(0, j + call_close_.size());
          ToolCall c;
          if (parse_json_call(body, tools_, c)) {
            held_.clear();
            c.id = make_call_id(seed_, calls_);
            Delta d;
            d.kind = Delta::Call;
            d.call = std::move(c);
            d.index = calls_++;
            out.push_back(std::move(d));
            skip_ws_ = true;
          } else {
            content(out, call_open_ + body + call_close_);   // not a call: verbatim, with its tags
          }
          state_ = State::Body;
          continue;
        }
        if (final) {   // cut by the end of generation: dropped - neither a call nor content (the Qwen stream's rule)
          buf_.clear();
          state_ = State::Body;
          continue;
        }
        return;
      }
    }
  }
}

std::vector<Delta> KolibriOutputStream::push(const std::string& piece) {
  std::vector<Delta> out;
  buf_ += piece;
  run(out, false, false);
  return out;
}

std::vector<Delta> KolibriOutputStream::finish(bool eos) {
  std::vector<Delta> out;
  run(out, true, eos);
  return out;
}

ParsedOutput parse_output_kolibri(const std::string& text, const json& tools) {
  KolibriOutputStream stream(tools);
  return fold_output(stream, text);
}

}  // namespace server
