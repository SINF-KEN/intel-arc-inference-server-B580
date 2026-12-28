#include "server/loop_guard.h"

#include <algorithm>

#include "server/toolcall_muse.h"

namespace server {
namespace {

bool ends_with(const std::string& s, const std::string& tail) {
  return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

constexpr const char* kFence = "```";
constexpr uint64_t kFnvBasis = 14695981039346656037ull, kFnvPrime = 1099511628211ull;

}  // namespace

GuardTags guard_tags(const ChatFormat& format, const std::string& prompt, bool calls) {
  GuardTags t;
  switch (format.kind) {
    case ChatFormat::Kind::Inkling:
      // A reply is a list of blocks the model opens itself; the reasoning and a call each run to <|end_message|>.
      t.sections = {{GuardSection::Think, "<|content_thinking|>", "<|end_message|>"},
                    {GuardSection::Call, "<|content_invoke_tool_json|>", "<|end_message|>"}};
      t.close_text = "<|end_message|>";
      return t;
    case ChatFormat::Kind::Muse:
      // the markers as the server hands them on: codes of their ids (server/toolcall_muse.h), never their text
      t.sections = {{GuardSection::Think, "to=self" + std::string(muse_mark::kMessage), std::string(muse_mark::kEom)},
                    {GuardSection::Call, "<atem:function_calls>", "</atem:function_calls>"}};
      // A message to the user ends the turn, so no call could follow a close that opens one: where the request may
      // call a tool the close leaves the next header to the model, and only a second close opens the answer.
      t.close_again = "<|eom|><|start|>assistant to=user<|message|>";
      t.close_text = calls ? "<|eom|><|start|>assistant" : t.close_again;
      return t;
    case ChatFormat::Kind::Qwen4:
      t.starts_thinking = ends_with(prompt, "<think>");
      break;
    case ChatFormat::Kind::Qwen:
      t.starts_thinking = ends_with(prompt, "<think>\n");
      break;
    case ChatFormat::Kind::Mistral5:
      t.sections = {{GuardSection::Think, "[THINK]", "[/THINK]"}};
      t.close_text = "[/THINK]";
      return t;
    case ChatFormat::Kind::Kolibri:   // the model opens its own <think>
      break;
  }
  t.sections = {{GuardSection::Think, "<think>", "</think>"}, {GuardSection::Call, "<tool_call>", "</tool_call>"}};
  // What the chat templates write between the reasoning and the answer.
  t.close_text = "\n</think>\n\n";
  return t;
}

LoopGuard::LoopGuard(GuardTags tags, bool detect, int64_t budget)
    : tags_(std::move(tags)), detect_(detect), budget_(budget) {
  keep_ = std::string_view(kFence).size() - 1;
  sent_hash_ = kFnvBasis;
  for (const GuardSection& s : tags_.sections) keep_ = std::max({keep_, s.open.size() - 1, s.close.size() - 1});
  if (tags_.starts_thinking) {
    for (const GuardSection& s : tags_.sections)
      if (s.kind == GuardSection::Think) {
        state_ = State::Think;
        section_ = &s;
        break;
      }
  }
}

void LoopGuard::restart() {
  floor_ = static_cast<uint32_t>(ids_.size());
  run_.fill(0);
  windows_.clear();
  long_period_ = long_run_ = 0;
  sent_hash_ = kFnvBasis;
  sent_chars_ = sent_words_ = 0;
  sent_gap_ = sent_in_word_ = sent_stop_ = sent_fence_ = false;
  sent_line_start_ = true;
  sent_ticks_ = 0;
  sents_.clear();
  sent_count_.clear();
  sent_hot_ = 0;
  steps_.clear();
  steps_drafted_ = steps_kept_ = 0;
}

// The markers in the text, in order. Text looks for a section's open tag and a fence, Think and Call for their own close,
// a fence for its end; a marker may arrive over several ids, so the text after the last one is kept as far as one may
// still be coming.
void LoopGuard::scan(std::string_view text) {
  buf_.append(text);
  for (;;) {
    size_t at = std::string::npos, len = 0;
    const GuardSection* opens = nullptr;
    bool fence = false;
    const auto find = [&](const std::string& marker, const GuardSection* s, bool is_fence) {
      const size_t p = buf_.find(marker);
      if (p != std::string::npos && p < at) {
        at = p;
        len = marker.size();
        opens = s;
        fence = is_fence;
      }
    };
    switch (state_) {
      case State::Text:
        for (const GuardSection& s : tags_.sections) find(s.open, &s, false);
        find(kFence, nullptr, true);
        break;
      case State::Think:
      case State::Call:
        find(section_->close, nullptr, false);
        break;
      case State::Fence:
        find(kFence, nullptr, true);
        break;
    }
    if (at == std::string::npos) break;
    buf_.erase(0, at + len);
    if (state_ == State::Text) {
      if (fence) {
        state_ = State::Fence;
      } else {
        section_ = opens;
        state_ = opens->kind == GuardSection::Think ? State::Think : State::Call;
      }
    } else {
      state_ = State::Text;
      section_ = nullptr;
    }
    restart();
  }
  if (buf_.size() > keep_) buf_.erase(0, buf_.size() - keep_);
}

uint32_t LoopGuard::update_runs() {
  const uint32_t n = static_cast<uint32_t>(ids_.size()), i = n - 1, id = ids_[i];
  uint32_t found = 0;
  for (uint32_t p = kLoopMinPeriod; p <= kLoopMaxPeriod; ++p) {
    uint32_t& run = run_[p - kLoopMinPeriod];
    run = i >= floor_ + p && ids_[i - p] == id ? run + 1 : 0;
    if (found == 0 && run >= (kLoopRepeats - 1) * p) found = p;
  }
  return found;
}

uint32_t LoopGuard::update_long_run() {
  const uint32_t n = static_cast<uint32_t>(ids_.size()), i = n - 1;
  if (long_period_ != 0 && ids_[i - long_period_] == ids_[i]) {
    ++long_run_;
  } else {
    long_period_ = long_run_ = 0;
  }
  if (n < floor_ + kLoopWindow) return 0;
  uint64_t h = kFnvBasis;
  for (uint32_t j = n - kLoopWindow; j < n; ++j) h = (h ^ ids_[j]) * kFnvPrime;
  uint32_t& end = windows_[h];
  const uint32_t p = n - end;
  if (long_period_ == 0 && end != 0 && p > kLoopMaxPeriod && p <= kLoopLongMaxPeriod &&
      std::equal(ids_.end() - kLoopWindow, ids_.end(), ids_.end() - kLoopWindow - p)) {
    long_period_ = p;
    long_run_ = kLoopWindow;
  }
  end = n;
  return long_period_ != 0 && long_run_ >= (kLoopRepeats - 1) * long_period_ ? long_period_ : 0;
}

void LoopGuard::end_sentence() {
  if (!sent_fence_ && sent_ticks_ < 3 && sent_chars_ >= kSentenceMinChars && sent_words_ >= kSentenceMinWords) {
    sents_.emplace_back(sent_hash_, static_cast<uint32_t>(ids_.size()));
    if (++sent_count_[sent_hash_] == kSentenceRepeats) ++sent_hot_;
  }
  sent_hash_ = kFnvBasis;
  sent_chars_ = sent_words_ = 0;
  sent_gap_ = sent_in_word_ = sent_stop_ = false;
}

// Byte by byte: ASCII letters case-folded, digits and every byte of a UTF-8 character kept, any other run of bytes one
// space (none at either end). A line that opens with ``` opens or closes a fenced block, whose lines are not read: a
// model that drafts the same code twice or three times in its reasoning repeats many of its lines verbatim.
bool LoopGuard::read_sentences(std::string_view text) {
  const size_t before = sents_.size();
  for (const char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    const bool space = c == ' ' || c == '\t' || c == '\n' || c == '\r';
    if (c == '\n') {
      end_sentence();
      if (sent_ticks_ >= 3) sent_fence_ = !sent_fence_;
      sent_line_start_ = true;
      sent_ticks_ = 0;
      continue;
    }
    if (sent_line_start_ && !space) {
      if (c == '`')
        ++sent_ticks_;
      else
        sent_line_start_ = false;
    }
    if (sent_stop_ && space) {
      end_sentence();
      continue;
    }
    sent_stop_ = c == '.' || c == '!' || c == '?';
    if (space) {
      sent_in_word_ = false;
    } else if (!sent_in_word_) {
      sent_in_word_ = true;
      ++sent_words_;
    }
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 0x80) {
      if (sent_gap_ && sent_chars_ > 0) {
        sent_hash_ = (sent_hash_ ^ ' ') * kFnvPrime;
        ++sent_chars_;
      }
      sent_gap_ = false;
      sent_hash_ = (sent_hash_ ^ (c >= 'A' && c <= 'Z' ? c + 32 : c)) * kFnvPrime;
      ++sent_chars_;
    } else {
      sent_gap_ = true;
    }
  }
  if (sents_.size() == before) return false;
  const uint32_t n = static_cast<uint32_t>(ids_.size());
  while (sents_.front().second + kSentenceWindow < n) {
    const auto it = sent_count_.find(sents_.front().first);
    if (it->second-- == kSentenceRepeats) --sent_hot_;
    if (it->second == 0) sent_count_.erase(it);
    sents_.pop_front();
  }
  return sent_hot_ >= (accepted_whole() ? kSentenceDistinctFast : kSentenceDistinct);
}

void LoopGuard::step(uint32_t drafted, uint32_t kept) {
  if (!detect_ || state_ != State::Think || drafted == 0) return;
  steps_.push_back({static_cast<uint32_t>(ids_.size()), drafted, std::min(kept, drafted)});
  steps_drafted_ += drafted;
  steps_kept_ += std::min(kept, drafted);
}

bool LoopGuard::accepted_whole() {
  const uint32_t n = static_cast<uint32_t>(ids_.size());
  while (!steps_.empty() && steps_.front()[0] + kAcceptStretch < n) {
    steps_drafted_ -= steps_.front()[1];
    steps_kept_ -= steps_.front()[2];
    steps_.pop_front();
  }
  return n - floor_ >= kAcceptStretch && steps_drafted_ > 0 &&
         steps_kept_ * kAcceptRateDen >= steps_drafted_ * kAcceptRateNum &&
         steps_kept_ * kAcceptRateDen >= kAcceptStretch * kAcceptCover;
}

GuardVerdict LoopGuard::push(uint32_t id, std::string_view text) {
  ids_.push_back(id);
  const bool was_thinking = state_ == State::Think;
  if (was_thinking) ++think_ids_;
  scan(text);
  // A section the scan closed or opened has just moved the floor (and cleared the counters) to this id.
  uint32_t period = detect_ ? update_runs() : 0;
  if (detect_ && update_long_run() != 0 && period == 0) period = long_period_;
  const auto repeats_of = [&](uint32_t p) {
    return (p <= kLoopMaxPeriod ? run_[p - kLoopMinPeriod] : long_run_) / p + 1;
  };
  // Only text wholly inside the reasoning: an id that opened or closed it holds a marker.
  const bool repeats = detect_ && was_thinking && state_ == State::Think && read_sentences(text);
  GuardVerdict v;
  v.at = static_cast<uint32_t>(ids_.size());
  if (state_ == State::Think) {
    if (budget_ >= 0 && static_cast<int64_t>(think_ids_) >= budget_) {
      v.kind = GuardVerdict::EndThinking;
      v.budget = true;
      return v;
    }
    if (period != 0) {
      v.kind = GuardVerdict::EndThinking;
      v.period = period;
      v.repeats = repeats_of(period);
      return v;
    }
    if (repeats) {
      v.kind = GuardVerdict::EndThinking;
      v.sentences = sent_hot_;
      v.accepted = sent_hot_ < kSentenceDistinct;
      v.repeats = kSentenceRepeats;
      return v;
    }
  } else if (state_ == State::Text && period != 0) {
    v.kind = GuardVerdict::StopLoop;
    v.period = period;
    v.repeats = repeats_of(period);
  }
  return v;
}

void LoopGuard::push_forced(uint32_t id, std::string_view text) {
  ids_.push_back(id);
  scan(text);
}

void LoopGuard::end_forced() {
  if (state_ == State::Think) {
    state_ = State::Text;
    section_ = nullptr;
  }
  restart();
}

}  // namespace server
