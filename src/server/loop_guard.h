#pragma once

// Two guards on one chat request's generated ids, host only (no engine, no tokenizer): a repetition-loop guard and a
// thinking budget. A model that reasons for 100k+ tokens of context can fall into a cycle of the same few sentences and
// write it until max_tokens; both guards end that early.
//
//   loop     the last P ids repeat the P ids before them, so that the cycle has occurred kLoopRepeats times in a row,
//            P in [kLoopMinPeriod, kLoopMaxPeriod]. Inside the reasoning the guard asks for the reasoning to be ended
//            (the server feeds the model's own close text and the model goes on to answer); in the answer it asks for
//            the request to stop. Never inside a tool call or a fenced code block: a call is never altered or cut.
//   repeats  the reasoning only: a model can also circle through a handful of sentences in a shifting order with other
//            words between them, which no id period catches. The reasoning's text is cut into sentences, and when
//            kSentenceDistinct of them have each occurred kSentenceRepeats times within its last kSentenceWindow ids,
//            the same close is asked for. In the answer only the exact cycle stops a request. With a drafter (MTP,
//            DFlash, lookup), the server also reports each speculative step's drafts and the ones kept: looping text
//            is accepted almost whole, so while the reasoning's last kAcceptStretch ids were accepted at
//            kAcceptRate or more, kSentenceDistinctFast repeated sentences are enough. Acceptance alone never fires
//            (code and boilerplate are accepted whole too); without a drafter the rule is the sentences' alone.
//   budget   a cap on the ids of the reasoning; when it is spent the same close is asked for.
//
// Where the reasoning, a tool call and a fence start and end is read from the detokenised text with the markers of
// the model's format (guard_tags: the same tags the format's output parser reads), so no model is named here.
#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "server/chat_format.h"

namespace server {

// A span of the output the guard keeps its hands off (a call) or counts (the reasoning), opened and closed by a marker.
struct GuardSection {
  enum Kind { Think, Call } kind;
  std::string open, close;
};

struct GuardTags {
  std::vector<GuardSection> sections;
  // The output opens inside the reasoning: the prompt ended in the model's think-open tag.
  bool starts_thinking = false;
  // The text that ends the reasoning when the server writes it for the model (tokenised with the model's own tokenizer).
  std::string close_text;
  // The text of every later close in the same request, where it differs (empty: close_text again).
  std::string close_again;
};

// The format's markers; `prompt` is the rendered prompt (its ending says whether the output opens in the reasoning,
// as make_output_parser reads it). `calls`: the request may call a tool (Muse's close texts depend on it).
GuardTags guard_tags(const ChatFormat& format, const std::string& prompt, bool calls = false);

// The shortest cycle worth a verdict (an id sequence this long repeated verbatim three times is not chance: a table
// row or a list marker is shorter) and the longest one looked for. Each pushed id updates one counter per period:
// kLoopMaxPeriod - kLoopMinPeriod + 1 = 241 compares of ids already in the cache, ~0.1 us against a decode step of
// milliseconds. A 256-id cycle three times is ~770 ids written before the guard speaks.
inline constexpr uint32_t kLoopMinPeriod = 16, kLoopMaxPeriod = 256, kLoopRepeats = 3;

// Longer verbatim cycles, up to kLoopLongMaxPeriod ids: a model that drafts a whole file and its deliberation in the
// reasoning can write the same few thousand ids many times over, far past a counter per period. Each id's last
// kLoopWindow ids are hashed; the window's previous end, when
// more than kLoopMaxPeriod and at most kLoopLongMaxPeriod ids back and its ids equal, is a candidate period, followed
// id by id while the ids keep equal to the ones that far back. One hash and one map lookup an id.
inline constexpr uint32_t kLoopWindow = 32, kLoopLongMaxPeriod = 16384;

// Repeated sentences in the reasoning. A sentence ends at a newline, or at . ! ? followed by white space (a file name
// or a decimal does not split); it is compared case-folded, with every run of punctuation and white space read as one
// space. It counts only with at least kSentenceMinChars characters so compared and kSentenceMinWords words split at
// white space: "Let me check.", "OK", a list marker, a table row of short cells, a path or an identifier on its own
// line are left out, while a sentence a stuck model restates ("OK, final decision: fetch it, then write.") counts.
// One sentence written three times can be a deliberate restatement; three different ones each three times within
// kSentenceWindow ids is a model going round. The window holds three rounds of a cycle of ~500 ids (five sentences
// of ~15 ids each with fillers between them make ~100 ids a round, so such a loop is ended in its third round), and is
// short enough that sentences a long reasoning legitimately returns to far apart do not add up.
inline constexpr uint32_t kSentenceMinChars = 20, kSentenceMinWords = 3, kSentenceRepeats = 3, kSentenceDistinct = 3,
                          kSentenceWindow = 1500;

// The drafter's view. kAcceptStretch ids: two and a half rounds of the ~100-id cycle above, so the drafter has seen
// every sentence of it and its misses are only where the order shifts, while an easy passage of reasoning (a list, a
// restated plan) accepted whole is seldom that long. kAcceptRate = kAcceptRateNum / kAcceptRateDen of the drafts
// kept: ordinary reasoning keeps well under it, a loop nearly all. At least kAcceptCover / kAcceptRateDen of the
// stretch's ids must be kept drafts, so a few lucky drafts among plain steps do not count. Then two sentences each
// three times end the reasoning: one restated sentence is still never enough.
inline constexpr uint32_t kAcceptStretch = 256, kAcceptRateNum = 9, kAcceptRateDen = 10, kAcceptCover = 3,
                          kSentenceDistinctFast = 2;

struct GuardVerdict {
  enum Kind { None, EndThinking, StopLoop } kind = None;
  bool budget = false;      // EndThinking: the budget was spent (not a loop)
  uint32_t period = 0;      // a loop: the cycle's length in ids (0: repeated sentences)
  uint32_t repeats = 0;     // ... and how many times it has occurred in a row
  uint32_t sentences = 0;   // repeated sentences: how many have each occurred kSentenceRepeats times in the window
  bool accepted = false;    // ... with the drafts of the last kAcceptStretch ids accepted at kAcceptRate
  uint32_t at = 0;          // the ids of the output so far
};

class LoopGuard {
 public:
  // detect: look for loops; budget: the most ids of reasoning (< 0: no cap, 0: none at all).
  LoopGuard(GuardTags tags, bool detect, int64_t budget);

  // The output opens inside the reasoning and the budget is 0: the close is due before the first id.
  bool close_due_at_start() const { return state_ == State::Think && budget_ == 0 && ids_.empty(); }
  // One generated id and its text (possibly empty: a held-back byte), in order. The verdict says what the server
  // does next; after EndThinking it feeds the close ids through push_forced().
  GuardVerdict push(uint32_t id, std::string_view text);
  // A speculative step, before its ids are pushed: the drafts verified and the ones kept (kept <= drafted).
  void step(uint32_t drafted, uint32_t kept);
  // An id the server wrote itself (the close): the markers it holds update the state, no verdict.
  void push_forced(uint32_t id, std::string_view text);
  // After the forced ids: the reasoning is over whatever the text said, and the cycle counters start again.
  void end_forced();
  // The server could not write the close (no room left): the guard stops speaking for this request.
  void give_up() {
    detect_ = false;
    budget_ = -1;
  }
  const GuardTags& tags() const { return tags_; }
  bool thinking() const { return state_ == State::Think; }
  uint32_t ids() const { return static_cast<uint32_t>(ids_.size()); }

 private:
  enum class State { Text, Think, Call, Fence };
  void scan(std::string_view text);
  void restart();                 // a section changed: counters and the floor start again from here
  uint32_t update_runs();         // the smallest period whose cycle has occurred kLoopRepeats times, 0: none
  uint32_t update_long_run();     // the same past kLoopMaxPeriod: the followed period when it has, 0: none
  bool read_sentences(std::string_view text);   // the reasoning's text: true when the repeated sentences are enough
  bool accepted_whole();          // the last kAcceptStretch ids of the reasoning were accepted at kAcceptRate
  void end_sentence();

  GuardTags tags_;
  bool detect_;
  int64_t budget_;
  State state_ = State::Text;
  const GuardSection* section_ = nullptr;   // Think / Call: the open one
  std::vector<uint32_t> ids_;
  uint32_t think_ids_ = 0;
  uint32_t floor_ = 0;            // the cycle must lie in ids_[floor_, n): after the last section change
  std::array<uint32_t, kLoopMaxPeriod - kLoopMinPeriod + 1> run_{};   // run_[P - min]: trailing ids equal to the one P back
  std::unordered_map<uint64_t, uint32_t> windows_;   // a kLoopWindow-id window's hash -> the ids of the output at its last end
  uint32_t long_period_ = 0, long_run_ = 0;          // the followed long period and its trailing ids equal that far back
  std::string buf_;               // the text not yet past a marker
  size_t keep_ = 0;               // the longest marker less one byte
  // The sentence being read (its normalised text as an FNV-1a hash, its length and words; its line's leading backticks
  // and whether that line lies in a fenced block) and the window's sentences
  // that count: (hash, ids of the output when it ended), each hash's count in the window, and the hashes at
  // kSentenceRepeats or more.
  uint64_t sent_hash_ = 0;
  uint32_t sent_chars_ = 0, sent_words_ = 0, sent_ticks_ = 0;
  bool sent_gap_ = false, sent_in_word_ = false, sent_stop_ = false, sent_fence_ = false, sent_line_start_ = true;
  std::deque<std::pair<uint64_t, uint32_t>> sents_;
  std::unordered_map<uint64_t, uint32_t> sent_count_;
  uint32_t sent_hot_ = 0;
  // The reasoning's speculative steps in the last kAcceptStretch ids: (ids of the output when reported, drafts, kept),
  // and the sums of the last two.
  std::deque<std::array<uint32_t, 3>> steps_;
  uint32_t steps_drafted_ = 0, steps_kept_ = 0;
};

}  // namespace server
