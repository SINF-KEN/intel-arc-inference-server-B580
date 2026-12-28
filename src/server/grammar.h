#pragma once
// A grammar over a request's generated ids, enforced on the sampler's logits: structured output's response_format and
// strict tools (server/structured_output.h builds the grammars). Pure host code: no engine, no tokenizer.
//
// A grammar is rules of alternatives, each a sequence of elements over bytes and marker ids (a tokenizer's added tokens
// - </think>, <tool_call>, the EOS - which a grammar matches whole, never as their text):
//
//   Bytes    one byte of a set
//   Marker   one marker id of a set
//   Free     any bytes and markers except the markers that end it, any number of them (a reasoning, a call the
//            grammar leaves alone)
//   Ref      another rule
//
// The matcher keeps llama.cpp's GBNF stacks (the rule positions the ids so far leave open, a set of them where
// alternatives are still alive). Each stack is interned once (its top position and the stack below it), a sorted set
// of stacks is a state, and each state's next state for a byte or a marker is computed the first time it is asked and
// kept - a DFA built as the request walks it, so a token's check is one table read a byte. The token table sorts the
// vocabulary's ids by their bytes, and a whole row's mask walks them in that order, each token's bytes after the
// prefix it shares with the one before (xgrammar's and llama.cpp's trie walk): a prefix the grammar refuses skips every
// token that starts with it.
//
// A grammar may come from a client's schema, so nothing in it may cost the server more than a refusal. finish()
// drops every alternative that can never end (it leads back to itself, or only ever deeper) and refuses a grammar
// whose root is one (GrammarError), and one where a rule comes back to itself at its left edge with text still owed
// after it. A rule that reaches itself through alternatives which add nothing (a schema's anyOf or $ref back to
// itself) is read once. The matcher opens the positions a state leaves with a work list, each once, so neither a
// deep nor a wide grammar deepens the call stack; a state of more than kMaxStacks open stacks - an ambiguous
// recursion doubles them with every level - is not kept: the grammar refuses what leads there.
#include <bitset>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

namespace server::grammar {

struct Elem {
  enum Kind : uint8_t { End, Bytes, Marker, Free, Ref };
  Kind kind = End;
  uint32_t arg = 0;   // Bytes: its byte set; Marker: its id set; Free: the ids that end it; Ref: the rule
};

using ByteSet = std::bitset<256>;

// A grammar no text can follow to its end, or one whose rules cannot be walked: finish() throws it.
struct GrammarError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

// A grammar while it is built (add_rule, alt, set_root), read only after finish().
class Grammar {
 public:
  static constexpr uint32_t kNoRule = UINT32_MAX;
  uint32_t add_rule();
  void alt(uint32_t rule, std::vector<Elem> seq);
  // A rule of one alternative.
  uint32_t seq(std::vector<Elem> elems);
  Elem bytes(const ByteSet& set);
  Elem byte(unsigned char c);
  Elem marker(std::vector<uint32_t> ids);
  Elem free(std::vector<uint32_t> stop);
  static Elem ref(uint32_t rule) { return {Elem::Ref, rule}; }
  // `s` as one Bytes element a byte.
  std::vector<Elem> lit(std::string_view s);
  void set_root(uint32_t rule) { root_ = rule; }
  // Lays the rules out for the matcher. An alternative that can never end is left out; GrammarError when the root is
  // one, or when a rule reaches itself at its left edge before the text after that reference.
  void finish();

  // After finish(): every alternative's elements, each closed by an End (a rule nothing can end has none).
  const std::vector<Elem>& elems() const { return elems_; }
  const std::vector<uint32_t>& alts(uint32_t rule) const { return alt_at_[rule]; }
  const ByteSet& byte_set(uint32_t i) const { return byte_sets_[i]; }
  const std::vector<uint32_t>& id_set(uint32_t i) const { return id_sets_[i]; }
  uint32_t root() const { return root_; }
  size_t rules() const { return rules_.size(); }
  size_t elements() const { return elements_; }   // of every alternative added

 private:
  std::vector<std::vector<std::vector<Elem>>> rules_;
  size_t elements_ = 0;
  std::vector<Elem> elems_;
  std::vector<std::vector<uint32_t>> alt_at_;
  std::vector<ByteSet> byte_sets_;
  std::unordered_map<std::string, uint32_t> byte_index_;
  std::vector<std::vector<uint32_t>> id_sets_;
  uint32_t root_ = kNoRule;
};

// The matcher's states over one grammar (one request's: the tables grow as it walks them).
class Matcher {
 public:
  explicit Matcher(std::shared_ptr<const Grammar> g);
  static constexpr uint32_t kDead = 0;   // no stack left: nothing continues it
  // A state of more open stacks is kDead. Each position that may come next is one: an object of 60,000 optional
  // members opens that many, an ambiguous recursion twice as many with every level.
  static constexpr size_t kMaxStacks = size_t(1) << 16;
  uint32_t start() const { return start_; }
  uint32_t byte(uint32_t state, unsigned char b);
  uint32_t marker(uint32_t state, uint32_t id);
  // Some stack is in a Free element: any bytes continue the state.
  bool free(uint32_t state) const { return states_[state].free; }
  // True when the state has no live Bytes or Free stacks (only Marker/Accept).
  bool only_markers(uint32_t state) const;
  // Unique forced next byte [0, 255] when every live stack accepts only that byte (no Free/Marker/Accept); else -1.
  int forced_byte(uint32_t state) const;
  // Longest deterministic sequence of forced bytes starting from `state` (up to `max_bytes`).
  std::string forced_bytes(uint32_t state, size_t max_bytes = 64);
  size_t stacks(uint32_t state) const { return states_[state].stacks.size(); }
  size_t states() const { return states_.size(); }

 private:
  static constexpr uint32_t kNone = UINT32_MAX, kAccept = 0, kUnknown = UINT32_MAX;
  struct Node {
    uint32_t pos, parent;
  };
  struct State {
    std::vector<uint32_t> stacks;
    bool free = false;
    std::unique_ptr<uint32_t[]> next;   // 256 entries once a byte is asked
    std::vector<std::pair<uint32_t, uint32_t>> markers;
  };
  uint32_t node(uint32_t pos, uint32_t parent);
  void expand(uint32_t pos, uint32_t parent, std::vector<uint32_t>& out);
  uint32_t state(std::vector<uint32_t>& stacks);

  std::shared_ptr<const Grammar> g_;
  std::vector<Node> nodes_;
  std::unordered_map<uint64_t, uint32_t> node_ids_;
  std::vector<State> states_;
  std::unordered_map<std::string, uint32_t> state_ids_;
  std::vector<uint32_t> scratch_;
  std::vector<std::pair<uint32_t, uint32_t>> work_;   // expand: the positions still to open
  std::unordered_set<uint64_t> opened_;               // ... and those opened for the state being built
  uint32_t start_ = kDead;
};

// Every id's bytes, and which ids are markers (added tokens: matched whole by Marker and Free, never as text).
struct TokenTable {
  std::vector<std::string> bytes;
  std::vector<uint8_t> marker;
  std::vector<uint32_t> markers;   // the marker ids
  std::vector<uint32_t> sorted;    // the other ids, by their bytes
  std::vector<uint32_t> lcp;       // sorted[i]'s common prefix with sorted[i - 1] (0 for the first)
  uint32_t size() const { return static_cast<uint32_t>(bytes.size()); }
  static std::shared_ptr<const TokenTable> make(std::vector<std::string> bytes, std::vector<uint8_t> marker);
  // A byte-level BPE tokenizer's table (tokenizer.json's decoder ByteLevel, or a Sequence holding it): each id's piece
  // (`piece(id)`, the vocabulary's string, e.g. "Ġthe") mapped back through GPT-2's byte-to-character table, the
  // added tokens markers. Null when the decoder is not byte-level.
  static std::shared_ptr<const TokenTable> byte_level(const nlohmann::json& tokenizer_json, uint32_t vocab,
                                                      const std::function<std::string(uint32_t)>& piece);
};

class Constraint;

// The grammar at one row: what may follow the request's consumed ids and the row's tail.
class Row {
 public:
  // No id is refused (the grammar is in a free part and refuses no marker, or it is off): nothing to mask.
  bool all() const;
  bool allows(uint32_t id) const;
  // When the grammar allows exactly one vocabulary id at this row, returns that id (allowing the sampler to skip
  // full-vocabulary logit scans and D2H readbacks); otherwise std::nullopt.
  std::optional<uint32_t> forced_single() const;
  // allows() over [0, TokenTable::size()), one bit an id: built once a state and kept by the constraint (~0.2 ms where
  // the grammar allows a few ids, ~6 ms inside a string, on a 248k vocabulary).
  const std::vector<uint64_t>& bits() const;

 private:
  friend class Constraint;
  Row(const Constraint* c, uint32_t state) : c_(c), state_(state) {}
  const Constraint* c_;
  uint32_t state_;
  mutable std::shared_ptr<const std::vector<uint64_t>> bits_;
};

// One request's grammar and the state its consumed ids reached. Row() and allows() grow the matcher's tables (const:
// the sampler's rows read it; one thread at a time, as one request's rows are filtered).
class Constraint {
 public:
  Constraint(std::shared_ptr<const Grammar> g, std::shared_ptr<const TokenTable> tokens);
  // A consumed id (generated or written by the server). An id the grammar refuses switches it off (off()).
  void advance(uint32_t id);
  bool off() const { return state_ == Matcher::kDead; }
  // The row after the consumed ids and then `tail` (ids not yet consumed: the pending id and the drafts before the
  // row). A tail the grammar refuses leaves the row unconstrained (Row::all).
  Row row(std::span<const uint32_t> tail = {}) const;
  // The state after `id` from `state` (Matcher::kDead: refused).
  uint32_t step(uint32_t state, uint32_t id) const;
  // Zero-cost speculative draft tokens covering deterministic grammar boilerplate (forced_single steps and minimal
  // tokenizations of forced_bytes) after the consumed ids and `tail`. Safe to verify against the target model.
  std::vector<uint32_t> forced_prefix(std::span<const uint32_t> tail = {}, uint32_t max_tokens = 16) const;

 private:
  friend class Row;
  bool all(uint32_t state) const;
  std::optional<uint32_t> forced_single(uint32_t state) const;
  mutable Matcher m_;
  std::shared_ptr<const TokenTable> tok_;
  uint32_t state_;
  mutable std::vector<int8_t> all_;      // per state: -1 not yet known
  mutable std::vector<int64_t> single_;  // per state: -2 unknown, -1 none/multiple, >= 0 unique id
  // Row::bits by state, at most kBitsKept of them (then started again)
  static constexpr size_t kBitsKept = 256;
  mutable std::unordered_map<uint32_t, std::shared_ptr<const std::vector<uint64_t>>> bits_;
};

}  // namespace server::grammar
