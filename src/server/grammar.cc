#include "server/grammar.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace server::grammar {

uint32_t Grammar::add_rule() {
  rules_.emplace_back();
  return static_cast<uint32_t>(rules_.size() - 1);
}

void Grammar::alt(uint32_t rule, std::vector<Elem> seq) {
  elements_ += seq.size();
  rules_.at(rule).push_back(std::move(seq));
}

uint32_t Grammar::seq(std::vector<Elem> elems) {
  const uint32_t r = add_rule();
  alt(r, std::move(elems));
  return r;
}

Elem Grammar::bytes(const ByteSet& set) {
  const std::string key = set.to_string();
  const auto [it, fresh] = byte_index_.emplace(key, static_cast<uint32_t>(byte_sets_.size()));
  if (fresh) byte_sets_.push_back(set);
  return {Elem::Bytes, it->second};
}

Elem Grammar::byte(unsigned char c) {
  ByteSet s;
  s.set(c);
  return bytes(s);
}

Elem Grammar::marker(std::vector<uint32_t> ids) {
  std::ranges::sort(ids);
  id_sets_.push_back(std::move(ids));
  return {Elem::Marker, static_cast<uint32_t>(id_sets_.size() - 1)};
}

Elem Grammar::free(std::vector<uint32_t> stop) {
  std::ranges::sort(stop);
  id_sets_.push_back(std::move(stop));
  return {Elem::Free, static_cast<uint32_t>(id_sets_.size() - 1)};
}

std::vector<Elem> Grammar::lit(std::string_view s) {
  std::vector<Elem> out;
  out.reserve(s.size());
  for (const char c : s) out.push_back(byte(static_cast<unsigned char>(c)));
  return out;
}

void Grammar::finish() {
  if (root_ == kNoRule) throw std::logic_error("grammar::Grammar: no root rule");
  const size_t n = rules_.size();
  for (size_t r = 0; r < n; ++r)
    if (rules_[r].empty()) throw std::logic_error("grammar::Grammar: rule " + std::to_string(r) + " has no alternative");
  // The rules with an alternative that holds - one whose terminals pass and whose references all hold - found from
  // the alternatives without references outwards, each reference looked at once. `left[r][a]`: the references of
  // alternative a of rule r not yet known to hold (kNever: it has a terminal that does not pass).
  constexpr uint32_t kNever = UINT32_MAX;
  const auto closure = [&](bool empty_text, std::vector<std::vector<uint32_t>>& left) {
    std::vector<uint8_t> holds(n, 0);
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> users(n);   // a rule's references: (rule, alternative)
    std::vector<uint32_t> ready;
    left.assign(n, {});
    for (uint32_t r = 0; r < n; ++r) {
      for (uint32_t a = 0; a < rules_[r].size(); ++a) {
        uint32_t refs = 0;
        bool never = false;
        for (const Elem& e : rules_[r][a]) {
          if (e.kind == Elem::Ref) {
            ++refs;
            users[e.arg].emplace_back(r, a);
          } else if (empty_text && e.kind != Elem::Free) {
            never = true;
          }
        }
        left[r].push_back(never ? kNever : refs);
        if (!never && refs == 0 && !holds[r]) {
          holds[r] = 1;
          ready.push_back(r);
        }
      }
    }
    while (!ready.empty()) {
      const uint32_t r = ready.back();
      ready.pop_back();
      for (const auto& [ur, ua] : users[r]) {
        uint32_t& open = left[ur][ua];
        if (open == kNever || --open != 0 || holds[ur]) continue;
        holds[ur] = 1;
        ready.push_back(ur);
      }
    }
    return holds;
  };
  // An alternative ends when every rule it refers to has an alternative that ends; one that does not is left out.
  std::vector<std::vector<uint32_t>> ends, unused;
  const std::vector<uint8_t> ending = closure(/*empty_text=*/false, ends);
  if (!ending[root_]) throw GrammarError("no text can follow it to its end: every way through it leads back into it");
  const std::vector<uint8_t> empty = closure(/*empty_text=*/true, unused);   // the rules that may write nothing

  // The rules an alternative may open before it writes anything (its references up to the first element that must
  // write), and whether text is still owed after each. A rule that comes back to itself that way with text owed
  // would open without end; coming back with nothing owed adds nothing and is opened once (Matcher::expand).
  std::vector<std::vector<std::pair<uint32_t, bool>>> first(n);   // (rule, owed)
  for (uint32_t r = 0; r < n; ++r) {
    for (uint32_t a = 0; a < rules_[r].size(); ++a) {
      if (ends[r][a] != 0) continue;
      const std::vector<Elem>& alt = rules_[r][a];
      for (size_t i = 0; i < alt.size(); ++i) {
        if (alt[i].kind == Elem::Ref) first[r].emplace_back(alt[i].arg, i + 1 < alt.size());
        if (alt[i].kind == Elem::Free || (alt[i].kind == Elem::Ref && empty[alt[i].arg])) continue;
        break;
      }
    }
  }
  // the rules that reach each other that way (Tarjan's strongly connected components, with its own stack)
  constexpr uint32_t kUnseen = UINT32_MAX;
  std::vector<uint32_t> order(n, kUnseen), low(n, 0), group(n, kUnseen), open;
  std::vector<std::pair<uint32_t, size_t>> path;   // a rule and its next reference to follow
  uint32_t seen = 0, groups = 0;
  for (uint32_t start = 0; start < n; ++start) {
    if (order[start] != kUnseen) continue;
    path.emplace_back(start, 0);
    while (!path.empty()) {
      const uint32_t r = path.back().first;
      if (order[r] == kUnseen) {
        order[r] = low[r] = seen++;
        open.push_back(r);
      }
      if (path.back().second < first[r].size()) {
        const uint32_t to = first[r][path.back().second++].first;
        if (order[to] == kUnseen) path.emplace_back(to, 0);
        else if (group[to] == kUnseen) low[r] = std::min(low[r], order[to]);
        continue;
      }
      if (low[r] == order[r]) {
        for (uint32_t member = kUnseen; member != r;) {
          member = open.back();
          open.pop_back();
          group[member] = groups;
        }
        ++groups;
      }
      path.pop_back();
      if (!path.empty()) low[path.back().first] = std::min(low[path.back().first], low[r]);
    }
  }
  for (uint32_t r = 0; r < n; ++r)
    for (const auto& [to, owed] : first[r])
      if (owed && group[to] == group[r])
        throw GrammarError("a rule refers to itself before the text that follows the reference");

  elems_.clear();
  alt_at_.assign(n, {});
  for (uint32_t r = 0; r < n; ++r) {
    for (uint32_t a = 0; a < rules_[r].size(); ++a) {
      if (ends[r][a] != 0) continue;
      alt_at_[r].push_back(static_cast<uint32_t>(elems_.size()));
      elems_.insert(elems_.end(), rules_[r][a].begin(), rules_[r][a].end());
      elems_.push_back({Elem::End, 0});
    }
  }
}

// ---- the matcher ----

Matcher::Matcher(std::shared_ptr<const Grammar> g) : g_(std::move(g)) {
  nodes_.push_back({kNone, kNone});   // kAccept: the empty stack
  states_.emplace_back();             // kDead: no stack
  std::vector<uint32_t> s;
  for (const uint32_t a : g_->alts(g_->root())) expand(a, kNone, s);
  start_ = state(s);
}

uint32_t Matcher::node(uint32_t pos, uint32_t parent) {
  const uint64_t key = uint64_t(pos) << 32 | parent;
  const auto [it, fresh] = node_ids_.emplace(key, static_cast<uint32_t>(nodes_.size()));
  if (fresh) nodes_.push_back({pos, parent});
  return it->second;
}

// The stacks a position opens: a terminal (Bytes, Marker, Free) on top, or the empty stack once the root's
// alternative ends. A Ref whose alternative ends right after it returns straight to its parent, so a right-recursive
// rule (a repetition) does not deepen the stack. The positions are opened from a work list, each once for the state
// being built (opened_, which state() empties): a rule that reaches itself with nothing written is opened once, and a
// chain of rules that write nothing costs no call depth.
void Matcher::expand(uint32_t pos, uint32_t parent, std::vector<uint32_t>& out) {
  const std::vector<Elem>& elems = g_->elems();
  work_.assign(1, {pos, parent});
  while (!work_.empty()) {
    std::tie(pos, parent) = work_.back();
    work_.pop_back();
    if (!opened_.insert(uint64_t(pos) << 32 | parent).second) continue;
    const Elem e = elems[pos];
    switch (e.kind) {
      case Elem::End:
        if (parent == kNone) out.push_back(kAccept);
        else work_.emplace_back(nodes_[parent].pos, nodes_[parent].parent);
        break;
      case Elem::Ref: {
        const uint32_t ret = elems[pos + 1].kind == Elem::End ? parent : node(pos + 1, parent);
        for (const uint32_t a : g_->alts(e.arg)) work_.emplace_back(a, ret);
        break;
      }
      case Elem::Free:
        out.push_back(node(pos, parent));
        work_.emplace_back(pos + 1, parent);
        break;
      case Elem::Bytes:
      case Elem::Marker:
        out.push_back(node(pos, parent));
        break;
    }
  }
}

uint32_t Matcher::state(std::vector<uint32_t>& stacks) {
  opened_.clear();   // the next state's positions are opened afresh
  std::ranges::sort(stacks);
  stacks.erase(std::unique(stacks.begin(), stacks.end()), stacks.end());
  if (stacks.empty() || stacks.size() > kMaxStacks) return kDead;
  const std::string key(reinterpret_cast<const char*>(stacks.data()), stacks.size() * sizeof(uint32_t));
  const auto [it, fresh] = state_ids_.emplace(key, static_cast<uint32_t>(states_.size()));
  if (!fresh) return it->second;
  State s;
  for (const uint32_t n : stacks)
    if (n != kAccept && g_->elems()[nodes_[n].pos].kind == Elem::Free) s.free = true;
  s.stacks = stacks;
  states_.push_back(std::move(s));
  return it->second;
}

uint32_t Matcher::byte(uint32_t from, unsigned char b) {
  if (from == kDead) return kDead;
  if (!states_[from].next) {
    states_[from].next = std::make_unique<uint32_t[]>(256);
    std::fill_n(states_[from].next.get(), 256, kUnknown);
  }
  if (const uint32_t to = states_[from].next[b]; to != kUnknown) return to;
  std::vector<uint32_t> out;
  const std::vector<Elem>& elems = g_->elems();
  const std::vector<uint32_t> stacks = states_[from].stacks;   // a copy: state() may grow states_
  for (const uint32_t n : stacks) {
    if (n == kAccept) continue;
    const Node at = nodes_[n];
    const Elem e = elems[at.pos];
    if (e.kind == Elem::Bytes && g_->byte_set(e.arg).test(b)) expand(at.pos + 1, at.parent, out);
    else if (e.kind == Elem::Free) expand(at.pos, at.parent, out);
  }
  const uint32_t to = state(out);
  states_[from].next[b] = to;
  return to;
}

uint32_t Matcher::marker(uint32_t from, uint32_t id) {
  if (from == kDead) return kDead;
  for (const auto& [m, to] : states_[from].markers)
    if (m == id) return to;
  std::vector<uint32_t> out;
  const std::vector<Elem>& elems = g_->elems();
  const std::vector<uint32_t> stacks = states_[from].stacks;
  for (const uint32_t n : stacks) {
    if (n == kAccept) continue;
    const Node at = nodes_[n];
    const Elem e = elems[at.pos];
    if (e.kind != Elem::Marker && e.kind != Elem::Free) continue;
    const bool listed = std::ranges::binary_search(g_->id_set(e.arg), id);
    if (e.kind == Elem::Marker && listed) expand(at.pos + 1, at.parent, out);
    else if (e.kind == Elem::Free && !listed) expand(at.pos, at.parent, out);
  }
  const uint32_t to = state(out);
  states_[from].markers.emplace_back(id, to);
  return to;
}

bool Matcher::only_markers(uint32_t from) const {
  if (from == kDead || states_[from].free) return false;
  bool has_marker = false;
  const std::vector<Elem>& elems = g_->elems();
  for (const uint32_t n : states_[from].stacks) {
    if (n == kAccept) continue;
    const Elem::Kind k = elems[nodes_[n].pos].kind;
    if (k == Elem::Bytes || k == Elem::Free) return false;
    if (k == Elem::Marker) has_marker = true;
  }
  return has_marker;
}

int Matcher::forced_byte(uint32_t from) const {
  if (from == kDead || states_[from].free) return -1;
  const std::vector<uint32_t>& stacks = states_[from].stacks;
  if (stacks.empty()) return -1;
  ByteSet allowed;
  const std::vector<Elem>& elems = g_->elems();
  for (const uint32_t n : stacks) {
    if (n == kAccept) return -1;
    const Elem e = elems[nodes_[n].pos];
    if (e.kind != Elem::Bytes) return -1;
    allowed |= g_->byte_set(e.arg);
    if (allowed.count() > 1) return -1;
  }
  if (allowed.count() != 1) return -1;
  for (int b = 0; b < 256; ++b)
    if (allowed.test(static_cast<size_t>(b))) return b;
  return -1;
}

std::string Matcher::forced_bytes(uint32_t from, size_t max_bytes) {
  std::string out;
  uint32_t s = from;
  while (out.size() < max_bytes) {
    const int b = forced_byte(s);
    if (b < 0) break;
    const uint32_t next = byte(s, static_cast<unsigned char>(b));
    if (next == kDead) break;
    out.push_back(static_cast<char>(b));
    s = next;
  }
  return out;
}

// ---- the token table ----

std::shared_ptr<const TokenTable> TokenTable::make(std::vector<std::string> bytes, std::vector<uint8_t> marker) {
  if (marker.size() != bytes.size()) throw std::invalid_argument("grammar::TokenTable: one marker flag an id");
  auto t = std::make_shared<TokenTable>();
  t->bytes = std::move(bytes);
  t->marker = std::move(marker);
  for (uint32_t id = 0; id < t->size(); ++id) {
    if (t->marker[id]) t->markers.push_back(id);
    else t->sorted.push_back(id);
  }
  std::ranges::sort(t->sorted, [&](uint32_t a, uint32_t b) { return t->bytes[a] < t->bytes[b]; });
  t->lcp.assign(t->sorted.size(), 0);
  for (size_t i = 1; i < t->sorted.size(); ++i) {
    const std::string& a = t->bytes[t->sorted[i - 1]];
    const std::string& b = t->bytes[t->sorted[i]];
    uint32_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
    t->lcp[i] = n;
  }
  return t;
}

std::shared_ptr<const TokenTable> TokenTable::byte_level(const nlohmann::json& tj, uint32_t vocab,
                                                         const std::function<std::string(uint32_t)>& piece) {
  const auto is_byte_level = [](const nlohmann::json& d) {
    if (!d.is_object()) return false;
    if (d.value("type", "") == "ByteLevel") return true;
    if (d.value("type", "") == "Sequence" && d.contains("decoders"))
      for (const nlohmann::json& s : d.at("decoders"))
        if (s.is_object() && s.value("type", "") == "ByteLevel") return true;
    return false;
  };
  if (!tj.contains("decoder") || !is_byte_level(tj.at("decoder"))) return nullptr;
  // GPT-2's bytes_to_unicode: the printable bytes stand for themselves, the rest for 256 + n in byte order
  std::unordered_map<uint32_t, unsigned char> back;
  uint32_t n = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    back[printable ? b : 256 + n++] = static_cast<unsigned char>(b);
  }
  std::vector<std::string> bytes(vocab);
  std::vector<uint8_t> marker(vocab, 0);
  if (tj.contains("added_tokens"))
    for (const nlohmann::json& a : tj.at("added_tokens")) {
      const uint32_t id = a.value("id", UINT32_MAX);
      if (id >= vocab) continue;
      marker[id] = 1;
      bytes[id] = a.value("content", "");
    }
  for (uint32_t id = 0; id < vocab; ++id) {
    if (marker[id]) continue;
    const std::string p = piece(id);
    std::string& out = bytes[id];
    for (size_t i = 0; i < p.size();) {   // the piece's UTF-8 characters, each one byte back
      const unsigned char c = static_cast<unsigned char>(p[i]);
      const size_t len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
      uint32_t cp = len == 1 ? c : len == 2 ? c & 0x1F : len == 3 ? c & 0x0F : c & 0x07;
      for (size_t k = 1; k < len && i + k < p.size(); ++k) cp = cp << 6 | (static_cast<unsigned char>(p[i + k]) & 0x3F);
      const auto it = back.find(cp);
      if (it == back.end()) {   // not a byte-level character: the piece as it is
        out = p;
        break;
      }
      out += static_cast<char>(it->second);
      i += len;
    }
  }
  return make(std::move(bytes), std::move(marker));
}

// ---- one request's constraint ----

Constraint::Constraint(std::shared_ptr<const Grammar> g, std::shared_ptr<const TokenTable> tokens)
    : m_(std::move(g)), tok_(std::move(tokens)) {
  state_ = m_.start();
}

uint32_t Constraint::step(uint32_t state, uint32_t id) const {
  if (state == Matcher::kDead || id >= tok_->size()) return Matcher::kDead;
  if (tok_->marker[id]) return m_.marker(state, id);
  const std::string& b = tok_->bytes[id];
  if (b.empty()) return m_.free(state) ? state : Matcher::kDead;   // an id of no text never moves a grammar on
  for (const char c : b) {
    state = m_.byte(state, static_cast<unsigned char>(c));
    if (state == Matcher::kDead) break;
  }
  return state;
}

void Constraint::advance(uint32_t id) { state_ = step(state_, id); }

Row Constraint::row(std::span<const uint32_t> tail) const {
  uint32_t s = state_;
  for (const uint32_t id : tail) s = step(s, id);
  return Row(this, s);
}

bool Constraint::all(uint32_t state) const {
  if (state == Matcher::kDead) return true;
  if (all_.size() <= state) all_.resize(state + 1, -1);
  if (all_[state] < 0) {
    bool every = m_.free(state);
    for (size_t i = 0; every && i < tok_->markers.size(); ++i)
      every = m_.marker(state, tok_->markers[i]) != Matcher::kDead;
    all_[state] = every ? 1 : 0;
  }
  return all_[state] == 1;
}

bool Row::all() const { return c_->all(state_); }

bool Row::allows(uint32_t id) const { return state_ == Matcher::kDead || c_->step(state_, id) != Matcher::kDead; }

std::optional<uint32_t> Row::forced_single() const { return c_->forced_single(state_); }

std::optional<uint32_t> Constraint::forced_single(uint32_t state) const {
  if (state == Matcher::kDead || tok_->size() == 0) return std::nullopt;
  if (single_.size() <= state) single_.resize(state + 1, -2);
  if (single_[state] != -2)
    return single_[state] >= 0 ? std::optional<uint32_t>(static_cast<uint32_t>(single_[state])) : std::nullopt;

  const TokenTable& t = *tok_;
  if (t.size() == 1) {
    const bool ok = step(state, 0) != Matcher::kDead;
    single_[state] = ok ? 0 : -1;
    return ok ? std::optional<uint32_t>(0u) : std::nullopt;
  }
  if (m_.free(state) || all(state)) {
    single_[state] = -1;
    return std::nullopt;
  }

  int64_t found = -1;
  uint32_t count = 0;

  if (const auto bit_it = bits_.find(state); bit_it != bits_.end()) {
    const std::vector<uint64_t>& bits = *bit_it->second;
    for (size_t w = 0; w < bits.size(); ++w) {
      const uint64_t word = bits[w];
      if (word == 0) continue;
      count += static_cast<uint32_t>(std::popcount(word));
      if (count > 1) break;
      found = static_cast<int64_t>(w * 64 + static_cast<size_t>(std::countr_zero(word)));
    }
    single_[state] = count == 1 ? found : -1;
    return count == 1 ? std::optional<uint32_t>(static_cast<uint32_t>(found)) : std::nullopt;
  }

  const int fb = m_.forced_byte(state);
  if (fb >= 0) {
    // Only non-marker tokens starting with byte `fb` can be valid.
    const char target = static_cast<char>(fb);
    auto it = std::lower_bound(t.sorted.begin(), t.sorted.end(), target, [&](uint32_t id, char c) {
      return t.bytes[id].empty() || static_cast<unsigned char>(t.bytes[id][0]) < static_cast<unsigned char>(c);
    });
    for (; it != t.sorted.end(); ++it) {
      const uint32_t id = *it;
      if (t.bytes[id].empty() || t.bytes[id][0] != target) break;
      if (step(state, id) != Matcher::kDead) {
        found = static_cast<int64_t>(id);
        if (++count > 1) break;
      }
    }
    single_[state] = count == 1 ? found : -1;
    return count == 1 ? std::optional<uint32_t>(static_cast<uint32_t>(found)) : std::nullopt;
  }

  for (const uint32_t id : t.markers) {
    if (m_.marker(state, id) != Matcher::kDead) {
      found = static_cast<int64_t>(id);
      if (++count > 1) break;
    }
  }
  if (count <= 1 && !m_.only_markers(state)) {
    std::vector<uint32_t> at{state};
    size_t dead = SIZE_MAX;
    for (size_t i = 0; i < t.sorted.size() && count <= 1; ++i) {
      const uint32_t id = t.sorted[i];
      const std::string& b = t.bytes[id];
      const size_t common = t.lcp[i];
      if (dead != SIZE_MAX && common > dead) continue;
      dead = SIZE_MAX;
      if (b.empty()) continue;
      if (at.size() < b.size() + 1) at.resize(b.size() + 1);
      size_t d = std::min(common, b.size());
      for (; d < b.size(); ++d) {
        at[d + 1] = m_.byte(at[d], static_cast<unsigned char>(b[d]));
        if (at[d + 1] == Matcher::kDead) break;
      }
      if (d == b.size()) {
        found = static_cast<int64_t>(id);
        ++count;
      } else {
        dead = d;
      }
    }
  }
  single_[state] = count == 1 ? found : -1;
  return count == 1 ? std::optional<uint32_t>(static_cast<uint32_t>(found)) : std::nullopt;
}

std::vector<uint32_t> Constraint::forced_prefix(std::span<const uint32_t> tail, uint32_t max_tokens) const {
  std::vector<uint32_t> out;
  if (max_tokens == 0 || tok_->size() == 0) return out;
  uint32_t s = state_;
  for (const uint32_t id : tail) s = step(s, id);
  if (s == Matcher::kDead) return out;

  const TokenTable& t = *tok_;
  while (out.size() < max_tokens) {
    if (const auto only = forced_single(s)) {
      const uint32_t ns = step(s, *only);
      if (ns == Matcher::kDead) break;
      out.push_back(*only);
      s = ns;
      continue;
    }
    const std::string fb = m_.forced_bytes(s, 64);
    if (fb.empty()) break;

    // Minimal-token cover of `fb` over `tok_->sorted` (preferring longer merges on ties), matching BPE greedily.
    const size_t n = fb.size();
    constexpr uint32_t kInf = UINT32_MAX;
    std::vector<uint32_t> dp(n + 1, kInf);
    std::vector<size_t> prev_pos(n + 1, 0);
    std::vector<size_t> prev_len(n + 1, 0);
    std::vector<uint32_t> prev_tok(n + 1, 0);
    dp[0] = 0;

    for (size_t p = 0; p < n; ++p) {
      if (dp[p] == kInf) continue;
      const size_t max_l = std::min<size_t>(32, n - p);
      for (size_t l = 1; l <= max_l; ++l) {
        const std::string_view sub(fb.data() + p, l);
        const auto it = std::lower_bound(t.sorted.begin(), t.sorted.end(), sub,
                                         [&](uint32_t id, std::string_view key) { return t.bytes[id] < key; });
        if (it == t.sorted.end() || !std::string_view(t.bytes[*it]).starts_with(sub)) break;
        if (t.bytes[*it] == sub) {
          const size_t q = p + l;
          const uint32_t cand = dp[p] + 1;
          if (cand < dp[q] || (cand == dp[q] && l > prev_len[q])) {
            dp[q] = cand;
            prev_pos[q] = p;
            prev_len[q] = l;
            prev_tok[q] = *it;
          }
        }
      }
    }

    const uint32_t room = max_tokens - static_cast<uint32_t>(out.size());
    size_t best_end = 0;
    for (size_t q = n; q > 0; --q) {
      if (dp[q] <= room) {
        best_end = q;
        break;
      }
    }
    if (best_end == 0) break;

    std::vector<uint32_t> seg;
    for (size_t q = best_end; q > 0; q = prev_pos[q]) seg.push_back(prev_tok[q]);
    std::reverse(seg.begin(), seg.end());

    bool ok = true;
    for (const uint32_t tok : seg) {
      const uint32_t ns = step(s, tok);
      if (ns == Matcher::kDead) {
        ok = false;
        break;
      }
      out.push_back(tok);
      s = ns;
    }
    if (!ok || best_end < n) break;
  }
  return out;
}

const std::vector<uint64_t>& Row::bits() const {
  if (bits_) return *bits_;
  if (const auto it = c_->bits_.find(state_); it != c_->bits_.end()) {
    bits_ = it->second;
    return *bits_;
  }
  const TokenTable& t = *c_->tok_;
  auto out = std::make_shared<std::vector<uint64_t>>((t.size() + 63) / 64, 0);
  std::vector<uint64_t>& bits = *out;
  const auto set = [&](uint32_t id) { bits[id / 64] |= uint64_t(1) << (id % 64); };
  if (state_ == Matcher::kDead || c_->all(state_)) {
    for (uint32_t id = 0; id < t.size(); ++id) set(id);
  } else {
    for (const uint32_t id : t.markers)
      if (c_->m_.marker(state_, id) != Matcher::kDead) set(id);
    const bool free = c_->m_.free(state_);
    // the sorted ids' walk: at[d] is the state after the current token's first d bytes; a prefix refused at byte
    // `dead` refuses every following token that shares more than `dead` bytes with it
    std::vector<uint32_t> at{state_};
    size_t dead = SIZE_MAX;
    for (size_t i = 0; i < t.sorted.size(); ++i) {
      const uint32_t id = t.sorted[i];
      const std::string& b = t.bytes[id];
      const size_t common = t.lcp[i];
      if (dead != SIZE_MAX && common > dead) continue;
      dead = SIZE_MAX;
      if (b.empty()) {
        if (free) set(id);
        continue;
      }
      if (at.size() < b.size() + 1) at.resize(b.size() + 1);
      size_t d = std::min(common, b.size());
      for (; d < b.size(); ++d) {
        at[d + 1] = c_->m_.byte(at[d], static_cast<unsigned char>(b[d]));
        if (at[d + 1] == Matcher::kDead) break;
      }
      if (d == b.size()) set(id);
      else dead = d;
    }
  }
  if (c_->bits_.size() >= Constraint::kBitsKept) c_->bits_.clear();
  c_->bits_[state_] = out;
  bits_ = std::move(out);
  return *bits_;
}

}  // namespace server::grammar
