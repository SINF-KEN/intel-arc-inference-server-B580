#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "runtime/prompt_media.h"
#include "server/lookup_in_dflash.h"   // LookupInDFlashOptions (lookup_policy)

namespace server::grammar {
class Constraint;
struct TokenTable;
}  // namespace server::grammar

namespace server {

struct StreamerIface {
  virtual ~StreamerIface() = default;
  virtual std::string push(uint32_t id) = 0;
  virtual std::string flush() = 0;
};

// One piece of a prompt a chat format builds in pieces (Qwen4, server/chat_qwen4.h): `special` pieces are the format's
// own markers, encoded with the added tokens matched; the others are message data, encoded as plain text.
struct PromptPiece {
  std::string text;
  bool special = false;
  // Not empty: the piece's ids as they are, not encoded (a thinking block restored from the ids the model wrote).
  std::vector<uint32_t> ids{};
  bool operator==(const PromptPiece&) const = default;
};

struct TokIface {
  virtual ~TokIface() = default;
  virtual std::vector<uint32_t> encode(std::string_view text) = 0;
  // A prompt in pieces: each piece encoded on its own and the ids joined. `reuse`: a request's prompts, one at
  // a time - the ids of the previous prompt's leading pieces that are unchanged are kept.
  virtual std::vector<uint32_t> encode_pieces(const std::vector<PromptPiece>& pieces, bool reuse) {
    (void)pieces;
    (void)reuse;
    throw std::logic_error("this tokenizer cannot encode a prompt in pieces");
  }
  // The requests' prompts, one at a time: encode(text), which may reuse the ids of the previous prompt's shared
  // start (tok::Tokenizer::encode_extending).
  virtual std::vector<uint32_t> encode_prompt(std::string_view text) { return encode(text); }
  virtual std::string decode(const std::vector<uint32_t>& ids) = 0;
  virtual std::unique_ptr<StreamerIface> streamer() = 0;
  virtual uint32_t vocab_used() = 0;
  // Every id's bytes and which ids are added tokens (structured output's grammar, server/grammar.h). Null (the
  // default): the server reads each id's text through decode().
  virtual std::shared_ptr<const grammar::TokenTable> token_table() { return nullptr; }
};

struct TemplateIface {
  virtual ~TemplateIface() = default;
  // `messages` and `tools` in the request's own key order (ordered_json): the template prints tools with tojson and
  // arguments with `| items`, so the order is part of the prompt - transformers' and vLLM's (Python dicts) keep it.
  virtual std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                             bool enable_thinking) = 0;
  // with the request's chat_template_kwargs as template variables beside
  // enable_thinking (Kolibri-1's reasoning_effort; server/chat_format.h says
  // which models get them). The default ignores them.
  virtual std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                         bool enable_thinking, const nlohmann::json& kwargs) {
    (void)kwargs;
    return render(messages, tools, enable_thinking);
  }
};

// the distinct token ids of one request's prompt and output so far - what HF's repetition penalty
// is applied to. A bit set over the ids (a vocabulary is at most 2^20 ids) plus the list in insertion order.
class SeenIds {
 public:
  static constexpr uint32_t kMaxId = 1u << 20;
  void add(uint32_t id) {
    if (id >= kMaxId) throw std::out_of_range("SeenIds: id " + std::to_string(id) + " is outside the vocabulary");
    if (bits_.size() <= id / 64) bits_.resize(id / 64 + 1, 0);
    const uint64_t bit = uint64_t(1) << (id % 64);
    if ((bits_[id / 64] & bit) != 0) return;
    bits_[id / 64] |= bit;
    list_.push_back(id);
  }
  bool contains(uint32_t id) const { return id / 64 < bits_.size() && (bits_[id / 64] >> (id % 64) & 1) != 0; }
  const std::vector<uint32_t>& distinct() const { return list_; }
  // An id the request generated: seen, and counted for the presence and frequency penalties (which, as in vLLM, cover
  // the generated ids only - the prompt's go through add()). One map update per id, never a rescan of the output.
  void add_output(uint32_t id) {
    add(id);
    ++counts_[id];
    if (calls_exempt_ && !call_step(id, call_)) ++outside_[id];
  }
  // The server-side penalties (Sampling::presence_exempt / frequency_exempt): they count the ids outside a tool-call
  // block (`open` .. `close`, the markers included) and leave a row inside one alone - a call's JSON or XML
  // legitimately repeats its keys and names. output_counts() still counts every generated id (a client's penalty).
  void exempt_calls(uint32_t open, uint32_t close) {
    calls_exempt_ = true;
    call_open_ = open;
    call_close_ = close;
  }
  // The same for a format whose call is a message to a tool with no marker of its own (Muse Glimmer 1.5): a message's
  // header - the ids from `start` to `message`, both included - is exempt whoever it names, and so is the body up to
  // the id that ends it (`ends`, included) unless the header's ids are one of `plain` (the headers of the reasoning,
  // the commentary and the answer, with and without the role the prompt may have written already). The markers of a
  // call are plain text there, written again in every call. `header_open`: the output starts inside a header.
  struct CallMessages {
    uint32_t start = 0, message = 0;
    std::vector<uint32_t> ends;
    std::vector<std::vector<uint32_t>> plain;
  };
  void exempt_call_messages(const CallMessages* marks, bool header_open) {
    calls_exempt_ = true;
    messages_ = marks;
    call_.header = header_open;
  }
  bool reads_messages() const { return messages_ != nullptr; }
  bool calls_exempt() const { return calls_exempt_; }
  // Where the ids so far end: inside a block, and (messages) inside a header with its ids.
  struct CallState {
    bool in_call = false, header = false;
    bool called = false;   // (messages) a message to a tool has ended
    bool opened = false;   // (messages) the header was opened by an id of the output, so its role is still to come
    std::vector<uint32_t> ids;
    bool exempt() const { return in_call || header; }   // the row after them is not penalised
  };
  const CallState& call_state() const { return call_; }
  // One id after the ones before it (`at`: where those end, updated): true when the id is exempt - a
  // marker or inside a block.
  bool call_step(uint32_t id, CallState& at) const {
    if (messages_) {
      if (id == messages_->start) {
        at.header = at.opened = true;
        at.in_call = false;
        at.ids.clear();
        return true;
      }
      if (at.header) {
        if (id == messages_->message) {
          at.header = false;
          at.in_call = std::ranges::find(messages_->plain, at.ids) == messages_->plain.end();
          at.ids.clear();
        } else if (at.ids.size() < kHeaderIds) {
          at.ids.push_back(id);
        }
        return true;
      }
      if (std::ranges::find(messages_->ends, id) == messages_->ends.end()) return at.in_call;
      at.called = at.called || at.in_call;
      at.in_call = false;
      return true;
    }
    if (id == call_open_) {
      at.in_call = true;
      return true;
    }
    if (id == call_close_) {
      at.in_call = false;
      return true;
    }
    return at.in_call;
  }
  uint32_t output_count(uint32_t id) const {
    const auto it = counts_.find(id);
    return it == counts_.end() ? 0 : it->second;
  }
  const std::unordered_map<uint32_t, uint32_t>& output_counts() const { return counts_; }
  // With exempt_calls: the generated ids outside a tool-call block.
  const std::unordered_map<uint32_t, uint32_t>& outside_counts() const { return outside_; }

 private:
  std::vector<uint64_t> bits_;
  std::vector<uint32_t> list_;
  std::unordered_map<uint32_t, uint32_t> counts_, outside_;
  bool calls_exempt_ = false;
  CallState call_;
  uint32_t call_open_ = 0, call_close_ = 0;
  const CallMessages* messages_ = nullptr;

 public:
  static constexpr size_t kHeaderIds = 64;   // a header longer than any plain one names a tool
};

// Muse Glimmer 1.5: what a row may write by where it stands among the messages (SeenIds::CallState after the
// request's ids and the row's tail), so nothing is refused inside a message's body, a tool call's arguments included.
//   no_self       no reasoning message: thinking off with tools to call, or the server closed the reasoning.
//   call_first    tool_choice required: until a message to a tool has ended, no id that ends the turn outside such
//                 a message and no message to the user.
// Under either, a header holds only what the template writes there: the role where the prompt did not write it, then
// " to=" and a recipient the case allows - a tool of the request, commentary, self unless no_self, user unless a call
// must come first - and <|message|> after a whole one. `nodes` is that list as a tree over ids, every way the
// tokenizer writes each header in whole tokens: a row inside a header may write only an id that stays on a branch
// to an allowed recipient, so no other separator, spelling or recipient can be written, and a header that is not on
// the tree cannot close. A tool whose name begins with a recipient's ("self_check") shares its branch: the id stays
// and only the close after the bare recipient is refused. Without either flag a header is free.
// The server sets no_self where it writes ids itself (a close of the reasoning), so every row of one speculative
// step reads the same rules.
struct HeaderRules {
  enum : uint8_t { kTool = 1, kCommentary = 2, kSelf = 4, kUser = 8 };
  struct Node {
    uint8_t leads = 0;    // the recipients a header through this node may name
    uint8_t closes = 0;   // the recipients whose header ends here
    std::vector<std::pair<uint32_t, uint32_t>> next;   // an id, and the node after it
  };
  std::vector<Node> nodes;   // nodes[0]: a header after its role
  // a text's one id, where one id writes exactly it: what the tree is built from, kept by the server across requests
  // and read under the tokenizer's lock
  std::shared_ptr<std::map<std::string, std::optional<uint32_t>>> tokens;
  bool no_self = false;
  bool call_first = false;
  std::vector<uint32_t> role;   // the ids of "assistant", which open a header the prompt did not open
  uint32_t message = 0;         // <|message|>
  std::vector<uint32_t> ends;   // the ids that end the turn

  // The row after the ids of `seen` and `tail`: true when it may write only the ids of `only`; the ids it may not
  // write are appended to `banned` either way.
  bool row(const SeenIds& seen, std::span<const uint32_t> tail, std::vector<uint32_t>& banned,
           std::vector<uint32_t>& only) const {
    SeenIds::CallState at = seen.call_state();
    for (uint32_t id : tail) seen.call_step(id, at);
    const bool first = call_first && !at.called;
    if (first && !at.in_call) banned.insert(banned.end(), ends.begin(), ends.end());
    if (!at.header || !(first || no_self)) return false;
    const uint8_t allowed = kTool | kCommentary | (no_self ? 0 : kSelf) | (first ? 0 : kUser);
    std::span<const uint32_t> h(at.ids);
    bool on = !nodes.empty() && h.size() < SeenIds::kHeaderIds;
    if (at.opened) {   // the role first
      const size_t n = std::min(h.size(), role.size());
      on = on && std::equal(h.begin(), h.begin() + n, role.begin());
      if (on && n < role.size()) {
        only.push_back(role[n]);
        return true;
      }
      h = h.subspan(n);
    }
    uint32_t node = 0;
    for (size_t i = 0; on && i < h.size(); ++i) {
      const auto it = std::ranges::find(nodes[node].next, h[i], &std::pair<uint32_t, uint32_t>::first);
      on = it != nodes[node].next.end();
      if (on) node = it->second;
    }
    if (on) {
      for (const auto& [id, to] : nodes[node].next)
        if (nodes[to].leads & allowed) only.push_back(id);
      if (nodes[node].closes & allowed) only.push_back(message);
    }
    if (!only.empty()) return true;
    banned.push_back(message);   // a header that is not the template's does not close
    return false;
  }
};

struct Sampling {
  bool greedy = true;
  float temperature = 1.0f;
  uint32_t top_k = 20;
  float top_p = 0.95f;
  uint64_t seed = 0;
  bool has_seed = false;
  // a model's logit transform before temperature / top-k / top-p, applied on the host
  // inside server::filter_probs (so sampling and every acceptance path see the same p): z' = logit_mult x z, then
  // with softcap > 0, softcap x tanh(z' / softcap) - fp32, monotone (greedy, the device argmax over the raw row, is
  // unchanged). No served model sets it (1 and 0: filter_probs untransformed).
  // Model properties, set with the server's sampling defaults - never request fields.
  float logit_mult = 1.0f;
  float softcap = 0.0f;
  // HF's repetition penalty (1.0: none), applied to the host logits row before temperature, top-k and top-p over `seen` -
  // the distinct ids of the request's prompt and of every id the server has consumed so far (null when the penalty is 1) -
  // and, in a step or a speculative iteration, the pending id and drafts not yet consumed (server::filter_probs' `tail`).
  float repetition_penalty = 1.0f;
  // OpenAI's presence and frequency penalties (0: none), applied to the same host row after the repetition penalty and
  // before temperature: logit[t] -= presence_penalty * (count[t] > 0) + frequency_penalty * count[t], count over the ids
  // the request generated (SeenIds::output_count, plus the pending id and drafts in `tail`), never its prompt.
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  // vLLM's min_p (0: off): after temperature, a candidate whose probability is below min_p x the top candidate's is
  // dropped, before top-p. It never drops the top candidate, so it does not make a greedy request sampled.
  float min_p = 0.0f;
  // The presence / frequency penalty is the server's (the built-in loop default or --override-generation-config, the
  // request naming none: server::with_loop_default): ids inside a tool-call block are exempt from it
  // (SeenIds::exempt_calls). A penalty the request sends is applied everywhere, as vLLM does.
  bool presence_exempt = false, frequency_exempt = false;
  const SeenIds* seen = nullptr;
  bool penalised() const { return repetition_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f; }
  // Ids the sampler never picks: their logits are -inf in server::filter_probs, so greedy and seeded requests stay
  // reproducible. The server points it at the request's own list (tool_choice none's call opener, and Inkling's
  // non-call block markers from the answer start of a forced call: server/chat_format.h ToolOpener) and makes a greedy
  // request the same choice taken on the host (top-k 1), as penalise() does - unless the engine redraws a banned
  // pending id itself (EngineIface::redraws_banned), when the greedy request keeps the device path and this masked copy
  // serves the redraw. The list grows only where the server
  // writes ids itself, so every row of one speculative step sees the same list.
  const std::vector<uint32_t>* banned = nullptr;
  // Muse's rules by a row's place among the messages (null: none); they read `seen`, which then holds every id the
  // request consumed whether or not a penalty counts them.
  const HeaderRules* header_rules = nullptr;
  bool banning() const { return (banned && !banned->empty()) || header_rules; }
  void rule(const HeaderRules& rules, const SeenIds& ids) {
    header_rules = &rules;
    seen = &ids;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
  void ban(const std::vector<uint32_t>& ids) {
    banned = &ids;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
  // Structured output (server/grammar.h): a row's ids outside the grammar's next ones are masked in
  // server::filter_probs and the candidate filters, the row's grammar state read after the request's consumed ids and
  // the row's tail (the pending id and the drafts before it), so the acceptance checks every draft against it. Null:
  // none.
  const grammar::Constraint* grammar = nullptr;
  // A request with a grammar: a greedy one becomes the same choice taken on the host (top-k 1 over the masked row), as
  // penalise() does.
  void constrain(const grammar::Constraint& c) {
    grammar = &c;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
  // A request with a penalty: `ids` are its seen ids, and a greedy one becomes the same choice taken on the host - top-k
  // 1 over the penalised row - since the device argmax knows nothing of the penalty.
  void penalise(const SeenIds& ids) {
    seen = &ids;
    if (greedy) {
      greedy = false;
      top_k = 1;
    }
  }
};

struct EngineIface {
  virtual ~EngineIface() = default;
  virtual void reset() = 0;
  // reset() and everything else back to the state the load left (POST /v1/control/reset; b70-decode between the
  // lengths of a --prefill-length list): an engine whose load plan changes at run time (Qwen3.8-Flash-Next's lend of the
  // prefill scratch to the expert tier) puts it back; the default is reset().
  virtual void reset_to_load() { reset(); }
  virtual void prefill(const std::vector<uint32_t>& ids) = 0;
  virtual uint32_t step(const Sampling& s) = 0;
  virtual uint32_t max_len() = 0;
  virtual uint32_t pos() = 0;
  // A call that threw left the session without a valid state although the cards are well (one card's part came too late, or a
  // step's n-gram rows from the drive):
  // reset() or load_state() starts it again, and the request may be computed again. false (the default): the error is
  // the request's.
  virtual bool state_lost() { return false; }
  // the pending id - what the next step(), step_many() or proposer iteration returns first - read without
  // running a decode step. After a prefill or ingest it is the first generated id, after a step or a speculative run
  // the id the run's last row gave; the server sends it before the next call runs. A request that samples draws its
  // first one here from the prompt's last logits row, as that call would. truncate_to() and redraw_banned() may replace
  // it, a second call without them returns the same id.
  // std::nullopt (the default) where the engine cannot say: the server learns it from the call.
  virtual std::optional<uint32_t> pending_id(const Sampling&) { return std::nullopt; }
  // A request's images (runtime/prompt_media.h): its tokens' rotary positions and the embedding rows its prompt pass
  // takes in place of the table's, for every later prefill, ingest and step until the next set_media (reset() keeps
  // them); null: positions are the index again. Only an engine whose model has a vision tower takes them.
  virtual void set_media(std::shared_ptr<const runtime::PromptMedia>) {
    throw std::logic_error("EngineIface: this engine takes no images");
  }

  // the prefix cache's engine calls, runtime::Engine's behind
  // EngineAdapter. Defaults throw, so an engine without them runs with the cache off only.
  virtual uint32_t block() { return 2048; }                  // runtime::Engine::kBlock
  // the positions a prompt-pass snapshot is restored at to continue with a prefill: multiples of it
  // (runtime::kRestoreGrid: the linear attention's sub-chunk), so the rest of the prompt is computed as a cold run
  // computes it. 1 (the default): every position, an engine whose prompt pass computes each row alone.
  virtual uint32_t restore_grid() { return 1; }
  virtual size_t state_bytes() { return unsupported<size_t>(); }
  virtual size_t kv_bytes(uint32_t) { return unsupported<size_t>(); }
  // the KV cache's form (0 = bf16, 1 = int8), which keys the prefix cache.
  virtual uint64_t kv_form() { return 0; }
  // the drafter whose ring save_state carries (runtime::TapDrafter::key), 0 without one - keys the
  // prefix cache beside kv_form (server::store_root), so a snapshot is restored only beside the drafter it was
  // written with.
  virtual uint64_t drafter_key() { return 0; }
  virtual void save_state(void*) { unsupported<int>(); }
  virtual void load_state(const void*, uint32_t) { unsupported<int>(); }
  virtual void save_kv(uint32_t, uint32_t, void*) { unsupported<int>(); }
  virtual void load_kv(uint32_t, uint32_t, const void*) { unsupported<int>(); }
  // BatchEngineIface::snap_beside's twin, for one request of several behind cli::ReplicaEngine: between
  // snap_beside(true) and snap_beside(false) save_state and save_kv return with their copies to the host still running;
  // from any thread, snap_beside_wait() waits for them and snap_beside_done() asks whether they ended. The caller waits
  // before a call that changes the session.
  // False: it copies within each call.
  virtual bool snap_beside(bool) { return false; }
  virtual void snap_beside_wait() {}
  virtual bool snap_beside_done() { return true; }
  // what the first decode call reads beyond the state and the KV once a prefill has ended - the last
  // prompt row's logits (a sampled first id draws from them) and the pending id. head_bytes() == 0 (the default):
  // none kept, a prompt is never restored whole. save_head runs once the prefill that ends the prompt has;
  // load_head after load_state and load_kv at that same pos, and then leaves the engine as that prefill did - the
  // first generated id pending, a new request begun - with nothing to prefill.
  virtual size_t head_bytes() { return 0; }
  virtual void save_head(void*) { unsupported<int>(); }
  virtual void load_head(const void*) { unsupported<int>(); }
  // runtime::Engine::ingest: ids through the decode replay, one each; the prefix cache
  // feeds the last prompt id this way so that the prompt-end snapshot sits at len - 1.
  virtual void ingest(const std::vector<uint32_t>&) { unsupported<int>(); }

  // speculative decoding. mtp_k() == 0 (the default) means the
  // server calls step() only. Otherwise step_many(s, k) runs one
  // draft/verify/accept iteration with k drafts (k <= mtp_k(); `--spec mtp`
  // chooses k per iteration, k = 0 is one plain step) and returns 1 .. k + 1 ids in
  // order, the first being what step() would have returned; pos() then counts all of
  // them. When the server keeps fewer (a stop, EOS or max_tokens inside the run),
  // truncate_to(pos) rewinds the engine to the last kept id, so the session holds exactly
  // the prompt and the ids the server consumed - as a run of step() calls would.
  virtual uint32_t mtp_k() { return 0; }
  virtual std::vector<uint32_t> step_many(const Sampling& s, uint32_t k) {
    (void)k;
    return {step(s)};
  }
  virtual void truncate_to(uint32_t pos) { (void)pos; }
  // Full attention only. Save the first rows at the end of the slot (restore_at == 0),
  // or put them back and resume at restore_at, including the untouched rows in between.
  virtual void move_prompt_kv(uint32_t /*rows*/, uint32_t /*restore_at*/) { unsupported<int>(); }
  // tool_choice's masked ids on a greedy request, decoded on the device path: before each step the server asks the
  // engine to redraw the pending id - what that step returns first - when it is one of `masked.banned`, from its own
  // logits row on the host with `masked` (top-k 1 over the masked row: the masked argmax). The server cuts a
  // speculative run just before a banned id (truncate_to), so that id is the pending one at the next call, and drafting
  // goes on. redraws_banned() false (the default): the server takes the request's every id on the host instead
  // (Sampling::ban).
  virtual bool redraws_banned() { return false; }
  virtual void redraw_banned(const Sampling& masked) { (void)masked; }
  // The drafts the last step_many(s, k) verified: k, or fewer when the engine's drafter stopped at a draft it was
  // unsure of (Inkling's DFlash 2: the walk's confidence). The policy learns from the drafts that were verified.
  virtual uint32_t drafted(uint32_t k) { return k; }
  // True when the engine drafts its deepest block (mtp_k()) whenever step_many asks for any drafts and verifies the
  // count it picks itself (Flash-Next's DFlash 2 with the draft stop): the scheduler then asks each row for mtp_k().
  virtual bool drafts_deepest() { return false; }

  // `--spec mtp` with auto K, greedy requests: the drafts chosen as they are made (server::StepK).
  // chooses_drafts() == false (the default) means the server never calls step_chosen(). Otherwise step_chosen(s, k,
  // choose) is step_many(s, k) whose MTP head drafts one at a time and, after draft j (1-based), calls choose(j, p)
  // with the head's probability p for it: < 0 drafts another (up to k; the engine may stop sooner near max_len, and
  // then verifies every draft made), otherwise the first that-many drafts are verified (0: one plain step after the
  // drafts). It returns what step_many returns.
  using DraftChoice = std::function<int(uint32_t j, float p)>;
  virtual bool chooses_drafts() { return false; }
  virtual std::vector<uint32_t> step_chosen(const Sampling& s, uint32_t k, const DraftChoice& choose) {
    (void)choose;
    return step_many(s, k);
  }

  // Verify drafts proposed OUTSIDE the engine
  // (prompt lookup). verify_k() == 0 (the default) means the engine cannot, and the server
  // never calls step_drafts(). Otherwise step_drafts(s, propose) runs one iteration:
  //   1. it calls propose(x) exactly once, with x the pending id (what step() would return
  //      now); the proposer answers d_1 .. d_k (k <= verify_k(), possibly 0) continuing x;
  //   2. it verifies them at M = k + 1 rows (the engine may verify fewer, near max_len; k = 0
  //      is one plain step) and keeps the longest acceptable prefix d_1 .. d_j - greedy: the
  //      target's argmax equals the draft; sampled: server::accept_sampled (the target's own
  //      draws at the rows: the ids plain steps draw there);
  //   3. it returns x, d_1 .. d_j (1 .. k + 1 ids); pos() counts all of them, and
  //      truncate_to() shortens the run exactly as after step_many().
  using Proposer = std::function<std::vector<uint32_t>(uint32_t pending)>;
  virtual uint32_t verify_k() { return 0; }
  virtual std::vector<uint32_t> step_drafts(const Sampling& s, const Proposer& propose) {
    (void)propose;
    return {step(s)};
  }

  // prompt lookup inside DFlash. dflash_window() == 0 (the default)
  // means the engine has no tap drafter, and the server never calls step_drafts_or_many(); otherwise it is the
  // drafter's window (the positions its ring holds back from the pending one). step_drafts_or_many(s, k, propose) runs
  // one iteration: it calls propose(x) exactly once, with x the pending id, and then
  //   - drafts d_1 .. d_m (m <= mtp_k()): verified exactly as step_drafts() verifies them (greedy: argmax; sampled:
  //     accept_sampled), the drafter's draft pass skipped - its projection of the committed rows still runs, so its
  //     ring is the one a DFlash iteration would leave;
  //   - no drafts: step_many(s, k) - one DFlash iteration at k (k = 0: one plain step).
  // It returns x and the kept drafts; truncate_to() shortens the run as after step_many().
  virtual uint32_t dflash_window() { return 0; }
  // The positions a tap drafter's ring holds (0: no such drafter), also where no lookup runs inside it.
  virtual uint32_t drafter_ring() { return 0; }
  virtual std::vector<uint32_t> step_drafts_or_many(const Sampling& s, uint32_t k, const Proposer& propose) {
    (void)propose;
    return step_many(s, k);
  }

  // prompt lookup inside MTP, `--spec auto` / `mtp`: mtp_lookup() == false (the default) means the
  // server never calls step_drafts_or_chosen(). Otherwise step_drafts_or_chosen(s, k, propose, choose) runs one
  // iteration as step_drafts_or_many() does - propose(x) exactly once; drafts d_1 .. d_m (m <= mtp_k()) verified
  // exactly as step_drafts() verifies them, the head's draft lists skipped (the verify rewrites the head's KV and
  // hidden as an MTP verify does) - except that no drafts is one MTP iteration: step_chosen(s, k, choose) when
  // `choose` is set (greedy requests, the per-step draft choice), step_many(s, k) otherwise.
  virtual bool mtp_lookup() { return false; }
  virtual std::vector<uint32_t> step_drafts_or_chosen(const Sampling& s, uint32_t k, const Proposer& propose,
                                                      const DraftChoice& choose) {
    (void)propose;
    (void)choose;
    return step_many(s, k);
  }
  // one card, the engine's wide verify list: lookup_wide_k() is the deepest lookup verify the engine
  // takes (runtime::Engine::kWideK, 15; 0: none - the server's policy then never proposes past mtp_k()).
  // step_drafts_or_confirmed is step_drafts_or_chosen that may also take a lookup run the MTP head confirms: when
  // propose(x) gave no drafts and `choose` is set, it asks confirm.candidate() once; with a candidate, the head's first
  // two drafts are compared with it and, when both agree, the candidate is verified instead of the head's drafts and confirm.confirmed() is
  // called (the iteration is then a lookup iteration with candidate.size() drafts); otherwise the MTP iteration runs as
  // step_drafts_or_chosen's. The default ignores `confirm`.
  struct LookupConfirm {
    std::function<std::vector<uint32_t>()> candidate;
    std::function<void()> confirmed;
    // Adapters without short prompt confirmation can still confirm store drafts within their row budget.
    std::function<std::vector<uint32_t>(uint32_t cap)> store_candidate;
  };
  virtual uint32_t lookup_wide_k() { return 0; }
  // The wide verify's bars for this engine (LookupInDFlashOptions::wide_keep / wide_after); the default keeps them.
  virtual void lookup_policy(LookupInDFlashOptions& o) { (void)o; }
  // lookup inside MTP, the server's round costs at pos in plain steps (LiveCost; server::HeadRound): the head's
  // round at K (its draft pass and verify) and a verify of `rows` rows (1 .. lookup_wide_k() + 1). 0 = no table:
  // lookup then runs as its policy proposes, unpriced.
  virtual double round_cost(uint32_t pos, uint32_t k) {
    (void)pos, (void)k;
    return 0;
  }
  virtual double verify_cost(uint32_t pos, uint32_t rows) {
    (void)pos, (void)rows;
    return 0;
  }
  // the deepest lookup verify beside it (runtime::Engine::widest_k: 31 or 63; 0: none).
  virtual uint32_t lookup_deep_k() { return 0; }
  // the most lookup drafts this iteration's verify checks (the engine's deepest list at this position, 16
  // rows for a sampled request); the server cuts a proposal to it, so the policy observes what was verified.
  virtual uint32_t lookup_cap(const Sampling& s) {
    (void)s;
    return UINT32_MAX;
  }
  virtual std::vector<uint32_t> step_drafts_or_confirmed(const Sampling& s, uint32_t k, const Proposer& propose,
                                                         const DraftChoice& choose, const LookupConfirm& confirm) {
    (void)confirm;
    return step_drafts_or_chosen(s, k, propose, choose);
  }

 private:
  template <class T>
  static T unsupported() {
    throw std::logic_error("EngineIface: this engine does not support the prefix cache");
  }
};

struct Deps {
  TokIface& tok;
  TemplateIface& tmpl;
  EngineIface& engine;
};

}  // namespace server
