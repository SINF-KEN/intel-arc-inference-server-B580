#pragma once
#include <array>
#include "loader/inkling2_loader.h"
#include "runtime/draft_pass.h"
#include "runtime/gpu_state.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill/fp32_operands.h"

namespace runtime::inkling2 {

inline constexpr uint32_t kRows = 8, kRing = 4096, kDraftRing = 2048, kPartitions = 32;
// ink_glue.cl INK_GLUE_SPLIT's fused mixes and controller norms: a work-group of FUSED_WG a (row, stream)
inline constexpr uint32_t kGlueFused = 768;
// The drafter's full layer: its key spans a kv head (df_attn FULL_TARGETS).
inline constexpr uint32_t kDraftPartitions = 128;
// candidate head (head_cand.cl): C candidates a row from the 2-bit pass, NC = 8 C columns rescored by the
// int8 head; df_candidate's 4096-logit chunks.
struct StepIo {
  uint32_t pos, n_active, cur_token[8];   // Control's first words, in its order
  uint32_t k, proj_pos, proj_n;           // DFlashCtl's first words
  uint32_t out_token[8], drafts[8];       // copied back: the predictions, cur_token (drafts from [1])
  uint32_t accepted;                      // copied back: DFlashCtl::proj_n after the round's ink_accept
};
inline constexpr uint32_t kCandidates = 64, kCandidateColumns = 512, kCandidateChunk = 4096;
inline constexpr size_t kCandidateHeadBytes =
    size_t(model::Inkling2Desc::head_rows / 16) * (model::Inkling2Desc::hidden / 64) * 72 * sizeof(uint32_t);
inline constexpr size_t kCandidateChunks = (model::Inkling2Desc::head_rows + kCandidateChunk - 1) / kCandidateChunk;
inline constexpr size_t kCandidateParts = size_t(kRows) * kCandidateChunks * kCandidates * 8,
                        kCandidateIds = size_t(kRows) * kCandidates * 4,
                        kCandidateWeights = size_t(kCandidateColumns) * model::Inkling2Desc::hidden,
                        kCandidateScales = size_t(kCandidateColumns) * 4,
                        kCandidateScores = size_t(kRows) * kCandidateColumns * 4;
// A prompt chunk's rows (the experts' sort fills its 256-row items best at 4096); attention takes a chunk in parts
// of kPrefillAttentionRows, which the window ring holds with their 1,023-key window.
inline constexpr uint32_t kPrefillRows = 4096, kPrefillAttentionRows = 2048, kPrefillExpertTile = 32,
                          kPrefillSlab = 1024, kDraftInt4Slab = 256;
// The widest chunk a --prefill-chunk may ask: the scratch grows with the rows (kPrefillRows is the planned width).
inline constexpr uint32_t kPrefillRowsMax = 16384;
// `--parallel tp`: this card's part, `rank` of `size`: half of every visit's heads (12 q / 4 kv) - their
// caches, rings and k / v convolution histories - and half of every expert's width (576); the drafter's layers split
// the same way (12 q / 4 kv heads and their caches, 4,608 of the MLP's 9,216 columns), its head and Markov fold by
// rows (100,032 of the 200,064); the rest of the walk, the head and the Markov recurrence whole on both cards. One
// card: rank 0 of 1.
struct Tp {
  uint32_t rank = 0, size = 1;
  constexpr bool on() const { return size > 1; }
  constexpr uint32_t draft_q_heads() const { return model::Inkling2Desc::q_heads / size; }
  constexpr uint32_t draft_kv_heads() const { return model::Inkling2Desc::kv_heads / size; }
  constexpr uint32_t draft_q_n() const { return draft_q_heads() * model::Inkling2Desc::head_dim; }
  constexpr uint32_t draft_kv_n() const { return draft_kv_heads() * model::Inkling2Desc::head_dim; }
  constexpr uint32_t draft_inter() const { return model::Inkling2Desc::draft_inter / size; }
  constexpr uint32_t q_heads() const { return model::Inkling2Desc::q_heads / size; }
  constexpr uint32_t kv_heads() const { return model::Inkling2Desc::kv_heads / size; }
  constexpr uint32_t q_n() const { return q_heads() * model::Inkling2Desc::head_dim; }
  constexpr uint32_t kv_n() const { return kv_heads() * model::Inkling2Desc::head_dim; }
  constexpr uint32_t rel_n() const { return q_heads() * model::Inkling2Desc::relative_dim; }
  constexpr uint32_t inter() const { return model::Inkling2Desc::inter / size; }
};
inline constexpr uint32_t kTpFoldG = 9;   // the all-reduce's chunks a row (tp.cl FOLD_G, kernels::inkling2::kTpFoldG)
// Inkling's int8 prompt-pass operands from fp32 (ink_mix, ink_ctrl, ink_wo; runtime/prefill/fp32_operands.h): on by
// default on one card, off under tp. Served f32 judge, rejected ids against the bf16 rows': one card the three 33 / 33;
// tp ink_mix 31 / 29, ink_ctrl 22 / 17, ink_wo 44 / 31.
inline bool fp32_op(prefill::Fp32Op op, const Tp& tp) { return prefill::fp32_op(op, !tp.on()); }

enum class SnapTensor { FullK, FullV, FullKScale, FullVScale, RingK, RingV, ConvK, ConvV, ConvAttn, ConvMlp,
                        DraftFullK, DraftFullV, DraftRingK, DraftRingV, DraftTap };
using Snap = gs::Snapshot<SnapTensor>;

struct WeightSizes {
  [[=gs::constant]] size_t model = 0;
  [[=gs::constant]] size_t layers = 0;
  [[=gs::constant]] size_t draft = 0;
  // The int8 prompt pass: its rotated int8 copies of the q / gate / k / v / o linears (written once at load).
  [[=gs::constant]] size_t prompt_int8 = 0;
  // ... and on two cards the NVFP4 layers' expert gate||up as rotated s4 blocks (s4_expert_bytes each; once at load).
  [[=gs::constant]] size_t prompt_experts = 0;
  // The head's 2-bit copy (gemm_sm's layout 3, built from the int8 head at load): the greedy steps' candidate pass.
  [[=gs::constant]] size_t candidate_head = 0;
};
struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("restoring the sequence position reconstructs control")]]
  size_t control = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::FullK}]] size_t full_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::FullV}]] size_t full_v = 0;
  // `--kv-cache int8`: full_k / full_v hold int8 rows, these their fp16 scales a (position, kv head).
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::FullKScale}]] size_t full_k_scale = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::FullVScale}]] size_t full_v_scale = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::RingK}]] size_t ring_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::RingV}]] size_t ring_v = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::ConvK}]] size_t conv_k = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::ConvV}]] size_t conv_v = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::ConvAttn}]] size_t conv_attn = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::ConvMlp}]] size_t conv_mlp = 0;
  // Several requests (pool_sizes): the KV page table, kv_pages(cap) entries a request (KvPool's tables, written by
  // the host before a step), and the row table a row step reads (runtime::BatchRowTable). 0 for one request.
  [[=gs::state, =gs::KeptOnReset("the host page pool writes the table and a request's reset its entries"),
    =gs::NotSnapshotted("the host page pool rewrites the table")]] size_t page_table = 0;
  [[=gs::state, =gs::KeptOnReset("written before each row step"), =gs::NotSnapshotted("written before each row step")]]
  size_t row_table = 0;
};
struct ScratchSizes {
  [[=gs::scratch]] size_t residual = 0;
  [[=gs::scratch]] size_t block_bank = 0;
  [[=gs::scratch]] size_t messages = 0;
  [[=gs::scratch]] size_t controller = 0;
  [[=gs::scratch]] size_t inputs = 0;
  [[=gs::scratch]] size_t projections = 0;
  [[=gs::scratch]] size_t full_taps = 0;
  [[=gs::scratch]] size_t attention_parts = 0;
  [[=gs::scratch]] size_t attn_output = 0;
  [[=gs::scratch]] size_t routes = 0;
  [[=gs::scratch]] size_t expert_union = 0;
  [[=gs::scratch]] size_t expert_hidden = 0;
  [[=gs::scratch]] size_t expert_output = 0;
  [[=gs::scratch]] size_t pending_conv = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_parts = 0;
  [[=gs::scratch]] size_t draft_taps = 0;
  // The candidate head's working set: the top-C passes' parts, the candidates, their gathered int8 columns and scales,
  // and their exact scores (kCandidate* below).
  [[=gs::scratch]] size_t head_candidates = 0;
  // The plain and drafted steps' host side (host memory, StepIo): their inputs copied into Control and the draft
  // control at the list's head, their outputs copied back at its end, so the host never touches those shared pages
  // in a step (a host write there migrates the page).
  [[=gs::scratch]] size_t step_io = 0;
};
struct DraftSizes {
  [[=gs::constant]] size_t rope = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each draft resets the recurrence from its anchor")]]
  size_t draft_control = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::DraftFullK}]] size_t draft_full_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::DraftFullV}]] size_t draft_full_v = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::DraftRingK}]] size_t draft_ring_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::DraftRingV}]] size_t draft_ring_v = 0;
  // The last committed position's four target taps: the Markov head's context for the next draft.
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::DraftTap}]] size_t draft_tap = 0;
  [[=gs::scratch]] size_t block_hidden = 0;
  [[=gs::scratch]] size_t block_projections = 0;
  [[=gs::scratch]] size_t draft_parts = 0;
  [[=gs::scratch]] size_t context_mix = 0;
  [[=gs::scratch]] size_t markov = 0;
  [[=gs::scratch]] size_t draft_logits = 0;
  // Several requests: the batched draft's row table and the rows commit's (df_prep.cl SEQS: uint [32 + 8 x 4] each).
  [[=gs::scratch]] size_t seqs = 0;
};
struct PrefillSizes {
  [[=gs::scratch]] size_t ids = 0;
  [[=gs::scratch]] size_t residual = 0;
  [[=gs::scratch]] size_t block_bank = 0;
  [[=gs::scratch]] size_t messages = 0;
  [[=gs::scratch]] size_t controller = 0;
  [[=gs::scratch]] size_t inputs = 0;
  [[=gs::scratch]] size_t projections = 0;
  [[=gs::scratch]] size_t conv = 0;
  [[=gs::scratch]] size_t full_taps = 0;
  [[=gs::scratch]] size_t attention = 0;
  [[=gs::scratch]] size_t linear_slab = 0;
  [[=gs::scratch]] size_t linear_tail_input = 0;
  [[=gs::scratch]] size_t linear_tail_output = 0;
  [[=gs::scratch]] size_t route_logits = 0;
  [[=gs::scratch]] size_t routes = 0;
  [[=gs::scratch]] size_t expert_counts = 0;
  [[=gs::scratch]] size_t expert_header = 0;
  [[=gs::scratch]] size_t expert_rows = 0;
  [[=gs::scratch]] size_t expert_pairs = 0;
  [[=gs::scratch]] size_t expert_items = 0;
  [[=gs::scratch]] size_t expert_inputs = 0;
  [[=gs::scratch]] size_t expert_hidden = 0;
  [[=gs::scratch]] size_t expert_output = 0;
  [[=gs::scratch]] size_t draft_taps = 0;
  [[=gs::scratch]] size_t draft_projection = 0;
  [[=gs::scratch]] size_t prelude_trace = 0;
  // The int8 prompt pass: a linear's input rows rotated and quantised (int8 [rows][K]), their scales (on two cards
  // a row's 64-k groups': the experts' rows). Under ink_mix / ink_ctrl (runtime/prefill/fp32_operands.h) the glue's
  // three streams' rows [3][rows][hidden] and their scales [3][rows] (tp: a row's 64-k groups' for the experts).
  [[=gs::scratch]] size_t int8_rows = 0;
  [[=gs::scratch]] size_t int8_scales = 0;
  // l0-int8 under ink_wo: the flash's gated output as fp32 rows, [rows][q_n], the quantiser before wo reads them
  [[=gs::scratch]] size_t int8_f32 = 0;
  // `--parallel tp`: the chunk's part of an all-reduce (fp32 [rows][hidden], then its bf16 copy - what crosses and is
  // summed) and the landing of the other card's bf16 rows, two slots (an all-reduce uses slot n % 2), written by that
  // card's copy engine.
  [[=gs::scratch]] size_t tp_part = 0;
  [[=gs::scratch]] size_t tp_landing = 0;
};
static_assert(gs::sizes_problem<WeightSizes, SnapTensor>().empty(), gs::sizes_problem<WeightSizes, SnapTensor>());
static_assert(gs::sizes_problem<PersistentSizes, SnapTensor>().empty(), gs::sizes_problem<PersistentSizes, SnapTensor>());
static_assert(gs::sizes_problem<ScratchSizes, SnapTensor>().empty(), gs::sizes_problem<ScratchSizes, SnapTensor>());
static_assert(gs::sizes_problem<DraftSizes, SnapTensor>().empty(), gs::sizes_problem<DraftSizes, SnapTensor>());
static_assert(gs::sizes_problem<PrefillSizes, SnapTensor>().empty(), gs::sizes_problem<PrefillSizes, SnapTensor>());
static_assert(gs::snapshot_problem<SnapTensor, PersistentSizes, DraftSizes>().empty());

// The prefix cache's shadow: under `--parallel tp` two images of the state buffers (Engine::shadow_image), each visit's
// slots copied right after the visit (the next chunk in flight rewrites them a visit later); on one card one image of
// the state a snapshot stores, the window rings' last window - 1 rows, at the block end's chunk end
// (Engine::record_state_shadow).
struct ShadowSizes {
  [[=gs::scratch]] size_t snapshot_shadow = 0;
};
static_assert(gs::sizes_problem<ShadowSizes, SnapTensor>().empty(), gs::sizes_problem<ShadowSizes, SnapTensor>());

// `--parallel tp`: the all-reduce's buffers (tp.cl, runtime/tp_protocol.h's layout at hidden 2304, one slice): the
// landing the other card's tp_send writes, this card's send and sum counters, the first failure's state words (shared,
// read by the host after the fence), and the part this card sends (fp32 [rows][hidden]). Several requests: the 16-row
// step's landing and counters, laid out for 16 rows (tp.cl TP_MROWS 16).
struct TpSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]]
  size_t tp_landing = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]]
  size_t tp_sum_ctr = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a step's first failure, read after its fence")]]
  size_t tp_state = 0;
  [[=gs::scratch]] size_t tp_part = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]]
  size_t tp_landing_wide = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]]
  size_t tp_sum_ctr_wide = 0;
};
static_assert(gs::sizes_problem<TpSizes, SnapTensor>().empty(), gs::sizes_problem<TpSizes, SnapTensor>());

struct Sizes {
  WeightSizes weights;
  PersistentSizes persistent;
  ScratchSizes scratch;
  DraftSizes draft;
  PrefillSizes prefill;
  PrefillSizes prefill_b;   // `--parallel tp`: the second chunk in flight's scratch
  ShadowSizes shadow;
  TpSizes tp;
  MemoryComponents memory() const;
};

// kv8: the full visits' cache in int8 (`--kv-cache int8`); the rings and the drafter's caches stay bf16.
// int8_pass: the int8 prompt pass's rotated linears and its quantised rows.
// tp: a `--parallel tp` card (its layout tp_weights').
Sizes sizes(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout, uint32_t max_len, bool draft,
            uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false, const Tp& tp = {});
uint32_t max_len_that_fits(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout,
                           size_t capacity, size_t reserve, bool draft, uint32_t prefill_rows = 0, bool kv8 = false,
                           bool int8_pass = false);
// `--parallel tp`: each card's sizes (card r's layout tp_weights(d, layout, r)), and the longest context both hold.
std::array<Sizes, 2> tp_sizes(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout, uint32_t max_len,
                              bool draft, uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false);
// `vision_bytes`: the vision tower's weights and scratch on card 0 (the embedding's card, where an image is encoded):
// card 0 holds that much more than `reserve`, so the context and the pool are what card 0 has left. One card takes
// them in its `reserve` (cli::inkling2::served_max_len adds them).
uint32_t tp_max_len_that_fits(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout,
                              size_t capacity, size_t reserve, bool draft, uint32_t prefill_rows = 0, bool kv8 = false,
                              bool int8_pass = false, size_t vision_bytes = 0);

// Several requests on one KV page pool (`--max-num-seqs N`): one card (and each card under `replica`) up to
// kMaxSeqs, `tp` up to kMaxTpSeqs on one pool split by heads over both cards. The full visits' K / V
// are pages of kKvPage positions any request may grow into up to the cap; each request owns its window rings,
// convolution histories, Control and DFlash 2 session (its rings and draft control). A step of several requests
// carries up to kStepRows rows (a request's run at most kRows); the DFlash 2 drafter drafts up to kDraftSeqs blocks
// of kRows rows in one pass, and past kDraftSeqs requests in two passes (kDraftGroups; each pass binds its own
// requests' rings), up to kMaxSeqs requests one a fixed group of them. More are any requests a pass: its list is
// recorded over the rings of a set of them (runtime/request_sets.h).
inline constexpr uint32_t kMaxSeqs = 8, kMaxTpSeqs = 16, kDraftSeqs = 4, kDraftGroups = 2, kStepRows = 16;
inline constexpr uint32_t kDraftSeqsRows = kDraftSeqs * kRows;   // the batched draft's rows: a block of kRows a request
inline constexpr size_t kSeqsTableBytes = (kDraftSeqsRows + 8 * kDraftSeqs) * sizeof(uint32_t);
// the tables of that size an engine of `requests` keeps: a draft pass's each, then the rows commit's, one a kDraftSeqs
// requests whose rings one launch of it writes
constexpr uint32_t seqs_tables(uint32_t requests) {
  return kDraftGroups + std::max(kDraftGroups, (requests + kDraftSeqs - 1) / kDraftSeqs);
}
// The batched draft's lists as the draft pass's table (runtime/draft_pass.h), on one card and on two (each card runs its
// half of every list): up to kDraftSeqs requests one group, more two groups of (requests + 1) / 2 and the rest, a list
// of kDraftSeqsRows rows each; past kMaxSeqs one list over any kDraftSeqs of them. A request's block is kRows rows.
// Throws for another number of cards.
constexpr DraftTable draft_table(uint32_t cards, uint32_t requests) {
  if (cards != 1 && cards != 2)
    throw std::invalid_argument("Inkling: the batched draft's lists are built over one card or two, not over " +
                                std::to_string(cards));
  DraftTable t{.cards = cards, .edge = kRows, .deepest = kRows, .lists = {}};
  if (requests > kMaxSeqs) {
    t.lists.push_back({kDraftSeqsRows, 0, requests, kDraftSeqs});
    return t;
  }
  const uint32_t group1 = requests > kDraftSeqs ? (requests + 1) / 2 : 0;
  t.lists.push_back({kDraftSeqsRows, 0, group1 ? group1 : requests, group1 ? group1 : requests});
  if (group1) t.lists.push_back({kDraftSeqsRows, group1, requests - group1, requests - group1});
  return t;
}
// sizes() for `pool` (2..kMaxTpSeqs requests, the drafter DFlash 2 or off): the full visits' K / V (and scales) at
// pool.pages x kKvPage positions, every request's own state x seqs (rings, histories, its Control and StepIo, one
// more of each for the row step; the drafter's rings and draft control), the page and row tables, the verify scratch
// and the tp crossings at kStepRows rows (the 16-row step's crossings on their own landing), the drafter's block
// scratch at kDraftSeqs blocks (and the candidate head's working set at their rows). The prompt pass's scratch, the
// decode scratch and the weights are one request's.
Sizes pool_sizes(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout, const PoolShape& pool,
                 bool draft, uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false, const Tp& tp = {})
    pre(pool.seqs >= 2 && pool.seqs <= kMaxTpSeqs && pool.cap > 0 && uint64_t(pool.cap) <= pool.positions())
    pre(!draft || d.draft.form == model::DFlashForm::Vllm);
// The largest pool of `seqs` requests whose pool_sizes fits `capacity - reserve` (both tp cards' with `tp`): the most
// pages no more than `seqs` requests at the cap use, the cap min(pages x kKvPage, `limit`) - `limit` the trained
// context under --max-len auto, else the explicit --max-len. pages 0 when not even a pool of
// kv_pages(min(kMinAutoMaxLen, limit)) fits.
PoolShape pool_that_fits(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout, uint32_t seqs,
                         size_t capacity, size_t reserve, uint32_t limit, bool draft, uint32_t prefill_rows = 0,
                         bool kv8 = false, bool int8_pass = false)
    pre(seqs >= 2 && seqs <= kMaxSeqs && limit >= kMaxLenQuantum);
PoolShape tp_pool_that_fits(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& layout, uint32_t seqs,
                            size_t capacity, size_t reserve, uint32_t limit, bool draft, uint32_t prefill_rows = 0,
                            bool kv8 = false, bool int8_pass = false, size_t vision_bytes = 0)
    pre(seqs >= 2 && seqs <= kMaxTpSeqs && limit >= kMaxLenQuantum);

// The int8 prompt pass's linears, (name under the layer's prefix, K, N), and one layer's rotated bytes: an int8
// [K / 4][Np] word array, then Np fp32 column scales, a linear after another; Np = N rounded up to the int8 GEMM's
// 256-column work-group (wr's 384), the columns past N zero. The sinks' projection (N 64, 24 live) stays bf16,
// faster there.
struct Int8Linear {
  const char* name;
  uint32_t K, N;
};
// At a `--parallel tp` card's widths (its rows of q / gate / k / v / relative, its K of o_proj).
inline constexpr std::array<Int8Linear, 6> int8_prompt_linears(const Tp& tp = {}) {
  return {{{"attn.wq_du.weight", model::Inkling2Desc::hidden, tp.q_n()},
           {"attn.gate_attn.weight", model::Inkling2Desc::hidden, tp.q_n()},
           {"attn.wk_dv.weight", model::Inkling2Desc::hidden, tp.kv_n()},
           {"attn.wv_dv.weight", model::Inkling2Desc::hidden, tp.kv_n()},
           {"attn.wo_ud.weight", tp.q_n(), model::Inkling2Desc::hidden},
           {"attn.wr_du.weight", model::Inkling2Desc::hidden, tp.rel_n()}}};
}
// Two cards' int8 pass: one expert's gate||up as pf_moe_w4a8.cl's s4 blocks (INK_S4) - a 136-word tile a 16 columns
// and 64 k, then the NVFP4 outer scale - at the card's columns (tp's half of the 2 x 1,152). One card keeps the NVFP4
// gate||up: the copy (~7.9 GB) would halve its context.
inline constexpr size_t s4_expert_bytes(const Tp& tp = {}) {
  return (size_t(2 * tp.inter() / 16) * (model::Inkling2Desc::hidden / 64) * 136 + 1) * sizeof(uint32_t);
}
inline constexpr uint32_t int8_columns(const Int8Linear& w) { return (w.N + 255) / 256 * 256; }
inline constexpr size_t int8_linear_bytes(const Int8Linear& w) {
  return size_t(w.K) * int8_columns(w) + size_t(int8_columns(w)) * 4;
}
inline constexpr size_t int8_layer_bytes(const Tp& tp = {}) {
  size_t b = 0;
  for (const auto& w : int8_prompt_linears(tp)) b += int8_linear_bytes(w);
  return b;
}

}  // namespace runtime::inkling2
