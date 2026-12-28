#include "runtime/inkling2/inkling2_engine.h"

#include <algorithm>
#include <bitset>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <print>
#include <stdexcept>

#include "common/round_parts.h"
#include "kernels/dflash_kernels.h"
#include "kernels/inkling2_kernels.h"
#include "loader/dflash_repack.h"
#include "loader/lm_head_int8.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/inkling2/inkling2_media.h"
#include "runtime/tp_protocol.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;
namespace k = kernels::inkling2;
constexpr size_t f32 = sizeof(float), bf16 = sizeof(uint16_t);
const std::string glue(k::kGlue), wide_glue(k::kWideGlue), prep(std::string(k::kPrep) + "_FUSED"),
    root(model::kInkling2Prefix);
const std::string controller_glue(k::kControllerGlue), split_glue(k::kSplitGlue);
const std::string draft_glue(k::kDraftRecurrent), draft_prep(k::kDraftPrep);
namespace kd = kernels::dflash;

void* at(const l0::Mem& mem, size_t offset = 0) { return static_cast<std::byte*>(mem.ptr()) + offset; }

struct Pending {
  void* k;
  void* v;
  void* attn;
  void* mlp;
};

// kv_n: the visit's k / v channels on this card (Tp::kv_n).
Pending pending(const ScratchBuffers& s, size_t visit, size_t m, size_t kv_n) {
  const size_t kv = m * kv_n * f32, hidden = m * D::hidden * f32;
  const size_t base = visit * 2 * (kv + hidden);
  const auto& mem = *s.pending_conv;
  return {at(mem, base), at(mem, base + kv), at(mem, base + 2 * kv), at(mem, base + 2 * kv + hidden)};
}

}  // namespace

Engine::Engine(l0::Context& ctx, const loader::Inkling2Checkpoint& checkpoint, uint32_t max_len, bool draft,
               uint32_t prefill_rows, bool kv8, bool int8_pass)
    : Engine(ctx, checkpoint, max_len, draft, prefill_rows, kv8, int8_pass, checkpoint.layout()) {
  buffers_.upload(ctx_, checkpoint);
  loaded();
}

Engine::Engine(l0::Context& ctx, const loader::Inkling2Checkpoint& checkpoint, const PoolShape& pool, bool draft,
               uint32_t prefill_rows, bool kv8, bool int8_pass)
    : Engine(ctx, checkpoint, pool.cap, draft, prefill_rows, kv8, int8_pass, checkpoint.layout(), Tp{}, pool) {
  buffers_.upload(ctx_, checkpoint);
  loaded();
}

Engine::Engine(l0::Context& ctx, const loader::Inkling2Checkpoint& checkpoint, uint32_t max_len, bool draft,
               uint32_t prefill_rows, bool kv8, bool int8_pass, const loader::Inkling2WeightLayout& layout,
               const Tp& tp, const PoolShape& pool)
    : ctx_(ctx), desc_(checkpoint.desc()), weights_(layout), max_len_(max_len), prefill_rows_(prefill_rows),
      kv8_(kv8), int8_pass_(int8_pass), tp_(tp),
      buffers_(ctx, pool.seqs > 1 ? pool_sizes(desc_, weights_, pool, draft, prefill_rows, kv8, int8_pass, tp)
                                  : sizes(desc_, weights_, max_len, draft, prefill_rows, kv8, int8_pass, tp),
               weights_),
      ctrl_(static_cast<Control*>(buffers_.persistent.control.ptr())), queue_(ctx), kv_rows_(max_len) {
  if (draft && weights_.draft_format == loader::DraftFormat::Int4G64 && prefill_rows > kPrefillRows)
    throw std::invalid_argument("--prefill-chunk above " + std::to_string(kPrefillRows) +
                                " rows: the packed int4 drafter's prompt pass holds " + std::to_string(kPrefillRows) +
                                "-row chunks at most");
  if (pool.seqs > 1) {
    const uint32_t n = pool.seqs;
    const auto& p = buffers_.persistent;
    seqs_.resize(n);
    pool_.emplace(pool.pages, n, kv_pages(pool.cap));
    cap_pages_ = kv_pages(pool.cap);
    kv_rows_ = pool.pages * kKvPage;
    pages_.assign(size_t(n) * cap_pages_, 0u);
    ring_stride_ = p.ring_k.size() / n;
    conv_kv_stride_ = p.conv_k.size() / n;
    conv_h_stride_ = p.conv_attn.size() / n;
    if (buffers_.draft.draft_ring_k) draft_ring_stride_ = buffers_.draft.draft_ring_k->size() / n;
    rows_ctrl_ = static_cast<Control*>(p.control.ptr()) + n;
    rows_io_ = static_cast<StepIo*>(buffers_.scratch.step_io->ptr()) + n;
    rows_host_ = reinterpret_cast<BatchRow*>(rows_io_ + 1);
    rows_wide_ = reinterpret_cast<uint32_t*>(rows_host_ + sizeof(BatchRowTable) / sizeof(BatchRow));
    if (draft) draft_table_ = rows_wide_ + 2 * kStepRows;
    if (draft) {
      draft_ids_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, n * sizeof(Control));
      std::memset(draft_ids_->ptr(), 0, draft_ids_->size());
    }
    anchors_.assign(n, 0);
    commit_image_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, sizeof(CommitImage));
    if (draft) draft_lists_ = inkling2::draft_table(tp_.size, n);
    if (draft && n > kMaxSeqs) {
      sets_.emplace(n, 64);
      set_lists_.resize(64);
    }
  }
  bind(0);
}

Engine::~Engine() {
  try {   // never free buffers under a running list
    draft_end();
  } catch (...) {
  }
}

void Engine::bind(uint32_t slot) {
  auto* dctl = buffers_.draft.draft_control ? static_cast<std::byte*>(buffers_.draft.draft_control->ptr()) : nullptr;
  const size_t dctl_bytes = buffers_.draft.draft_control ? buffers_.draft.draft_control->size() / slots() : 0;
  ctrl_ = static_cast<Control*>(buffers_.persistent.control.ptr()) + slot;
  view_ = {ctrl_,
           slot * ring_stride_,
           slot * conv_kv_stride_,
           slot * conv_h_stride_,
           slot * draft_ring_stride_,
           dctl ? dctl + slot * dctl_bytes : nullptr,
           static_cast<StepIo*>(buffers_.scratch.step_io->ptr()) + slot,
           pool_ ? static_cast<const uint32_t*>(buffers_.persistent.page_table->ptr()) + size_t(slot) * cap_pages_
                 : nullptr};
}

void Engine::swap_seq(Seq& q) {
  std::swap(target_, q.target);
  std::swap(draft_list_, q.draft_list);
  std::swap(plain_, q.plain);
  std::swap(commits_, q.commits);
  std::swap(rounds_, q.rounds);
  std::swap(deep_rounds_, q.deep_rounds);
  std::swap(target_launches_, q.target_launches);
  std::swap(commit_launches_, q.commit_launches);
  std::swap(committed_, q.committed);
  std::swap(pending_, q.pending);
  std::swap(written_, q.written);
  std::swap(prefill_logits_, q.prefill_logits);
  std::swap(row_run_, q.row_run);
  std::swap(block_hook_, q.block_hook);
  std::swap(media_, q.media);
}

void Engine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (m) check_media(*m, D::hidden);
  media_ = std::move(m);
}

void Engine::select(uint32_t slot) {
  if (slot == cur_) return;
  swap_seq(seqs_[cur_]);   // the selected request's state into its Seq, then the next one's out of its own
  cur_ = slot;
  swap_seq(seqs_[slot]);
  bind(slot);
}

void Engine::loaded() {
  build_candidate_head();
  deep_attn_ = std::filesystem::exists(kernels::path(deep_attn()));
  if (std::filesystem::exists(kernels::path(std::string(k::kHeadCandidates)))) {
    // read_top_logits' kernels built and launched once here (TopLogits::warm)
    top_ = std::make_unique<TopLogits>(ctx_, std::string(k::kHeadCandidates), D::head_rows);
    auto& s = buffers_.scratch;
    auto list = l0::CmdList::immediate(ctx_);
    top_->warm(list, s.logits->ptr(), s.attention_parts->ptr(), s.attention_parts->size());
  }
  if (int8_pass_ && prefill_rows_) rotate_int8_linears();
  if (buffers_.weights.prompt_experts) make_s4_experts();
  reset();
}

// The int8 pass's linears rotated and re-quantised once, from the int8 weights decode reads (ink_int8.cl).
void Engine::rotate_int8_linears() {
  auto list = l0::CmdList::immediate(ctx_);
  auto* base = static_cast<std::byte*>(buffers_.weights.prompt_int8->ptr());
  list.fill(base, 0, buffers_.weights.prompt_int8->size());   // the columns past N
  size_t offset = 0;
  for (uint32_t l = 0; l < D::layers; ++l)
    for (const auto& lin : int8_prompt_linears(tp_)) {
      const auto name = model::inkling2_layer_prefix(l) + lin.name;
      const auto& w = weights_.weights.at(name);
      contract_assert(w.K == lin.K && w.N == lin.N && w.scales != 0);
      const auto& mem = buffers_.weights.arena(w.arena);
      auto it = modules_.find("ink_int8_K" + std::to_string(lin.K));
      if (it == modules_.end()) it = add_module("ink_int8_K" + std::to_string(lin.K));
      auto k = it->second->kernel("ink_rot_weight");
      k.group_size(16);
      k.arg_ptr(0, at(mem, w.offset));
      k.arg_ptr(1, at(mem, w.scales));
      k.arg_ptr(2, base + offset);
      const uint32_t columns = int8_columns(lin);
      k.arg_ptr(3, base + offset + size_t(lin.K) * columns);
      k.arg(4, columns);
      list.launch(k, lin.N);
      int8_linears_.emplace(name, RotatedLinear{offset, lin.K, lin.N, columns});
      offset += int8_linear_bytes(lin);
    }
  contract_assert(offset == buffers_.weights.prompt_int8->size());
}

// Two cards' int8 pass: each held NVFP4 layer's expert gate||up rotated and requantised to s4 once (ink_s4_weight, a
// step every kPrefillExpertS4Step k), from the NVFP4 blocks decode keeps reading.
void Engine::make_s4_experts() {
  auto list = l0::CmdList::immediate(ctx_);
  auto* base = static_cast<std::byte*>(buffers_.weights.prompt_experts->ptr());
  const std::string rot = "ink_int8_K" + std::to_string(D::hidden);
  auto it = modules_.find(rot);
  if (it == modules_.end()) it = add_module(rot);
  auto k = it->second->kernel("ink_s4_weight");
  k.group_size(16);
  size_t offset = 0;
  for (uint32_t l = 0; l < D::layers; ++l) {
    if (desc_.expert_format[l] != common::ExpertFpFormat::Nvfp4) continue;
    k.arg_ptr(0, weight(model::inkling2_layer_prefix(l) + "mlp.experts.w13_weight"));
    k.arg_ptr(1, base + offset);
    k.arg(2, 2 * tp_.inter());
    k.arg(3, k::kPrefillExpertS4Step);
    list.launch(k, 2 * tp_.inter(), D::experts);
    s4_experts_[l] = base + offset;
    offset += size_t(D::experts) * s4_expert_bytes(tp_);
  }
  contract_assert(offset == buffers_.weights.prompt_experts->size());
}

void Engine::reset() {
  draft_end();
  queue_.synchronize();
  if (!pool_) {
    buffers_.zero(ctx_, written_, max_len_, desc_.full_visits);
  } else {
    drop_row_run();
    flush_rows();
    if (written_ == UINT32_MAX) {   // the first reset: every buffer (the allocations' contents are unknown)
      zero_all();
    } else {
      zero_slot();
    }
  }
  committed_ = pending_ = written_ = 0;
  prefill_logits_ = false;
}

// The selected request's state zeroed and its pages given back: the rings, histories, Control, drafter rings and
// draft control in its parts of their buffers; on each page that returns to the free list, the rows below its
// written bound (KvPool::release) in every full visit's K / V (and scales).
void Engine::zero_slot() {
  auto list = l0::CmdList::immediate(ctx_);
  const auto& p = buffers_.persistent;
  const auto& d = buffers_.draft;
  list.fill(at(p.ring_k, view_.ring), 0, ring_stride_);
  list.fill(at(p.ring_v, view_.ring), 0, ring_stride_);
  for (const l0::Mem* m : {&p.conv_k, &p.conv_v}) list.fill(at(*m, view_.conv_kv), 0, conv_kv_stride_);
  for (const l0::Mem* m : {&p.conv_attn, &p.conv_mlp}) list.fill(at(*m, view_.conv_h), 0, conv_h_stride_);
  std::memset(ctrl_, 0, sizeof(Control));
  if (d.draft_ring_k) {
    list.fill(at(*d.draft_ring_k, view_.draft_ring), 0, draft_ring_stride_);
    list.fill(at(*d.draft_ring_v, view_.draft_ring), 0, draft_ring_stride_);
  }
  if (view_.dctl) std::memset(view_.dctl, 0, d.draft_control->size() / slots());
  give_back(0);
}

void Engine::keep_pages(uint32_t upto) {
  if (!pool_) return;
  draft_end();
  queue_.synchronize();
  give_back(kv_pages(upto));
}

void Engine::give_back(uint32_t keep) {
  const uint32_t held = pages_held(cur_);
  if (keep >= held) return;
  auto list = l0::CmdList::immediate(ctx_);
  const auto& p = buffers_.persistent;
  const uint32_t bound = uint32_t(std::min<uint64_t>(written_, uint64_t(held) * kKvPage));
  const size_t row = kv8_ ? tp_.kv_n() : tp_.kv_n() * bf16, scale_row = size_t(tp_.kv_heads()) * bf16;
  for (const KvPool::Zero& z : pool_->release(cur_, bound, keep))
    for (uint32_t v = 0; v < desc_.full_visits; ++v) {
      const size_t first = size_t(v) * kv_rows_ + size_t(z.page) * kKvPage;
      list.fill(at(p.full_k, first * row), 0, z.rows * row);
      list.fill(at(p.full_v, first * row), 0, z.rows * row);
      if (kv8_) {
        list.fill(at(*p.full_k_scale, first * scale_row), 0, z.rows * scale_row);
        list.fill(at(*p.full_v_scale, first * scale_row), 0, z.rows * scale_row);
      }
    }
  written_ = std::min(bound, keep * kKvPage);
  std::fill_n(pages_.begin() + size_t(cur_) * cap_pages_ + keep, held - keep, 0u);
  write_table(cur_, keep, held - keep);
}

void Engine::write_table(uint32_t slot, uint32_t index, uint32_t n) {
  const size_t first = size_t(slot) * cap_pages_ + index;
  const auto& held = pool_->pages_of(slot);
  for (uint32_t i = 0; i < n && index + i < held.size(); ++i) pages_[first + i] = held[index + i];
  auto list = l0::CmdList::immediate(ctx_);
  list.copy(static_cast<uint32_t*>(buffers_.persistent.page_table->ptr()) + first, pages_.data() + first,
            size_t(n) * sizeof(uint32_t));
}

void Engine::copy_rows(uint32_t src_row, uint32_t dst_row, uint32_t n) {
  auto list = l0::CmdList::immediate(ctx_);
  const auto& p = buffers_.persistent;
  const size_t row = kv8_ ? tp_.kv_n() : tp_.kv_n() * bf16, scale_row = size_t(tp_.kv_heads()) * bf16;
  for (uint32_t v = 0; v < desc_.full_visits; ++v) {
    const size_t s = size_t(v) * kv_rows_ + src_row, d = size_t(v) * kv_rows_ + dst_row;
    list.copy(at(p.full_k, d * row), at(p.full_k, s * row), size_t(n) * row);
    list.copy(at(p.full_v, d * row), at(p.full_v, s * row), size_t(n) * row);
    if (kv8_) {
      list.copy(at(*p.full_k_scale, d * scale_row), at(*p.full_k_scale, s * scale_row), size_t(n) * scale_row);
      list.copy(at(*p.full_v_scale, d * scale_row), at(*p.full_v_scale, s * scale_row), size_t(n) * scale_row);
    }
  }
}

void Engine::zero_all() {
  buffers_.zero(ctx_, UINT32_MAX, kv_rows_, desc_.full_visits);
  auto list = l0::CmdList::immediate(ctx_);
  list.fill(buffers_.persistent.page_table->ptr(), 0, buffers_.persistent.page_table->size());
  std::fill(pages_.begin(), pages_.end(), 0u);
  for (auto& q : seqs_) q.written = 0;
}

bool Engine::take_pages(uint32_t upto, uint32_t from) {
  const auto& held = pool_->pages_of(cur_);
  const uint32_t before = uint32_t(held.size()), want = kv_pages(upto);
  // all or nothing: the new pages and a fresh page for each shared one the write reaches
  if (want > pool_->max_pages()) return false;
  uint32_t need = want > before ? want - before : 0;
  for (uint32_t i = from / kKvPage; i < std::min(before, want); ++i) need += pool_->refs(held[i]) > 1;
  if (need > pool_->pages_free()) return false;
  if (!pool_->take(cur_, upto)) return false;
  const uint32_t now = pages_held(cur_);
  if (now != before) write_table(cur_, before, now - before);
  // a shared page this request will write becomes its own: a fresh page with its rows below the request's position
  // copied, its table entry swapped; the other holders keep the old one.
  for (uint32_t i = from / kKvPage; i < std::min(before, kv_pages(upto)); ++i) {
    uint32_t old = 0, fresh = 0;
    const bool made = pool_->make_private(cur_, i, &old, &fresh);
    contract_assert(made);   // its page counted above
    if (old == fresh) continue;
    const uint32_t keep = from > i * kKvPage ? std::min(from - i * kKvPage, kKvPage) : 0;
    if (keep) copy_rows(old * kKvPage, fresh * kKvPage, keep);
    write_table(cur_, i, 1);
  }
  return true;
}

bool Engine::share_page(uint32_t slot, uint32_t index, uint32_t from) {
  if (from == slot || pages_held(slot) != index || pages_held(from) <= index) return false;
  pool_->share(slot, index, from);
  write_table(slot, index, 1);
  return true;
}

void Engine::need_pages(uint32_t upto, const char* what, uint32_t from) {
  if (!pool_ || take_pages(upto, from)) return;
  throw std::runtime_error(std::string("Inkling ") + what + ": the KV pool has no free page for request " +
                           std::to_string(cur_) + "'s positions up to " + std::to_string(upto) + " (" +
                           std::to_string(pool_->pages_total()) + " pages, " + std::to_string(pool_->pages_free()) +
                           " free) - nothing was written");
}

Engine::Modules::iterator Engine::add_module(const std::string& name) {
  return modules_.emplace(name, ctx_.module(kernels::path(name))).first;
}

const void* Engine::weight(const std::string& name) const {
  const auto& w = weights_.weights.at(name);
  return at(buffers_.weights.arena(w.arena), w.offset);
}

void Engine::linear(l0::CmdList& list, const std::string& name, uint32_t rows, const void* input, void* output) {
  const auto& w = weights_.weights.at(name);
  const auto& mem = buffers_.weights.arena(w.arena);
  if (w.arena == loader::Inkling2WeightLayout::kDraft && weights_.draft_format == loader::DraftFormat::Int4G64) {
    // gemm_sm where kSmallMTuning has the shape (gemv's arguments, grid and output slices), else gemv (one row)
    const uint32_t slices = kd::int4_slices(w.K, w.N);
    const auto* packed = at(mem, w.offset);
    const auto kind = kernels::gemv_kind(rows);
    const auto* t = kind == kernels::LinearKind::SmallM ? kernels::small_m_tuning(w.K, w.N, slices, 1) : nullptr;
    launch(list, kd::linear_variant(2, rows, w.K, w.N, kind), t ? kernels::gemm_sm_entry(rows, *t) : "gemv",
           t ? kernels::gemm_sm_wg_size(rows, *t) : 64, w.N / (t ? kernels::gemm_sm_cols(rows, *t) : 64), slices, packed,
           packed, input, output);
  } else if (!w.scales) {
    const auto t = k::bf16_tiling(w.N);
    launch(list, k::bf16_linear(rows, w.K, w.N), "gemv_bf16", t.cols * t.ksplit, w.N / t.cols, 1, at(mem, w.offset),
           input, output);
  } else if (w.N == k::kTapColumns || (rows == 1 && !kernels::pool_plain_tuning(w.K, w.N, 1, 2))) {
    // The full visits' 64-column tap projections stay on gemv_i8w at every width (one gemm_sm work-group took 52 us
    // at 2 rows), their K split in 16 (kTapKSplit) at every row count. One row elsewhere: the row lists' gemm_sm where
    // it is built at M 1 (the head), so a row's bits do not depend on the list.
    const bool tap = w.N == k::kTapColumns;
    const uint32_t wg = tap ? 64 * k::kTapKSplit : 64;
    launch(list, kernels::gemv_i8w_variant(rows, w.K, w.N) + (tap && rows == 1 ? "_KS" : ""), "gemv_i8w", wg,
           w.N / 64, 1, at(mem, w.offset), at(mem, w.scales), input, output);
  } else {
    const auto& t = rows == 1 ? *kernels::pool_plain_tuning(w.K, w.N, 1, 2) : *kernels::small_m_tuning(w.K, w.N, 1, 2);
    launch(list, k::int8(rows, w.K, w.N), "gemm_sm_i8w", kernels::gemm_sm_wg_size(t), w.N / kernels::gemm_sm_cols(t),
           1, at(mem, w.offset), at(mem, w.scales), input, output);
  }
}

std::string Engine::deep_attn() const {
  return (tp_.on() ? k::tp_prefill_attn(false) : k::prefill_attn(false)) + (kv8_ ? "_KV8" : "") + "_PAIR_VERIFY" +
         (pool_ ? "_PAGED" : "");
}

void Engine::record_target(l0::CmdList& list, uint32_t m, bool candidates, bool deep) {
  const auto& s = buffers_.scratch;
  const auto& p = buffers_.persistent;
  const size_t hidden = m * D::hidden * f32, arow = m * D::hidden * bf16;
  const size_t qn = m * tp_.q_n() * f32, rn = m * tp_.rel_n() * f32;
  const auto residual = [&](uint32_t slot) { return at(*s.residual, slot * hidden); };
  const auto bank = [&](uint32_t slot) { return at(*s.block_bank, slot * hidden); };
  const auto activ = [&](uint32_t slot) { return at(*s.inputs, slot * arow); };
  // `--parallel tp`: this card's first head of each kind, its per-head weights' offsets into the whole tensors.
  const size_t q0 = size_t(tp_.rank) * tp_.q_heads(), kv0 = size_t(tp_.rank) * tp_.kv_heads();
  void* current = residual(0);
  void* next = residual(1);
  const auto stage = [&](const char* name) { profile_stage_ = name; };
  // a request's own verify on the row form's full visits: its one-run row table (lone_rows) first
  const bool lone = !recording_rows_ && lone_rows_attn(m);
  if (lone) list.copy(buffers_.persistent.row_table->ptr(), rows_host_, size_t(m) * sizeof(BatchRow));
  stage("embed");
  // more than kRows rows: the ids in Control::wide_cur
  launch(list, m > kRows ? wide_glue : glue, "ink_embed_norm", 128, m, 1, ctrl_, weight(root + "embed.weight"),
         weight(root + "embed_norm.weight"), current, desc_.eps);

  uint32_t finished = 0, visit = 0;
  // The mixes and norms a (row, stream) a work-group of kGlueFused, each chain of the split kernels in one launch
  // (bitwise them: ink_glue.cl, ink_fused_*): the mixed row, its norm, and around the controller's two GEMVs its
  // A row (the mixed row kept fp32 in the controller's `mixed` rows for the blend), then the blend and its norm. A
  // controller's four launches are one (ink_controller) where the build holds that kernel for the list's rows and the
  // controller's streams.
  auto* mixed = s.controller->ptr();
  const auto fused = [&](const char* entry, uint32_t streams, auto... args) {
    launch_3d(list, split_glue, entry, kGlueFused, 1, m, streams, args...);
  };
  const auto mix_norm = [&](const void* last, const void* query, uint32_t queries, const void* q,
                            const void* k = nullptr, const void* v = nullptr) {
    stage("mix");
    fused("ink_fused_mix_norm", queries, bank(0), last, query, activ(0), finished + 1, m, desc_.eps, q, k, v);
  };
  const auto control = [&](const void* last, const void* query, const void* messages,
                           const std::string& layer, std::array<const char*, 3> names,
                           std::array<const void*, 3> norms, uint32_t streams, bool shared_mix,
                           const void* raw = nullptr) {
    auto* cat = at(*s.controller, 3 * hidden);
    auto* fg = at(*s.controller, 6 * hidden);
    auto* low = at(*s.controller, 12 * hidden);
    std::array<const void*, 3> down{}, forget{}, gain{};
    for (uint32_t i = 0; i < streams; ++i) {
      const auto prefix = layer + "controllers." + names[i] + ".";
      down[i] = weight(prefix + "down_weight");
      forget[i] = weight(prefix + "forget_weight");
      gain[i] = weight(prefix + "gain_weight");
    }
    stage(streams == 1 ? "controller mlp" : "controller qkv");
    // The attention residual is already in `last` (o_proj's epilogue or ink_post_conv).
    contract_assert(raw == nullptr);
    // One launch at the rows and streams whose file the build holds, on a card with an Xe-core a (row, stream), else
    // the four; the same bits.
    if (const auto one = k::controller_one(m, streams);
        k::controller_one_fits(m, streams, ctx_.xe_cores()) && std::filesystem::exists(kernels::path(one))) {
      launch_3d(list, one, "ink_controller", kGlueFused, 1, m, streams, bank(0), last, query, messages, activ(0),
                finished + 1, uint32_t(shared_mix), desc_.eps, down[0], down[1], down[2], forget[0], forget[1],
                forget[2], gain[0], gain[1], gain[2], norms[0], norms[1], norms[2]);
      return;
    }
    fused("ink_fused_mix_cat", streams, bank(0), last, query, messages, mixed, cat, finished + 1, m,
          uint32_t(shared_mix), desc_.eps);
    launch_3d(list, k::controller(m, true), "gemv_bf16", k::kControllerDown.cols * k::kControllerDown.ksplit,
              D::controller_rank / k::kControllerDown.cols, streams, 1,
              down[0], down[1], down[2], nullptr, nullptr, nullptr, cat, low);
    launch_3d(list, k::controller(m, false), "gemv_bf16", 64, D::hidden / 64, streams, 2,
              forget[0], forget[1], forget[2], gain[0], gain[1], gain[2], low, fg);
    fused("ink_fused_blend_norm", streams, mixed, messages, fg, activ(0), m, streams, desc_.eps, norms[0], norms[1],
          norms[2]);
  };
  for (const auto& v : desc_.visits) {
    const auto l = v.layer;
    const auto layer = model::inkling2_layer_prefix(l);
    const auto a = layer + "attn.";
    // Every core pass starts at the prelude residual. Passes two and three
    // also mix the previous pass's midpoint and output into their controllers.
    if (l == D::core_start) {
      if (v.pass == 0) {
        list.copy(residual(2), current, hidden);
      } else {
        list.copy(residual(4), current, hidden);
        list.copy(current, residual(2), hidden);
        finished = D::core_start / D::block_layers;
        stage("controller");
        launch(list, controller_glue, "ink_cross_mix", 128, m, 4 * (D::core_end - D::core_start),
               residual(3), weight(root + "middle_cycle_cross_pass_queries"),
               weight(root + "middle_cycle_cross_pass_kv_queries"), s.messages->ptr(), m);
      }
    }
    if (l == D::core_start + D::block_layers) list.copy(residual(3), current, hidden);
    const auto msg = [&](uint32_t stream) -> const void* {
      return v.controller ? at(*s.messages, (4 * (l - D::core_start) + stream) * hidden) : nullptr;
    };

    const auto qnorm = layer + (v.window ? "attn_norm.weight" : "q_input_norm.weight");
    const auto knorm = v.window ? qnorm : layer + "k_input_norm.weight";
    const auto vnorm = v.window ? qnorm : layer + "v_input_norm.weight";
    if (l == 0) {
      stage("mix");
      launch(list, glue, "ink_norm", 128, m, 1, current, nullptr, weight(qnorm), activ(0), desc_.eps);
    } else {
      const auto* query = weight(root + "attn_res.attn_queries." + std::to_string(l - 1));
      if (v.controller) {
        control(current, query, msg(0), layer, {"attn", "k", "v"},
                {weight(qnorm), weight(knorm), weight(vnorm)}, 3, bool(v.window));
      } else {
        mix_norm(current, query, v.window ? 1 : 3, weight(qnorm),
                 v.window ? nullptr : weight(knorm), v.window ? nullptr : weight(vnorm));
      }
    }
    const void* ak = v.window && !v.controller ? activ(0) : activ(1);
    const void* av = v.window && !v.controller ? activ(0) : activ(2);

    void* q = at(*s.projections), *g = at(*s.projections, qn);
    void* relative = at(*s.projections, 2 * qn), *sinks = at(*s.projections, 2 * qn + rn);
    const auto fresh = pending(s, visit, m, tp_.kv_n());
    const auto& wq = weights_.weights.at(a + "wq_du.weight");
    const auto& wk = weights_.weights.at(a + "wk_dv.weight");
    const auto& wv = weights_.weights.at(a + "wv_dv.weight");
    const auto& qkv_arena = buffers_.weights.arena(wq.arena);
    const auto& wg = weights_.weights.at(a + "gate_attn.weight");
    const auto& wr = weights_.weights.at(a + "wr_du.weight");
    const auto& ws = weights_.weights.at(a + "attn_sink_proj.weight");
    void* kt = v.window ? nullptr : at(*s.full_taps);
    void* vt = v.window ? nullptr : at(*s.full_taps, size_t(m) * 64 * f32);
    // side by side: q / k / v / gate / relative / sinks into the projections and the pending rows, a full visit's k and
    // v taps into full_taps, all from the activations
    list.group([&] {
      stage("qkv");
      // gemm_sm at every row count, the one row too, so a row's bits do not depend on the list
      launch(list, tp_.on() ? k::tp_qkv(m) : k::qkv(m), "gemm_sm_i8w", 64,
             (2 * tp_.q_n() + 2 * tp_.kv_n() + tp_.rel_n() + 64) / 64, 1,
             at(qkv_arena, wq.offset), at(qkv_arena, wq.scales), activ(0), q,
             at(qkv_arena, wk.offset), at(qkv_arena, wk.scales), ak, fresh.k,
             at(qkv_arena, wv.offset), at(qkv_arena, wv.scales), av, fresh.v,
             at(qkv_arena, wg.offset), at(qkv_arena, wg.scales), g,
             at(qkv_arena, wr.offset), at(qkv_arena, wr.scales), relative,
             at(qkv_arena, ws.offset), at(qkv_arena, ws.scales), sinks);
      if (v.window) return;
      stage("taps");
      linear(list, a + "k_sconv.weight_proj", m, ak, kt);
      linear(list, a + "v_sconv.weight_proj", m, av, vt);
    });
    if (!v.window) {
      // tp: every head's taps are projected (64 columns a row); this card's kv heads read theirs, 4 a head
      kt = static_cast<std::byte*>(kt) + kv0 * D::conv_taps * f32;
      vt = static_cast<std::byte*>(vt) + kv0 * D::conv_taps * f32;
    }

    const bool kv8 = kv8_ && !v.window;
    // the selected request's ring (several requests: its part of the rings), the full visits' kv_rows_ positions
    const size_t kv_off = v.window ? size_t(v.kv_slot) * kRing * tp_.kv_n() * bf16 + view_.ring
                                   : size_t(v.kv_slot) * kv_rows_ * tp_.kv_n() * (kv8 ? 1 : bf16);
    void* ck = at(v.window ? p.ring_k : p.full_k, kv_off), *cv = at(v.window ? p.ring_v : p.full_v, kv_off);
    const size_t kh = view_.conv_kv + size_t(visit) * 3 * tp_.kv_n() * f32;
    const size_t ah = view_.conv_h + size_t(visit) * 3 * D::hidden * f32;
    const char* taps = v.window ? "weight" : "static_w";
    // the convolution taps of this card's channels: [channel][4] on window visits, [4][kv_n] (from the first) on full
    const size_t tap_off = (v.window ? kv0 * D::head_dim * D::conv_taps : kv0 * D::head_dim) * f32;
    const auto* k_taps = static_cast<const std::byte*>(weight(a + "k_sconv." + taps)) + tap_off;
    const auto* v_taps = static_cast<const std::byte*>(weight(a + "v_sconv." + taps)) + tap_off;
    const auto* q_scale = static_cast<const std::byte*>(weight(a + "q_l2_clip.scale")) + q0 * D::head_dim * f32;
    const auto* r_scale = static_cast<const std::byte*>(weight(a + "rel_l2_clip.scale")) + q0 * D::relative_dim * f32;
    const uint32_t ring = v.window ? kRing : 0;
    // (a row step binds the row forms, attn_rows below: the plain forms are not built at 16 rows)
    const auto attn = recording_rows_ ? std::string()
                                      : (tp_.on() ? k::tp_attn(m, bool(v.window)) : k::attn(m, bool(v.window))) +
                                            (kv8 ? "_KV8" : "");
    // the rows over grid z (ATTN_RSPLIT): tp's verify rows, one card's from kOneCardAttnRowSplitFrom rows
    const uint32_t row_split = m > 1 && (tp_.on() || m >= k::kOneCardAttnRowSplitFrom) ? k::kTpAttnRowSplit : 1;
    const auto attn_decode = attn + (row_split > 1 ? "_RS2" : "");
    const std::string prep_variant = tp_.on() ? std::string(k::kTpPrep) : prep;
    auto* part = s.attention_parts->ptr();
    // A deep verify's full visit: the split prompt flash over the same q, keys and partials area (kVerifySpans x
    // kRows rows of {m, l, O} is kol_attn's kPartitions x kRows), then its merge into attn_output.
    const bool flash = deep && !v.window;
    const auto verify = deep_attn();
    static_assert(kVerifySpans == k::kPartitions);
    stage(v.window ? "attention window" : "attention full");
    if (pool_) {
      // Several requests: a request's own lists read and write its full visits through its page table (_PAGED); a
      // row step's carry several requests' rows (_ROWS: the row table, the requests' strides, the whole page table).
      const size_t scale_off = size_t(v.kv_slot) * kv_rows_ * tp_.kv_heads() * bf16;
      void* ks = kv8 ? at(*p.full_k_scale, scale_off) : nullptr, *vs = kv8 ? at(*p.full_v_scale, scale_off) : nullptr;
      const bool rows = recording_rows_;
      // under --deterministic a request's own full visits read through the row form too (lone_rows_attn)
      const bool table = rows || (lone && !v.window);
      const void* rt = table ? buffers_.persistent.row_table->ptr() : nullptr;
      const void* pages = v.window ? nullptr : rows ? buffers_.persistent.page_table->ptr() : view_.pages;
      const void* attn_pages = table && !v.window ? buffers_.persistent.page_table->ptr() : pages;
      const uint32_t hist = uint32_t(conv_kv_stride_ / f32), ring_rows = uint32_t(ring_stride_ / bf16);
      const auto pv = prep_variant + (kv8 ? "_KV8" : "") + (rows ? "_ROWS" : "_PAGED");
      const uint32_t heads = tp_.q_heads() + 2 * tp_.kv_heads();
      const auto* kc = at(p.conv_k, kh), *vc = at(p.conv_v, kh);
      const auto* rel = weight(a + "rel_logits_proj.proj");
      if (kv8 && rows)
        launch(list, pv, "ink_qkv_prep", 128, heads, m, q, relative, q_scale, r_scale, fresh.k, fresh.v, kc, vc, k_taps,
               v_taps, kt, vt, ck, cv, ks, vs, ctrl_, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip,
               desc_.log_floor, desc_.log_alpha, rt, hist, ring_rows, pages);
      else if (kv8)
        launch(list, pv, "ink_qkv_prep", 128, heads, m, q, relative, q_scale, r_scale, fresh.k, fresh.v, kc, vc, k_taps,
               v_taps, kt, vt, ck, cv, ks, vs, ctrl_, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip,
               desc_.log_floor, desc_.log_alpha, pages);
      else if (rows)
        launch(list, pv, "ink_qkv_prep", 128, heads, m, q, relative, q_scale, r_scale, fresh.k, fresh.v, kc, vc, k_taps,
               v_taps, kt, vt, ck, cv, ctrl_, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
               desc_.log_alpha, rt, hist, ring_rows, pages);
      else
        launch(list, pv, "ink_qkv_prep", 128, heads, m, q, relative, q_scale, r_scale, fresh.k, fresh.v, kc, vc, k_taps,
               v_taps, kt, vt, ck, cv, ctrl_, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
               desc_.log_alpha, pages);
      // a request's own list: the row split (attn_decode); a row step: kol_attn's row form over the row table, a
      // work-group a run of one request's rows (grid z: at most one run a request), each row's blocks, waves and sums
      // the one-request attn(m, local)'s, so a request's rows hold their bits beside other requests'.
      const auto attn_rows = !table   ? std::string()
                             : tp_.on() ? k::tp_attn_rows(m, bool(v.window), kv8)
                                        : k::attn_rows(m, bool(v.window), kv8);
      const auto av = attn_decode + (v.window ? "" : "_PAGED");
      const uint32_t runs = rows ? std::min(m, recording_runs_) : 1;
      if (table && kv8)
        launch_3d(list, attn_rows, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, runs, ctrl_, q, ck, cv, ks,
                  vs, part, relative, rel, rt, ring_rows, attn_pages);
      else if (rows && v.window)   // the rings: no page table
        launch_3d(list, attn_rows, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, runs, ctrl_, q, ck, cv, part,
                  relative, rel, rt, ring_rows);
      else if (table)
        launch_3d(list, attn_rows, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, runs, ctrl_, q, ck, cv, part,
                  relative, rel, rt, ring_rows, attn_pages);
      else if (flash && kv8)
        launch_3d(list, verify, "kol_pf_flash_attn", k::kPrefillAttnGroup, 1, tp_.kv_heads(), kVerifySpans, q, ck, cv,
                  ks, vs, s.attn_output->ptr(), ctrl_, relative, rel, sinks, g, part, pages);
      else if (flash)
        launch_3d(list, verify, "kol_pf_flash_attn", k::kPrefillAttnGroup, 1, tp_.kv_heads(), kVerifySpans, q, ck, cv,
                  s.attn_output->ptr(), ctrl_, relative, rel, sinks, g, part, pages);
      else if (kv8)
        launch_3d(list, av, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, row_split, ctrl_, q, ck, cv, ks,
                  vs, part, relative, rel, pages);
      else if (v.window)
        launch_3d(list, av, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, row_split, ctrl_, q, ck, cv, part,
                  relative, rel);
      else
        launch_3d(list, av, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, row_split, ctrl_, q, ck, cv, part,
                  relative, rel, pages);
      if (table)
        launch(list, attn_rows, "kol_attn_reduce", 128, tp_.q_heads(), m, ctrl_, part, s.attn_output->ptr(),
               static_cast<std::byte*>(sinks) + q0 * f32, g, rt);
      else if (flash)
        launch(list, verify, "kol_pf_flash_merge", D::head_dim, tp_.q_heads(), m, part, s.attn_output->ptr(), ctrl_,
               kVerifySpans, static_cast<std::byte*>(sinks) + q0 * f32, g);
      else
        launch(list, attn, "kol_attn_reduce", 128, tp_.q_heads(), m, ctrl_, part, s.attn_output->ptr(),
               static_cast<std::byte*>(sinks) + q0 * f32, g);
    } else if (kv8) {
      const size_t scale_off = size_t(v.kv_slot) * max_len_ * tp_.kv_heads() * bf16;
      void* ks = at(*p.full_k_scale, scale_off), *vs = at(*p.full_v_scale, scale_off);
      launch(list, prep_variant + "_KV8", "ink_qkv_prep", 128, tp_.q_heads() + 2 * tp_.kv_heads(), m,
             q, relative, q_scale, r_scale, fresh.k, fresh.v, at(p.conv_k, kh), at(p.conv_v, kh), k_taps, v_taps,
             kt, vt, ck, cv, ks, vs, ctrl_, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
             desc_.log_alpha);
      if (flash)
        launch_3d(list, verify, "kol_pf_flash_attn", k::kPrefillAttnGroup, 1, tp_.kv_heads(), kVerifySpans, q, ck, cv,
                  ks, vs, s.attn_output->ptr(), ctrl_, relative, weight(a + "rel_logits_proj.proj"), sinks, g, part);
      else
        launch_3d(list, attn_decode, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, row_split, ctrl_, q, ck,
                  cv, ks, vs, part, relative, weight(a + "rel_logits_proj.proj"));
    } else {
      launch(list, prep_variant, "ink_qkv_prep", 128, tp_.q_heads() + 2 * tp_.kv_heads(), m,
             q, relative, q_scale, r_scale, fresh.k, fresh.v, at(p.conv_k, kh), at(p.conv_v, kh), k_taps, v_taps,
             kt, vt, ck, cv, ctrl_, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
             desc_.log_alpha);
      if (flash)
        launch_3d(list, verify, "kol_pf_flash_attn", k::kPrefillAttnGroup, 1, tp_.kv_heads(), kVerifySpans, q, ck, cv,
                  s.attn_output->ptr(), ctrl_, relative, weight(a + "rel_logits_proj.proj"), sinks, g, part);
      else
        launch_3d(list, attn_decode, "kol_attn_decode", 128, tp_.kv_heads(), k::kPartitions, row_split, ctrl_, q, ck,
                  cv, part, relative, weight(a + "rel_logits_proj.proj"));
    }
    if (!pool_) {   // (several requests: the merge or reduce above)
      // tp: the sinks' projection is whole (every head's logit, 64 a row); this card's heads read theirs
      if (flash)
        launch(list, verify, "kol_pf_flash_merge", D::head_dim, tp_.q_heads(), m, part, s.attn_output->ptr(), ctrl_,
               kVerifySpans, static_cast<std::byte*>(sinks) + q0 * f32, g);
      else
        launch(list, attn, "kol_attn_reduce", 128, tp_.q_heads(), m, ctrl_, part, s.attn_output->ptr(),
               static_cast<std::byte*>(sinks) + q0 * f32, g);
    }
    stage("o_proj");
    const auto* history = at(p.conv_attn, ah);
    const auto* post_taps = weight(layer + "attn_sconv.weight");
    const auto* post_residual = v.block_boundary ? nullptr : current;
    // The output convolution and the partial sum before the MLP mix, which then starts from `next`: o_proj's
    // epilogue at one row and in a row step (its row form: a row's convolution over its run's earlier rows and its
    // request's history, the one-row build's values); ink_post_conv at more rows of one request.
    const void* raw = fresh.attn;
    if (tp_.on()) {
      // This card's heads' share of o_proj, the all-reduce into the row, then its convolution and partial sum.
      const auto& wo = weights_.weights.at(a + "wo_ud.weight");
      const auto& wo_arena = buffers_.weights.arena(wo.arena);
      auto* share = buffers_.tp.tp_part->ptr();
      launch(list, k::tp_o_proj(m), "gemm_sm_i8w", 256, D::hidden / 32, 1, at(wo_arena, wo.offset),
             at(wo_arena, wo.scales), s.attn_output->ptr(), share);
      record_all_reduce_conv(list, m, share, fresh.attn, history, post_taps, post_residual, next, nullptr);
      raw = nullptr;
    } else if (m == 1) {
      const auto& wo = weights_.weights.at(a + "wo_ud.weight");
      const auto& wo_arena = buffers_.weights.arena(wo.arena);
      launch(list, k::attn_post(), "gemm_sm_i8w", 256, D::hidden / 32, 1, at(wo_arena, wo.offset),
             at(wo_arena, wo.scales), s.attn_output->ptr(), fresh.attn, history, post_taps, post_residual, next);
      raw = nullptr;
    } else if (recording_rows_) {   // each row's convolution over its request's rows and history
      const auto& wo = weights_.weights.at(a + "wo_ud.weight");
      const auto& wo_arena = buffers_.weights.arena(wo.arena);
      launch(list, k::attn_post_rows(m), "gemm_sm_i8w", 256, D::hidden / 32, 1, at(wo_arena, wo.offset),
             at(wo_arena, wo.scales), s.attn_output->ptr(), fresh.attn, history, post_taps, post_residual, next,
             buffers_.persistent.row_table->ptr(), uint32_t(conv_h_stride_ / f32));
      raw = nullptr;
    } else {
      linear(list, a + "wo_ud.weight", m, s.attn_output->ptr(), fresh.attn);
      launch(list, glue, "ink_post_conv", 128, D::hidden / 128, m, fresh.attn, history, post_taps, post_residual,
             next, nullptr);
      raw = nullptr;
    }
    if (v.block_boundary) list.copy(bank(finished++), current, hidden);
    const auto* mlp_query = weight(root + "attn_res.mlp_queries." + std::to_string(l));
    const auto* mlp_norm = weight(layer + "mlp_norm.weight");
    if (v.controller) {
      control(next, mlp_query, msg(3), layer, {"mlp", nullptr, nullptr},
              {mlp_norm, nullptr, nullptr}, 1, true, raw);
    } else {
      stage("mix");
      contract_assert(raw == nullptr);
      fused("ink_fused_mix_norm", 1, bank(0), next, mlp_query, activ(0), finished + 1, m, desc_.eps, mlp_norm, nullptr,
            nullptr);
    }

    auto* route = at(*s.routes, size_t(visit) * m * 32 * sizeof(uint32_t));
    const auto* route_bias = weight(layer + "mlp.gate.bias");
    stage("router");
    // The router's logits a work-group a tile (bitwise the fused kernel's sums), then the selection; the logits
    // pass through the head's buffer, which the head writes only after the last visit.
    launch(list, k::route() + "_M1_FUSED", "kol_route_logits", 16 * k::kRouteSplit, 8, m,
           weight(layer + "mlp.gate.weight"), activ(0), s.logits->ptr());
    launch(list, k::route_select(), "kol_route", 128, 1, m, s.logits->ptr(), route_bias, route);
    const auto moe = tp_.on()          ? k::tp_moe(m, desc_.expert_format[l])
                     : recording_rows_ ? k::moe_rows(m, desc_.expert_format[l])   // the finish a row's request's
                                       : k::moe(m, desc_.expert_format[l]);
    auto* expert = s.expert_hidden->ptr();
    void* draft_tap = nullptr;
    if (s.draft_taps)
      for (uint32_t t = 0; t + 1 < desc_.draft.taps.size(); ++t)
        if (visit + 1 == desc_.draft.taps[t]) draft_tap = at(*s.draft_taps, size_t(t) * D::hidden * bf16);
    stage(desc_.expert_format[l] == desc_.expert_format[0] ? "experts fp4" : "experts fp8");
    if (tp_.on()) {
      // This card's half of every routed expert's width, the weighted sum of its parts, the all-reduce into the
      // row, then the convolution and the partial sum (one row: kol_moe_down's sum; more: the union's finish stops
      // at the sum, INK_MOE_TP_SUM).
      auto* share = buffers_.tp.tp_part->ptr();
      if (m == 1) {
        launch(list, moe, "kol_moe_gate_up", 256, D::top_k * tp_.inter() / 32, m, route, activ(0),
               weight(layer + "mlp.experts.w13_weight"), nullptr, expert);
        launch(list, moe, "kol_moe_down", 128, D::hidden / 16, m, route, expert,
               weight(layer + "mlp.experts.w2_weight"), nullptr, share);
      } else {
        auto* plan = s.expert_union->ptr();
        auto* expert_out = s.expert_output->ptr();
        launch(list, moe, "kol_moe_union_plan", D::experts, 1, 1, route, plan);
        launch(list, moe, "kol_moe_union_gate_up", 256, tp_.inter() / 32, m * D::top_k, plan, activ(0),
               weight(layer + "mlp.experts.w13_weight"), expert);
        launch(list, moe, "kol_moe_union_down", 64, D::hidden / 64, m * D::top_k, plan, expert,
               weight(layer + "mlp.experts.w2_weight"), expert_out);
        launch(list, moe, "kol_moe_union_finish", 128, D::hidden / 128, 1, route, expert_out,
               at(p.conv_mlp, ah), weight(layer + "mlp_sconv.weight"), share, next, nullptr);
      }
      record_all_reduce_conv(list, m, share, fresh.mlp, at(p.conv_mlp, ah), weight(layer + "mlp_sconv.weight"), next,
                             next, draft_tap);
    } else if (m == 1) {
      launch(list, moe, "kol_moe_gate_up", 256, D::top_k * D::inter / 32, m, route, activ(0),
             weight(layer + "mlp.experts.w13_weight"), nullptr, expert);
      launch(list, moe + "_POST", "kol_moe_down", 128, D::hidden / 16, m, route, expert,
             weight(layer + "mlp.experts.w2_weight"), nullptr, fresh.mlp,
             at(p.conv_mlp, ah), weight(layer + "mlp_sconv.weight"), next, draft_tap);
    } else {
      // Each expert of the rows' union read once for every row that chose it (consecutive tokens share about half
      // their experts), each row's sums the one-row kernels', bitwise.
      auto* plan = s.expert_union->ptr();
      auto* expert_out = s.expert_output->ptr();
      launch(list, moe, "kol_moe_union_plan", D::experts, 1, 1, route, plan);
      launch(list, moe, "kol_moe_union_gate_up", 256, D::inter / 32, m * D::top_k, plan, activ(0),
             weight(layer + "mlp.experts.w13_weight"), expert);
      launch(list, moe, "kol_moe_union_down", 64, D::hidden / 64, m * D::top_k, plan, expert,
             weight(layer + "mlp.experts.w2_weight"), expert_out);
      if (recording_rows_)
        launch(list, moe, "kol_moe_union_finish", 128, D::hidden / 128, m, route, expert_out,
               at(p.conv_mlp, ah), weight(layer + "mlp_sconv.weight"), fresh.mlp, next, draft_tap,
               buffers_.persistent.row_table->ptr(), uint32_t(conv_h_stride_ / f32));
      else
        launch(list, moe, "kol_moe_union_finish", 128, D::hidden / 128, m, route, expert_out,
               at(p.conv_mlp, ah), weight(layer + "mlp_sconv.weight"), fresh.mlp, next, draft_tap);
    }
    std::swap(current, next);
    ++visit;
  }

  mix_norm(current, weight(root + "attn_res.output_query"), 1, weight(root + "norm.weight"));
  stage("head");
  if (s.draft_taps)
    launch(list, glue, "ink_tap", 128, D::hidden / 128, m, nullptr, activ(0), s.draft_taps->ptr(), 3u);
  const auto argmax = k::argmax(m);
  if (candidates) {
    record_candidate_head(list, m);
  } else {
    linear(list, root + "unembed.weight", m, activ(0), s.logits->ptr());
    launch(list, argmax, "argmax_stage1", 256, (D::head_rows + 1023) / 1024, m, s.logits->ptr(),
           s.argmax_parts->ptr());
  }
  launch(list, argmax, "argmax_stage2", 256, 1, 1, ctrl_, s.argmax_parts->ptr());
  profile_stage_.clear();
}

// on a greedy step: the 2-bit head over the rows into `logits`, the top kCandidates of each row, those columns
// of the int8 head gathered and rescored with the full head's own kernel (gemm_sm_i8w at every width: a column's
// score does not depend on the width, so each is bitwise the full head's), then the best of them into
// argmax_parts for argmax_stage2. The pick equals the full head's whenever its winner is among the candidates.
void Engine::record_candidate_head(l0::CmdList& list, uint32_t m) {
  const auto& s = buffers_.scratch;
  const auto& head = weights_.weights.at(root + "unembed.weight");
  const auto& head_arena = buffers_.weights.arena(head.arena);
  auto* part = at(*s.head_candidates);
  auto* cand = at(*s.head_candidates, kCandidateParts);
  auto* cw = at(*s.head_candidates, kCandidateParts + kCandidateIds);
  auto* cs = at(*s.head_candidates, kCandidateParts + kCandidateIds + kCandidateWeights);
  auto* score = at(*s.head_candidates, kCandidateParts + kCandidateIds + kCandidateWeights + kCandidateScales);
  const auto* activ = s.inputs->ptr();
  const auto& t2 = *kernels::small_m_tuning(D::hidden, D::head_rows, 1, 3);
  launch(list, kernels::gemm_sm_variant(m, t2), "gemm_sm", kernels::gemm_sm_wg_size(t2),
         D::head_rows / kernels::gemm_sm_cols(t2), kernels::gemm_sm_grid_y(t2), buffers_.weights.candidate_head->ptr(),
         buffers_.weights.candidate_head->ptr(), activ, s.logits->ptr());
  launch(list, std::string(k::kHeadCandidates), "df_candidate_select1", 256, uint32_t(kCandidateChunks), m,
         s.logits->ptr(), part);
  launch(list, std::string(k::kHeadCandidates), "df_candidate_stage2", 256, m, 1, part, cand);
  launch(list, k::head_candidates(), "head_cand_gather", 256, m * kCandidates * (D::hidden / 16) / 256, 1,
         at(head_arena, head.offset), at(head_arena, head.scales), cand, cw, cs);
  const auto& tx = *kernels::small_m_tuning(D::hidden, kCandidateColumns, 1, 2);
  launch(list, k::int8(m, D::hidden, kCandidateColumns), "gemm_sm_i8w", kernels::gemm_sm_wg_size(tx),
         kCandidateColumns / kernels::gemm_sm_cols(tx), 1, cw, cs, activ, score);
  launch(list, k::head_candidates(), "head_cand_argmax", 256, m, 1, score, cand, s.argmax_parts->ptr());
}

void Engine::record_all_reduce(l0::CmdList& list, uint32_t m, const void* part, void* sum, bool bf16_wire) {
  static_assert(kTpFoldG == k::kTpFoldG);
  const auto& t = buffers_.tp;
  const auto cross = m > 1 && !bf16_wire ? k::tp_cross_f32(m, tp_.rank) : k::tp_cross(m, tp_.rank);
  const std::string stage = profile_stage_;
  profile_stage_ = "all-reduce";
  const bool wide = m > kRows;   // the 16-row step's own landing (TP_MROWS 16)
  launch(list, cross, "tp_mail", 256, kTpFoldG, m, part, wide ? peer_landing_wide_ : peer_landing_,
         (wide ? t.tp_landing_wide : t.tp_landing)->ptr(), (wide ? t.tp_sum_ctr_wide : t.tp_sum_ctr)->ptr(),
         t.tp_state->ptr(), tp::spin_rounds(tp::Wait::Word), sum);
  profile_stage_ = stage;
}

void Engine::record_all_reduce_conv(l0::CmdList& list, uint32_t m, const void* part, void* sum, const void* history,
                                    const void* taps, const void* residual, void* out, void* draft_tap) {
  const auto& t = buffers_.tp;
  const void* table = recording_rows_ ? buffers_.persistent.row_table->ptr() : nullptr;
  const auto stride = uint32_t(conv_h_stride_ / sizeof(float));
  const auto conv = (m > 1 ? k::tp_cross_f32(m, tp_.rank) : k::tp_cross(m, tp_.rank)) +
                    (recording_rows_ ? "_CONV_ROWS" : "_CONV");
  if (std::filesystem::exists(kernels::path(conv))) {
    const std::string stage = profile_stage_;
    profile_stage_ = "all-reduce";
    const bool wide = m > kRows;
    const auto one = [&](const auto&... rows) {
      launch(list, conv, "tp_mail_conv", 256, kTpFoldG, 1, part,
             wide ? peer_landing_wide_ : peer_landing_, (wide ? t.tp_landing_wide : t.tp_landing)->ptr(),
             (wide ? t.tp_sum_ctr_wide : t.tp_sum_ctr)->ptr(), t.tp_state->ptr(), tp::spin_rounds(tp::Wait::Word), sum, history, taps,
             residual, out, draft_tap, rows...);
    };
    if (recording_rows_)
      one(table, stride);
    else
      one();
    profile_stage_ = stage;
    return;
  }
  record_all_reduce(list, m, part, sum);
  if (recording_rows_)
    launch(list, glue + "_ROWS", "ink_post_conv", 128, D::hidden / 128, m, sum, history, taps, residual, out, draft_tap,
           table, stride);
  else
    launch(list, glue, "ink_post_conv", 128, D::hidden / 128, m, sum, history, taps, residual, out, draft_tap);
}

// The 2-bit copy of the int8 head (loader::dflash_candidate_head2's quantisation of its fp32 values, per 64 k).
void Engine::build_candidate_head() {
  const auto& head = weights_.weights.at(root + "unembed.weight");
  const auto& head_arena = buffers_.weights.arena(head.arena);
  auto list = l0::CmdList::immediate(ctx_);
  std::vector<int8_t> rows(size_t(D::head_rows) * D::hidden);
  std::vector<float> scales(D::head_rows);
  list.copy(rows.data(), at(head_arena, head.offset), rows.size());
  list.copy(scales.data(), at(head_arena, head.scales), scales.size() * sizeof(float));
  const auto h = loader::dflash_candidate_head2(rows.data(), scales.data(), D::hidden, D::head_rows);
  contract_assert(h.int4.size() * sizeof(uint32_t) == buffers_.weights.candidate_head->size());
  list.copy(buffers_.weights.candidate_head->ptr(), h.int4.data(), buffers_.weights.candidate_head->size());
}

void Engine::record_commit(l0::CmdList& list, uint32_t m, uint32_t accepted, bool on_device) {
  // Target replay writes tentative KV rows past the cursor. The next replay
  // overwrites any rejected suffix, while convolution must keep only the
  // accepted raw rows in each visit's three-token history. On the device the accepted count is ink_accept's
  // projection rows, and the drafter's context runs on all m rows (df_ink_context stores the accepted ones).
  const auto& p = buffers_.persistent;
  auto* dctl = on_device ? reinterpret_cast<dflash::DFlashCtl*>(view_.dctl) : nullptr;
  const uint32_t* count = nullptr;
  if (on_device) {
    launch(list, draft_glue, "ink_accept", 1, 1, 1, ctrl_, dctl);
    count = &dctl->proj_n;
  }
  launch(list, tp_.on() ? std::string(k::kTpGlue) : glue, "ink_commit_conv", 128, 2 * (tp_.kv_n() + D::hidden) / 128,
         D::visit_count, buffers_.scratch.pending_conv->ptr(), at(p.conv_k, view_.conv_kv), at(p.conv_v, view_.conv_kv),
         at(p.conv_attn, view_.conv_h), at(p.conv_mlp, view_.conv_h), m, accepted, count);
  if (buffers_.weights.draft) record_draft_context(list, on_device ? m : accepted, on_device);
}

std::span<const uint32_t> Engine::verify(std::span<const uint32_t> ids, bool candidates) {
  common::round_verify();
  if (pending_) throw std::logic_error("Commit pending Inkling rows before verifying again");
  if (ids.empty() || ids.size() > kRows || ids.size() > max_len_ - committed_)
    throw std::invalid_argument("Inkling input rows exceed the context or verify width");
  for (const auto id : ids)
    if (id >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
  const auto m = uint32_t(ids.size());
  if (pool_) {
    flush_rows();
    need_pages(committed_ + m, "verify");
  }
  const bool deep = deep_verify(m, committed_);
  auto& list = target_[candidates][deep][m - 1];
  if (!list) {
    list = std::make_unique<l0::CmdList>(verify_list(ctx_, m));
    const Recording recording{list};
    const auto first = kernels_.size();
    record_target(*list, m, candidates, deep);
    // A single row has exactly one legal commit. Keep its state update on
    // the target list and publish the cursor only when the caller commits.
    if (m == 1) record_commit(*list, m, 1);
    if (!candidates) target_launches_[m - 1] = kernels_.size() - first;
    list->close();
  }
  std::copy(ids.begin(), ids.end(), ctrl_->cur_token);
  ctrl_->pos = committed_;
  ctrl_->n_active = m;
  lone_rows(committed_, m);
  written_ = std::max(written_, committed_ + m);
  if (m == 1) set_commit_control(1);
  queue_.execute(*list);
  queue_.synchronize();
  pending_ = m;
  prefill_logits_ = false;
  return {ctrl_->out_token, pending_};
}

void Engine::profile_target(std::span<const uint32_t> ids) {
  const auto m = uint32_t(ids.size());
  std::copy(ids.begin(), ids.end(), ctrl_->cur_token);
  ctrl_->pos = committed_;
  ctrl_->n_active = m;
  lone_rows(committed_, m);
  profile_list("decode profile: " + std::to_string(m) + "-row target at " + std::to_string(committed_),
               [&](l0::CmdList& list) { record_target(list, m, true); });
  // The expert weights the step read: each visit's union of its rows' choices, each expert once (the union kernels).
  std::vector<uint32_t> words(size_t(D::visit_count) * m * 32);
  {
    auto list = l0::CmdList::immediate(ctx_);
    list.copy(words.data(), buffers_.scratch.routes->ptr(), words.size() * sizeof(uint32_t));
  }
  std::array<uint64_t, 2> visits{}, experts{}, bytes{};
  for (uint32_t v = 0; v < D::visit_count; ++v) {
    std::bitset<D::experts> chosen;
    for (uint32_t r = 0; r < m; ++r)
      for (uint32_t j = 0; j < D::top_k; ++j) chosen.set(words[(size_t(v) * m + r) * 32 + j]);
    const auto format = desc_.expert_format[desc_.visits[v].layer];
    const uint32_t i = format == common::ExpertFpFormat::Nvfp4 ? 0 : 1;
    const uint64_t tiles = 2 * D::inter / 16 * (D::hidden / 64) + D::hidden / 16 * (D::inter / 64);
    ++visits[i];
    experts[i] += chosen.count();
    // NVFP4: each matrix's fp32 outer scale after its tiles
    bytes[i] += chosen.count() * (tiles * common::expert_fp_tile_words(format) * sizeof(uint32_t) + (1 - i) * 2 * f32);
  }
  for (uint32_t i = 0; i < 2; ++i)
    if (visits[i])
      std::print(stderr, "Inkling {}-row experts {}: {} visits, {:.2f} experts a visit, {:.1f} MB of weights read\n", m,
                 i ? "fp8" : "fp4", visits[i], double(experts[i]) / visits[i], bytes[i] / 1e6);
}

void Engine::profile_draft(uint32_t anchor) {
  ctrl_->cur_token[0] = anchor;
  ctrl_->pos = committed_;
  reinterpret_cast<dflash::DFlashCtl*>(view_.dctl)->k = kRows - 1;
  profile_list("draft profile at " + std::to_string(committed_), [&](l0::CmdList& list) { record_draft(list); });
}

void Engine::profile_list(const std::string& what, std::function_ref<void(l0::CmdList&)> record) {
  constexpr uint32_t events = 1u << 12;
  profile_pool_ = std::make_unique<l0::EventPool>(ctx_, events);
  profile_events_.reserve(events);
  const auto first = kernels_.size();
  const auto start = std::chrono::steady_clock::now();
  {
    auto list = l0::CmdList::immediate_async(ctx_);
    record(list);
    list.host_synchronize();
  }
  report_profile(what, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  profile_stage_.clear();
  while (kernels_.size() > first) kernels_.pop_back();
}

std::array<uint32_t, 8 * D::visit_count> Engine::routes() {
  std::array<uint32_t, 8 * D::visit_count> ids{};
  std::vector<uint32_t> words(size_t(D::visit_count) * 32);
  auto list = l0::CmdList::immediate(ctx_);
  list.copy(words.data(), buffers_.scratch.routes->ptr(), words.size() * sizeof(uint32_t));
  for (uint32_t v = 0; v < D::visit_count; ++v) std::copy_n(words.begin() + v * 32, 8, ids.begin() + v * 8);
  return ids;
}

void Engine::read_logits(uint32_t row, std::span<float> out) {
  if (row >= pending_ || out.size() != D::vocab_used)
    throw std::invalid_argument("Inkling logit read requires a pending row and the live vocabulary");
  copy_logits(row, out);
}

uint32_t Engine::top_logits_width(uint32_t vocab_used) const {
  return vocab_used == D::vocab_used && std::filesystem::exists(kernels::path(std::string(k::kHeadCandidates))) &&
                 TopLogits::scratch_bytes(D::head_rows, max_rows()) <= buffers_.scratch.attention_parts->size()
             ? kTopLogits
             : 0;
}

void Engine::read_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits) {
  auto& s = buffers_.scratch;
  if (rows == 0 || size_t(row0 + rows) * D::head_rows * f32 > s.logits->size() ||
      TopLogits::scratch_bytes(D::head_rows, rows) > s.attention_parts->size())
    throw std::out_of_range("Inkling read_top_logits: " + std::to_string(rows) + " rows");
  auto list = l0::CmdList::immediate(ctx_);
  top_->read(list, at(*s.logits, size_t(row0) * D::head_rows * f32), rows, s.attention_parts->ptr(), 0, ids, logits,
             kTopLogits);
  for (size_t i = 0; i < size_t(rows) * kTopLogits; ++i) logits[i] = D::logit_cap * std::tanh(logits[i] / D::logit_cap);
}

l0::CmdList* Engine::rows_top_list(uint32_t rows) {
  auto& s = buffers_.scratch;
  step_top_.drop();
  return rows_top_ && top_ ? step_top_.list(ctx_, *top_, s.logits->ptr(), s.logits->size(), rows, s.attention_parts->ptr(),
                                            s.attention_parts->size())
                           : nullptr;
}

void Engine::read_rows_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits) {
  if (!step_top_.has(row0 + rows)) return read_top_logits(row0, rows, ids, logits);
  step_top_.take(*top_, row0, rows, 0, ids, logits, kTopLogits);
  for (size_t i = 0; i < size_t(rows) * kTopLogits; ++i) logits[i] = D::logit_cap * std::tanh(logits[i] / D::logit_cap);
}

void Engine::read_taps(bool prompt, uint32_t first, uint32_t rows, void* host) {
  constexpr size_t tap_row = 4 * D::hidden * bf16;
  const auto& taps = prompt ? *buffers_.prefill.draft_taps : *buffers_.scratch.draft_taps;
  if (size_t(first + rows) * tap_row > taps.size())
    throw std::invalid_argument("Inkling tap read past the step's rows");
  auto list = l0::CmdList::immediate(ctx_);
  list.copy(host, at(taps, first * tap_row), rows * tap_row);
}

void Engine::copy_logits(uint32_t row, std::span<float> out) {
  const auto* from = at(*buffers_.scratch.logits, size_t(row) * D::head_rows * f32);
  if (closed_) closed_->read(0, out.data(), from, out.size_bytes());
  else l0::CmdList::immediate(ctx_).copy(out.data(), from, out.size_bytes());
  for (float& value : out) value = D::logit_cap * std::tanh(value / D::logit_cap);
}

void Engine::set_commit_control(uint32_t rows) {
  if (buffers_.weights.draft) {
    auto* dctl = reinterpret_cast<dflash::DFlashCtl*>(view_.dctl);
    dctl->proj_pos = committed_;
    dctl->proj_n = rows;
  }
}

void Engine::commit(uint32_t rows) {
  const common::RoundCommit commit_part;
  if (rows == 0 || rows > pending_) throw std::invalid_argument("Inkling commit must consume a prefix of the pending rows");
  if (row_run_ >= 0) {   // its rows of a row step: the count, committed with every run's at the next step
    rows_runs_[row_run_].accepted = rows;
    rows_runs_[row_run_].done = true;
    row_run_ = -1;
  } else if (pending_ > 1) {
    auto& list = commits_[pending_ - 1][rows - 1];
    if (!list) {
      list = std::make_unique<l0::CmdList>(verify_list(ctx_, pending_));
      const Recording recording{list};
      const auto first = kernels_.size();
      record_commit(*list, pending_, rows);
      commit_launches_[pending_ - 1][rows - 1] = kernels_.size() - first;
      list->close();
    }
    set_commit_control(rows);
    queue_.execute(*list);
    queue_.synchronize();
  }
  committed_ += rows;
  pending_ = 0;
  ctrl_->pos = committed_;
}

void Engine::record_draft_context(l0::CmdList& list, uint32_t rows, bool on_device) {
  if (dflash()) return record_dflash_context(list, rows);   // ink_accept / set_commit_control set its count
  const auto& s = buffers_.scratch;
  const auto& d = buffers_.draft;
  constexpr size_t tap_row = 4 * D::hidden * bf16;
  const size_t kv_row = tp_.draft_kv_n() * bf16;
  auto* taps = s.draft_taps->ptr();
  if (on_device)
    launch(list, draft_glue, "ink_tap_keep", 256, 4 * D::hidden / 256, 1, d.draft_control->ptr(), taps,
           d.draft_tap->ptr());
  else
    list.copy(d.draft_tap->ptr(), at(*s.draft_taps, (rows - 1) * tap_row), tap_row);
  auto* mix = at(*d.context_mix);
  auto* kv_k = at(*d.context_mix, size_t(kRows) * D::hidden * bf16);
  auto* kv_v = at(*d.context_mix, size_t(kRows) * (D::hidden * bf16 + D::kv_n * f32));
  const auto* fuse = static_cast<const std::byte*>(weight("fuse_weight"));
  for (uint32_t l = 0, ring_index = 0; l < desc_.draft.layers; ++l) {
    const auto layer = "layers." + std::to_string(l) + ".";
    const auto a = layer + "self_attn.";
    const bool local = desc_.draft.window[l] != 0;
    const size_t off = local ? ring_index++ * kDraftRing * kv_row : 0;
    launch(list, draft_glue, "ink_draft_mix", 256, rows, 1, taps, fuse + l * 4 * f32,
           weight(layer + "dflare_norm.weight"), mix, desc_.draft.eps);
    list.group([&] {   // k into kv_k, v into kv_v, both from mix
      linear(list, a + "k_proj_ctx.weight", rows, mix, kv_k);
      linear(list, a + "v_proj_ctx.weight", rows, mix, kv_v);
    });
    launch(list, tp_.on() ? std::string(k::kTpDraftPrep) : draft_prep, "df_ink_context", 128,
           tp_.draft_kv_heads(), rows, d.draft_control->ptr(),
           kv_k, kv_v, weight(a + "k_norm_ctx.weight"), d.rope->ptr(),
           at(local ? *d.draft_ring_k : *d.draft_full_k, off),
           at(local ? *d.draft_ring_v : *d.draft_full_v, off), local ? kDraftRing : 0u);
  }
}

std::pair<void*, void*> Engine::head_half(const std::string& name) const {
  const size_t first = size_t(tp_.rank) * k::kTpHeadHalf;
  const auto& w = weights_.weights.at(name);
  const auto& mem = buffers_.weights.arena(w.arena);
  return {at(mem, w.offset + first / 16 * loader::kInt8HeadKBlock * 256), at(mem, w.scales + first * f32)};
}

void Engine::record_draft(l0::CmdList& list) {
  if (dflash()) return record_dflash_draft(list);
  const auto& d = buffers_.draft;
  constexpr uint32_t m = kRows;
  constexpr size_t HR = m * D::hidden * f32, QR = m * D::q_n * f32, KR = m * D::kv_n * f32;
  constexpr size_t FF = m * D::draft_inter * f32, AR = m * D::draft_inter * bf16;
  auto* resid = at(*d.block_hidden);
  auto* norm = at(*d.block_hidden, HR);
  auto* act = at(*d.block_hidden, 2 * HR);
  auto* attention = at(*d.block_hidden, 2 * HR + AR);
  auto* q = at(*d.block_projections), *kk = at(*d.block_projections, QR);
  auto* vv = at(*d.block_projections, QR + KR);
  auto* u = at(*d.block_projections, FF);
  auto* dctl = d.draft_control->ptr();
  // tp: the card's heads and MLP columns, o_proj's and down's partial sums all-reduced into u.
  const bool split = tp_.on();
  const std::string prep = split ? std::string(k::kTpDraftPrep) : draft_prep;
  launch(list, draft_glue, "ink_draft_embed", 256, m, 1, ctrl_, weight(root + "embed.weight"),
         weight(root + "embed_norm.weight"), weight("mask_embed"), resid, desc_.eps);
  for (uint32_t l = 0, ring_index = 0; l < desc_.draft.layers; ++l) {
    const auto layer = "layers." + std::to_string(l) + ".";
    const auto a = layer + "self_attn.";
    const bool local = desc_.draft.window[l] != 0;
    const size_t off = local ? ring_index++ * kDraftRing * tp_.draft_kv_n() * bf16 : 0;
    const auto module = std::string(local ? (split ? k::kTpDraftWindow : k::kDraftWindow)
                                          : (split ? k::kTpDraftGlobal : k::kDraftGlobal));
    profile_stage_ = "draft attention";
    launch(list, prep, "df_norm", 256, 1, m, resid, weight(layer + "input_layernorm.weight"), norm, act);
    linear(list, a + "q_proj.weight", m, act, q);
    linear(list, a + "k_proj.weight", m, act, kk);
    linear(list, a + "v_proj.weight", m, act, vv);
    launch(list, prep, "df_ink_qkv", 128, tp_.draft_q_heads() + 2 * tp_.draft_kv_heads(), m, ctrl_, q, kk, vv,
           weight(a + "q_norm.weight"), weight(a + "k_norm.weight"), d.rope->ptr(), q, kk, vv);
    const float scale = 1.f / std::sqrt(float(D::head_dim));
    // The full layer's part on DPAS (a work-group of one sub-group a q head), its reduce the scalar binary's.
    const auto part = local ? module : std::string(split ? k::kTpDraftGlobalDpas : k::kDraftGlobalDpas);
    launch(list, part, "df_attn_part", local ? 128 : 16 * D::q_heads / D::kv_heads, tp_.draft_kv_heads(),
           local ? kDraftRing / kd::kAttnPb : kDraftPartitions,
           ctrl_, dctl, q, at(local ? *d.draft_ring_k : *d.draft_full_k, off),
           at(local ? *d.draft_ring_v : *d.draft_full_v, off), scale, d.draft_parts->ptr());
    launch(list, module, "df_attn_reduce", 128, tp_.draft_q_heads(), m,
           ctrl_, dctl, d.draft_parts->ptr(), q, kk, vv, scale, attention);
    linear(list, a + "o_proj.weight", m, attention, q);
    if (split) record_all_reduce(list, m, q, u, /*bf16_wire=*/true);
    launch(list, prep, "df_add", 256, D::hidden / 256, m, split ? u : q, resid);
    profile_stage_ = "draft mlp";
    launch(list, prep, "df_norm", 256, 1, m, resid, weight(layer + "post_attention_layernorm.weight"), norm, act);
    linear(list, layer + "mlp.gate_proj.weight", m, act, q);
    linear(list, layer + "mlp.up_proj.weight", m, act, u);
    launch(list, draft_glue, "ink_draft_silu", 128, m * tp_.draft_inter() / 128, 1, q, u, act);
    linear(list, layer + "mlp.down_proj.weight", m, act, q);
    if (split) record_all_reduce(list, m, q, u, /*bf16_wire=*/true);
    launch(list, prep, "df_add", 256, D::hidden / 256, m, split ? u : q, resid);
  }

  profile_stage_ = "draft head";
  launch(list, prep, "df_norm", 256, 1, m, resid, weight("norm.weight"), norm, act);
  constexpr uint32_t rank = D::markov_rank;
  constexpr size_t head_row = size_t(D::head_rows) * f32;
  const auto* hidden = static_cast<const std::byte*>(act);
  // tp: the card's kTpHeadHalf rows of the head and the fold, each draft's pick over them, then
  // an all-reduce of the two cards' best (ink_draft_argmax2_tp's row in tp_part, its sum after the fold's rows).
  const bool head_split = tp_.on();
  const size_t first = size_t(tp_.rank) * k::kTpHeadHalf, row = head_split ? size_t(k::kTpHeadHalf) * f32 : head_row;
  if (head_split) {
    const auto [w, s] = head_half(root + "unembed.weight");
    launch(list, std::string(k::kTpDraftHead), "gemm_sm_i8w", 64, k::kTpHeadHalf / 64, 1, w, s,
           hidden + D::hidden * bf16, d.draft_logits->ptr());
  } else {
    linear(list, root + "unembed.weight", m - 1, hidden + D::hidden * bf16, d.draft_logits->ptr());
  }
  auto* fold = at(*d.draft_logits, (m - 1) * row);
  auto* state = at(*d.markov);
  auto* latent = at(*d.markov, rank * bf16);
  auto* rnn = at(*d.markov, 2 * rank * bf16);
  auto* raw = at(*d.markov, (4 * rank + 2 * D::hidden) * bf16);
  list.fill(state, 0, rank * bf16);
  auto* context = at(*d.context_mix);
  const auto* fuse = static_cast<const std::byte*>(weight("fuse_weight"));
  launch(list, draft_glue, "ink_draft_mix", 256, 1, 1, d.draft_tap->ptr(),
         fuse + D::draft_layers * 4 * f32, weight("markov_head.dflare_norm.weight"), context, desc_.draft.eps);
  profile_stage_ = "draft markov";
  for (uint32_t j = 0; j < m - 1; ++j) {
    launch(list, draft_glue, "ink_markov_input", 128, (2 * rank + 2 * D::hidden) / 128, 1,
           state, weight("markov_head.markov_w1.weight"), hidden + size_t(j + 1) * D::hidden * bf16,
           context, ctrl_->cur_token + j, rnn);
    linear(list, "markov_head.rnn_proj.weight", 1, rnn, raw);
    launch(list, draft_glue, "ink_markov_step", 128, rank / 128, 1,
           raw, weight("markov_head.rnn_proj.bias"), state, latent);
    if (head_split) {
      const auto [w, s] = head_half("markov_head.fold.weight");
      const auto recurrent = k::tp_draft_recurrent(tp_.rank);
      auto* parts = buffers_.scratch.argmax_parts->ptr();
      auto* best = buffers_.tp.tp_part->ptr();
      auto* both = at(*d.draft_logits, m * row);
      launch(list, std::string(k::kTpDraftFold), "gemv_i8w", 64, k::kTpHeadHalf / 64, 1, w, s, latent, fold);
      launch(list, recurrent, "ink_draft_argmax1_tp", 256, (k::kTpHeadHalf + 1023) / 1024, 1,
             at(*d.draft_logits, j * row), fold,
             static_cast<const std::byte*>(weight("markov_head.fold.bias")) + first * f32, parts);
      launch(list, recurrent, "ink_draft_argmax2_tp", 256, 1, 1, parts, best);
      record_all_reduce(list, 1, best, both);
      launch(list, recurrent, "ink_draft_pick", 1, 1, 1, both, ctrl_->cur_token + j + 1);
      continue;
    }
    linear(list, "markov_head.fold.weight", 1, latent, fold);
    launch(list, draft_glue, "ink_draft_argmax1", 256, k::kDraftArgmaxChunks, 1, at(*d.draft_logits, j * head_row),
           fold, weight("markov_head.fold.bias"), buffers_.scratch.argmax_parts->ptr());
    launch(list, draft_glue, "ink_draft_argmax2", 256, 1, 1, buffers_.scratch.argmax_parts->ptr(),
           ctrl_->cur_token + j + 1);
  }
}

// The DFlash 2 drafter's scratch (inkling2_sizes.cc's block).
namespace {
struct Df2Scratch {
  void *resid, *h, *x, *xa, *co, *gout, *q, *kb, *vb, *hid, *cand, *unary, *tpart;
};
// `m`: the pass's rows (kRows; the batched draft's kDraftSeqsRows, in its scratch kDraftSeqs times as large).
Df2Scratch df2_scratch(const DraftBuffers& d, const model::DFlashDesc& f, bool int4, size_t m = kRows) {
  const size_t H = f.hidden, wide = std::max({H, size_t(f.q_n()), size_t(f.inter)});
  const size_t HR = m * H * f32, XR = m * H * bf16, AR = m * wide * bf16;
  const size_t QR = dflash::q_bytes(m, f.q_n()), KR = m * f.kv_n() * f32;
  const size_t GR = d.block_projections->size() - QR - 2 * KR, CR = (m - 1) * kd::kTopK * f32;
  const size_t RR = m * f.sel_rank * f32 * (int4 ? kd::int4_slices(f.hidden, f.sel_rank) : 1);
  return {at(*d.block_hidden), at(*d.block_hidden, HR), at(*d.block_hidden, 2 * HR), at(*d.block_hidden, 2 * HR + XR),
          at(*d.block_hidden, 2 * HR + XR + AR), at(*d.block_projections), at(*d.block_projections, GR),
          at(*d.block_projections, GR + QR), at(*d.block_projections, GR + QR + KR), at(*d.markov),
          at(*d.markov, RR), at(*d.markov, RR + CR), at(*d.markov, RR + 2 * CR)};
}
}  // namespace

void Engine::record_dflash_draft(l0::CmdList& list) {
  const auto& d = buffers_.draft;
  const auto& f = desc_.draft;
  constexpr uint32_t m = kRows;
  const uint32_t H = f.hidden, groups = (H + 255) / 256;
  const bool int4 = weights_.draft_format == loader::DraftFormat::Int4G64;
  const auto df2_prep = kd::prep_variant(kd::kInkling, int4);
  const auto s = df2_scratch(d, f, int4);
  auto* dctl = view_.dctl;
  const size_t ring = size_t(kDraftRing) * f.kv_n() * bf16;
  const float scale = 1.f / std::sqrt(float(f.head_dim));
  profile_stage_ = "draft embed";
  launch(list, draft_glue, "ink_draft_embed", 256, m, 1, ctrl_, weight(root + "embed.weight"),
         weight(root + "embed_norm.weight"), weight("df2.mask_embed"), s.resid, desc_.eps);
  for (uint32_t l = 0; l < f.layers; ++l) {
    const auto layer = "layers." + std::to_string(l) + ".";
    const auto a = layer + "self_attn.";
    const auto* attn_base = weight(layer + "attention_conv.base_kernel");
    const auto* mlp_base = weight(layer + "mlp_conv.base_kernel");
    profile_stage_ = "draft attention";
    launch(list, df2_prep, "df_norm", 256, 1, m, s.resid, weight(layer + "input_layernorm.weight"), s.h, s.x);
    linear(list, layer + "attention_conv.kernel_projection.weight", m, s.x, s.co);
    launch(list, df2_prep, "df_conv_prep", 256, groups, m, s.h, s.co, attn_base, s.xa);
    linear(list, a + "qkv_proj.weight", m, s.xa, s.gout);
    launch(list, df2_prep, "df_qkv_prep", f.head_dim, f.q_heads + 2 * f.kv_heads, m, ctrl_, s.gout,
           weight(a + "qk_norm"), d.rope->ptr(), s.q, s.kb, s.vb);
    launch(list, kd::attn_dpas_variant(kd::kInkling, 2), "df_attn_part", 16 * (f.q_heads / f.kv_heads) * 2, f.kv_heads,
           kDraftRing / kd::kAttnPb, ctrl_, dctl, s.q, at(*d.draft_ring_k, view_.draft_ring + l * ring),
           at(*d.draft_ring_v, view_.draft_ring + l * ring),
           scale, d.draft_parts->ptr());
    launch(list, kd::attn_variant(kd::kInkling, 1, 4), "df_attn_reduce", f.head_dim, f.q_heads, m, ctrl_, dctl,
           d.draft_parts->ptr(), s.q, s.kb, s.vb, scale, s.xa);
    linear(list, a + "o_proj.weight", m, s.xa, s.gout);
    launch(list, df2_prep, "df_conv_add", 256, groups, m, s.gout, s.co, attn_base, s.resid);
    profile_stage_ = "draft mlp";
    launch(list, df2_prep, "df_norm", 256, 1, m, s.resid, weight(layer + "post_attention_layernorm.weight"), s.h, s.x);
    linear(list, layer + "mlp_conv.kernel_projection.weight", m, s.x, s.co);
    launch(list, df2_prep, "df_conv_prep", 256, groups, m, s.h, s.co, mlp_base, s.xa);
    linear(list, layer + "mlp.gate_up_proj.weight", m, s.xa, s.gout);
    launch(list, df2_prep, "df_silu_mul", 256, (f.inter + 255) / 256, m, s.gout, s.xa);
    linear(list, layer + "mlp.down_proj.weight", m, s.xa, s.gout);
    launch(list, df2_prep, "df_conv_add", 256, groups, m, s.gout, s.co, mlp_base, s.resid);
  }
  profile_stage_ = "draft head";
  launch(list, df2_prep, "df_norm", 256, 1, m, s.resid, weight("norm.weight"), s.h, s.x);
  // rows 1..7 through the target's head; the top 16 of its 200058 live rows, raw (the cap is the selector's)
  auto* rows = static_cast<std::byte*>(s.x) + H * bf16;
  if (tp_.on()) {
    // tp: one card's form on the card's half of the head's rows (the 2-bit copy's tiles of those rows, its top
    // kCandidates a row, their exact int8 dots reranked to the half's top 16), the two cards' lists through one
    // all-reduce row into the stage-1 parts (spent by then), merged on both into the whole head's top 16
    const auto& t2 = *kernels::small_m_tuning(D::hidden, k::kTpHeadHalf, 1, 3);
    auto* half2 = at(*buffers_.weights.candidate_head, kCandidateHeadBytes / D::head_rows * tp_.rank * k::kTpHeadHalf);
    auto* cpart = at(*buffers_.scratch.head_candidates);
    auto* ids = at(*buffers_.scratch.head_candidates, kCandidateParts);
    launch(list, kernels::gemm_sm_variant(m - 1, t2), "gemm_sm", kernels::gemm_sm_wg_size(t2),
           k::kTpHeadHalf / kernels::gemm_sm_cols(t2), kernels::gemm_sm_grid_y(t2), half2,
           head_scales(list, m - 1, t2, half2, rows, cpart), rows,
           d.draft_logits->ptr());
    const std::string cands = kd::inkling_tp_candidate_variant(tp_.rank);
    launch(list, cands, "df_candidate_select1", 256, (k::kTpHeadHalf + kCandidateChunk - 1) / kCandidateChunk, m - 1,
           d.draft_logits->ptr(), cpart);
    launch(list, cands, "df_candidate_select2", 256, m - 1, 1, cpart, ids);
    const auto [w, sc] = head_half(root + "unembed.weight");
    const std::string rr = kd::inkling_tp_rerank_variant(tp_.rank);   // the scores into the spent parts
    launch(list, rr, "df_rerank", kd::kRerankCands * 16, kCandidates / kd::kRerankCands, m - 1, w, sc, rows, ids,
           cpart);
    launch(list, rr, "df_rerank_top", kCandidates, m - 1, 1, ids, cpart, 1.f, 0.f, s.cand, s.unary);
    const std::string recurrent = k::tp_draft_recurrent(tp_.rank);
    auto* part = buffers_.tp.tp_part->ptr();
    launch(list, recurrent, "ink_df_topk_tp", 256, D::hidden / 256, 1, s.cand, s.unary, part);
    record_all_reduce(list, 1, part, s.tpart);
    launch(list, recurrent, "ink_df_topk_merge", 16, 1, 1, s.tpart, f.out_mult, s.cand, s.unary);
  } else {
    // the head's 2-bit copy over the rows, its top kCandidates a row, their exact int8 dots reranked to the top 16
    // (df_rerank); the candidate scratch is the greedy head's, which the round's verify reuses after the draft
    const auto& t2 = *kernels::small_m_tuning(D::hidden, D::head_rows, 1, 3);
    const auto& head = weights_.weights.at(root + "unembed.weight");
    const auto& head_arena = buffers_.weights.arena(head.arena);
    auto* part = at(*buffers_.scratch.head_candidates);
    auto* ids = at(*buffers_.scratch.head_candidates, kCandidateParts);
    launch(list, kernels::gemm_sm_variant(m - 1, t2), "gemm_sm", kernels::gemm_sm_wg_size(t2),
           D::head_rows / kernels::gemm_sm_cols(t2), kernels::gemm_sm_grid_y(t2), buffers_.weights.candidate_head->ptr(),
           head_scales(list, m - 1, t2, buffers_.weights.candidate_head->ptr(), rows, part), rows, d.draft_logits->ptr());
    launch(list, std::string(k::kHeadCandidates), "df_candidate_select1", 256, uint32_t(kCandidateChunks), m - 1,
           d.draft_logits->ptr(), part);
    // the chunks' lists merged by the radix select (df_rerank does not read their order)
    launch(list, std::string(k::kHeadCandidates), "df_candidate_select2", 256, m - 1, 1, part, ids);
    const std::string rr = kd::inkling_rerank_variant();   // the scores into the spent parts
    launch(list, rr, "df_rerank", kd::kRerankCands * 16, kCandidates / kd::kRerankCands, m - 1,
           at(head_arena, head.offset), at(head_arena, head.scales), rows, ids, part);
    launch(list, rr, "df_rerank_top", kCandidates, m - 1, 1, ids, part, f.out_mult, 0.f, s.cand, s.unary);
  }
  profile_stage_ = "draft selector";
  linear(list, "candidate_selector.hidden_projection.weight", m, s.x, s.hid);
  if (pairs_.on()) list.copy(pairs_.image(0), s.hid, hid_bytes(kRows));
  launch(list, kd::inkling_select_variant(int4), "df_select", 256, 1, 1, ctrl_, dctl, s.cand, s.unary, s.hid,
         weight("candidate_selector.predecessor_codebook"), weight("candidate_selector.successor_codebook"),
         static_cast<std::byte*>(dctl) + sizeof(dflash::DFlashCtl));
  profile_stage_.clear();
}

const void* Engine::head_scales(l0::CmdList& list, uint32_t rows, const kernels::SmallMTuning& t, const void* head,
                                const void* x, void* table) {
  if (!kernels::gemm_sm_rowsum(rows, t)) return head;
  launch(list, kernels::gemm_sm_variant(rows, t), "gemm_sm_rowsum", 16, D::hidden / 64, (rows + 7) / 8, x, table);
  return table;
}

void Engine::record_dflash_context(l0::CmdList& list, uint32_t rows) {
  const auto& d = buffers_.draft;
  const auto& f = desc_.draft;
  const bool int4 = weights_.draft_format == loader::DraftFormat::Int4G64;
  const auto df2_prep = kd::prep_variant(kd::kInkling, int4);
  const size_t H = f.hidden, fc_slices = int4 ? kd::int4_slices(f.fc_k(D::hidden), f.hidden) : 1;
  auto* fc = at(*d.context_mix);
  auto* fcx = at(*d.context_mix, size_t(kRows) * H * f32 * fc_slices);
  auto* kv = at(*d.context_mix, size_t(kRows) * H * (f32 * fc_slices + bf16));
  const size_t ring = size_t(kDraftRing) * f.kv_n() * bf16;
  linear(list, "fc.weight", rows, buffers_.scratch.draft_taps->ptr(), fc);
  // The folded norm writes fp32 scratch as well as fc's bf16 rows. Reuse the KV region before its projection.
  launch(list, df2_prep, int4 ? "df_norm_fc" : "df_norm", 256, 1, rows, fc, weight("hidden_norm.weight"),
         int4 ? kv : fc, fcx);
  for (uint32_t l = 0; l < f.layers; ++l) {
    const auto a = "layers." + std::to_string(l) + ".self_attn.";
    linear(list, a + "kv_proj.weight", rows, fcx, kv);
    launch(list, df2_prep, "df_ctx_store", f.head_dim, 2 * f.kv_heads, rows, view_.dctl, kv, weight(a + "qk_norm"),
           d.rope->ptr(), at(*d.draft_ring_k, view_.draft_ring + l * ring),
           at(*d.draft_ring_v, view_.draft_ring + l * ring));
  }
}

std::span<const uint32_t> Engine::propose(uint32_t anchor, uint32_t count, float temperature, uint64_t seed) {
  if (!buffers_.weights.draft || pending_ || !committed_ || anchor >= D::vocab ||
      count >= kRows || count + 1 > max_len_ - committed_)
    throw std::invalid_argument("Inkling draft is outside the committed context or the draft width");
  if (pool_) flush_rows();
  if (!draft_list_) {
    draft_list_ = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx_));
    const Recording recording{draft_list_};
    record_draft(*draft_list_);
    draft_list_->close();
  }
  ctrl_->cur_token[0] = anchor;
  ctrl_->pos = committed_;
  auto* dctl = reinterpret_cast<dflash::DFlashCtl*>(view_.dctl);
  dctl->k = kRows - 1;
  dctl->temperature = temperature;
  dctl->seed_lo = uint32_t(seed);
  dctl->seed_hi = uint32_t(seed >> 32);
  queue_.execute(*draft_list_);
  queue_.synchronize();
  return {ctrl_->cur_token + 1, count};
}

void Engine::keep_draft_pairs() {
  pairs_.keep(ctx_, weight("candidate_selector.predecessor_codebook"), weight("candidate_selector.successor_codebook"),
              D::vocab, desc_.draft.sel_rank, hid_bytes(kRows), float(kd::kInklingCap));
}

size_t Engine::hid_bytes(uint32_t rows) const {
  const auto& f = desc_.draft;
  const bool int4 = weights_.draft_format == loader::DraftFormat::Int4G64;
  return size_t(rows) * f.sel_rank * f32 * (int4 ? kd::int4_slices(f.hidden, f.sel_rank) : 1);
}

dflash::PairView Engine::draft_pairs() {
  pairs_.drafted(0, 0, uint32_t(hid_bytes(1) / (desc_.draft.sel_rank * f32)), kRows, 0);
  return pairs_.view(0);
}

uint32_t Engine::step_drafted(uint32_t anchor, uint32_t max_drafts, std::vector<uint32_t>& output) {
  if (max_drafts > 0 && max_len_ - committed_ > 1 && buffers_.weights.draft && committed_) {
    if (pending_) throw std::logic_error("Commit pending Inkling rows before a drafted step");
    if (anchor >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
    // One submission: the draft, the verify of the anchor and k drafts, and the commit of the accepted prefix,
    // which ink_accept counts on the device.
    const uint32_t k = std::min({max_drafts, kRows - 1, max_len_ - committed_ - 1});
    if (pool_) {
      flush_rows();
      need_pages(committed_ + k + 1, "step_drafted");
    }
    const bool deep = deep_verify(k + 1, committed_);
    auto& list = (deep ? deep_rounds_ : rounds_)[k - 1];
    if (!list) {
      // in order: the drafted round is slower on the grouped list
      list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx_));
      const Recording recording{list};
      record_step_inputs(*list);
      record_draft(*list);
      record_target(*list, k + 1, true, deep);
      record_commit(*list, k + 1, 0, true);
      record_step_outputs(*list, true);
      list->close();
    }
    auto* io = step_io();
    io->cur_token[0] = anchor;
    io->pos = io->proj_pos = committed_;
    io->n_active = k + 1;
    io->k = kRows - 1;
    io->proj_n = 0;
    lone_rows(committed_, k + 1);
    written_ = std::max(written_, committed_ + k + 1);
    queue_.execute(*list);
    queue_.synchronize();
    const uint32_t accepted = io->accepted;
    uint32_t host_accepted = 1;
    while (host_accepted <= k && io->drafts[host_accepted] == io->out_token[host_accepted - 1]) ++host_accepted;
    contract_assert(accepted == host_accepted);
    // drafts[0] is not the anchor by now: argmax_stage2 wrote the last row's prediction there (the next step's input).
    output.push_back(anchor);
    output.insert(output.end(), io->drafts + 1, io->drafts + accepted);
    committed_ += accepted;
    prefill_logits_ = false;
    return io->out_token[accepted - 1];
  }
  output.push_back(anchor);
  return append(anchor);
}

// A greedy plain step: the target list with the candidate head and the one-row commit, one submission.
uint32_t Engine::append(uint32_t token) {
  common::round_verify();
  if (pending_) throw std::logic_error("Commit pending Inkling rows before appending");
  if (committed_ >= max_len_) throw std::invalid_argument("Inkling input rows exceed the context");
  if (token >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
  if (pool_) {
    flush_rows();
    need_pages(committed_ + 1, "append");
  }
  if (!plain_) {
    plain_ = std::make_unique<l0::CmdList>(l0::CmdList::regular_grouped(ctx_));
    const Recording recording{plain_};
    record_step_inputs(*plain_);
    record_target(*plain_, 1, true);
    record_commit(*plain_, 1, 1);
    record_step_outputs(*plain_, false);
    plain_->close();
  }
  auto* io = step_io();
  io->pos = io->proj_pos = committed_;
  io->n_active = io->proj_n = 1;
  io->cur_token[0] = token;
  io->k = kRows - 1;
  written_ = std::max(written_, committed_ + 1);
  queue_.execute(*plain_);
  queue_.synchronize();
  committed_ += 1;
  prefill_logits_ = false;
  return io->out_token[0];
}

StepIo* Engine::step_io() const { return view_.io; }

// A step's inputs into Control and the draft control (their first words, StepIo's order), from host memory.
void Engine::record_step_inputs(l0::CmdList& list) {
  static_assert(offsetof(Control, pos) == offsetof(StepIo, pos) && offsetof(Control, cur_token) == offsetof(StepIo, cur_token));
  static_assert(offsetof(dflash::DFlashCtl, proj_n) - offsetof(dflash::DFlashCtl, k) ==
                offsetof(StepIo, proj_n) - offsetof(StepIo, k));
  auto* io = step_io();
  list.group([&] {   // into Control and the draft control
    list.copy(ctrl_, io, offsetof(StepIo, k));
    if (buffers_.weights.draft) list.copy(view_.dctl, &io->k, 3 * sizeof(uint32_t));
  });
}

// Its outputs back: the predictions; a round's drafts (Control's cur_token) and accepted rows too.
void Engine::record_step_outputs(l0::CmdList& list, bool round) {
  auto* io = step_io();
  list.group([&] {   // each into its own StepIo field
    list.copy(io->out_token, ctrl_->out_token, sizeof(io->out_token));
    if (!round) return;
    list.copy(io->drafts, ctrl_->cur_token, sizeof(io->drafts));
    list.copy(&io->accepted, &reinterpret_cast<dflash::DFlashCtl*>(view_.dctl)->proj_n,
              sizeof(uint32_t));
  });
}

l0::CmdList& Engine::rows_step(std::span<const RowRun> runs, std::function_ref<void(l0::CmdList&)> close) {
  if (!pool_) throw std::logic_error("Inkling verify_rows: one request has no row step");
  uint32_t m = 0;
  for (const RowRun& r : runs) m += uint32_t(r.ids.size());
  if (runs.size() < 1 || m < 2 || m > max_rows())
    throw std::invalid_argument("Inkling verify_rows: a row step carries 2.." + std::to_string(max_rows()) + " rows");
  if (held_.on_cards()) draft_end();
  // the last step's commit goes ahead of this step's list, but for a drafter's context not stored yet: that list may
  // run again behind this step
  if (context_left()) flush_rows();
  const uint32_t keep = cur_;
  const KeepSelected restore{*this, keep};   // a throw below leaves the caller's request selected
  std::vector<bool> seen(slots(), false);
  uint32_t* const ids = m > kRows ? rows_wide_ : rows_io_->cur_token;   // Control::wide_cur's image past kRows rows
  for (const RowRun& r : runs) {   // every request's checks and pages before anything is written
    if (r.slot >= slots() || seen[r.slot] || r.ids.empty())
      throw std::invalid_argument("Inkling verify_rows: each run one request, once, with an id");
    seen[r.slot] = true;
    select(r.slot);
    if (pending_) throw std::logic_error("Inkling verify_rows: request " + std::to_string(r.slot) + " has rows pending");
    if (r.ids.size() > max_len_ - committed_)
      throw std::invalid_argument("Inkling verify_rows: request " + std::to_string(r.slot) + "'s rows pass its context");
    for (const uint32_t id : r.ids)
      if (id >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
  }
  for (const RowRun& r : runs) {
    select(r.slot);
    need_pages(committed_ + uint32_t(r.ids.size()), "verify_rows");
  }
  stage_commit();
  uint32_t row = 0;
  for (const RowRun& r : runs) {
    select(r.slot);
    rows_runs_.push_back({r.slot, row, uint32_t(r.ids.size()), 0, false});
    for (uint32_t j = 0; j < r.ids.size(); ++j, ++row) {
      BatchRow b;
      b.pos = committed_ + j;
      b.kv_base = r.slot * cap_pages_ * kKvPage;
      b.slot = r.slot;
      rows_host_[row] = b;
      ids[row] = r.ids[j];
    }
    written_ = std::max(written_, committed_ + uint32_t(r.ids.size()));
    pending_ = uint32_t(r.ids.size());
    row_run_ = int32_t(rows_runs_.size() - 1);
    prefill_logits_ = false;
  }
  select(keep);
  rows_io_->pos = 0;
  rows_io_->n_active = m;
  const bool many = runs.size() > kMaxSeqs;
  auto& list = (many ? rows_many_ : rows_target_)[m - 1];
  if (!list) {
    list = std::make_unique<l0::CmdList>(verify_list(ctx_, m));
    recording_runs_ = many ? slots() : std::min(slots(), kMaxSeqs);
    const Recording recording{list};
    const View own = view_;
    Control* const ctrl = ctrl_;
    struct Undo {   // the recording threw: the selected request's view back, the step as if never called
      Engine& e;
      const View& own;
      Control* const ctrl;
      const int thrown = std::uncaught_exceptions();
      ~Undo() {
        if (std::uncaught_exceptions() == thrown) return;
        e.recording_rows_ = false;
        e.view_ = own;
        e.ctrl_ = ctrl;
        e.undo_rows_step();
      }
    } const undo{*this, own, ctrl};
    bind(0);   // request 0's buffers: each row's request is the row table's
    ctrl_ = view_.ctrl = rows_ctrl_;
    view_.io = rows_io_;
    recording_rows_ = true;
    record_rows_target(*list, m);
    recording_rows_ = false;
    view_ = own;
    ctrl_ = ctrl;
    close(*list);
  }
  return *list;
}

std::span<const uint32_t> Engine::verify_rows(std::span<const RowRun> runs) {
  common::round_verify();
  l0::CmdList& list = rows_step(runs, [](l0::CmdList& l) { l.close(); });
  l0::CmdList* const top = rows_top_list(rows_io_->n_active);
  rows_top_read_ = top != nullptr;
  if (!rows_fence_) rows_fence_.emplace(queue_);
  submit_rows(list, top, *rows_fence_);
  std::exception_ptr behind;   // thrown once the step has ended
  if (held_.at == HeldDraft::At::Asked) {
    try {
      submit_behind();
    } catch (...) {
      behind = std::current_exception();
    }
  }
  rows_fence_->wait();
  if (behind) std::rethrow_exception(behind);
  return {rows_out(), rows_io_->n_active};
}

void Engine::drop_row_run() {
  if (row_run_ < 0) return;
  rows_runs_[row_run_].accepted = 0;
  rows_runs_[row_run_].done = true;
  row_run_ = -1;
}

void Engine::undo_rows_step() {
  const KeepSelected restore{*this, cur_};
  for (const PendingRun& r : rows_runs_) {
    select(r.slot);
    pending_ = 0;
  }
  drop_all_runs();
  flush_rows();
}

void Engine::submit_rows(l0::CmdList& list, l0::CmdList* behind, l0::Fence& fence) {
  std::array<ze_command_list_handle_t, 3> h{};
  uint32_t nh = 0;
  if (std::exchange(commit_staged_, false)) h[nh++] = rows_commit_->handle();
  h[nh++] = list.handle();
  if (behind) h[nh++] = behind->handle();
  queue_.execute(nh, h.data(), &fence);
}

void Engine::drop_all_runs() {
  rows_runs_.clear();
  row_run_ = -1;
  for (auto& q : seqs_) q.row_run = -1;
}

void Engine::read_row_logits(uint32_t row, std::span<float> out) {
  if (rows_runs_.empty() || row >= rows_io_->n_active || out.size() != D::vocab_used)
    throw std::invalid_argument("Inkling row logits: a row of the last row step and the live vocabulary");
  copy_logits(row, out);
}

// The row step's walk: its inputs (the rows' ids and count, the row table) from host memory into its Control and the
// device table, the target walk of `m` rows on the row forms (the full head), its predictions back.
void Engine::record_rows_target(l0::CmdList& list, uint32_t m) {
  static_assert(sizeof(BatchRowTable) == 32 * sizeof(BatchRow) && kStepRows <= 32);
  static_assert(sizeof(Control::wide_cur) == kStepRows * sizeof(uint32_t));
  const bool wide = m > kRows;
  list.group([&] {   // Control's first words, its wide ids, the row table
    list.copy(ctrl_, rows_io_, wide ? offsetof(StepIo, cur_token) : offsetof(StepIo, k));
    if (wide) list.copy(ctrl_->wide_cur, rows_wide_, sizeof(ctrl_->wide_cur));
    list.copy(buffers_.persistent.row_table->ptr(), rows_host_, size_t(m) * sizeof(BatchRow));
  });
  record_target(list, m, false, false);
  if (wide)
    list.copy(rows_wide_ + kStepRows, ctrl_->wide_out, sizeof(ctrl_->wide_out));
  else
    list.copy(rows_io_->out_token, ctrl_->out_token, sizeof(rows_io_->out_token));
}

// Every run's accepted rows (the row table's BROW_ACC word) into its request's convolution histories, the step's count
// and table from commit_image_: the next step's are already in rows_io_ and rows_host_.
void Engine::record_rows_commit(l0::CmdList& list) {
  const auto& p = buffers_.persistent;
  list.group([&] {   // into the row step's Control, the row table
    list.copy(rows_ctrl_, &commit_image_->as<CommitImage>()->io, offsetof(StepIo, k));
    list.copy(p.row_table->ptr(), commit_image_->as<CommitImage>()->rows, kStepRows * sizeof(BatchRow));
  });
  launch_3d(list, (tp_.on() ? std::string(k::kTpGlue) : glue) + "_ROWS", "ink_commit_conv", 128,
            2 * (tp_.kv_n() + D::hidden) / 128, D::visit_count, kStepRows,
            buffers_.scratch.pending_conv->ptr(), p.conv_k.ptr(), p.conv_v.ptr(), p.conv_attn.ptr(), p.conv_mlp.ptr(),
            rows_ctrl_, p.row_table->ptr(), uint32_t(conv_kv_stride_ / f32), uint32_t(conv_h_stride_ / f32));
}

// The DFlash 2 drafter's context of the step's `m` rows - fc and each layer's k || v over every row, each accepted row
// stored into its request's rings at its position (df_ctx_store's SEQS form over the commit's tables, one a kDraftSeqs
// of the requests `of`).
void Engine::record_rows_context(l0::CmdList& list, uint32_t m, std::span<const uint32_t> of) {
  const auto& d = buffers_.draft;
  const auto& f = desc_.draft;
  const bool int4 = weights_.draft_format == loader::DraftFormat::Int4G64;
  const size_t H = f.hidden, fc_slices = int4 ? kd::int4_slices(f.fc_k(D::hidden), f.hidden) : 1;
  auto* fc = at(*d.context_mix);
  auto* fcx = at(*d.context_mix, size_t(kStepRows) * H * f32 * fc_slices);
  auto* kv = at(*d.context_mix, size_t(kStepRows) * H * (f32 * fc_slices + bf16));
  const uint32_t groups = (uint32_t(of.size()) + kDraftSeqs - 1) / kDraftSeqs;
  list.group([&] {
    for (uint32_t g = 0; g < groups; ++g)   // each group's commit table
      list.copy(at(*d.seqs, table_at(g, true)), draft_table_ + table_at(g, true) / sizeof(uint32_t), kSeqsTableBytes);
  });
  const size_t ring = size_t(kDraftRing) * f.kv_n() * bf16;
  const auto seqs = kd::inkling_prep_seqs_variant();
  linear(list, "fc.weight", m, buffers_.scratch.draft_taps->ptr(), fc);
  launch(list, seqs, int4 ? "df_norm_fc" : "df_norm", 256, 1, m, fc, weight("hidden_norm.weight"), int4 ? kv : fc, fcx);
  for (uint32_t l = 0; l < f.layers; ++l) {
    const auto a = "layers." + std::to_string(l) + ".self_attn.";
    linear(list, a + "kv_proj.weight", m, fcx, kv);
    // side by side: each launch reads kv and writes only its own requests' rings (a block past the last request, clamped
    // to it, has no rows in its table)
    list.group([&] {
      for (uint32_t g = 0; g < groups; ++g) {
        const auto ring_of = [&](const l0::Mem& r, uint32_t z) {
          return at(r, of[std::min(size_t(g * kDraftSeqs + z), of.size() - 1)] * draft_ring_stride_ + l * ring);
        };
        launch(list, seqs, "df_ctx_store", f.head_dim, 2 * f.kv_heads, m, at(*d.seqs, table_at(g, true)), kv,
               weight(a + "qk_norm"), d.rope->ptr(), ring_of(*d.draft_ring_k, 0), ring_of(*d.draft_ring_k, 1),
               ring_of(*d.draft_ring_k, 2), ring_of(*d.draft_ring_k, 3), ring_of(*d.draft_ring_v, 0),
               ring_of(*d.draft_ring_v, 1), ring_of(*d.draft_ring_v, 2), ring_of(*d.draft_ring_v, 3));
      }
    });
  }
}

void Engine::lone_rows(uint32_t pos, uint32_t m) {
  if (!lone_rows_attn(m)) return;
  for (uint32_t j = 0; j < m; ++j) {   // as rows_step's run of the selected request
    BatchRow b;
    b.pos = pos + j;
    b.kv_base = cur_ * cap_pages_ * kKvPage;
    b.slot = cur_;
    rows_host_[j] = b;
  }
}

void Engine::context_table(bool none) {
  const auto table = [&](uint32_t g) { return draft_table_ + table_at(g, true) / sizeof(uint32_t); };
  for (uint32_t g = 0; g < seqs_tables(slots()) - kDraftGroups; ++g) {
    std::fill(table(g), table(g) + kSeqsTableBytes / sizeof(uint32_t), 0u);
    std::fill(table(g), table(g) + kDraftSeqsRows, 0xFFFFFFFFu);
  }
  if (none) return;
  // each run's accepted rows into its request's rings (df_prep.cl's table)
  const std::vector<uint32_t> of = context_to().of;
  for (PendingRun& r : rows_runs_) {
    if (!r.done || std::exchange(r.stored, true)) continue;
    const auto i = uint32_t(std::ranges::find(of, r.slot) - of.begin()), g = i / kDraftSeqs, z = i % kDraftSeqs;
    for (uint32_t j = 0; j < r.rows; ++j) table(g)[r.first + j] = z;
    uint32_t* f = table(g) + kDraftSeqsRows + 8 * z;
    f[0] = r.first;
    f[1] = r.accepted;
    f[2] = rows_host_[r.first].pos;
  }
}

Engine::RingsList Engine::set_list(uint32_t g, uint32_t kind, std::span<const uint32_t> slots, uint32_t size) {
  const RequestSets::Place p = sets_->place(kind, slots, size);
  if (p.record) set_lists_[p.at].reset();
  return {g, sets_->of(p.at), &set_lists_[p.at]};
}

Engine::RingsList Engine::context_to() {
  const uint32_t m = rows_io_->n_active;
  if (sets_ && !rows_runs_.empty() && rows_runs_.size() <= kMaxSeqs) {
    std::vector<uint32_t> slots;
    for (const PendingRun& r : rows_runs_) slots.push_back(r.slot);
    return set_list(0, kDraftGroups + m, slots, kMaxSeqs);   // (the kinds below: the draft passes', draft_to)
  }
  RingsList all{0, std::vector<uint32_t>(slots()), &rows_context_[m - 1]};
  std::iota(all.of.begin(), all.of.end(), 0u);
  return all;
}

l0::CmdList& Engine::context_list() {
  const uint32_t m = rows_io_->n_active;
  const RingsList to = context_to();
  std::unique_ptr<l0::CmdList>& list = *to.list;
  if (!list)
    common::round_records("no list for these requests' kept rows", to.of, [&] {
      list = std::make_unique<l0::CmdList>(verify_list(ctx_, m));
      const Recording recording{list};
      record_rows_context(*list, m, to.of);
      list->close();
    });
  return *list;
}

bool Engine::context_left() const {
  for (const PendingRun& r : rows_runs_)
    if (!r.done)
      throw std::logic_error("Inkling: request " + std::to_string(r.slot) +
                             "'s rows of the last row step are neither committed nor reset");
  return draft_table_ && dflash() &&
         std::ranges::any_of(rows_runs_, [](const PendingRun& r) { return r.accepted && !r.stored; });
}

void Engine::stage_commit() {
  if (rows_runs_.empty()) return;
  for (const PendingRun& r : rows_runs_) rows_host_[r.first].pad[0] = r.accepted;   // BROW_ACC (0: dropped)
  if (!rows_commit_) {
    rows_commit_ = std::make_unique<l0::CmdList>(verify_list(ctx_, kStepRows));
    const Recording recording{rows_commit_};
    record_rows_commit(*rows_commit_);
    rows_commit_->close();
  }
  auto* image = commit_image_->as<CommitImage>();
  image->io = *rows_io_;
  std::copy_n(rows_host_, kStepRows, image->rows);
  commit_staged_ = true;
  rows_runs_.clear();
}

void Engine::flush_rows() {
  const common::RoundCommit commit_part;
  if (held_.on_cards()) draft_end();
  std::array<ze_command_list_handle_t, 2> h{};
  uint32_t nh = 0;
  if (context_left()) {
    context_table(false);
    h[nh++] = context_list().handle();
  }
  stage_commit();
  if (std::exchange(commit_staged_, false)) h[nh++] = rows_commit_->handle();
  if (nh == 0) return;
  queue_.execute(nh, h.data());
  queue_.synchronize();
}

// --- the next round's draft behind the running row step (runtime/held_draft.h) --------------------------------------
bool Engine::draft_behind(const std::vector<TapDrafter::DraftRun>& runs) {
  draft_end();
  if (!batched_draft() || runs.empty()) return false;
  held_ = {.at = HeldDraft::At::Asked, .passes = {runs}};
  return true;
}

std::vector<ze_command_list_handle_t> Engine::behind_lists(const std::vector<TapDrafter::DraftRun>& runs,
                                                           std::function_ref<void(l0::CmdList&)> close) {
  std::vector<ze_command_list_handle_t> h{context_list().handle()};
  uint32_t i = 0;
  for (const DraftPass& p : passes_of(std::span<const TapDrafter::DraftRun>(runs)))
    h.push_back(draft_seqs_list(draft_to(p, i++), close).handle());
  return h;
}

void Engine::behind_tables(const std::vector<TapDrafter::DraftRun>& runs, bool none) {
  context_table(none);
  uint32_t i = 0;
  for (const DraftPass& p : passes_of(std::span<const TapDrafter::DraftRun>(runs))) {
    std::vector<DraftRun> pass;
    for (const DraftBlock& b : p.blocks)
      pass.push_back({b.slot, anchors_[b.slot], runs[b.ask].temperature, runs[b.ask].seed});
    if (none) draft_table(draft_to(p, i++), {}, {});
    else draft_table(draft_to(p, i++), pass, p.blocks);
  }
}

void Engine::take_drafts(uint32_t slot) {
  const Control& from = draft_ids_->as<Control>()[slot];
  Control& to = static_cast<Control*>(buffers_.persistent.control.ptr())[slot];
  std::copy(from.cur_token + 1, from.cur_token + kRows, to.cur_token + 1);
}

void Engine::submit_behind() {
  held_.at = HeldDraft::At::None;
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&ctx_});
  std::vector<ze_command_list_handle_t> h = behind_lists(held_.passes[0], [](l0::CmdList& l) { l.close(); });
  h.insert(h.begin(), gate_->list(0));
  if (!held_fence_) held_fence_.emplace(queue_);
  gate_->shut();
  queue_.execute(uint32_t(h.size()), h.data(), &*held_fence_);
  held_.at = HeldDraft::At::Shut;
  closed_ = gate_.get();
}

void Engine::release_draft(bool empty) {
  if (!draft_shut()) throw std::logic_error("Inkling: no draft waits behind the row step");
  closed_ = nullptr;
  if (const std::exception_ptr err =
          held_.release(*gate_, empty, [&](bool none) { behind_tables(held_.passes[0], none); })) {
    draft_end();
    std::rethrow_exception(err);
  }
}

void Engine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(true);
  if (std::exchange(held_.at, HeldDraft::At::None) == HeldDraft::At::Asked) return;
  held_fence_->wait();
  if (held_.empty) return;
  for (const TapDrafter::DraftRun& r : held_.passes[0]) take_drafts(r.slot);
}

void Engine::recommit(uint32_t rows) {
  draft_end();
  const auto r = std::ranges::find(rows_runs_, cur_, &PendingRun::slot);
  if (r == rows_runs_.end() || !r->done || rows == 0 || rows >= r->accepted)
    throw std::logic_error("Inkling recommit: no commit of a row step to shorten to " + std::to_string(rows) + " rows");
  committed_ -= r->accepted - rows;
  r->accepted = rows;
  ctrl_->pos = committed_;
}

void Engine::draft_rows(std::span<const DraftRun> runs) {
  flush_rows();
  for (const std::vector<DraftRun>& pass : draft_passes_of(runs)) {
    queue_.execute(draft_rows_list(pass, [](l0::CmdList& l) { l.close(); }));
    queue_.synchronize();
  }
  for (const DraftRun& r : runs) take_drafts(r.slot);
}

l0::CmdList& Engine::draft_rows_list(std::span<const DraftRun> runs, std::function_ref<void(l0::CmdList&)> close) {
  if (!batched_draft()) throw std::logic_error("Inkling draft_rows: the batched draft is the packed int4 drafter's");
  const std::vector<DraftPass> p = passes_of(runs);
  if (p.size() != 1)
    throw std::invalid_argument("Inkling draft_rows: the requests of one pass (draft_passes_of), not " +
                                std::to_string(runs.size()) + " in " + std::to_string(p.size()) + " passes");
  const RingsList to = draft_to(p[0], 0);
  draft_table(to, runs, p[0].blocks);
  return draft_seqs_list(to, close);
}

Engine::RingsList Engine::draft_to(const DraftPass& p, uint32_t i) {
  if (!sets_) return {p.list, group_of(p.list), &draft_seqs_[p.list]};
  if (i >= kDraftGroups) throw std::invalid_argument("Inkling: a round of more than two draft passes");
  std::vector<uint32_t> slots;
  for (const DraftBlock& b : p.blocks) slots.push_back(b.slot);
  return set_list(i, i, slots, kDraftSeqs);
}

std::vector<std::vector<Engine::DraftRun>> Engine::draft_passes_of(std::span<const DraftRun> runs) const {
  std::vector<std::vector<DraftRun>> v;
  for (const DraftPass& p : passes_of(runs)) {
    std::vector<DraftRun>& pass = v.emplace_back();
    for (const DraftBlock& b : p.blocks) pass.push_back(runs[b.ask]);
  }
  return v;
}

void Engine::draft_table(const RingsList& to, std::span<const DraftRun> runs, std::span<const DraftBlock> at) {
  uint32_t* t = draft_table_ + table_at(to.g, false) / sizeof(uint32_t);
  std::fill(t, t + kSeqsTableBytes / sizeof(uint32_t), 0u);
  std::fill(t, t + kDraftSeqsRows, 0xFFFFFFFFu);
  const uint32_t keep = cur_;
  const KeepSelected restore{*this, keep};
  for (size_t b = 0; b < runs.size(); ++b) {
    const DraftRun& r = runs[b];
    const auto z = uint32_t(std::ranges::find(to.of, r.slot) - to.of.begin());
    if (z >= to.of.size() || t[kDraftSeqsRows + 8 * z + 1] != 0 || r.anchor >= D::vocab)
      throw std::invalid_argument("Inkling draft_rows: each request once, with an id, all of one pass's");
    select(r.slot);
    if (pending_ || !committed_ || committed_ + 1 >= max_len_)   // the block's later rows are the drafter's alone
      throw std::invalid_argument("Inkling draft_rows: request " + std::to_string(r.slot) +
                                  " is outside the committed context or the draft width");
    const uint32_t row0 = at[b].row0;
    for (uint32_t i = 0; i < kRows; ++i) t[row0 + i] = z;
    uint32_t* f = t + kDraftSeqsRows + 8 * z;
    f[0] = row0;
    f[1] = kRows;            // the whole block, as the request's own draft (bitwise it)
    f[2] = committed_;
    f[3] = kRows - 1;
    f[4] = r.anchor;
    std::memcpy(&f[5], &r.temperature, sizeof(float));
    f[6] = uint32_t(r.seed);
    f[7] = uint32_t(r.seed >> 32);
    ctrl_->cur_token[0] = r.anchor;
  }
}

l0::CmdList& Engine::draft_seqs_list(const RingsList& to, std::function_ref<void(l0::CmdList&)> close) {
  std::unique_ptr<l0::CmdList>& list = *to.list;
  if (!list)
    common::round_records("no draft list over these requests", to.of, [&] {
      list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx_));
      const Recording recording{list};
      record_dflash_draft_seqs(*list, to.g, to.of);
      close(*list);
    });
  return *list;
}

// The batched draft: record_dflash_draft's one-card walk over kDraftSeqsRows rows (four blocks of kRows, block z the
// request of[z]'s, its rows at the table's row0) in the SEQS forms - the embedding, the convolutions, the q / k / v prep,
// the attention over each request's rings, the selector walk into each request's Control and readback; the row-wise
// kernels (norms, SiLU, the linears at 32 rows, the 2-bit head at 31, the candidates and their rerank) as they are.
void Engine::record_dflash_draft_seqs(l0::CmdList& list, uint32_t g, std::span<const uint32_t> of) {
  const auto& d = buffers_.draft;
  const auto& f = desc_.draft;
  constexpr uint32_t m = kDraftSeqsRows;
  const uint32_t H = f.hidden, groups = (H + 255) / 256;
  const auto s = df2_scratch(d, f, true, m);
  auto* seqs = at(*d.seqs, table_at(g, false));
  list.copy(seqs, draft_table_ + table_at(g, false) / sizeof(uint32_t), kSeqsTableBytes);
  const auto prep = kd::inkling_prep_seqs_variant();
  const size_t ring = size_t(kDraftRing) * f.kv_n() * bf16;
  const float scale = 1.f / std::sqrt(float(f.head_dim));
  const auto n = uint32_t(of.size());   // the blocks past them are bound to the last request and have no rows
  const auto ring_of = [&](const l0::Mem& r, uint32_t z, uint32_t l) {
    return at(r, of[std::min(z, n - 1)] * draft_ring_stride_ + l * ring);
  };
  auto* ctl = static_cast<std::byte*>(d.draft_control->ptr());
  const size_t ctl_bytes = d.draft_control->size() / slots();
  const auto ctrl_of = [&](uint32_t z) { return draft_ids_->as<Control>() + of[std::min(z, n - 1)]; };
  const auto out_of = [&](uint32_t z) { return ctl + of[std::min(z, n - 1)] * ctl_bytes + sizeof(dflash::DFlashCtl); };
  kd::Shape w = kd::kQwen38;   // the attention's SEQS binaries: Qwen3.8's drafter's heads, at 32 rows
  w.M = m;
  profile_stage_ = "draft embed";
  launch(list, draft_glue + "_SEQS", "ink_draft_embed", 256, m, 1, seqs, weight(root + "embed.weight"),
         weight(root + "embed_norm.weight"), weight("df2.mask_embed"), s.resid, desc_.eps);
  for (uint32_t l = 0; l < f.layers; ++l) {
    const auto layer = "layers." + std::to_string(l) + ".";
    const auto a = layer + "self_attn.";
    const auto* attn_base = weight(layer + "attention_conv.base_kernel");
    const auto* mlp_base = weight(layer + "mlp_conv.base_kernel");
    profile_stage_ = "draft attention";
    launch(list, prep, "df_norm", 256, 1, m, s.resid, weight(layer + "input_layernorm.weight"), s.h, s.x);
    linear(list, layer + "attention_conv.kernel_projection.weight", m, s.x, s.co);
    launch(list, prep, "df_conv_prep", 256, groups, m, seqs, s.h, s.co, attn_base, s.xa);
    linear(list, a + "qkv_proj.weight", m, s.xa, s.gout);
    launch(list, prep, "df_qkv_prep", f.head_dim, f.q_heads + 2 * f.kv_heads, m, seqs, s.gout, weight(a + "qk_norm"),
           d.rope->ptr(), s.q, s.kb, s.vb);
    launch_3d(list, kd::attn_seqs_part_variant(w), "df_attn_part", 16 * (f.q_heads / f.kv_heads), f.kv_heads,
              kDraftRing / kd::kAttnPb, n, seqs, s.q, ring_of(*d.draft_ring_k, 0, l), ring_of(*d.draft_ring_k, 1, l),
              ring_of(*d.draft_ring_k, 2, l), ring_of(*d.draft_ring_k, 3, l), ring_of(*d.draft_ring_v, 0, l),
              ring_of(*d.draft_ring_v, 1, l), ring_of(*d.draft_ring_v, 2, l), ring_of(*d.draft_ring_v, 3, l), scale,
              d.draft_parts->ptr());
    launch(list, kd::attn_seqs_reduce_variant(w), "df_attn_reduce", f.head_dim, f.q_heads, m, seqs,
           d.draft_parts->ptr(), s.q, s.kb, s.vb, scale, s.xa);
    linear(list, a + "o_proj.weight", m, s.xa, s.gout);
    launch(list, prep, "df_conv_add", 256, groups, m, seqs, s.gout, s.co, attn_base, s.resid);
    profile_stage_ = "draft mlp";
    launch(list, prep, "df_norm", 256, 1, m, s.resid, weight(layer + "post_attention_layernorm.weight"), s.h, s.x);
    linear(list, layer + "mlp_conv.kernel_projection.weight", m, s.x, s.co);
    launch(list, prep, "df_conv_prep", 256, groups, m, seqs, s.h, s.co, mlp_base, s.xa);
    linear(list, layer + "mlp.gate_up_proj.weight", m, s.xa, s.gout);
    launch(list, prep, "df_silu_mul", 256, (f.inter + 255) / 256, m, s.gout, s.xa);
    linear(list, layer + "mlp.down_proj.weight", m, s.xa, s.gout);
    launch(list, prep, "df_conv_add", 256, groups, m, seqs, s.gout, s.co, mlp_base, s.resid);
  }
  profile_stage_ = "draft head";
  launch(list, prep, "df_norm", 256, 1, m, s.resid, weight("norm.weight"), s.h, s.x);
  // rows 1..31 through the 2-bit head (every block's draft rows among them), their top 16 reranked
  auto* rows = static_cast<std::byte*>(s.x) + H * bf16;
  if (tp_.on()) {
    // tp: record_dflash_draft's split head at the 31 rows - the card's half of the 2-bit tiles, its candidates and
    // their rerank, every row's top 16 of the half into one all-reduce row ([rank][31][16] value, id), merged on both
    const auto& t2 = *kernels::small_m_tuning(D::hidden, k::kTpHeadHalf, 1, 3);
    auto* half2 = at(*buffers_.weights.candidate_head, kCandidateHeadBytes / D::head_rows * tp_.rank * k::kTpHeadHalf);
    auto* cpart = at(*buffers_.scratch.head_candidates);
    auto* ids = at(*buffers_.scratch.head_candidates, kCandidateParts / kRows * m);
    launch(list, kernels::gemm_sm_variant(m - 1, t2), "gemm_sm", kernels::gemm_sm_wg_size(t2),
           k::kTpHeadHalf / kernels::gemm_sm_cols(t2), kernels::gemm_sm_grid_y(t2), half2,
           head_scales(list, m - 1, t2, half2, rows, cpart), rows,
           d.draft_logits->ptr());
    const std::string cands = kd::inkling_tp_candidate_variant(tp_.rank);
    launch(list, cands, "df_candidate_select1", 256, (k::kTpHeadHalf + kCandidateChunk - 1) / kCandidateChunk, m - 1,
           d.draft_logits->ptr(), cpart);
    launch(list, cands, "df_candidate_select2", 256, m - 1, 1, cpart, ids);
    const auto [w, sc] = head_half(root + "unembed.weight");
    const std::string rr = kd::inkling_tp_rerank_variant(tp_.rank);   // the scores into the spent parts
    launch(list, rr, "df_rerank", kd::kRerankCands * 16, kCandidates / kd::kRerankCands, m - 1, w, sc, rows, ids,
           cpart);
    launch(list, rr, "df_rerank_top", kCandidates, m - 1, 1, ids, cpart, 1.f, 0.f, s.cand, s.unary);
    const std::string recurrent = k::tp_draft_recurrent_seqs(tp_.rank);
    auto* part = buffers_.tp.tp_part->ptr();
    launch(list, recurrent, "ink_df_topk_tp", 256, D::hidden / 256, 1, s.cand, s.unary, part);
    record_all_reduce(list, 1, part, s.tpart);
    launch(list, recurrent, "ink_df_topk_merge", m, 1, 1, s.tpart, f.out_mult, s.cand, s.unary);
    profile_stage_ = "draft selector";
    linear(list, "candidate_selector.hidden_projection.weight", m, s.x, s.hid);
    launch(list, kd::inkling_select_seqs_variant(), "df_select", 256, n, 1, seqs, ctrl_of(0), ctrl_of(1), ctrl_of(2),
           ctrl_of(3), s.cand, s.unary, s.hid, weight("candidate_selector.predecessor_codebook"),
           weight("candidate_selector.successor_codebook"), out_of(0), out_of(1), out_of(2), out_of(3));
    profile_stage_.clear();
    return;
  }
  const auto& t2 = *kernels::small_m_tuning(D::hidden, D::head_rows, 1, 3);
  const auto& head = weights_.weights.at(root + "unembed.weight");
  const auto& head_arena = buffers_.weights.arena(head.arena);
  auto* part = at(*buffers_.scratch.head_candidates);
  auto* ids = at(*buffers_.scratch.head_candidates, kCandidateParts / kRows * m);
  launch(list, kernels::gemm_sm_variant(m - 1, t2), "gemm_sm", kernels::gemm_sm_wg_size(t2),
         D::head_rows / kernels::gemm_sm_cols(t2), kernels::gemm_sm_grid_y(t2), buffers_.weights.candidate_head->ptr(),
         head_scales(list, m - 1, t2, buffers_.weights.candidate_head->ptr(), rows, part), rows, d.draft_logits->ptr());
  launch(list, std::string(k::kHeadCandidates), "df_candidate_select1", 256, uint32_t(kCandidateChunks), m - 1,
         d.draft_logits->ptr(), part);
  launch(list, std::string(k::kHeadCandidates), "df_candidate_select2", 256, m - 1, 1, part, ids);
  const std::string rr = kd::inkling_rerank_variant();   // the scores into the spent parts
  launch(list, rr, "df_rerank", kd::kRerankCands * 16, kCandidates / kd::kRerankCands, m - 1,
         at(head_arena, head.offset), at(head_arena, head.scales), rows, ids, part);
  launch(list, rr, "df_rerank_top", kCandidates, m - 1, 1, ids, part, f.out_mult, 0.f, s.cand, s.unary);
  profile_stage_ = "draft selector";
  linear(list, "candidate_selector.hidden_projection.weight", m, s.x, s.hid);
  launch(list, kd::inkling_select_seqs_variant(), "df_select", 256, n, 1, seqs, ctrl_of(0), ctrl_of(1), ctrl_of(2),
         ctrl_of(3), s.cand, s.unary, s.hid, weight("candidate_selector.predecessor_codebook"),
         weight("candidate_selector.successor_codebook"), out_of(0), out_of(1), out_of(2), out_of(3));
  profile_stage_.clear();
}

}  // namespace runtime::inkling2
