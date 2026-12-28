#include "runtime/inkling2/inkling2_engine.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <print>
#include <utility>

#include "kernels/dflash_kernels.h"
#include "kernels/inkling2_kernels.h"
#include "kernels/kolibri_kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "runtime/inkling2/inkling2_media.h"
#include "runtime/prefill/fp32_operands.h"
#include "runtime/prefill_chunks.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;
namespace k = kernels::inkling2;
constexpr size_t f32 = sizeof(float), bf16 = sizeof(uint16_t);
const std::string root(model::kInkling2Prefix);
const std::string df2_wide = kernels::dflash::proj_wide_variant(kernels::dflash::kInkling);

void* at(const l0::Mem& mem, size_t offset = 0) { return static_cast<std::byte*>(mem.ptr()) + offset; }
}  // namespace

void Engine::report_profile(const std::string& what, double wall) {
  std::map<std::string, std::pair<uint32_t, double>> each;
  std::map<std::string, double> idle;   // the card's idle time ahead of each kernel (under tp: waiting for a crossing)
  double busy = 0, end = 0;
  for (size_t i = 0; i < profile_events_.size(); ++i) {
    const double ms = profile_events_[i].duration_us() / 1000;
    const double done = profile_events_[i].elapsed_us(profile_events_.front()) / 1000;
    idle[profile_names_[i]] += std::max(0.0, done - ms - end);
    end = std::max(end, done);
    auto& [launches, total] = each[profile_names_[i]];
    ++launches;
    total += ms;
    busy += ms;
  }
  const double span = profile_events_.back().elapsed_us(profile_events_.front()) / 1000;
  std::print(stderr, "Inkling {}, {} launches, {:.2f} ms wall, {:.2f} ms device span, {:.2f} ms inside kernels\n",
             what, profile_events_.size(), wall, span, busy);
  std::vector<std::pair<std::string, std::pair<uint32_t, double>>> rows(each.begin(), each.end());
  std::ranges::sort(rows, [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
  for (const auto& [name, value] : rows)
    std::print(stderr, "  {:9.3f} ms {:6} launches {:9.3f} ms idle before  {}\n", value.second, value.first, idle[name], name);
  profile_events_.clear();
  profile_names_.clear();
  profile_pool_.reset();
}

uint32_t Engine::prefill(std::span<const uint32_t> ids, uint32_t cap, bool head, uint32_t reach) {
  auto* staging = static_cast<uint32_t*>(buffers_.prefill.ids->ptr());
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  contract_assert(std::ranges::all_of(ids, [](uint32_t id) { return id < D::vocab; }));
  std::copy(ids.begin(), ids.end(), staging);
  begin_media_stage(media_rows(media_.get(), committed_, committed_ + uint32_t(ids.size()), D::hidden));

  const auto first = kernels_.size();
  const uint32_t end = committed_ + uint32_t(ids.size());
  if (pool_) {
    flush_rows();
    need_pages(end, "prefill");
  }
  ctrl_->pos = end - 1;
  ctrl_->n_active = 1;
  const char* profile = std::getenv("B70_PREFILL_PROFILE");
  if (profile && std::strcmp(profile, "2") == 0) {
    constexpr uint32_t events = 1u << 18;
    profile_pool_ = std::make_unique<l0::EventPool>(ctx_, events);
    profile_events_.reserve(events);
  }
  const auto start = std::chrono::steady_clock::now();
  const uint32_t base = committed_;
  written_ = std::max(written_, end);
  prefill_end_ = std::max(end, reach);
  empty_rings(base, prefill_end_);
  // With the prefix cache's hook every chunk ends at a snapshot point or the prompt's end (runtime::prefill_chunk_rows,
  // the wide stride: a 4096-row chunk over 2048-position blocks), and the chunks up to a mid-prompt block end run
  // before the hook stores them.
  std::vector<PrefillChunk> chunks;
  if (block_hook_) {
    for (uint32_t pos = base; pos < end;) {
      const uint32_t rows = prefill_chunk_rows(pos, end - pos, cap, true, kBlock, /*wide_stride=*/true,
                                               /*tail=*/0, /*grid=*/true);
      chunks.push_back({pos, rows, desc_.visits});
      pos += rows;
    }
  } else {
    chunks = prefill_chunks(desc_, base, uint32_t(ids.size()), cap, prefill_rows_);
  }
  {
    auto list = l0::CmdList::immediate_async(ctx_);
    const auto store = [&](uint32_t at, bool image) {
      committed_ = at;   // what the hook stores; a hook that throws leaves the chunks written
      overlap_kv_ = true;
      shadow_ = image;
      try {
        block_hook_(at, at % kBlock == 0);
      } catch (...) {
        overlap_kv_ = shadow_ = false;
        list.host_synchronize();
        if (kv_store_) kv_store_->host_synchronize();
        throw;
      }
      overlap_kv_ = shadow_ = false;
    };
    // A store-only hook (set_block_hook's): a mid-prompt snapshot point's state (a block end or the grid point) goes
    // into the shadow image at its chunk's end, and the hook runs once the next chunk is recorded - the device keeps
    // prefilling while the host stores it.
    uint32_t hooked = 0;   // the snapshot point whose hook waits for the next chunk (0: none)
    for (const auto& chunk : chunks) {
      const uint32_t chunk_end = chunk.position + chunk.rows;
      record_prefill_chunk(list, chunk, staging + (chunk.position - base), head && chunk_end == end);
      if (hooked) {
        shadowed_->host_wait(UINT64_MAX);
        store(std::exchange(hooked, 0u), true);
      }
      if (block_hook_ && chunk_end < end && prefill_hook_point(chunk_end, end, kBlock)) {
        if (store_only_hook_) {
          if (!shadowed_) shadowed_ = std::make_unique<l0::SyncEvent>(ctx_, std::vector<const l0::Context*>{&ctx_});
          shadowed_->host_reset();
          record_state_shadow(list, chunk_end);
          list.barrier_signal(shadowed_->handle());
          hooked = chunk_end;
        } else {
          list.host_synchronize();
          store(chunk_end, false);
        }
      }
    }
    list.host_synchronize();
    if (kv_store_) kv_store_->host_synchronize();   // the mid-prompt KV stores, beside the chunks after them
  }
  if (profile_pool_)
    report_profile("prompt profile: " + std::to_string(ids.size()) + " ids",
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  while (kernels_.size() > first) kernels_.pop_back();
  committed_ = ctrl_->pos = end;
  prefill_logits_ = head;
  if (!head) return 0;
  if (block_hook_) block_hook_(end, end % kBlock == 0);   // the prompt's end: its first id chosen
  return ctrl_->out_token[0];
}

void Engine::prefill_runs(std::span<const PrefillRunIn> runs) {
  auto bad = [](const std::string& what) { throw std::runtime_error("inkling2::Engine::prefill_runs: " + what); };
  std::vector<CallRun> in;
  for (const PrefillRunIn& r : runs) {
    if (r.slot < slots()) select(r.slot);
    in.push_back({r.slot, committed_, r.n, 0});
  }
  if (const std::string why = call_error(in, call_rules(slots(), prefill_rows_), max_len_); !why.empty()) bad(why);
  if (pass_heads_.size() != slots()) pass_heads_.assign(slots(), PassHead{});
  if (runs.size() == 1) {   // one request: prefill() of its ids (its head in the walk)
    const PrefillRunIn& r = runs[0];
    select(r.slot);
    const uint32_t first = prefill({r.ids, r.n}, prefill_rows_, r.last, r.reach);
    pass_heads_[r.slot] = r.last ? PassHead{committed_, UINT32_MAX, first, true} : PassHead{};
    return;
  }
  if (tp_.on() || !pool_) bad("several requests' prompts in one pass: one card's pool");
  if (buffers_.weights.draft && !dflash()) bad("several requests' prompts beside the DSpark drafter");
  auto* staging = static_cast<uint32_t*>(buffers_.prefill.ids->ptr());
  std::vector<PassRun> pass;
  uint32_t rows = 0;
  // every run checked before any takes pages, so a refused call holds none
  for (size_t k = 0; k < runs.size(); ++k) {
    const PrefillRunIn& r = runs[k];
    select(r.slot);
    if (pending_ != 0) bad("request " + std::to_string(r.slot) + "'s last step is not committed");
  }
  rows = 0;
  for (const PrefillRunIn& r : runs) {
    select(r.slot);
    // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
    contract_assert(std::all_of(r.ids, r.ids + r.n, [](uint32_t id) { return id < D::vocab; }));
    flush_rows();
    const uint32_t end = committed_ + r.n;
    need_pages(end, "prefill");
    written_ = std::max(written_, end);
    empty_rings(committed_, std::max(end, r.reach));
    pass.push_back({rows, r.n, committed_, std::max(end, r.reach), view_, media_.get()});
    std::copy(r.ids, r.ids + r.n, staging + rows);
    rows += r.n;
  }
  const auto first = kernels_.size();
  uint64_t image_rows = 0;
  for (const PassRun& r : pass) image_rows += media_rows(r.media, r.position, r.position + r.rows, D::hidden);
  begin_media_stage(image_rows);
  {
    auto list = l0::CmdList::immediate_async(ctx_);
    PrefillWalk w = prefill_walk(PrefillChunk{pass[0].position, rows, desc_.visits}, staging, false, buffers_.prefill);
    w.runs = pass;
    while (!w.done) {
      const auto crossing = record_prefill_part(list, w);
      contract_assert(!crossing);
    }
    list.host_synchronize();
  }
  while (kernels_.size() > first) kernels_.pop_back();
  for (size_t k = 0; k < runs.size(); ++k) {
    select(runs[k].slot);
    const uint32_t end = pass[k].position + pass[k].rows;   // behind the rows read; PassRun::end can lie past them
    committed_ = ctrl_->pos = end;
    prefill_logits_ = false;
    pass_heads_[runs[k].slot] =
        runs[k].last ? PassHead{end, pass[k].row0 + pass[k].rows - 1, 0, false} : PassHead{};
  }
}

uint32_t Engine::prefill_head(uint32_t slot) {
  PassHead h = pass_heads_.at(slot);
  pass_heads_[slot] = PassHead{};
  select(slot);
  if (h.walked) return h.first;
  if (h.row == UINT32_MAX)
    throw std::logic_error("inkling2::Engine::prefill_head: slot " + std::to_string(slot) +
                           " has no ending run from the last prefill_runs");
  head_from_row(buffers_.prefill, h.row, h.end);
  committed_ = ctrl_->pos = h.end;
  prefill_logits_ = true;
  return ctrl_->out_token[0];
}

void Engine::head_from_row(const PrefillBuffers& s, uint32_t row, uint32_t end) {
  // prefill()'s head over a pass's normed row: the unembedding, the argmax into the selected request's Control.
  ctrl_->pos = end - 1;
  ctrl_->n_active = 1;
  const auto first = kernels_.size();
  {
    auto list = l0::CmdList::immediate_async(ctx_);
    const auto& decode = buffers_.scratch;
    linear(list, root + "unembed.weight", 1, at(*s.inputs, size_t(row) * D::hidden * bf16), decode.logits->ptr());
    const auto argmax = k::argmax(1);
    launch(list, argmax, "argmax_stage1", 256, (D::head_rows + 1023) / 1024, 1, decode.logits->ptr(),
           decode.argmax_parts->ptr());
    launch(list, argmax, "argmax_stage2", 256, 1, 1, ctrl_, decode.argmax_parts->ptr());
    list.host_synchronize();
  }
  while (kernels_.size() > first) kernels_.pop_back();
}

void Engine::read_prefill_logits(std::span<float> out) { copy_logits(0, out); }

void Engine::prefill_linear(l0::CmdList& list, const std::string& name, uint32_t rows, const void* input, void* output) {
  const auto& w = weights_.weights.at(name);
  const auto& mem = buffers_.weights.arena(w.arena);
  const auto* weights = at(mem, w.offset);
  const auto& s = *pf_;
  const auto stage = profile_stage_;
  if (profile_pool_) {
    const auto layers = name.find("layers.");
    const auto cut = layers == std::string::npos ? 0 : name.find('.', layers + 7) + 1;
    profile_stage_ = "linear " + name.substr(cut);
  }
  if (const auto it = int8_linears_.find(name); it != int8_linears_.end()) {
    // The int8 pass: the input rotated and quantised once (rows reused by the linears that share it), then
    // pf_gemm_i8 against the rotated int8 copy; rows past `rows` and columns past N read as zeros and are not stored.
    const auto [offset, K, N, columns] = it->second;
    const void* xq = s.int8_rows->ptr();
    const void* xs = s.int8_scales->ptr();
    if (const auto g = std::ranges::find(glue_q_, input, &GlueRows::input); g != glue_q_.end()) {
      xq = g->xq;   // the glue's own int8 rows of this stream (ink_mix / ink_ctrl)
      xs = g->xs;
    } else if (quantized_ != input) {
      // ink_wo: the flash's gated output as fp32 rows (int8_f32), the `_F32` quantiser
      const bool f32_rows = s.int8_f32 && input == s.int8_f32->ptr();
      launch(list, "ink_int8_K" + std::to_string(K) + (f32_rows ? "_F32" : ""), "ink_quant_rot", 16 * K / 256, rows,
             1, input, s.int8_rows->ptr(), s.int8_scales->ptr());
      quantized_ = input;
      glue_q_ = {};
    }
    auto* rotated = static_cast<std::byte*>(buffers_.weights.prompt_int8->ptr()) + offset;
    // the work-group's rows; its 16-lane sub-groups wgm / 32 along m by 4 along n
    const uint32_t wgm = kernels::pf_gemm_i8_wg_m(K, N, (rows + 255) / 256 * 256);
    const std::string gemm = kernels::pf_gemm_i8_variant(false);
    launch(list, wgm == 128 ? kernels::pf_gemm_i8_m128_variant(gemm) : gemm, "pf_gemm_i8", wgm / 32 * 4 * 16,
           (rows + wgm - 1) / wgm, columns / kernels::kPfGemmI8WgN, xq, xs, rotated,
           rotated + size_t(K) * columns, output, rows, K, N, K / 2, columns, N);
    profile_stage_ = stage;
    return;
  }
  auto* slab = s.linear_slab->ptr();
  const std::string unpack = "pf_ink_slab";
  // The shared GEMMs address complete row tiles. Keep the padding separate
  // from the other live matrices packed immediately after each input/output.
  const bool large = rows > 1024 && w.N % 256 == 0;
  const bool int4 = w.arena == loader::Inkling2WeightLayout::kDraft &&
                    weights_.draft_format == loader::DraftFormat::Int4G64;
  const uint32_t tile = large ? 256 : 16;
  const uint32_t whole = rows / tile * tile, tail = rows - whole;
  auto* padded_input = static_cast<std::byte*>(s.linear_tail_input->ptr());
  auto* padded_output = s.linear_tail_output->ptr();
  if (tail) {
    const size_t input_row = w.K * bf16;
    list.copy(padded_input, static_cast<const std::byte*>(input) + whole * input_row, tail * input_row);
    list.fill(padded_input + tail * input_row, 0, (tile - tail) * input_row);
  }
  // The packed path fits two full-precision weight parts and two output planes in the same slab.
  static_assert(2 * (4 * D::hidden * bf16 + kPrefillRows * f32) * kDraftInt4Slab <=
                4 * D::hidden * bf16 * kPrefillSlab);
  const size_t bytes_per_col = 2 * (size_t(w.K) * bf16 + size_t(rows) * f32);
  // a linear's whole N in one slab where the slab holds it (one unpack and one GEMM, not one a 1,024 columns) and,
  // with a tail, the tail's padded output holds a tile of its rows (256 x 1,024 fp32: past it a 3,924-row chunk's
  // 84-row tail wrote past the buffer, DEVICE_LOST on a 12,116-id prompt under tp). Between kWholeSmallRows and 1,024
  // rows pf_gemm_small is slower over a whole N than over 1,024 columns a launch: a pass of 1,024 rows 30k deep takes
  // 307 ms with the whole N and 281 without, of 256 rows 170 and 163, of 59 rows 131 and 135. On tp only on large
  // chunks: its half-width linears lost with it at 256 / 1,000 ids (2.4-2.7 %) and won at 4,096 (1.5 %).
  constexpr uint32_t kWholeSmallRows = 128;
  const bool whole_n = (large || (!tp_.on() && rows <= kWholeSmallRows)) &&
                       s.linear_slab->size() >= size_t(w.K) * w.N * bf16 &&
                       (!tail || size_t(tile) * w.N * f32 <= s.linear_tail_output->size());
  const uint32_t slab_width = int4 ? std::min<size_t>(kPrefillSlab, s.linear_slab->size() / bytes_per_col /
                                                                     kDraftInt4Slab * kDraftInt4Slab)
                              : whole_n ? w.N
                                        : kPrefillSlab;
  for (uint32_t n0 = 0; n0 < w.N; n0 += slab_width) {
    const uint32_t width = std::min(slab_width, w.N - n0);
    auto* dest = static_cast<float*>(output) + n0;
    const auto project = [&](const void* a, const void* b, void* c, uint32_t height, uint32_t pitch) {
      if (large && w.scales) {   // the channel scales in the epilogue
        launch(list, "pf_gemm_T0_CS", "pf_gemm", 512, height / tile, width / 256, a, b, c, height, w.K, width,
               w.K, width, pitch, uint64_t(0), uint64_t(0), uint64_t(0),
               static_cast<const float*>(at(mem, w.scales)) + n0);
      } else if (large) {
        launch(list, kernels::pf_gemm_variant(false), "pf_gemm", 512, height / tile, width / 256,
               a, b, c, height, w.K, width, w.K, width, pitch, uint64_t(0), uint64_t(0), uint64_t(0));
      } else if (w.scales) {   // the channel scales in the epilogue
        const uint32_t sn = width % 128 == 0 ? 4 : 2;
        const auto gemm = kernels::pf_gemm_small_variant(2, 2, sn, false) + (sn == 2 ? "_INK_CS" : "_CS");
        launch(list, gemm, "pf_gemm_small", 16 * sn, width / (32 * sn), height / tile,
               a, b, c, height, w.K, width, w.K, width, pitch, static_cast<const float*>(at(mem, w.scales)) + n0);
      } else {
        const uint32_t sn = width % 128 == 0 ? 4 : 2;
        const auto gemm = kernels::pf_gemm_small_variant(2, 2, sn, false) + (sn == 2 ? "_INK" : "");
        launch(list, gemm, "pf_gemm_small", 16 * sn, width / (32 * sn), height / tile,
               a, b, c, height, w.K, width, w.K, width, pitch);
      }
    };
    const auto run = [&](const void* b, float* c, uint32_t pitch, uint32_t full_rows) {
      if (full_rows) project(input, b, c, full_rows, pitch);
      if (tail) {
        project(padded_input, b, padded_output, tile, width);
        launch(list, unpack, "pf_ink_tail", 64, width / 64, tail,
               padded_output, c + size_t(whole) * pitch, width, pitch);
      }
    };
    if (int4) {
      // Preserve the full int4 dequantized value with the shared wide projection's hi and lo slabs.
      auto* hi = static_cast<uint16_t*>(slab);
      auto* lo = hi + size_t(w.K) * width;
      auto* partials = reinterpret_cast<float*>(lo + size_t(w.K) * width);
      const uint64_t plane = uint64_t(rows) * width;
      launch(list, df2_wide, "df_w_slab_q4", 256, width / 256, w.K / 64, weights, hi, n0, w.K, width);
      if (large && whole) {
        launch_3d(list, kernels::pf_gemm_variant(false), "pf_gemm", 512, whole / tile, width / 256, 2,
                  input, hi, partials, whole, w.K, width, w.K, width, width, uint64_t(0), uint64_t(w.K) * width, plane);
      }
      run(hi, partials, width, large ? 0 : whole);
      run(lo, partials + plane, width, large ? 0 : whole);
      launch(list, df2_wide, "df_w_add", 256, width / 256, rows, partials, dest, width, w.N, plane);
    } else {
      launch(list, unpack, "pf_ink_slab", 64, width / 64, w.K / 8, weights, slab, w.K, n0, width,
             uint32_t(w.scales != 0));
      run(slab, dest, w.N, whole);
    }
  }
  profile_stage_ = stage;
}

void Engine::empty_rings(uint32_t base, uint32_t to) {
  const auto& d = buffers_.draft;
  if (!buffers_.weights.draft || !dflash() || to <= kDraftRing || to - kDraftRing <= base) return;
  auto list = l0::CmdList::immediate(ctx_);
  for (const l0::Mem* m : {d.draft_ring_k.get(), d.draft_ring_v.get()})
    list.fill(at(*m, view_.draft_ring), 0, m->size() / slots());
}

void Engine::record_dflash_prompt_context(l0::CmdList& list, const PrefillChunk& chunk, const PrefillBuffers& s,
                                          uint32_t row0) {
  const auto& d = buffers_.draft;
  const auto& f = desc_.draft;
  const uint32_t first = prefill_end_ > kDraftRing ? std::max(chunk.position, prefill_end_ - kDraftRing) : chunk.position;
  if (first >= chunk.position + chunk.rows) return;   // the chunk ends before the rings' reach
  const uint32_t r0 = first - chunk.position, n = chunk.rows - r0;
  const size_t H = f.hidden, m = chunk.rows;
  auto* fc = at(*s.draft_projection);
  auto* fcx = at(*s.draft_projection, m * H * f32);
  auto* kv = at(*s.draft_projection, m * H * (f32 + bf16));
  const size_t ring = size_t(kDraftRing) * f.kv_n() * bf16;
  const auto* taps = static_cast<const std::byte*>(s.draft_taps->ptr()) + size_t(row0 + r0) * 4 * D::hidden * bf16;
  const size_t own = view_.draft_ring;   // the selected request's rings
  prefill_linear(list, "fc.weight", n, taps, fc);
  launch(list, df2_wide, "df_w_norm", 256, 1, n, fc, nullptr, weight("hidden_norm.weight"), fcx, 0u);
  for (uint32_t l = 0; l < f.layers; ++l) {
    const auto a = "layers." + std::to_string(l) + ".self_attn.";
    prefill_linear(list, a + "kv_proj.weight", n, fcx, kv);
    launch(list, df2_wide, "df_w_ctx_store", f.head_dim, 2 * f.kv_heads, n, kv, nullptr,
           static_cast<const std::byte*>(weight(a + "qk_norm")) + f.head_dim * f32, d.rope->ptr(),
           at(*d.draft_ring_k, own + l * ring), at(*d.draft_ring_v, own + l * ring), first, 0u);
  }
}

void Engine::begin_media_stage(uint64_t rows) {
  media_staged_ = 0;
  if (rows * D::hidden * f32 > (media_stage_ ? media_stage_->size() : 0))
    media_stage_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, rows * D::hidden * f32);
}

void Engine::inject_media(l0::CmdList& list, void* x, const PassRun& run) {
  if (!run.media) return;
  constexpr size_t H = D::hidden;
  for (const PromptMedia::Rows& r : run.media->rows) {
    const uint32_t a = std::max(r.at, run.position);
    const uint32_t b = std::min<uint32_t>(r.at + r.bf16.size() / H, run.position + run.rows);
    if (a >= b) continue;
    contract_assert((media_staged_ + (b - a)) * H * f32 <= media_stage_->size());
    // bf16 to fp32 is a shift: the rows reach x exactly as the tower made them
    auto* to = media_stage_->as<uint32_t>() + media_staged_ * H;
    const uint16_t* from = r.bf16.data() + size_t(a - r.at) * H;
    for (size_t i = 0; i < size_t(b - a) * H; ++i) to[i] = uint32_t(from[i]) << 16;
    list.copy(static_cast<std::byte*>(x) + size_t(run.row0 + a - run.position) * H * f32, to,
              size_t(b - a) * H * f32);
    media_staged_ += b - a;
  }
}

void Engine::record_prefill_chunk(l0::CmdList& list, const PrefillChunk& chunk, const uint32_t* ids, bool head) {
  auto walk = prefill_walk(chunk, ids, head, buffers_.prefill);
  while (!walk.done) {
    const auto crossing = record_prefill_part(list, walk);
    contract_assert(!crossing);   // only tp's walk crosses
  }
}

Engine::PrefillWalk Engine::prefill_walk(const PrefillChunk& chunk, const uint32_t* ids, bool head, PrefillBuffers& s) {
  const size_t hidden = size_t(chunk.rows) * D::hidden * f32;
  PrefillWalk w{chunk, ids, head, &s, {}};
  w.current = at(*s.residual);
  w.next = at(*s.residual, hidden);
  w.midpoint = at(*s.residual, 3 * hidden);
  w.prev_midpoint = at(*s.residual, 5 * hidden);
  return w;
}

std::optional<Engine::Crossing> Engine::record_prefill_part(l0::CmdList& list, PrefillWalk& w) {
  pf_ = w.s;
  quantized_ = w.quantized;
  glue_q_ = w.glue_q;
  struct Keep {   // the walk's int8 input, kept for its next part
    PrefillWalk& w;
    const void*& quantized;
    std::array<GlueRows, 3>& glue_q;
    ~Keep() {
      w.quantized = quantized;
      w.glue_q = glue_q;
    }
  } keep{w, quantized_, glue_q_};
  const auto& s = *w.s;
  const auto& p = buffers_.persistent;
  const auto& chunk = w.chunk;
  const uint32_t m = chunk.rows;
  const size_t hidden = size_t(m) * D::hidden * f32, arow = size_t(m) * D::hidden * bf16;
  const size_t qn = size_t(m) * tp_.q_n() * f32, rn = size_t(m) * tp_.rel_n() * f32;
  const size_t kv = size_t(m) * tp_.kv_n() * f32;
  // tp: this card's first head of each kind (its per-head weights' offsets into the whole tensors)
  const size_t q0 = size_t(tp_.rank) * tp_.q_heads(), kv0 = size_t(tp_.rank) * tp_.kv_heads();
  // The glue's messages, controller mixes and expert rows are bf16 (each sum rounded once at its store).
  const std::string glue(tp_.on() ? k::kTpPrefillGlue : k::kPrefillGlue);
  const size_t message = size_t(m) * D::hidden * bf16;
  const auto residual = [&](uint32_t slot) { return at(*s.residual, slot * hidden); };
  const auto bank = [&](uint32_t slot) { return at(*s.block_bank, slot * hidden); };
  const auto activ = [&](uint32_t slot) { return at(*s.inputs, slot * arow); };
  // The int8 prompt pass's operands from fp32 (runtime/prefill/fp32_operands.h): the glue's norms and controller
  // rotate and quantise their rows themselves (the `_Q` builds; `_Q64` a 64-k group's scale, the experts' rows), the
  // flash stores its gated output as fp32 for wo's quantiser.
  const bool mix_q = int8_pass_ && fp32_op(prefill::kInkMix, tp_);
  const bool ctrl_q = int8_pass_ && fp32_op(prefill::kInkCtrl, tp_);
  const bool wo_f32 = int8_pass_ && fp32_op(prefill::kInkWo, tp_);
  constexpr uint32_t glue_q_group = 144;   // the `_Q` row kernels' nine sub-groups (ink_glue.cl WG_Q)
  constexpr uint32_t g64 = D::hidden / 64;
  // stream `slot`'s int8 rows and scales (`per` a row: 1, or a 64-k group's), at the chunk's row `r`; tp's rows behind
  // the four bf16 messages (half of `messages`, which holds them at 8 bytes a value): three streams' at once, 0 bytes more
  const auto glue_xq = [&](uint32_t slot, uint32_t r = 0) {
    void* streams = tp_.on() ? at(*s.messages, 4 * message) : s.int8_rows->ptr();
    return static_cast<std::byte*>(streams) + (size_t(slot) * m + r) * D::hidden;
  };
  // (tp: the attention streams' scales from the chunk's rows on, past the ones wo's quantiser writes)
  const auto glue_xs = [&](uint32_t slot, uint32_t per, uint32_t r = 0) {
    return static_cast<std::byte*>(s.int8_scales->ptr()) + (size_t(slot + (tp_.on() && per == 1)) * m + r) * per * f32;
  };
  const auto glue_wrote = [&](uint32_t streams, uint32_t per) {
    quantized_ = nullptr;
    for (uint32_t i = 0; i < 3; ++i)
      glue_q_[i] = i < streams ? GlueRows{activ(i), glue_xq(i), glue_xs(i, per), per} : GlueRows{};
  };
  // tp: a long enough chunk's glue rows split between the cards - card 0 the rows before `half`, card 1 the rest -
  // each part's glue output gathered onto both before the column-split linears read it (one card: every row).
  const uint32_t half = tp_.on() && w.runs.empty() ? tp_split_rows(m) : 0;   // prefill_runs' chunks: every row
  const uint32_t row0 = half && tp_.rank ? half : 0, own = half ? (tp_.rank ? m - half : half) : m;
  // The int8 pass: this card's rows of `streams` streams rotated and quantised here (unless the glue wrote them), so
  // that they cross as int8 rows and scales, 2,308 bytes a row for the bf16 rows' 4,608, and each card quantises half.
  const auto quantize_own = [&](uint32_t streams, uint32_t per) {
    if (glue_q_[0].input == activ(0)) return;
    for (uint32_t i = 0; i < streams; ++i)
      launch(list, "ink_int8_K" + std::to_string(D::hidden), per == 1 ? "ink_quant_rot" : "ink_quant_rot_g64",
             16 * D::hidden / 256, own, 1, static_cast<const std::byte*>(activ(i)) + size_t(row0) * D::hidden * bf16,
             glue_xq(i, row0), glue_xs(i, per, row0));
    glue_wrote(streams, per);
  };
  const auto gather = [&](Crossing& x, std::initializer_list<uint32_t> slots) {
    for (const auto slot : slots) {
      if (glue_q_[slot].input != activ(slot)) {
        x.gather[x.ranges++] = {at(*s.inputs, slot * arow + size_t(row0) * D::hidden * bf16),
                                size_t(own) * D::hidden * bf16};
      } else {   // every reader of the stream's other rows reads them as int8
        const uint32_t per = glue_q_[slot].per;
        x.gather[x.ranges++] = {glue_xq(slot, row0), size_t(own) * D::hidden};
        x.gather[x.ranges++] = {glue_xs(slot, per, row0), size_t(own) * per * f32};
      }
    }
  };
  void*& current = w.current;
  void*& next = w.next;
  void*& midpoint = w.midpoint;
  void*& prev_midpoint = w.prev_midpoint;
  uint32_t& finished = w.finished;
  // the requests of the pass (prefill_runs), or the selected request's chunk: each one's rows, positions and buffers
  const bool multi = w.runs.size() > 1;
  std::vector<PassRun> runs = w.runs;
  if (runs.empty()) runs.push_back({0, m, chunk.position, prefill_end_, view_, media_.get()});
  // a run's rows of a [rows][width] buffer at the chunk's stride (several requests: each one's own rows)
  const auto run_rows = [](void* base, const PassRun& r, size_t width, size_t bytes) -> void* {
    return base ? static_cast<std::byte*>(base) + size_t(r.row0) * width * bytes : nullptr;
  };

  if (w.visit == 0 && w.phase == 0) {
    launch(list, glue, "ink_embed_norm", 128, m, 1, w.ids, weight(root + "embed.weight"),
           weight(root + "embed_norm.weight"), current, desc_.eps);
    for (const PassRun& run : runs) inject_media(list, current, run);
  }
  const auto mix_norm = [&](const void* last, const void* query, uint32_t queries, const void* q,
                            const void* k = nullptr, const void* v = nullptr) {
    if (profile_pool_) profile_stage_ = queries == 1 ? "1 query" : "3 queries";
    if (mix_q) {
      launch(list, glue + "_Q", "ink_depth_mix_norm", glue_q_group, queries, own, bank(0), query, activ(0),
             finished + 1, m, desc_.eps, q, k, v, last, row0, glue_xq(0), glue_xs(0, 1));
      glue_wrote(queries, 1);
    } else {
      launch(list, glue, "ink_depth_mix_norm", 128, queries, own, bank(0), query, activ(0),
             finished + 1, m, desc_.eps, q, k, v, last, row0);
    }
    profile_stage_.clear();
  };
  size_t history_at = 0;   // the visit's attention history's offset in a request's slice (set per visit)
  const auto controller = [&](void* last, const void* query, const void* messages,
                             const std::string& layer, std::span<const char* const> names,
                             std::array<const void*, 3> norms, bool shared_mix, const std::string& form,
                             const void* raw = nullptr, const void* history = nullptr,
                             const void* taps = nullptr, const void* prior = nullptr) {
    // `form` "_Q" / "_Q64": the controller rotates and quantises its rows (its mixes fp32 between the two kernels)
    const std::string cg = glue + form;
    const size_t mixed_bytes = form.empty() ? bf16 : f32;
    auto* mixed = at(*s.controller);
    auto* cat = at(*s.controller, 3 * hidden);
    auto* low = at(*s.controller, 12 * hidden);
    auto* low_f32 = s.route_logits->ptr();
    const auto streams = uint32_t(names.size());
    if (profile_pool_) profile_stage_ = streams == 1 ? "mlp" : shared_mix ? "attn shared" : "attn";
    if (shared_mix && streams == 3)   // a window visit's attention controller: one x for its three streams
      launch(list, cg, "ink_prefill_mix_cat", 128, own, 1, bank(0), last, query, messages, mixed, cat, finished + 1,
             m, desc_.eps, row0);
    else if (multi && raw)   // several requests: each one's rows over its own history of o_proj's rows
      for (const PassRun& r : runs)
        launch(list, cg, "ink_mix_cat", 128, streams, r.rows, run_rows(bank(0), r, D::hidden, f32),
               run_rows(last, r, D::hidden, f32), query, run_rows(const_cast<void*>(messages), r, D::hidden, bf16),
               run_rows(mixed, r, D::hidden, mixed_bytes), run_rows(cat, r, 2 * D::hidden, bf16), finished + 1, m,
               uint32_t(shared_mix), desc_.eps, run_rows(const_cast<void*>(raw), r, D::hidden, f32),
               at(p.conv_attn, r.view.conv_h + history_at), taps, run_rows(const_cast<void*>(prior), r, D::hidden, f32),
               0u);
    else
      launch(list, cg, "ink_mix_cat", 128, streams, own, bank(0), last, query, messages,
             mixed, cat, finished + 1, m, uint32_t(shared_mix), desc_.eps, raw, history, taps, prior, row0);
    for (uint32_t i = 0; i < streams; ++i) {
      const auto prefix = layer + "controllers." + names[i] + ".";
      auto* rank = static_cast<std::byte*>(low) + (size_t(i) * m + row0) * D::controller_rank * bf16;
      auto* low_rows = static_cast<std::byte*>(low_f32) + size_t(row0) * D::controller_rank * f32;
      prefill_linear(list, prefix + "down_weight", own,
                     static_cast<std::byte*>(cat) + 2 * (i * arow + size_t(row0) * D::hidden * bf16), low_rows);
      launch(list, glue, "ink_pack", 64, own * D::controller_rank / 64, 1, low_rows, rank);
    }
    std::array<const void*, 6> gates{};
    for (uint32_t i = 0; i < streams; ++i) {
      const auto prefix = layer + "controllers." + names[i] + ".";
      gates[i] = weight(prefix + "forget_weight");
      gates[3 + i] = weight(prefix + "gain_weight");
    }
    if (form.empty()) {
      launch(list, cg, "ink_prefill_controller", 128, (own + 7) / 8, streams, low, mixed, messages, activ(0),
             gates[0], gates[1], gates[2], gates[3], gates[4], gates[5], norms[0], norms[1], norms[2], m, desc_.eps,
             row0);
    } else {
      const uint32_t per = form == "_Q64" ? g64 : 1;
      launch(list, cg, "ink_prefill_controller", 128, (own + 7) / 8, streams, low, mixed, messages, activ(0),
             gates[0], gates[1], gates[2], gates[3], gates[4], gates[5], norms[0], norms[1], norms[2], m, desc_.eps,
             row0, glue_xq(0), glue_xs(0, per));
      glue_wrote(streams, per);
    }
    profile_stage_.clear();
  };

  for (; w.visit < chunk.visits.size(); ++w.visit, w.phase = 0) {
    const auto& v = chunk.visits[w.visit];
    const auto l = v.layer;
    const auto layer = model::inkling2_layer_prefix(l);
    const auto a = layer + "attn.";
    auto* raw_k = at(*s.conv), *raw_v = at(*s.conv, kv);
    auto* raw_attn = at(*s.conv, 2 * kv), *raw_mlp = at(*s.conv, 2 * kv + hidden);
    const size_t kh_at = size_t(v.conv_slot) * 3 * tp_.kv_n() * f32, ah_at = size_t(v.conv_slot) * 3 * D::hidden * f32;
    const size_t kh = view_.conv_kv + kh_at, ah = view_.conv_h + ah_at;
    auto* hist_k = at(p.conv_k, kh), *hist_v = at(p.conv_v, kh);
    auto* hist_attn = at(p.conv_attn, ah), *hist_mlp = at(p.conv_mlp, ah);
    history_at = ah_at;
    void* draft_tap = nullptr;
    if (s.draft_taps)
      for (uint32_t t = 0; t + 1 < desc_.draft.taps.size(); ++t)
        if (v.conv_slot + 1 == desc_.draft.taps[t]) draft_tap = at(*s.draft_taps, size_t(t) * D::hidden * bf16);

    // the attention's bf16 linears, 64 columns of every head's a row: the sinks', on a full visit k's and v's taps
    // (by the stream they read: q's, k's and v's)
    struct SmallLinear {
      const char* name;
      void* out;
    };
    const std::array<SmallLinear, 3> small{{{"attn_sink_proj.weight", at(*s.projections, 2 * qn + rn)},
                                            {"k_sconv.weight_proj", at(*s.full_taps)},
                                            {"v_sconv.weight_proj", at(*s.full_taps, size_t(m) * 64 * f32)}}};
    const std::span<const SmallLinear> small_linears(small.data(), v.window ? 1 : 3);

    if (w.phase == 0 && !w.gathered) {
      quantized_ = nullptr;   // this visit rewrites the linears' inputs
      glue_q_ = {};
      if (l == D::core_start) {
        if (v.pass == 0) {
          list.copy(residual(2), current, hidden);
        } else {
          std::swap(midpoint, prev_midpoint);
          list.copy(residual(4), current, hidden);
          list.copy(current, residual(2), hidden);
          finished = D::core_start / D::block_layers;
        }
      }
      if (l == D::core_start + D::block_layers) list.copy(midpoint, current, hidden);
      if (v.controller)
        launch(list, glue, "ink_prefill_cross_mix", 128, own, 1, prev_midpoint,
               weight(root + "middle_cycle_cross_pass_queries"), weight(root + "middle_cycle_cross_pass_kv_queries"),
               s.messages->ptr(), m, residual(4), l - D::core_start, row0);

      const auto qnorm = layer + (v.window ? "attn_norm.weight" : "q_input_norm.weight");
      const auto knorm = v.window ? qnorm : layer + "k_input_norm.weight";
      const auto vnorm = v.window ? qnorm : layer + "v_input_norm.weight";
      if (l == 0 && mix_q) {
        launch(list, glue + "_Q", "ink_norm", glue_q_group, m, 1, current, nullptr, weight(qnorm), activ(0), desc_.eps,
               glue_xq(0), glue_xs(0, 1));
        glue_wrote(1, 1);
      } else if (l == 0) {
        launch(list, glue, "ink_norm", 128, m, 1, current, nullptr, weight(qnorm), activ(0), desc_.eps);
      } else {
        const auto* query = weight(root + "attn_res.attn_queries." + std::to_string(l - 1));
        if (v.controller) {
          controller(current, query, s.messages->ptr(), layer, std::array{"attn", "k", "v"},
                     {weight(qnorm), weight(knorm), weight(vnorm)}, bool(v.window), ctrl_q ? "_Q" : "");
        } else {
          mix_norm(current, query, v.window ? 1 : 3, weight(qnorm),
                   v.window ? nullptr : weight(knorm), v.window ? nullptr : weight(vnorm));
        }
        if (half) {   // the attention's inputs (q || gate || relative || sinks, then k and v unless one row serves)
          w.gathered = true;
          const bool one = v.window && !v.controller;
          if (int8_pass_) quantize_own(one ? 1 : 3, 1);
          Crossing x;
          for (uint32_t i = 0; i < (one ? 1 : 3); ++i) {
            gather(x, {i});
            if (int8_pass_ && i < small_linears.size()) {   // the bf16 linear's rows in place of the bf16 rows it reads
              const SmallLinear& o = small_linears[i];
              auto* rows = static_cast<std::byte*>(o.out) + size_t(row0) * 64 * f32;
              prefill_linear(list, a + o.name, own,
                             static_cast<const std::byte*>(activ(i)) + size_t(row0) * D::hidden * bf16, rows);
              x.gather[x.ranges++] = {rows, size_t(own) * 64 * f32};
            }
            if (i == 0) x.late = x.ranges;
          }
          return x;
        }
      }
    }
    if (w.phase == 0) {
      w.gathered = false;
      const auto* ak = activ(v.window && !v.controller ? 0 : 1);
      const auto* av = activ(v.window && !v.controller ? 0 : 2);
      auto* q = at(*s.projections);
      auto* gate = at(*s.projections, qn);
      auto* relative = at(*s.projections, 2 * qn);
      auto* sinks = small[0].out;
      prefill_linear(list, a + "wq_du.weight", m, activ(0), q);
      prefill_linear(list, a + "gate_attn.weight", m, activ(0), gate);
      prefill_linear(list, a + "wr_du.weight", m, activ(0), relative);   // the int8 pass: q's rows, before k / v's
      const bool small_here = !half || !int8_pass_ || l == 0;   // (else each card ran them before the crossing)
      if (small_here) prefill_linear(list, a + small[0].name, m, activ(0), small[0].out);
      if (w.late_rows) l0::wait_rows(list, *std::exchange(w.late_rows, nullptr), w.card, w.late);   // k's and v's rows crossed behind q's
      prefill_linear(list, a + "wk_dv.weight", m, ak, raw_k);
      prefill_linear(list, a + "wv_dv.weight", m, av, raw_v);
      if (small_here && !v.window) {
        prefill_linear(list, a + small[1].name, m, ak, small[1].out);
        prefill_linear(list, a + small[2].name, m, av, small[2].out);
      }
      void *kt = nullptr, *vt = nullptr;
      if (!v.window) {
        // tp: every head's taps are projected (64 columns a row); this card's kv heads read theirs, 4 a head
        kt = static_cast<std::byte*>(small[1].out) + kv0 * D::conv_taps * f32;
        vt = static_cast<std::byte*>(small[2].out) + kv0 * D::conv_taps * f32;
      }

      const uint32_t ring = v.window ? kRing : 0;
      const bool kv8 = kv8_ && !ring;
      for (const PassRun& run : runs) {   // each request's attention over its own keys
      const View& view = run.view;
      hist_k = at(p.conv_k, view.conv_kv + kh_at);
      hist_v = at(p.conv_v, view.conv_kv + kh_at);
      // the selected request's ring; the full visits' kv_rows_ positions (several requests: its pages, `pages`)
      const size_t kv_off = ring ? size_t(v.kv_slot) * ring * tp_.kv_n() * bf16 + view.ring
                                 : size_t(v.kv_slot) * kv_rows_ * tp_.kv_n() * (kv8 ? 1 : bf16);
      auto* ck = at(ring ? p.ring_k : p.full_k, kv_off);
      auto* cv = at(ring ? p.ring_v : p.full_v, kv_off);
      const size_t scale_off = size_t(v.kv_slot) * kv_rows_ * tp_.kv_heads() * bf16;
      const void* pages = ring ? nullptr : view.pages;
      void* ks = kv8 ? at(*p.full_k_scale, scale_off) : nullptr;
      void* vs = kv8 ? at(*p.full_v_scale, scale_off) : nullptr;
      const char* taps = ring ? "weight" : "static_w";
      // the convolution taps of this card's channels: [channel][4] on window visits, [4][kv_n] (from the first) on full
      const size_t tap_off = (ring ? kv0 * D::head_dim * D::conv_taps : kv0 * D::head_dim) * f32;
      const auto* k_taps = static_cast<const std::byte*>(weight(a + "k_sconv." + taps)) + tap_off;
      const auto* v_taps = static_cast<const std::byte*>(weight(a + "v_sconv." + taps)) + tap_off;
      const auto* q_scale = static_cast<const std::byte*>(weight(a + "q_l2_clip.scale")) + q0 * D::head_dim * f32;
      const auto* r_scale = static_cast<const std::byte*>(weight(a + "rel_l2_clip.scale")) + q0 * D::relative_dim * f32;
      const std::string prep_variant(tp_.on() ? k::kTpPrefillPrep : k::kPrefillPrep);
      const auto attn_variant = [&](bool local) { return tp_.on() ? k::tp_prefill_attn(local) : k::prefill_attn(local); };
      const uint32_t heads = tp_.q_heads() + 2 * tp_.kv_heads();
      const std::string fo = wo_f32 ? "_F32" : "";
      // The ring holds kPrefillAttentionRows rows and their window: a longer chunk writes and reads its keys in
      // parts, each part's convolution history the previous part's last rows.
      for (uint32_t r0 = 0; r0 < run.rows; r0 += kPrefillAttentionRows) {
        const uint32_t n = std::min(kPrefillAttentionRows, run.rows - r0);
        const auto row = [&](void* base, size_t width, size_t bytes = f32) {
          return base ? static_cast<std::byte*>(base) + size_t(run.row0 + r0) * width * bytes : nullptr;
        };
        auto* part_k = row(raw_k, tp_.kv_n()), *part_v = row(raw_v, tp_.kv_n());
        void* part_hk = r0 ? static_cast<std::byte*>(part_k) - 3 * tp_.kv_n() * f32 : hist_k;
        void* part_hv = r0 ? static_cast<std::byte*>(part_v) - 3 * tp_.kv_n() * f32 : hist_v;
        auto* part_q = row(q, tp_.q_n()), *part_rel = row(relative, tp_.rel_n());
        auto* part_sinks = static_cast<std::byte*>(row(sinks, 64)) + q0 * f32;
        // ink_wo: the gated output as fp32 rows (the flash's `_F32` form), wo's quantiser reads them
        auto* attn_out = wo_f32 ? row(s.int8_f32->ptr(), tp_.q_n()) : row(s.attention->ptr(), tp_.q_n(), bf16);
        const uint32_t at_pos = run.position + r0;
        // Every part walks its keys in one span, at every row count: a short part split into key spans and merged
        // rounds its rows apart from the same rows inside a longer part, and a prefix cache walk's short chunk at the
        // grid point must hold the cold run's bits.
        if (kv8 && pool_) {   // several requests: the request's pages
          launch(list, prep_variant + "_KV8_PAGED", "ink_qkv_prep", k::kPrefillPrepGroup, heads, n, part_q, part_rel, q_scale, r_scale,
                 part_k, part_v, part_hk, part_hv, k_taps, v_taps, row(kt, 64), row(vt, 64), ck, cv, ks, vs,
                 at_pos, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
                 desc_.log_alpha, pages);
          if (profile_pool_) profile_stage_ = "full";
          const auto flash = attn_variant(false) + (int8_pass_ ? "_KV8_I8S_PAIR" : "_KV8_PAIR");
          launch_3d(list, flash + "_PAGED" + fo, "kol_pf_flash_attn", k::kPrefillAttnGroup, (n + 15) / 16,
                    tp_.kv_heads(), 1, part_q, ck, cv, ks, vs, attn_out, at_pos, n, part_rel,
                    weight(a + "rel_logits_proj.proj"), part_sinks, row(gate, tp_.q_n()), pages);
        } else if (kv8) {
          launch(list, prep_variant + "_KV8", "ink_qkv_prep", k::kPrefillPrepGroup, heads, n, part_q, part_rel, q_scale, r_scale,
                 part_k, part_v, part_hk, part_hv, k_taps, v_taps, row(kt, 64), row(vt, 64), ck, cv, ks, vs,
                 at_pos, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
                 desc_.log_alpha);
          if (profile_pool_) profile_stage_ = "full";
          const auto flash = attn_variant(false) + (int8_pass_ ? "_KV8_I8S_PAIR" : "_KV8_PAIR");
          launch_3d(list, flash + fo, "kol_pf_flash_attn", k::kPrefillAttnGroup, (n + 15) / 16, tp_.kv_heads(), 1,
                    part_q, ck, cv, ks, vs, attn_out, at_pos, n, part_rel, weight(a + "rel_logits_proj.proj"),
                    part_sinks, row(gate, tp_.q_n()));
        } else if (pool_) {   // several requests: a full visit through the request's pages, a window its own ring
          launch(list, prep_variant + "_PAGED", "ink_qkv_prep", k::kPrefillPrepGroup, heads, n, part_q, part_rel, q_scale, r_scale,
                 part_k, part_v, part_hk, part_hv, k_taps, v_taps, row(kt, 64), row(vt, 64), ck, cv,
                 at_pos, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
                 desc_.log_alpha, pages);
          if (profile_pool_) profile_stage_ = ring ? "window" : "full";
          const auto flash = attn_variant(bool(ring)) + "_PAIR";
          if (ring) {
            launch_3d(list, flash + fo, "kol_pf_flash_attn", k::kPrefillAttnGroup, (n + 15) / 16, tp_.kv_heads(), 1,
                      part_q, ck, cv, attn_out, at_pos, n, part_rel, weight(a + "rel_logits_proj.proj"), part_sinks,
                      row(gate, tp_.q_n()));
          } else {
            launch_3d(list, flash + "_PAGED" + fo, "kol_pf_flash_attn", k::kPrefillAttnGroup, (n + 15) / 16,
                      tp_.kv_heads(), 1, part_q, ck, cv, attn_out, at_pos, n, part_rel,
                      weight(a + "rel_logits_proj.proj"), part_sinks, row(gate, tp_.q_n()), pages);
          }
        } else {
          launch(list, prep_variant, "ink_qkv_prep", k::kPrefillPrepGroup, heads, n, part_q, part_rel, q_scale, r_scale,
                 part_k, part_v, part_hk, part_hv, k_taps, v_taps, row(kt, 64), row(vt, 64), ck, cv,
                 at_pos, ring, desc_.eps, desc_.qk_clip, desc_.relative_clip, desc_.log_floor,
                 desc_.log_alpha);
          if (profile_pool_) profile_stage_ = ring ? "window" : "full";
          const auto flash = attn_variant(bool(ring)) + "_PAIR";
          launch_3d(list, flash + fo, "kol_pf_flash_attn", k::kPrefillAttnGroup, (n + 15) / 16, tp_.kv_heads(), 1,
                    part_q, ck, cv, attn_out, at_pos, n, part_rel, weight(a + "rel_logits_proj.proj"), part_sinks,
                    row(gate, tp_.q_n()));
        }
        profile_stage_.clear();
      }
      }
      const void* attention = wo_f32 ? s.int8_f32->ptr() : s.attention->ptr();
      if (tp_.on()) {   // this card's heads' share of o_proj; both cards' into raw_attn
        prefill_linear(list, a + "wo_ud.weight", m, attention, s.tp_part->ptr());
        w.phase = 1;
        return Crossing{s.tp_part->ptr(), raw_attn, m, half};
      }
      prefill_linear(list, a + "wo_ud.weight", m, attention, raw_attn);
      w.phase = 1;
    }

    if (w.phase == 1 && !w.gathered && !w.sent_first) {
      if (v.block_boundary) list.copy(bank(finished++), current, hidden);
      const auto* mlp_query = weight(root + "attn_res.mlp_queries." + std::to_string(l));
      const auto* mlp_norm = weight(layer + "mlp_norm.weight");
      const auto* post_taps = weight(layer + "attn_sconv.weight");
      const auto* prior = v.block_boundary ? nullptr : current;
      // two cards' int8 pass on an NVFP4 layer: the experts' rows a 64-k group's scale, from the glue (`_Q64`)
      const bool mlp_q = s4_experts_[l] != nullptr && (v.controller ? ctrl_q : mix_q);
      if (v.controller) {
        controller(next, mlp_query, at(*s.messages, 3 * message), layer, std::array{"mlp"},
                   {mlp_norm, nullptr, nullptr}, true, mlp_q ? "_Q64" : "", raw_attn, hist_attn, post_taps, prior);
      } else if (multi) {   // several requests: each one's rows over its own history of o_proj's rows
        for (const PassRun& r : runs)
          if (mlp_q)
            launch(list, glue + "_Q64", "ink_post_mix_norm", glue_q_group, r.rows, 1,
                   run_rows(bank(0), r, D::hidden, f32), run_rows(next, r, D::hidden, f32), mlp_query,
                   run_rows(activ(0), r, D::hidden, bf16), mlp_norm, finished + 1, m, desc_.eps,
                   run_rows(raw_attn, r, D::hidden, f32), at(p.conv_attn, r.view.conv_h + ah_at), post_taps,
                   run_rows(const_cast<void*>(prior), r, D::hidden, f32), 0u, glue_xq(0, r.row0),
                   glue_xs(0, g64, r.row0));
          else
            launch(list, glue, "ink_post_mix_norm", 128, r.rows, 1, run_rows(bank(0), r, D::hidden, f32),
                   run_rows(next, r, D::hidden, f32), mlp_query, run_rows(activ(0), r, D::hidden, bf16), mlp_norm,
                   finished + 1, m, desc_.eps, run_rows(raw_attn, r, D::hidden, f32),
                   at(p.conv_attn, r.view.conv_h + ah_at), post_taps,
                   run_rows(const_cast<void*>(prior), r, D::hidden, f32), 0u);
        if (mlp_q) glue_wrote(1, g64);
      } else if (mlp_q) {
        launch(list, glue + "_Q64", "ink_post_mix_norm", glue_q_group, own, 1, bank(0), next, mlp_query, activ(0),
               mlp_norm, finished + 1, m, desc_.eps, raw_attn, hist_attn, post_taps, prior, row0, glue_xq(0),
               glue_xs(0, g64));
        glue_wrote(1, g64);
      } else {
        launch(list, glue, "ink_post_mix_norm", 128, own, 1, bank(0), next, mlp_query, activ(0), mlp_norm,
               finished + 1, m, desc_.eps, raw_attn, hist_attn, post_taps, prior, row0);
      }
      if (half) {   // the router's and the experts' input; this card routes its own rows, their route rows cross too
        w.gathered = true;
        constexpr size_t route_row = kernels::kolibri::route::kWords * sizeof(uint32_t);
        auto* logits = at(*s.route_logits, size_t(row0) * D::experts * f32);
        auto* routes = at(*s.routes, size_t(row0) * route_row);
        prefill_linear(list, layer + "mlp.gate.weight", own, at(*s.inputs, size_t(row0) * D::hidden * bf16), logits);
        launch(list, k::route_select(), "kol_route", 128, 1, own, logits, weight(layer + "mlp.gate.bias"), routes);
        if (s4_experts_[l]) quantize_own(1, g64);
        Crossing x;
        gather(x, {0});
        x.gather[x.ranges++] = {routes, size_t(own) * route_row};
        return x;
      }
    }
    // tp: rows [first, end) of this card's part of the experts' sum (the combine stops there), whole tiles
    const auto combine_part = [&](uint32_t first, uint32_t end) {
      if (first >= end) return;
      launch(list, std::string(k::kTpPrefillMoe), "ink_prefill_moe_combine", 256, D::hidden / 256,
             (end - first + kPrefillExpertTile - 1) / kPrefillExpertTile,
             at(*s.routes, size_t(first) * kernels::kolibri::route::kWords * sizeof(uint32_t)),
             at(*s.expert_pairs, size_t(first) * D::top_k * sizeof(uint32_t)), s.expert_output->ptr(),
             weight(layer + "mlp_sconv.weight"), hist_mlp, at(*s.tp_part, size_t(first) * D::hidden * f32), next,
             nullptr, end - first);
    };
    // the tiles of the rows the other card sums, and the ones between or before them
    const uint32_t tile = kPrefillExpertTile;
    const uint32_t first_end = tp_.rank ? (half + tile - 1) / tile * tile : half ? (half - 3) / tile * tile : 0;
    const uint32_t last_tile = std::max(first_end, tp_.rank ? (m - 3) / tile * tile : m);
    if (w.phase == 1 && w.sent_first) {   // the rest of the part, while the other card's rows cross
      w.sent_first = false;
      combine_part(tp_.rank ? first_end : 0, tp_.rank ? last_tile : first_end);
      w.phase = 2;
      return Crossing{s.tp_part->ptr(), raw_mlp, m, half, int32_t(w.visit)};
    }
    if (w.phase == 1) {
      w.gathered = false;

      if (!half) {
        prefill_linear(list, layer + "mlp.gate.weight", m, activ(0), s.route_logits->ptr());
        launch(list, k::route_select(), "kol_route", 128, 1, m, s.route_logits->ptr(), weight(layer + "mlp.gate.bias"),
               s.routes->ptr());
      }
      const std::string sorter(k::kPrefillSort);
      const std::string moe(tp_.on() ? k::kTpPrefillMoe : k::kPrefillMoe);
      const uint32_t tiles = (m * D::top_k + D::experts * (kPrefillExpertTile - 1)) / kPrefillExpertTile;
      constexpr uint32_t item_rows = k::kPrefillExpertRows;
      const uint32_t items = (m * D::top_k + D::experts * (item_rows - 1)) / item_rows;
      const uint32_t groups = (m + kPrefillExpertTile - 1) / kPrefillExpertTile;
      auto* cnt = s.expert_counts->ptr();
      auto* hdr = s.expert_header->ptr();
      auto* row_tok = s.expert_rows->ptr();
      auto* pair_row = s.expert_pairs->ptr();
      auto* work = s.expert_items->ptr();
      launch(list, sorter, "pf_moe_hist", 128, groups, 1, s.routes->ptr(), cnt, m);
      launch(list, sorter, "pf_moe_scan", 128, 1, 1, cnt, hdr, nullptr, row_tok, work, m, 0u, items);
      launch(list, sorter, "pf_moe_scatter", 128, groups, 1, s.routes->ptr(), cnt, row_tok, pair_row, m);
      const auto fmt = desc_.expert_format[l];
      // Two cards' int8 pass on an NVFP4 layer: the rows rotated and quantised a 64-k group, read in place through
      // the sort's row table by the gate||up on the layer's rotated s4 copy, its epilogue the SwiGLU into expert_hidden.
      const auto* s4 = s4_experts_[l];
      if (s4) {
        quantize_own(1, g64);   // a chunk without the row split: every row here (own = m)
      } else {
        launch(list, moe, "kol_pf_gather", 64, tiles * kPrefillExpertTile, 1, activ(0), hdr, row_tok,
               s.expert_inputs->ptr());
      }
      const auto expert = [&](bool gate_up) {
        return tp_.on() ? k::tp_prefill_expert(fmt, gate_up) : k::prefill_expert(fmt, gate_up);
      };
      if (profile_pool_) profile_stage_ = std::string(fmt == desc_.expert_format[0] ? "fp4" : "fp8") + " w13";
      if (s4)
        launch(list, std::string(k::kTpPrefillExpertI8), "pf_moe_i8_gu",
               16 * k::kTpPrefillExpertI8WgN / 32 * k::kTpPrefillExpertI8Wgr,
               2 * tp_.inter() / k::kTpPrefillExpertI8WgN, 4 * items, work, glue_q_[0].xq, glue_q_[0].xs, s4,
               nullptr, s.expert_hidden->ptr(), nullptr, nullptr, row_tok, 2u);
      else
        launch(list, expert(true), "pf_moe_q4gemm", k::kPrefillExpertGroup, 2 * tp_.inter() / 128, items,
               work, s.expert_inputs->ptr(), weight(layer + "mlp.experts.w13_weight"), nullptr, s.expert_output->ptr());
      const uint32_t swiglu = tp_.on() ? k::kTpSwigluGroup : 96;
      if (!s4)
        launch(list, moe, "ink_prefill_swiglu", swiglu, tp_.inter() / (4 * swiglu), tiles * kPrefillExpertTile,
               s.expert_output->ptr(), hdr, s.expert_hidden->ptr());
      if (profile_pool_) profile_stage_.replace(profile_stage_.size() - 3, 3, "w2");
      launch(list, expert(false), "pf_moe_q4gemm", k::kPrefillExpertGroup, D::hidden / 128, items,
             work, s.expert_hidden->ptr(), weight(layer + "mlp.experts.w2_weight"), nullptr, s.expert_output->ptr());
      profile_stage_.clear();
      if (half) {   // both cards' parts of the experts' sum into raw_mlp: the rows the other card sums first
        combine_part(tp_.rank ? 0 : first_end, tp_.rank ? first_end : m);
        if (tp_.rank) combine_part(last_tile, m);
        w.sent_first = true;
        Crossing x{s.tp_part->ptr(), raw_mlp, m, half, int32_t(w.visit)};
        x.more = true;
        return x;
      }
      if (tp_.on()) {
        combine_part(0, m);
        w.phase = 2;
        return Crossing{s.tp_part->ptr(), raw_mlp, m, half, int32_t(w.visit)};
      }
      if (multi) {   // each request's rows over its own history of the experts' rows
        for (const PassRun& r : runs)
          launch(list, moe, "ink_prefill_moe_combine", 256, D::hidden / 256,
                 (r.rows + kPrefillExpertTile - 1) / kPrefillExpertTile,
                 run_rows(s.routes->ptr(), r, kernels::kolibri::route::kWords, sizeof(uint32_t)),
                 run_rows(pair_row, r, D::top_k, sizeof(uint32_t)), s.expert_output->ptr(),
                 weight(layer + "mlp_sconv.weight"), at(p.conv_mlp, r.view.conv_h + ah_at),
                 run_rows(raw_mlp, r, D::hidden, f32), run_rows(next, r, D::hidden, f32),
                 run_rows(draft_tap, r, 4 * D::hidden, bf16), r.rows);
      } else {
        launch(list, moe, "ink_prefill_moe_combine", 256, D::hidden / 256, groups, s.routes->ptr(), pair_row,
               s.expert_output->ptr(), weight(layer + "mlp_sconv.weight"), hist_mlp, raw_mlp, next, draft_tap, m);
      }
    }

    if (tp_.on() && multi)   // each request's rows over its own history of the all-reduced experts' rows
      for (const PassRun& r : runs)
        launch(list, glue, "ink_post_conv", 128, D::hidden / 128, r.rows, run_rows(raw_mlp, r, D::hidden, f32),
               at(p.conv_mlp, r.view.conv_h + ah_at), weight(layer + "mlp_sconv.weight"),
               run_rows(next, r, D::hidden, f32), run_rows(next, r, D::hidden, f32),
               run_rows(draft_tap, r, 4 * D::hidden, bf16), 0u);
    else if (tp_.on())   // the experts' convolution and partial sum over the all-reduced rows
      launch(list, glue, "ink_post_conv", 128, D::hidden / 128, own, raw_mlp, hist_mlp,
             weight(layer + "mlp_sconv.weight"), next, next, draft_tap, row0);
    for (const PassRun& r : runs)   // each request's histories from its own last rows
      launch(list, glue, "ink_prefill_commit_conv", 128, 2 * (tp_.kv_n() + D::hidden) / 128, 1, raw_k,
             at(p.conv_k, r.view.conv_kv + kh_at), at(p.conv_v, r.view.conv_kv + kh_at),
             at(p.conv_attn, r.view.conv_h + ah_at), at(p.conv_mlp, r.view.conv_h + ah_at), r.rows, m, r.row0);
    if (w.head && trace_prelude_ && v.conv_slot < D::core_start) {
      constexpr size_t row_bytes = D::hidden * f32;
      list.copy(at(*s.prelude_trace, v.conv_slot * row_bytes), static_cast<std::byte*>(next) + (m - 1) * row_bytes,
                row_bytes);
    }
    std::swap(current, next);
  }

  const bool drafter = buffers_.weights.draft != nullptr;
  // DFlash reads the taps of the rows its rings reach only (record_dflash_prompt_context): a chunk that ends before
  // every run's reach needs neither the output mix-norm nor the tap
  const auto reached = [&](const PassRun& r) {
    const uint32_t first = r.end > kDraftRing ? std::max(r.position, r.end - kDraftRing) : r.position;
    return first < r.position + r.rows;
  };
  const bool taps = drafter && (!dflash() || std::any_of(runs.begin(), runs.end(), reached));
  constexpr size_t tap_row = 4 * D::hidden * bf16;
  if (!w.gathered) {
    if (w.head || taps || multi)   // several requests: every ending run's head reads its row later (prefill_head)
      mix_norm(current, weight(root + "attn_res.output_query"), 1, weight(root + "norm.weight"));
    if (taps)
      launch(list, glue, "ink_tap", 128, D::hidden / 128, own, nullptr, activ(0), s.draft_taps->ptr(), 3u, row0);
    if (half && (w.head || taps)) {   // the head's row and the drafter's taps
      w.gathered = true;
      glue_q_ = {};   // the head reads the bf16 rows
      Crossing x;
      gather(x, {0});
      if (taps) x.gather[x.ranges++] = {at(*s.draft_taps, size_t(row0) * tap_row), size_t(own) * tap_row};
      return x;
    }
  }
  w.gathered = false;
  w.done = true;
  if (drafter && dflash()) {
    const View selected = view_;
    const uint32_t end = prefill_end_;
    for (const PassRun& r : runs) {   // each request's rows into its own rings
      view_ = r.view;
      prefill_end_ = r.end;
      record_dflash_prompt_context(list, PrefillChunk{r.position, r.rows, chunk.visits}, s, r.row0);
    }
    view_ = selected;
    prefill_end_ = end;
  } else if (drafter) {
    contract_assert(!multi);   // DSpark's context: one request a pass
    auto* taps = s.draft_taps->ptr();
    const size_t kv_row = tp_.draft_kv_n() * bf16, kv_f32 = tp_.draft_kv_n() * f32;   // the card's heads (tp)
    list.copy(buffers_.draft.draft_tap->ptr(), at(*s.draft_taps, (m - 1) * tap_row), tap_row);
    const auto& d = buffers_.draft;
    auto* mix = at(*s.draft_projection);
    auto* key = at(*s.draft_projection, arow);
    auto* value = at(*s.draft_projection, arow + size_t(m) * D::kv_n * f32);
    const auto* fuse = static_cast<const std::byte*>(weight("fuse_weight"));
    for (uint32_t l = 0, ring_index = 0; l < desc_.draft.layers; ++l) {
      const auto layer = "layers." + std::to_string(l) + ".";
      const auto a = layer + "self_attn.";
      const bool local = desc_.draft.window[l] != 0;
      const size_t off = local ? ring_index++ * kDraftRing * kv_row : 0;
      launch(list, std::string(k::kDraftRecurrent), "ink_draft_mix", 256, m, 1, taps, fuse + l * 4 * f32,
             weight(layer + "dflare_norm.weight"), mix, desc_.draft.eps);
      prefill_linear(list, a + "k_proj_ctx.weight", m, mix, key);
      prefill_linear(list, a + "v_proj_ctx.weight", m, mix, value);
      for (uint32_t r0 = 0; r0 < m; r0 += kDraftRing)   // a ring's rows a launch: no two rows of one write a slot
        launch(list, std::string(tp_.on() ? k::kTpDraftContextPrefill : k::kDraftContextPrefill),
               "df_ink_context", 128, tp_.draft_kv_heads(), std::min(kDraftRing, m - r0), chunk.position + r0,
               static_cast<std::byte*>(key) + r0 * kv_f32, static_cast<std::byte*>(value) + r0 * kv_f32,
               weight(a + "k_norm_ctx.weight"), d.rope->ptr(),
               at(local ? *d.draft_ring_k : *d.draft_full_k, off),
               at(local ? *d.draft_ring_v : *d.draft_full_v, off), local ? kDraftRing : 0u);
    }
  }
  if (!w.head) return std::nullopt;
  const auto& decode = buffers_.scratch;
  linear(list, root + "unembed.weight", 1, at(*s.inputs, (m - 1) * D::hidden * bf16), decode.logits->ptr());
  const auto argmax = k::argmax(1);
  launch(list, argmax, "argmax_stage1", 256, (D::head_rows + 1023) / 1024, 1, decode.logits->ptr(),
         decode.argmax_parts->ptr());
  launch(list, argmax, "argmax_stage2", 256, 1, 1, ctrl_, decode.argmax_parts->ptr());
  return std::nullopt;
}

}  // namespace runtime::inkling2
