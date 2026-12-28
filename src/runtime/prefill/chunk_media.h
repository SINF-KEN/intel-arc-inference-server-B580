#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <span>

#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill/context.h"
#include "runtime/prompt_media.h"
#include "runtime/qwen4exp/qwen4exp_media.h"

// A request's images (runtime::PromptMedia) as one prompt chunk of runtime::Engine's models (Qwen3.8-27B)
// reads them - qwen4exp_media.h's staging and rules, the positions' (t, h, w) table from the group start (a multiple of
// kMediaBlock) before the chunk. An engine stages them only with a vision tower loaded (loader::LoadedModel::mrope).
namespace runtime::prefill {

using qwen4exp::MediaRuns;

// One chunk's (or one pass run's) images: the walk passes `pos3` (device memory) to the prep as its last argument and
// copies `rows` (host memory) over the embedding gather's rows.
struct ChunkMedia {
  // u32 [pos % kMediaBlock + C][3]: (t, h, w) of tokens pos - pos % kMediaBlock .. pos + C - 1
  const uint32_t* pos3 = nullptr;
  const uint16_t* rows = nullptr;   // bf16 [C][hidden] with the chunk's row r at r, valid in `runs`; null: no rows
  std::span<const std::array<uint32_t, 2>> runs;   // the chunk rows the media's rows replace: {first, count}, ascending
};

// The buffers one chunk in flight stages its media in: the positions of up to kMaxPassParts parts back to back, written
// in host memory and copied once a chunk to the device copy the writers read (upload: every attention prep of every
// layer reads them, so none reads host memory), and, made on the first request with rows, the bf16 rows of a chunk at
// the chunk cap in host memory (copied once over the embedding's rows). Outside the device plan: the positions' device
// copy is 12 B a chunk row (197,040 B at a 16,384-row cap), inside the plan's reserve (memory_plan.h
// kDefaultReserveGb). A chunk's staging is rewritten once the list that read it has finished, as the chunk's ids are.
class MediaStage {
 public:
  MediaStage(l0::Context& ctx, uint32_t cap, uint32_t hidden)
      : ctx_(ctx),
        cap_(cap),
        hidden_(hidden),
        pos3_(ctx, l0::MemKind::Host, pos3_bytes(cap)),
        pos3_dev_(ctx, l0::MemKind::Device, pos3_bytes(cap)) {}

  // A pass (or a lone chunk) starts: the runs are staged from the first.
  void begin() {
    pos_off_ = 0;
    nruns_ = 0;
  }
  // The run of C tokens at `pos`, as rows [row0, row0 + C) of the pass; `m` null: a text request (index positions).
  ChunkMedia stage(const PromptMedia* m, uint32_t pos, uint32_t C, uint32_t row0 = 0) {
    const bool rows = m && !m->rows.empty();
    if (rows && !rows_) rows_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, size_t(cap_) * hidden_ * 2);
    const size_t at = size_t(pos_off_) * 3;
    uint16_t* stage = rows ? rows_->as<uint16_t>() : nullptr;
    qwen4exp::MediaRuns& runs = runs_.at(nruns_++);
    qwen4exp::fill_chunk_media(m, pos, C, hidden_, pos3_.as<uint32_t>() + at, stage, row0, runs);
    pos_off_ += pos % qwen4exp::kMediaBlock + C;
    return {pos3_dev_.as<uint32_t>() + at, stage ? stage + size_t(row0) * hidden_ : nullptr, runs};
  }
  // The runs staged since begin() to the device copy their `pos3` points at: one copy on `cx`'s in-order list, before
  // the walk that reads them.
  void upload(Context& cx) { cx.copy(pos3_dev_.ptr(), pos3_.ptr(), size_t(pos_off_) * 3 * 4); }

 private:
  static size_t pos3_bytes(uint32_t cap) { return size_t(cap + qwen4exp::kMediaBlock * (kMaxPassParts + 1)) * 3 * 4; }
  l0::Context& ctx_;
  uint32_t cap_, hidden_;
  l0::Mem pos3_, pos3_dev_;
  std::unique_ptr<l0::Mem> rows_;
  std::array<qwen4exp::MediaRuns, kMaxPassParts> runs_;
  uint32_t pos_off_ = 0, nruns_ = 0;
};

}  // namespace runtime::prefill
