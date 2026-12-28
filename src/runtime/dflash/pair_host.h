#pragma once
// What scores a DFlash 2 drafter's candidates after any sender (pair_scores.h), kept on the host: the selector's two
// codebooks, copied once, and the projection of the last draft pass's rows, which every draft list copies here. One image
// a group of requests: two groups' passes run before the host reads either.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/dflash/pair_scores.h"

namespace runtime::dflash {

class PairHost {
 public:
  // The codebooks (bf16 [vocab][rank], device memory) and images of `hid_bytes`, the widest list's projection (fp32
  // [slices][rows][rank]: the slices of an int4 linear, summed here). Before the draft lists are captured.
  void keep(l0::Context& ctx, const void* pred, const void* succ, uint32_t vocab, uint32_t rank, size_t hid_bytes,
            float cap = 0.0f) {
    if (rank > PairView::kMaxRank) throw std::invalid_argument("PairHost: a selector of a rank past PairView::kMaxRank");
    const size_t n = size_t(vocab) * rank;
    pred_.resize(n);
    succ_.resize(n);
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    imm.copy(pred_.data(), pred, n * 2);
    imm.copy(succ_.data(), succ, n * 2);
    for (auto& m : image_) m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, hid_bytes);
    vocab_ = vocab;
    rank_ = rank;
    cap_ = cap;
  }
  bool on() const { return rank_ != 0; }
  void* image(uint32_t group) const { return image_.at(group)->ptr(); }
  // The last pass drafted `slot` in a list of `list_rows` rows of `slices` slices, its block from row `row0` on.
  void drafted(uint32_t slot, uint32_t group, uint32_t slices, uint32_t list_rows, uint32_t row0) {
    if (slot >= at_.size()) at_.resize(slot + 1);
    at_[slot] = {group, slices, list_rows, row0, true};
  }
  // `slot`'s scores of its last draft, valid until the next one; none without keep().
  PairView view(uint32_t slot) {
    if (!on()) return {};
    At& a = at_.at(slot);
    if (a.fresh) {
      const uint32_t n = std::min(a.list_rows - a.row0, 16u);
      const auto* hid = static_cast<const float*>(image(a.group));
      a.sum.assign(size_t(n) * rank_, 0.0f);
      for (uint32_t s = 0; s < a.slices; ++s) {
        const float* from = hid + (size_t(s) * a.list_rows + a.row0) * rank_;
        for (size_t i = 0; i < a.sum.size(); ++i) a.sum[i] += from[i];
      }
      a.fresh = false;
    }
    return {pred_.data(), succ_.data(), a.sum.data(), vocab_, rank_, cap_};
  }

 private:
  struct At {
    uint32_t group = 0, slices = 1, list_rows = 0, row0 = 0;
    bool fresh = false;
    std::vector<float> sum{};
  };
  std::vector<uint16_t> pred_, succ_;
  std::array<std::unique_ptr<l0::Mem>, 2> image_;
  std::vector<At> at_;
  uint32_t vocab_ = 0, rank_ = 0;
  float cap_ = 0.0f;
};

}  // namespace runtime::dflash
