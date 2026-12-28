#include "runtime/row_moves.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/kernels.h"

namespace runtime {
namespace {
constexpr uint32_t kBuffers = 16, kGroup = 256;   // tree_rows_move's buffers a launch and its work-group
constexpr const char* kKernel = "tree_rows_move";
}  // namespace

bool RowMover::built() {
  static const bool b = std::filesystem::exists(kernels::path(kKernel));
  return b;
}

RowMover::RowMover(l0::Context& ctx)
    : ctx_(ctx), module_(ctx, kernels::path(kKernel)), kernel_(module_, kKernel),
      list_(l0::CmdList::regular_grouped(ctx)) {
  kernel_.group_size(kGroup);
}

uint32_t RowMover::kind(std::vector<void*> buffers, size_t row_bytes, size_t step) {
  if (row_bytes == 0 || step == 0 || step % 2 != 0 || row_bytes % step != 0)
    throw std::invalid_argument("RowMover: rows of whole steps of 16-bit words");
  kinds_.push_back({std::move(buffers), uint32_t(row_bytes / 2), uint32_t(step / 2)});
  return uint32_t(kinds_.size() - 1);
}

void RowMover::record() {
  const size_t bytes = kinds_.size() * kTable * 4;
  host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, bytes);
  device_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes);
  std::memset(host_->ptr(), 0, bytes);
  list_.copy(device_->ptr(), host_->ptr(), bytes);
  list_.group([&] {   // every kind's rows are its own
    for (size_t i = 0; i < kinds_.size(); ++i) {
      const Kind& k = kinds_[i];
      kernel_.arg_ptr(0, device_->as<uint32_t>() + i * kTable);
      kernel_.arg(1, uint64_t(k.unit));
      kernel_.arg(2, k.width);
      for (size_t at = 0; at < k.buffers.size(); at += kBuffers) {
        const uint32_t n = uint32_t(std::min<size_t>(kBuffers, k.buffers.size() - at));
        for (uint32_t b = 0; b < kBuffers; ++b) kernel_.arg_ptr(3 + b, b < n ? k.buffers[at + b] : nullptr);
        list_.launch(kernel_, (k.width + kGroup - 1) / kGroup, n, 1);
      }
    }
  });
  list_.close();
}

void RowMover::add(uint32_t slot, uint32_t kind, uint64_t from, uint64_t to) {
  const uint64_t step = 2 * uint64_t(kinds_.at(kind).unit);
  if (from % step != 0 || to % step != 0 || std::max(from, to) / step > UINT32_MAX)
    throw std::invalid_argument("RowMover: a row off its kind's steps");
  moves_.push_back({slot, kind, uint32_t(from / step), uint32_t(to / step)});
}

void RowMover::drop(uint32_t slot) {
  std::erase_if(moves_, [&](const Move& m) { return m.slot == slot; });
}

void RowMover::fill(bool none) {
  auto* tables = host_->as<uint32_t>();
  for (size_t i = 0; i < kinds_.size(); ++i) tables[i * kTable] = 0;
  if (none) return;
  for (const Move& m : moves_) {
    uint32_t* t = tables + m.kind * kTable;
    if (t[0] == kMost) throw std::length_error("RowMover: more moves than a list has rows");
    t[1 + 2 * t[0]] = m.from;
    t[2 + 2 * t[0]] = m.to;
    ++t[0];
  }
  moves_.clear();
}

}  // namespace runtime
