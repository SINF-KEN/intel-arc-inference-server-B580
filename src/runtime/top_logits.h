#pragma once
// A sampled verify's candidate readback: each logits row's top C ids and their logits (df_candidate.cl:
// stage 1 a 4,096-logit chunk's best C, df_candidate_values the row's C best of those with their values, best first:
// the larger logit, then the lower id; ids at or above the binary's USED never) - 512 B a row (C 64) read back instead
// of the row's ~1 MB, for the host's acceptance on the candidates (server::TopRows, server::filter_top). The kernels
// run on the engine's immediate list after the verify's fence; their scratch is decode scratch the next list rewrites
// before it reads (the attention partials).
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "kernels/dflash_kernels.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"

namespace runtime {

// C: at least the model's default top-k (generation_config.json) rounded up to 64 or 128, so a default request reads
// candidates - 64 for the Qwens' 20 and BetterBench's; Kolibri's 128 (KolibriEngine::kTopLogits).
inline constexpr uint32_t kTopLogits = 64;

class TopLogits {
 public:
  // The df_candidate binary for logits rows of `n` with `used` real ids (the one-card head, or a tp card's half), or ""
  // where none is built at that shape.
  static std::string variant(uint32_t n, uint32_t used) {
    namespace kd = kernels::dflash;
    std::string v;
    if (n == kd::kQwen38.vocab && used == kd::kQwen38.used) v = kd::candidate_topk_variant(kTopLogits);
    if (n == kd::kTpVocabHalf && (used == kd::kTpVocabHalf || used == kd::kQwen38.used - kd::kTpVocabHalf))
      v = kd::candidate_half_variant(used, kTopLogits);
    return v.empty() || !std::filesystem::exists(kernels::path(v)) ? std::string() : v;
  }
  // the scratch `rows` rows of `n` take at C `c`: stage 1's part [rows][chunks][C][2], then the ids and values
  // [rows][C] each
  static size_t scratch_bytes(uint32_t n, uint32_t rows, uint32_t c = kTopLogits) {
    return size_t(rows) * ((n + kChunk - 1) / kChunk) * c * 2 * 4 + size_t(rows) * c * 8;
  }

  // `c`: the binary's C (its name's K)
  TopLogits(l0::Context& ctx, const std::string& variant, uint32_t n, uint32_t c = kTopLogits)
      : mod_(ctx, kernels::path(variant)), stage1_(mod_, "df_candidate_stage1"), values_(mod_, "df_candidate_values"),
        n_(n), c_(c) {
    stage1_.group_size(256);
    values_.group_size(256);
  }

  // One row read and dropped, at load: df_candidate_stage1 kept its lists in per-thread scratch memory (8 KB a thread),
  // and its first launch on a list after a request has run lost the device (a page fault at address 0) on the B70 -
  // Qwen4 one card, a penalised request (whole rows read) and then one read as candidates. The lists are in registers
  // now; the launch at load stays.
  // `scratch_size`: the scratch's bytes; one smaller than a row's (no read could run) is left alone.
  void warm(l0::CmdList& imm, const void* logits, void* scratch, size_t scratch_size) {
    if (scratch_bytes(n_, 1, c_) > scratch_size) return;
    std::vector<uint32_t> ids(c_);
    std::vector<float> vals(c_);
    read(imm, logits, 1, scratch, 0, ids.data(), vals.data(), c_);
  }

  // rows [0, rows) of `logits` (fp32 [rows][n], device) -> row r's C ids (+ id_base; the kernel's empty places stay
  // 0x7FFFFFFF) at ids[r * stride] and their logits at vals[r * stride]
  void read(l0::CmdList& imm, const void* logits, uint32_t rows, void* scratch, uint32_t id_base, uint32_t* ids,
            float* vals, uint32_t stride) {
    start(imm, logits, rows, scratch);
    finish(imm, id_base, ids, vals, stride);
  }
  // read() in two halves, for an asynchronous immediate list: start appends the kernels and the copy back, finish
  // waits for them and writes the ids and values - two cards' reads run side by side between the two calls.
  void start(l0::CmdList& list, const void* logits, uint32_t rows, void* scratch) {
    rows_ = rows;
    host_.resize(size_t(rows) * c_ * 2);
    record(list, logits, rows, scratch, host_.data());
  }
  // start()'s commands on any list, the rows' ids [rows][C], then their values, copied to `host`
  void record(l0::CmdList& list, const void* logits, uint32_t rows, void* scratch, void* host) {
    uint8_t* part = static_cast<uint8_t*>(scratch);
    uint8_t* out = part + scratch_bytes(n_, rows, c_) - size_t(rows) * c_ * 8;   // ids [rows][C], then values
    stage1_.arg_ptr(0, logits);
    stage1_.arg_ptr(1, part);
    list.launch(stage1_, (n_ + kChunk - 1) / kChunk, rows);
    values_.arg_ptr(0, part);
    values_.arg_ptr(1, out);
    values_.arg_ptr(2, out + size_t(rows) * c_ * 4);
    list.launch(values_, rows);
    list.copy(host, out, size_t(rows) * c_ * 8);
  }
  void finish(l0::CmdList& list, uint32_t id_base, uint32_t* ids, float* vals, uint32_t stride) {
    list.host_synchronize();
    take(host_.data(), rows_, 0, rows_, id_base, ids, vals, stride);
  }
  // rows [r0, r0 + rows) of the `all` rows record() copied to `host`, as read() writes them
  void take(const uint32_t* host, uint32_t all, uint32_t r0, uint32_t rows, uint32_t id_base, uint32_t* ids, float* vals,
            uint32_t stride) const {
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t c = 0; c < c_; ++c) {
        const uint32_t id = host[size_t(r0 + r) * c_ + c];
        ids[size_t(r) * stride + c] = id == kNoId ? id : id + id_base;
        std::memcpy(&vals[size_t(r) * stride + c], &host[(size_t(all) + r0 + r) * c_ + c], 4);
      }
  }
  uint32_t n() const { return n_; }
  uint32_t c() const { return c_; }

 private:
  static constexpr uint32_t kChunk = 4096, kNoId = 0x7FFFFFFFu;   // df_candidate.cl's CH and NO_IDX
  l0::Module mod_;
  l0::Kernel stage1_, values_;
  uint32_t n_, c_;
  uint32_t rows_ = 0;   // the rows start() appended
  std::vector<uint32_t> host_;
};

// A row step's candidate rows read in the step's own submission: the kernels and the copy to host memory as a list
// behind the step's, so the rows are there with the step's fence and the card waits for no second submission.
class StepTopLogits {
 public:
  // The list over rows [0, at least `rows`) of `logits` (`logits_size` bytes, device), recorded at a row count's first
  // use, or null where they or their scratch do not fit. The next submission carries it, and has() then answers.
  l0::CmdList* list(l0::Context& ctx, TopLogits& top, const void* logits, size_t logits_size, uint32_t rows,
                    void* scratch, size_t scratch_size) {
    rows_ = 0;
    const uint32_t most = uint32_t(logits_size / (size_t(top.n()) * 4)), R = std::min(std::bit_ceil(rows), most);
    if (rows == 0 || rows > most || TopLogits::scratch_bytes(top.n(), R, top.c()) > scratch_size) return nullptr;
    auto it = lists_.find(R);
    if (it == lists_.end()) {
      l0::Mem host(ctx, l0::MemKind::Host, size_t(R) * top.c() * 8);
      auto l = l0::CmdList::regular(ctx);
      top.record(l, logits, R, scratch, host.ptr());
      l.close();
      it = lists_.emplace(R, std::pair(std::move(host), std::move(l))).first;
    }
    rows_ = R;
    return &it->second.second;
  }
  void drop() { rows_ = 0; }   // the next submission carries none
  bool has(uint32_t rows) const { return rows != 0 && rows <= rows_; }
  // rows [r0, r0 + rows) of the last submission's, as TopLogits::read writes them
  void take(const TopLogits& top, uint32_t r0, uint32_t rows, uint32_t id_base, uint32_t* ids, float* vals,
            uint32_t stride) const {
    top.take(lists_.at(rows_).first.as<uint32_t>(), rows_, r0, rows, id_base, ids, vals, stride);
  }

 private:
  std::map<uint32_t, std::pair<l0::Mem, l0::CmdList>> lists_;
  uint32_t rows_ = 0;   // the last submission's
};

}  // namespace runtime
