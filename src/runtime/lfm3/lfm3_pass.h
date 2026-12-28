#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "model/lfm3.h"
#include "runtime/lfm3/sequence.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

// d1-Omni-2B's or d1-2B's one pass on one card, bf16: a sequence's state and questions through LFM3's 24 layers at
// once (no cache, no decode - d1 answers at slot rows), the `set` mask on the full layers (a state row sees every row,
// every row the state, a question row its own question), the window of 256 on the sliding ones. Returns the
// final-normed hidden of the rows asked and the tied head's logits at the code slots: over the whole vocabulary, or
// only at the ids each slot asks (an option's softmax reads nothing else; the vocabulary's logsumexp cancels in it).
//
// Audio (d1-Omni-2B): a sequence's media rows (the audio encoder's projected rows, Sequence::media) are written over
// the embedding of their <|audio|> runs right after the gather, on the pass's list; every later launch reads them as
// it reads any row, under both backends.
//
// W8A8 (`w8a8`): every layer linear int8 x int8 from our AutoRound export of the model (loader::lfm3_w8a8_source:
// urakozz/d1-Omni-2B-W8A8-AutoRound or urakozz/d1-2B-W8A8-AutoRound, d1-w8a8.safetensors: the int8 of W R_K per
// output channel, VNNI-4, one slab over all its padded columns), the linear's bf16 input rotated by R_K and quantised
// a row (pf_quant_had), y = acc x row scale x column scale (pf_gemm_i8); the norm before in_proj, q||k||v||gate and
// gate||up writes their rows rotated and quantised itself, the sandwich and that norm in one launch
// (pf_sandwich_norm_quant), and so does the conv before out_proj (lfm3_short_conv_quant). The attention, the norms,
// the conv taps and the head stay bf16.
namespace runtime::lfm3 {

// The rows of a full layer each row sees past the state: [first, end) of its question (rows past the state);
// throws when a question's tokens are not one run.
std::vector<uint32_t> question_spans(const Sequence& s);
// d1's placeholder rule for a sequence's media rows (Sequence::media): each run of rows inside the
// sequence over ids that are all `audio_id`, the runs disjoint and in order, and every `audio_id` of the sequence
// inside one; throws naming the first that is not.
void check_media(const Sequence& s, uint32_t audio_id);

class Pass {
 public:
  static constexpr uint32_t kMaxRows = kPassRows;   // the norms' compiled row stride (kernels::lfm3::kRows)
  Pass(l0::Context& ctx, const std::string& snapshot, bool w8a8 = false);
  bool w8a8() const { return w8a8_; }
  ~Pass();
  const model::Lfm3Desc& desc() const { return d_; }
  Answer run(const Sequence& s);
  // Several sequences in one pass, one after another in the rows (together at most kMaxRows): each answer is bitwise
  // the answer of its sequence's own pass; ms and the profile are the whole pass's.
  std::vector<Answer> run(std::span<const Sequence* const> seqs);
  size_t weight_bytes() const { return weight_bytes_; }
  // The device bytes of a pass of `rows` (reserve's buffers, the head's at `head_rows`) and of the weights as loaded.
  static size_t scratch_bytes(const model::Lfm3Desc& d, uint32_t rows, uint32_t head_rows, bool w8a8);
  static size_t weights_bytes(const model::Lfm3Desc& d, bool w8a8);

 private:
  struct Lin;
  struct Layer;
  void linear(const Lin& w, const l0::Mem* x, uint32_t C, l0::Mem& out, bool silu, bool b16 = false);
  const l0::Mem& signs(uint32_t Kq);
  void reserve(uint32_t rows);
  l0::Mem up(const void* p, size_t bytes);

  l0::Context& ctx_;
  model::Lfm3Desc d_;
  bool w8a8_;
  prefill::Context cx_;
  prefill::KernelCache kc_;
  std::vector<Layer> layers_;
  std::unique_ptr<l0::Mem> embed_, final_norm_, rope_full_, rope_sliding_, ctrl_;
  size_t weight_bytes_ = 0;
  uint32_t audio_id_ = 0;   // config.json's audio_token_id (<|audio|>), 0 for a checkpoint without audio
  // the pass's rows, sized to the longest sequence so far (pad 256)
  uint32_t cap_ = 0;
  std::unique_ptr<l0::Mem> ids_, resid_, x_, part_, y_, h_, aq_, k_, v_, gate_, span_, sumsq_r_, head_x_,
      logits_, xq_, xs_, sk_, seg_;   // sk_: W8A8 split-K's int32 slices; seg_: the row table of several sequences
  std::unique_ptr<l0::Mem> head_idx_, head_w_;   // the head rows then the asked ids (each once); their embedding rows
  std::map<uint32_t, l0::Mem> signs_;   // W8A8: R_K's signs a rotated K
};

}  // namespace runtime::lfm3
