#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// What d1's one pass (runtime::lfm3::Pass) takes and gives back, apart from the pass itself: the host side of the
// decision routes (runtime/lfm3/decide.h) builds the one and reads the other without a card.
namespace runtime::lfm3 {

inline constexpr uint32_t kPassRows = 65536;   // a sequence's most tokens (the norms' compiled row stride)

// The bf16 rows [n][hidden] that replace the embedding of tokens [at, at + n): a clip's, on the card as the audio encoder
// left them, held by every sequence that reads the clip.
struct MediaRows {
  uint32_t at = 0, n = 0;
  std::shared_ptr<const void> bf16;
};

struct Sequence {
  std::vector<uint32_t> ids;
  uint32_t state_len = 0;
  std::vector<int32_t> question;      // each token's question, -1 on the state; a question's tokens contiguous
  std::vector<uint32_t> slot_rows;    // rows whose hidden is returned
  std::vector<uint32_t> head_rows;    // rows projected through the head (bf16 logits over the vocabulary)
  std::vector<std::vector<uint32_t>> head_ids;   // each head row's asked ids (only their logits), or none: the vocabulary
  uint32_t state_rows = 0;            // rows [0, state_rows) returned as well (pointer reads)
  std::vector<MediaRows> media;   // each <|audio|> run's encoder rows in place of the table's
};

struct Answer {
  std::vector<uint16_t> slot_hidden;    // [slot_rows][2048] bf16
  std::vector<uint16_t> logits;         // [head_rows][vocab] bf16, or each head row's head_ids in order
  std::vector<uint16_t> state_hidden;   // [state_rows][2048] bf16
  double ms = 0;                        // the pass on the card, the head included
  // B70_PREFILL_PROFILE=2: (stage, entry) -> launches, device ms, the pass's launches by the stage they ran in
  // (embed, norm, conv_in, conv, qkvg, attn_prep, flash_full, flash_sliding, conv_out, o_proj, sandwich, w13, w2, head)
  std::map<std::pair<std::string, std::string>, std::pair<size_t, double>> profile;
};

}  // namespace runtime::lfm3
