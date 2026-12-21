#pragma once

// The Qwen4 chat format (Qwen/Qwen4-35B-A3B, Qwen/Qwen4-27B): the release's own encoder (encoding_qwen4.py,
// Qwen4ChatEncoder), not a Jinja template. It builds the prompt in pieces: the format's markers (<|im_start|>,
// <|im_end|>, <think>, <tool_call>, the tools prose) are encoded with the added tokens matched, message data
// (content, reasoning, tool schemas, a call's body) as plain text - a "<think>" or "<|im_end|>" a user writes stays
// text. The release's tokenizer-compat/chat_template.jinja renders the same text, but re-encoding that flat string
// matches the markers inside data and merges across piece borders ("." + "\n\n" -> ".\n\n"), so its ids differ.
//
//   reasoning effort   xhigh | high | low | off, written as the first system turn "Reasoning effort is set to <e>.";
//                      default high; off pre-fills the generation's "<think></think>". The request's
//                      chat_template_kwargs.reasoning_effort, else its top-level reasoning_effort;
//                      chat_template_kwargs.enable_thinking false alone is off; enable_thinking true with off, and
//                      false with any other effort, are refused (std::invalid_argument naming both).
//   preserve_thinking  chat_template_kwargs.preserve_thinking (default true, the release's): false drops the
//                      reasoning of every assistant turn before the last user turn.
//   the generation     "<|im_start|>assistant\n<think>" (no newline after it; "<think></think>" with effort off).
//   images             an image part (server::parse_request's form, {"type": "image_url", "image_url": {"url": ...}})
//                      is the special piece "<|vision_start|><|image_pad|><|vision_end|>" in any role's content; one
//                      pad an image, expanded to the image's tokens after the encode (server/images.h).

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/deps.h"

namespace server {

struct Qwen4Controls {
  std::string effort = "high";
  bool preserve_thinking = true;
};

// A request's controls from its chat_template_kwargs (an object, or null) and top-level reasoning_effort (null:
// absent). Throws std::invalid_argument naming the field, or both fields of a conflict.
Qwen4Controls qwen4_controls(const nlohmann::json& kwargs, const nlohmann::json& reasoning_effort);

// The prompt's pieces for `messages` and `tools` (the request's, in their own key order), ending with the generation
// prompt. Throws std::invalid_argument where the release's encoder raises. `images`: the URLs of the image parts in
// the order their pads appear in the prompt (the tool results reordered, as the release's processor harvests them).
// `reasoning_ids`: an assistant message's reasoning as the ids the model wrote, by its index in `messages` (the
// Messages API's signed thinking blocks): written as they are in place of its reasoning text, unless
// preserve_thinking false drops that reasoning.
std::vector<PromptPiece> qwen4_prompt(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                      const Qwen4Controls& controls, std::vector<std::string>* images = nullptr,
                                      const std::map<size_t, std::vector<uint32_t>>* reasoning_ids = nullptr,
                                      size_t* prefix_piece_end = nullptr);

// The ids of a prompt in pieces: each special piece through tok.encode(text, false) (the added tokens matched), each
// other through tok.encode_plain(text), joined. With `memo` (the serial server's prompts, one at a time), the ids of the
// previous prompt's leading pieces that are unchanged are kept, and the memo then holds this prompt's.
struct PieceMemo {
  std::vector<std::pair<PromptPiece, std::vector<uint32_t>>> pieces;
};
template <class Tok>
std::vector<uint32_t> encode_pieces(const Tok& tok, const std::vector<PromptPiece>& pieces, PieceMemo* memo) {
  std::vector<uint32_t> ids;
  size_t kept = 0;
  if (memo) {
    while (kept < pieces.size() && kept < memo->pieces.size() && memo->pieces[kept].first == pieces[kept]) {
      ids.insert(ids.end(), memo->pieces[kept].second.begin(), memo->pieces[kept].second.end());
      ++kept;
    }
    memo->pieces.resize(kept);
  }
  for (size_t i = kept; i < pieces.size(); ++i) {
    std::vector<uint32_t> piece = !pieces[i].ids.empty() ? pieces[i].ids
                                  : pieces[i].special    ? tok.encode(pieces[i].text, false)
                                                         : tok.encode_plain(pieces[i].text);
    ids.insert(ids.end(), piece.begin(), piece.end());
    if (memo) memo->pieces.emplace_back(pieces[i], std::move(piece));
  }
  return ids;
}

}  // namespace server
