#pragma once
#include <cstddef>
#include <cstdint>

#include "kernels/tree_desc.h"

namespace runtime {
// A draft tree verified in the 16-row tap list (src/kernels/tree_desc.h says what each field is).
struct TreeDesc {
  uint8_t parent[16];
  uint8_t depth[16];
  uint16_t anc[16];
  uint8_t sched[16][4];   // {row, restore slot, save slot, 0}, TREE_NONE = none
  uint8_t path[16];
  uint32_t rows;
  uint32_t path_n;
};
static_assert(offsetof(TreeDesc, parent) == TREE_PARENT && offsetof(TreeDesc, depth) == TREE_DEPTH &&
                  offsetof(TreeDesc, anc) == TREE_ANC && offsetof(TreeDesc, sched) == TREE_SCHED &&
                  offsetof(TreeDesc, path) == TREE_PATH && offsetof(TreeDesc, rows) == TREE_ROWS &&
                  offsetof(TreeDesc, path_n) == TREE_PATH_N && sizeof(TreeDesc) == TREE_BYTES,
              "TreeDesc and src/kernels/tree_desc.h disagree");

// The ONLY mutable state the host and the captured list share. Lives in
// zeMemAllocShared memory; every kernel that needs position or the current
// token reads it; argmax_stage2 writes out_token/cur_token and advances pos.
// The host writes cur_token[0] before a replay only during prompt ingestion,
// and reads out_token[0] after the fence. Nothing else moves per token.
// 128 B = two cache lines (64 B is too small: its own
// fields need 96); 256 B (the wide rows' ids), 768 B
// (the deep rows' ids), 832 B (the rope shift, the cut rows).
struct Control {
  uint32_t pos;            // KV slot / position of token 0 of this step
  uint32_t n_active;       // tokens in this step (1 in this plan)
  uint32_t cur_token[8];   // input ids for this step
  uint32_t out_token[8];   // argmax outputs
  uint32_t debug_flag;     // check_finite writes first bad layer+1 here (debug builds)
  // the live GDN state slot, 0..MtpBuffers::kSlots-1. Only the
  // SPEC_SLOTS gdn_step variants (the MTP verify lists) read it; everything else
  // uses slot 0 (`gdn_state`) and never looks. 0 whenever MTP is off.
  uint32_t gdn_live;
  // tensor parallel: each card's argmax over its vocabulary half writes the winner's fp32 bits here
  // (tp.cl's tp_argmax_stage2, CTRL_OUTV); the host merges the two cards' rows. Untouched by every other list.
  uint32_t out_value[8];
  // a draft list's softmax max and normaliser (fp32 bits, draft_prob.cl) - the head's probability for
  // its draft is 1 / normaliser. Written only by the draft lists captured with the probability (runtime::build_draft).
  uint32_t draft_stat[2];
  // verify-cost-m8: the one-card verify lists' committed rows (gdn_step.cl, DEFERRED): bits 0..7 the rows the next
  // launch replays, bit 8 the parity they sit in. Engine::commit sets it, Engine::verify clears the count. 0 elsewhere.
  uint32_t gdn_pend;
  // after a 32- / 64-row verify, j + 1 when its accepted rows 16.. must reach the conv ring (gdn_ring_commit.cl
  // copies rows max(16, j - 2) .. j from the conv scratch); 0 otherwise. Engine::commit sets it and runs the copy.
  uint32_t ring_commit;
  // the one-card 16-row verify list's ids (its builds read CTRL_CUR 32 and write CTRL_OUT 48, so the
  // 8-id fields above keep their offsets for every other list): wide_cur[0..15] in, wide_out[0..15] out.
  uint32_t wide_cur[16];
  uint32_t wide_out[16];
  // the 32- and 64-row verify lists' ids (their embed_gather reads CTRL_CUR 64, their argmax writes
  // CTRL_OUT 128; every other list keeps its offsets): deep_cur[0..63] in, deep_out[0..63] out. Qwen3.8-Flash-Next's
  // 16-row list under tp (no deep list there) writes each row's winning value (fp32 bits) to deep_out[0..15].
  // A drafter's engine builds no deep list: its draft tree (the TREE builds' CTRL_TREE 64) takes deep_cur's words.
  union {
    uint32_t deep_cur[64];
    TreeDesc tree;
  };
  uint32_t deep_out[64];
  // The Qwen family's M-RoPE (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B; kernels/mrope.h; the _MR binaries'
  // CTRL_SHIFT = word 192): the rotary position of the token at p is p + rope_shift on every axis - a generated token,
  // a prompt token after the last image (<= 0: an image's rows take fewer positions than they have tokens). 0 for
  // every text request and on the other models. The tokens an image's rows take, and the prompt pass's, have their
  // own positions (runtime::PromptMedia).
  int32_t rope_shift;
  // a verify over several requests (Qwen4ExpEngine::verify_rows, the qwen4_exp row lists): bit r set when row r of
  // the list is no request's pending id or a draft it verifies (a run's rows past its drafts) - q4_moe_plan plans
  // none of its pairs, so the MoE reads no expert for it. 0 everywhere else: every row. cut_rows_hi holds rows 32..63
  // of a 64-row list (q4_moe_plan reads the two words in turn).
  uint32_t cut_rows;
  uint32_t cut_rows_hi;
  uint32_t pad[13];
};
static_assert(sizeof(Control) == 832, "control block is thirteen cache lines");
static_assert(offsetof(Control, rope_shift) == 192 * 4, "src/kernels/CMakeLists.txt's MROPE_DECODE_DEFINES CTRL_SHIFT");
static_assert(offsetof(Control, cut_rows_hi) == offsetof(Control, cut_rows) + 4, "q4_moe_plan's cut[0] / cut[1]");
}  // namespace runtime
