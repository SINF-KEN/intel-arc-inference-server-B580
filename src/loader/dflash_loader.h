#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/dflash_layout.h"
#include "loader/loader.h"   // DeviceWeight, LoadedModel - reused
#include "model/dflash.h"

// a DFlash / DFlash 2 drafter on the card BESIDE a loaded target: its own
// linears, norms, conv bases and codebooks; the target's embedding and lm_head are SHARED - read through the target's
// LoadedModel at capture, never copied. Only the mask row is the drafter's: the target's embedding
// row `mask_id` (copied once at load), or the checkpoint's mask_embedding.safetensors.
//
// The layouts are loader/dflash_layout.h's (the planner's formula); load_drafter asserts its allocations add up to
// loader::dflash_weight_bytes exactly (plus the optional C3 candidate head).
namespace loader {

struct DFlashLayerWeights {
  DeviceWeight qkv, o, gate_up, down;                  // K / N: hidden -> qkv_n, q_n -> hidden, ... (layout.h)
  std::unique_ptr<DeviceWeight> attn_kproj, mlp_kproj; // DFlash 2 only: hidden -> kproj_n
  l0::Mem norms;                                       // fp32 [input_layernorm | post_attention_layernorm][hidden]
};

// DSpine's code bridge (loader/dflash_layout.h: bf16 in every format) and its serial refinement tables.
struct DSpineBridgeWeights {
  std::vector<DeviceWeight> read, write;   // per layer: hidden -> code_size, sel_rank -> hidden
  std::unique_ptr<DeviceWeight> packed;    // code_size -> 3 sel_rank: gate || predecessor_gate || prev
  std::unique_ptr<l0::Mem> bias;           // fp32 [sel_rank]: gate.bias
  std::unique_ptr<l0::Mem> tg, tsv;        // bf16 [vocab][sel_rank], [vocab][2 sel_rank]
};

struct DFlashWeights {
  model::DFlashDesc desc;
  DraftFormat format = DraftFormat::Int8;
  bool packed = false;                               // the checkpoint's own packed int4 linears (DFlashCheckpoint)
  uint32_t target_hidden = 0;
  // optional int4 copy; the exact int8 head stays in target. Shared: the target's greedy verify lists read
  // the 2-bit copy too - runtime::TapDrafter::candidate_head2, or loader::LoadedModel::cand_head when the target has one.
  std::shared_ptr<const DeviceWeight> candidate_head;
  // the 2-bit head with 80 candidates by default; 4 (layout 1) / 64
  // is the int4 form.
  unsigned candidate_bits = 2;                       // 4 (layout 1) or 2 (gemm_sm's layout 3)
  unsigned candidates = 80;                          // re-ranked exactly a row: 64 or 80
  std::unique_ptr<DeviceWeight> fc;                  // taps x target hidden -> hidden
  std::unique_ptr<l0::Mem> hidden_norm, final_norm;  // fp32 [hidden] each
  std::vector<DFlashLayerWeights> layers;
  std::unique_ptr<l0::Mem> qk_norm;                  // fp32 [layers][q | k][head_dim]
  std::unique_ptr<l0::Mem> conv_base;                // DFlash 2: fp32 [layers][attn, mlp][side][tap][hidden]
  std::unique_ptr<DeviceWeight> sel_proj;            // DFlash 2: hidden -> sel_rank
  std::unique_ptr<l0::Mem> pred, succ;               // DFlash 2: bf16 [vocab][sel_rank] each
  std::unique_ptr<DSpineBridgeWeights> bridge;       // DSpine
  std::unique_ptr<l0::Mem> mask_row;                 // fp32 [hidden]
  bool mask_from_checkpoint = false;
  size_t bytes = 0;                                  // body weights plus the optional candidate head
  double seconds = 0, quant_seconds = 0;
  std::string line;                                  // the load line (also printed)
};

// Loads the drafter at `snapshot_or_repo` (resolve_snapshot rules) onto `ctx`'s device beside `target` (loaded on
// the same device). Before a byte is allocated: the host half's checks (config, names, dtypes, shapes,
// dflash_repack.h), the drafter held to the target (model::check_dflash_target + fc's K, against the target's
// lm_head rows). One load line:
//   DFlash drafter: DFlash2DraftModel, 5 layers, taps 5/19/33/47/61, block 8, int8 (quantised at load 3.1 s),
//   mask row from the target's embedding, 2015363072 B, 4.2 s
//
// `tp_rank` 0 / 1 loads that `--parallel tp` card's half beside the card's target (loader::load_tp): the
// descriptor model::dflash_tp_card_desc, every layer linear its piece (loader/dflash_tp_split.h), the rest whole, and
// the candidate head made from the card's vocabulary half of the int8 head (its first id rank x the half's rows).
DFlashWeights load_drafter(l0::Context& ctx, const std::string& snapshot_or_repo, const LoadedModel& target,
                           DraftFormat format, unsigned threads = 0, bool candidate_head = false,
                           unsigned candidate_bits = 2, unsigned candidates = 80, int tp_rank = -1);
// the 2-bit copy (gemm_sm's layout 3, dflash_candidate_head2) of an int8 head on `ctx`'s device, its bytes
// added to `bytes`.
std::shared_ptr<const DeviceWeight> candidate_head2(l0::Context& ctx, const DeviceWeight& int8_head, size_t& bytes);
// The same against a target given by its parts: its descriptor, its lm_head rows and its embedding (bf16
// [rows][hidden] on this device) - what the overload above reads off a LoadedModel; a device test passes a synthetic
// target (tests/runtime/dflash_draft_test.cc).
DFlashWeights load_drafter(l0::Context& ctx, const std::string& snapshot_or_repo, const model::ModelDesc& target,
                           uint32_t target_vocab_rows, const l0::Mem& target_embed, DraftFormat format,
                           unsigned threads = 0, int tp_rank = -1);
// Kolibri DSpark: the same against a target given by its shape (Kolibri-1: model::DFlashTargetShape) and the embedding the
// mask row is read from (the drafter's device's replica). A DSpark drafter's Markov head lands in `pred` / `succ` (bf16
// [vocab][rank], markov_w1 / markov_w2 - df_select V2's codebooks).
DFlashWeights load_drafter(l0::Context& ctx, const std::string& snapshot_or_repo, const model::DFlashTargetShape& target,
                           const l0::Mem& target_embed, DraftFormat format, unsigned threads = 0);

}  // namespace loader
