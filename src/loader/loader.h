#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/lm_head_int8.h"
#include "loader/quant.h"
#include "loader/small_layout.h"
#include "loader/snapshot.h"
#include "model/model_desc.h"
#include "model/qwen35.h"

namespace loader {

// `LoadedModel::linears` is keyed by (layer, id); tensors that belong to no
// layer (lm_head) use this sentinel instead of a second map.
constexpr uint32_t kTopLevel = 65535;

struct DeviceWeight {
  l0::Mem mem;                 // the canonical bytes on device
  // Layout 0's real, independent f16 [K/64][N] allocation. Null for layout 1
  // (scales are inline in mem) and for bf16 weights. For the int8 `lm_head`
  // it is the fp32 [N] per-row scale allocation.
  std::unique_ptr<l0::Mem> scales;
  model::GemvShape shape;      // K, N, S, layout as the kernel variant needs
  model::WeightKind kind;
};

// A device allocation holding `bytes` from `src`, one immediate copy; upload_u owned.
l0::Mem upload(l0::Context& ctx, l0::CmdList& imm, const void* src, size_t bytes);
std::unique_ptr<l0::Mem> upload_u(l0::Context& ctx, l0::CmdList& imm, const void* src, size_t bytes);

// The family loaders' lm_head [vocab][hidden] bf16 on the card: int8 rows + fp32 scales for gemv_i8w (
// quantise_int8_tiled's seconds into quant_seconds) or bf16 tiles for gemv_bf16. Its bytes are added to `bytes`.
std::unique_ptr<DeviceWeight> upload_lm_head(l0::Context& ctx, l0::CmdList& imm, const uint16_t* w, uint32_t hidden,
                                             uint32_t vocab, bool int8, double& quant_seconds, size_t& bytes);

struct SmallTensors {          // per layer: everything that is not a GEMV weight
  l0::Mem norms;               // input_ln(1+w) ‖ post_ln(1+w) fp32 [2][hidden]
  l0::Mem gdn;                 // the layer-kind block: GDN = conv fp32
                               //   [conv dim][4] ‖ negA fp32 [v-heads] ‖ dt_bias fp32
                               //   [v-heads] ‖ gated-norm plain w bf16 [128] (Qwen3.8:
                               //   conv dim 10240, 48 v-heads);
                               //   FA = q_norm ‖ k_norm (1+w) fp32 [2][256].
                               // Offsets: loader/small_layout.h (one place).
};

// the checkpoint's multi-token-prediction head, loaded only when asked
// (`load(..., mtp = true)`). Its linears are bf16, in gemv_bf16's tiled layout
// (common::repack_bf16_tiled), [N][K] logically, S = 1, layout 0 (a filler for bf16).
// It shares `embed` and the `lm_head` linear with the main model.
struct MtpHead {
  // Shapes from the descriptor; Qwen3.8's in the comments.
  DeviceWeight fc;        // K 2 x hidden 10240 -> N 5120, over cat(pre_fc_norm_embedding(e), pre_fc_norm_hidden(h))
  DeviceWeight qkv;       // K 5120 -> N fa_qkv_n 14336: q_proj (q||gate per head) || k_proj || v_proj
  DeviceWeight o;         // K fa_value_dim 6144 -> N 5120
  // K 5120 -> N 2 x mtp_intermediate 34816, gate/up in alternating
  // 16-column blocks; down K mtp_intermediate 17408 -> N 5120.
  std::unique_ptr<DeviceWeight> gate_up, down;
  l0::Mem norms;          // fp32 (1 + w) [5][hidden], mtp_norm_off below
  l0::Mem fa;             // q_norm || k_norm fp32 (1 + w), the FA block (small_layout.h)
};
// The five RMSNorms inside MtpHead::norms, in row order; row i sits at byte
// i x hidden x 4 (hidden is the descriptor's, 5120 on Qwen3.8).
enum MtpNorm : uint32_t {
  kMtpNormPreE,    // mtp.pre_fc_norm_embedding
  kMtpNormPreH,    // mtp.pre_fc_norm_hidden
  kMtpNormInput,   // mtp.layers.0.input_layernorm
  kMtpNormPost,    // mtp.layers.0.post_attention_layernorm
  kMtpNormFinal,   // mtp.norm
  kMtpNormCount
};
inline size_t mtp_norm_off(const model::ModelDesc& d, MtpNorm n) {
  return size_t(n) * d.hidden * 4;
}
inline size_t mtp_norms_bytes(const model::ModelDesc& d) {
  return size_t(kMtpNormCount) * d.hidden * 4;
}
// The MTP head's tensor count; its bf16 bytes are ModelDesc::mtp_checkpoint_bytes()
// (849,398,784 on Qwen3.8, docs/03: 0.849 GB).
constexpr size_t kMtpTensors = 15;

struct LoadReport {            // printed by load(); asserted by the checkpoint test
  size_t int4_bytes = 0, scale_bytes = 0, bf16_linear_bytes = 0;
  size_t embed_bytes = 0, lm_head_bytes = 0, pad_bytes = 0;
  // Every non-GEMV byte allocated, the RoPE table included. The printed
  // `small` line nets rope out (it is resident but not per-token traffic) and
  // reports it on its own line; total() and this field do not.
  size_t small_bytes = 0;
  // The RoPE table's share of small_bytes (model::Qwen35::rope_table_bytes(max_len)):
  // `total() - rope_bytes` is what the memory planner calls the model's bytes, the
  // part that does not scale with max_len.
  size_t rope_bytes = 0;
  // the MTP head's device bytes (0 unless loaded) - in total(), not in
  // read_per_token (the main step never reads it).
  size_t mtp_bytes = 0;
  size_t mtp_checkpoint_bytes = 0;  // what those came from: desc.mtp_checkpoint_bytes() when loaded
                                    // from an all-bf16 head
  size_t mtp_tensors = 0;           // mtp.* tensors consumed (desc.mtp_checkpoint_tensors() when
                                    // all bf16; an int4 linear counts its qweight and scales)
  size_t total() const;             // the eight byte fields above, + ab_prefill_bytes
                                    // and cand_head_bytes below
  // **`W`, as this load actually measured it** - the bytes a decode step
  // streams: everything in total() except `embed_tokens` (gathered one row per
  // token) and the RoPE table (~256 B per token). It is a FIELD rather than a
  // constant because it is no longer one number: the published checkpoint's
  // bf16 `lm_head` makes it 15.540 GB and a packed one makes it 13.673 GB
  // (both measured 2026-08-26). Anything that divides by W - the MBU line the
  // bench prints, the roofline - has to read it from here, or it reports one
  // checkpoint's efficiency against another's denominator.
  size_t read_per_token = 0;
  size_t unconsumed = 0;            // checkpoint tensors nothing loaded (must be 0)
  // compressed-tensors checkpoints only: the one conversion note load() printed to
  // stderr (loader::ct_conversion_note - the group found, the linears converted, the
  // recommended format). Empty for a GPTQ / auto-round checkpoint.
  std::string quant_note;
  // the host quantisation of an int8 `lm_head` (0 unless LmHeadForm::Int8).
  double lm_head_quant_seconds = 0;
  double seconds = 0;
  // an int4 a||b's bf16 copy for prefill (LoadedModel::ab_prefill, loader/ab.h):
  // resident, in total(), NOT in read_per_token - decode never reads it. 0 when the
  // checkpoint ships a||b bf16 (prefill then reads the decode weight itself).
  size_t ab_prefill_bytes = 0;
  // LoadedModel::cand_head's device bytes when the loader's caller built it (in total(), not per-token).
  size_t cand_head_bytes = 0;
};

struct LoadedModel {
  std::map<std::pair<uint32_t, model::LinearId>, DeviceWeight> linears;  // layer kTopLevel = lm_head
  std::vector<SmallTensors> layer_small;   // [desc->layers]
  l0::Mem embed;                            // bf16 [248320][hidden] row-major (gathered)
  l0::Mem final_norm;                       // pre-lm_head RMSNorm, (1+w) fp32 [hidden]
  l0::Mem rope;                             // fp32 [max_len][2][32] cos/sin pairs
  LoadReport report;
  uint32_t max_len = 0;                     // the RoPE table's length (load, set_max_len)
  // config.json's max_position_embeddings (loader/trained_context.h); 0 = not declared.
  uint32_t trained_max_len = 0;
  std::unique_ptr<MtpHead> mtp;             // null unless load(..., mtp = true)
  // the model this checkpoint is, chosen from config.json's
  // architectures[0] (model::desc_for_architecture). A process-lifetime singleton.
  const model::ModelDesc* desc = nullptr;
  // when the checkpoint ships a||b int4, the
  // linears' (layer, AB) weight is that int4 row (decode binds gemv.cl) and this holds, per
  // GDN layer index, its bf16 copy dequantised once at load by the prefill dequant's
  // arithmetic (loader/ab.h) - what prefill's pf_ab_proj reads. Empty when a||b is bf16.
  std::map<uint32_t, DeviceWeight> ab_prefill;
  // a 2-bit copy of the int8 lm_head (gemm_sm's layout 3, loader::candidate_head2; Qwen3.8: 357,580,800 B)
  // that a one-card engine's greedy verify lists scan for candidates before rescoring them on the int8 head. Built
  // beside the MTP head by the CLI (cli::dflash::main_candidate_head, in report.cand_head_bytes), or a DFlash drafter's
  // own (runtime::TapDrafter::candidate_head2, shared). Null: every verify runs the full head.
  std::shared_ptr<const DeviceWeight> cand_head;
  // Not the checkpoint's: a vision tower is loaded (`--vision`), so an engine over this model binds the M-RoPE builds
  // of the target's attention writers (kernels::attn_prep_variant's `mr`) and stages every prompt chunk's rotary
  // positions; false binds the plain writers at index positions. Set by the caller before the engine is built.
  bool mrope = false;
};

// The bf16 a||b weight prefill's pf_ab_proj reads for GDN layer `layer`: the int4
// checkpoint's dequantised copy (LoadedModel::ab_prefill), or the bf16 decode weight itself.
inline const DeviceWeight& prefill_ab(const LoadedModel& m, uint32_t layer) {
  const DeviceWeight& w = m.linears.at({layer, model::LinearId::AB});
  return w.kind == model::WeightKind::Int4 ? m.ab_prefill.at(layer) : w;
}

// Only the small tensors, a||b and the BF16 head live on the card. embed is
// host staging for the gathered rows. The stream supplies the remaining linears.
class SafetensorsSet;
LoadedModel load_stream_base(l0::Context& ctx, const std::string& snap, const SafetensorsSet& set,
                             uint32_t max_len, uint32_t chunk, bool skip_lm_head = false);

// Refuse bad configuration or missing model files before the CLI enumerates GPUs.
const model::ModelDesc& check_checkpoint(const std::string& snapshot_dir, uint32_t max_len, bool tp);

// Loads the qwen3_5 checkpoint at `snapshot_or_repo` (resolve_snapshot rules)
// into ctx's device. Skips model.visual.* and (v1) mtp.*. Strips the
// "model.language_model." prefix so model::Qwen35's layer-relative names bind.
// Asserts quant invariants and the doc-03 shape table; throws by name on any
// mismatch. max_len sizes the RoPE table only (default 16384); it must be at least 1
// and at most config.json's max_position_embeddings (positions the model
// was never trained on are refused here, before a byte is read). Whether the KV cache
// at that max_len FITS is not the loader's question - runtime/memory_plan.h answers it
// from the loaded bytes.
// `mtp`: also load the MTP head into LoadedModel::mtp. Without it the
// head's tensors are skipped by name, counted, and never read - exactly as before.
// `lm_head`: Checkpoint loads the head as shipped; Int8 quantises a bf16
// head to int8 rows + fp32 row scales on the host (loader/lm_head_int8.h) and throws
// if the checkpoint's head is not bf16.
LoadedModel load(l0::Context& ctx, const std::string& snapshot_or_repo, uint32_t max_len = 16384,
                 bool mtp = false, LmHeadForm lm_head = LmHeadForm::Checkpoint);

// `--max-len auto`: the planner needs the loaded byte count, and load()
// needs a max_len. So auto loads at a small max_len, plans, and then re-tables the
// model here: a RoPE table of `max_len` positions is built and uploaded, the old one is
// freed, and m.max_len / m.report (small_bytes, rope_bytes) say so - exactly what
// load(..., max_len) would have produced. Same bound as load(): 1..trained_max_len.
// **Only before anything has captured `m.rope.ptr()`** - before the Engine is built:
// a captured list bakes the old pointer. Nothing reads the table's length from the
// allocation; every kernel indexes it by position (capture.cc, prefill/step.cc).
// `longest`: under sequence slots the table spans the slots' sum, but a slot counts its positions from 0, so the
// trained-context bound holds the longest slot instead (0: max_len itself).
void set_max_len(l0::Context& ctx, LoadedModel& m, uint32_t max_len, uint32_t longest = 0);

// --- tensor parallel (`--parallel tp`) -----------------------------------------------------------------
//
// One card's slice of the checkpoint, loaded straight onto that card (no whole-model load first): `desc` is
// model::tp_card_desc(one, crossing) and every linear is the one-card fused linear's slice, through the column map
// load() builds for the one-card row - column-parallel rows (qkv||z, q||k||v, gate||up, the head) take the card's
// columns (its heads' q, k, v, z / q||gate, k, v; its contiguous half of the 16-column interleave; its vocabulary
// half), row-parallel rows (out_proj, o_proj, down) take the card's K rows (the qweight / scales pointers offset by
// rank x K/2 rows), a||b (bf16) its v-heads' rows of in_proj_a and in_proj_b, zero-padded to 128 as one card's. The
// GDN small tensors take the card's conv channels (q, k, v) and v-heads (A_log, dt_bias); norms, q_norm / k_norm,
// the gated norm, the embedding, the final norm and the RoPE table are whole on both cards. So every device byte
// of a card is a byte of the one-card repack (tests/loader/tp_slice_test.cc) and the two cards' int4 bytes sum to
// one card's. The checkpoint's a||b must be bf16 (Qwen3.8's). `mtp` loads the MTP head WHOLE on the card
// (LoadedModel::mtp at the checkpoint's one-card shapes - both cards hold the same head and run it on the same
// residual).
struct TpSlice {
  uint32_t rank = 0;
  model::TpCrossing crossing = model::TpCrossing::Slices;
};
LoadedModel load_tp(l0::Context& ctx, const std::string& snapshot_or_repo, const TpSlice& tp,
                    uint32_t max_len = 16384, LmHeadForm lm_head = LmHeadForm::Checkpoint, bool mtp = false);

// The slicing rules as host functions (load_tp's, and tp_slice_test's on a synthetic checkpoint): the one-card
// fused column indices card `rank` takes of a column-parallel linear, in the card's column order; and the source
// element indices of a small tensor (`name` layer-relative, e.g. "linear_attn.conv1d.weight"), or an empty vector
// when the card takes it whole.
std::vector<uint32_t> tp_columns(const model::ModelDesc& one, model::LinearId id, uint32_t rank);
std::vector<uint32_t> tp_small_elems(const model::ModelDesc& one, const std::string& name, uint32_t rank);
// True for the row-parallel linears (their K is split; an all-reduce follows them).
bool tp_row_parallel(model::LinearId id);

}  // namespace loader
