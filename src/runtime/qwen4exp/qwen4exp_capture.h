#pragma once
#include <span>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/qwen4exp_loader.h"
#include "runtime/capture.h"   // CapturedStep - the same records
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_cpu_experts.h"

// one device's Qwen3.8-Flash-Next decode step, captured once and replayed per token - Kolibri's
// arrangement (runtime/kolibri/kolibri_capture.h: a straight walk, every per-token value read from
// runtime::Control at execution, the expert ids and the QSA selections produced and consumed on the device,
// the PLE rows read from host USM by an index the device computes) over the device's layers [first, end).
//
// **The pending combine.** The residual H (4 streams x 2560 bf16) is materialised only by the combines: a
// block's output y and its inject weights are folded into H by the NEXT q4_hc_combine_norm (vLLM's fusion), so
// the walk carries what is pending - the embedding (layer 0: _E), a mixer's GEMV slices (_S<S>), the MoE's y
// (_Y) or nothing (_X) - into the next combine; the PLE layer materialises it with a combine-only _Y_NN. One gated
// residual = combine_norm, the down||inject gemv_bf16, up_mix:
//
//   device 0     embed_gather (into x; layer 0's combine _E repeats it into the 4 streams)
//   GDN layer    hc(attn) [3] - qkv||z GEMV, a||b gemv_bf16, gdn_step, prep_gated_head _SIG, out_proj GEMV -
//                hc(mlp) [3] - router gemv_bf16, q4_route, q4_moe_gate_up, q4_moe_down                     15
//   QSA layer    hc(attn) [3] - q||gate||k||v GEMV, indexer gemv_bf16, attn_prep _Q24KV2, q4_qsa_prep,
//                q4_qsa_score, q4_qsa_select, q4_qsa_attn + q4_qsa_reduce, o_proj GEMV -
//                hc(mlp) [3] - the MoE's 4                                                                19
//   PLE layer    + combine_norm _Y_NN, q4_ple_gather, key||value gemv_bf16, q4_ple_block; its attn side's
//                combine is _X                                                                            + 4
//   last device  the final mixer (combine_norm _Y, gemv_bf16 {10240, 320}, up_mix), lm_head, argmax x 2       6
// 779 launches at 48 layers on one card (runtime::qwen4exp::decode_launches), asserted per device at capture.
//
// **Injected selections** (`injected` non-null; debug run): every QSA layer reads its list from the
// host-USM rows [qsa layers][M][kListRow] the caller writes before each replay, and q4_qsa_score / _select are not
// in the list (2 launches fewer a QSA layer).
//
// tap (debug): H copied to tap row l right after the combine that materialises layer l's output (the next
// layer's first combine, the PLE prologue's, or the final mixer's) - the reference's H.L<l>.
//
// **lists** (`spec.kind`; runtime/engine.h's draft / verify / commit contracts):
//   Verify at M = k + 1 rows, every device: the decode list at M rows (Control::cur_token[0..M) the ids, positions
//     pos .. pos + M - 1; every kernel row-independent - the verify row r IS the M = 1 step at its position)
//     with gdn_step_defer_M<M>_G1 (the rows the last commit left replayed into the state
//     first, the M rows' recurrence inputs into the other parity of the pending rows, no per-row state) and, on the PLE
//     layer at M > 1, q4_pf_ple's gate / conv / ring at C = 4 for q4_ple_block; on the
//     last device the final mixer, lm_head and argmax at M (out_token[0..M), pos += M), then a copy of the M
//     pre-mixer rows of H into the head's hh rows 1..M, then the head's KV pass over the M rows - positions pos - 1 ..
//     pos + M - 2 (the head's Control), inputs (hh[r], cur_token[r]) = (R_{pos-1+r}, t_{pos+r}): q4_mtp_norm,
//     fc_embedding, fc_hidden (one M = 4 GEMV a row), q4_mtp_fuse, the attn side's gated residual (_X), q||gate||k||v,
//     the indexer, attn_prep (the head's K / V) and q4_qsa_prep (its tail ring, its compressed keys):
//     the head's KV is written for every position the main model has;
//   Draft step i (the last device, M = 1, the head's Control: position pos - 1 + i): q4_mtp_norm over R = hh row 0
//     (step 0) or the previous step's pre-mixer H (b.H, which its final mixer's combine materialised) and the head
//     Control's cur_token[0], the fc's, q4_mtp_fuse, the head's QSA layer - q4_qsa_score / _select into the head's
//     list on step 0, steps 1.. attend step 0's list as it is
// - and MoE (bf16 dense and shared, int4 experts), its own final mixer (b.H = the head's pre-mixer H:
//     the next step's R), lm_head into the head's logits row i, argmax into the head's Control (out_token[0],
//     cur_token[0], pos + 1), then the row's softmax max and normaliser into its draft_stat (draft_prob.cl:
//     the head's probability for the per-step K).
//   GdnFlush (every device): the DEFERRED gdn_step of each of the device's GDN layers at M = 1, run at
//     n_active 0 - the committed rows replayed into the state, nothing else; one launch a GDN layer.
//   Wide (every device; under tp each card): the verify list at kWideRows = 16 rows for prompt lookup's long runs, its
//     ids in Control::wide_cur / wide_out (tp: each card's half's winners, their values in deep_out; the host merges). A row past the accepted ones must not leave anything the next step reads, so
//     the list writes no ring slot: each QSA layer's indexer rows go to its own rows of wide_idx and its prep is
//     q4_qsa.cl's prefill form (no tail write; the blocks it completes read their older raw keys from the ring), the
//     PLE gather is the prefill form (ids from wide_cur) and the PLE block q4_pf_ple's gate and conv at C = 16; the GDN
//     step is the DEFERRED build (its conv ring is 32 deep), K / V and the compressed keys are per position (a
//     rejected row's are rewritten before any row reads them). The MoE is the union read (with `cpu`, its CPU route;
//     tp: the card's halves, the two cards' partials summed between the down and the finish over the list's own
//     crossings - the Q4TpBinding's link / moe are the 16-row ones). The 8-row lists (one card or tp, M = 5..8
//     rows: the DFlash drafter's 4..7 drafts) are this form at M rows, their ids in Control::cur_token / out_token (8
//     slots; tp: the winners' values in out_value) and the engine's copy in wide_cur (the PLE gather's and the
//     commit's), without the head's KV pass beside the drafter (tp: over the 16-row lists' crossings).
//     At the shape set's hc_tail_rows (q4m's 16 rows) a normed combine after the MoE's finish (and under tp after
//     tp_sum) runs in that launch (the _HCT forms, q4_hc_tail.h: one launch fewer a gated residual, the same bits).
//   WideCommit (every device): after commit(j) of a Wide list, the ring writes of rows 0..j - q4_qsa_ring of every QSA
//     layer from its wide_idx rows, q4_pf_ple_ring on the PLE layer's device, and the head's q4_qsa_ring from the
//     head pass's indexer rows (b.idx_f32, which only the head pass writes in the Wide list) on the last device (tp:
//     both cards' QSA and PLE rings, the head's on its card).
// The launch counts are runtime::qwen4exp's verify_device_launches / draft_launches, asserted at capture.
namespace runtime::qwen4exp {

// Wide: the 16-row verify list (M = kWideRows) and the 8-row ones (M = 5..kDfRows); WideCommit: their commit list -
// the accepted rows' ring writes.
enum class ListKind { Decode, Verify, Draft, GdnFlush, Wide, WideCommit };
struct MtpBinding;
// A request's rows in a verify over several requests (ListSpec::runs): its buffers (Control, state, KV through its page
// table, its own verify scratch) and its head's. `rows`: kVerifyRows, or beside the drafter kDfRows - the run's own
// parts then the 8-row list's wide forms (no ring slot written: its commit list writes them; its indexer rows through
// its buffers' wide rows, its ids in its Control's wide_cur).
struct RowRun {
  Qwen4ExpBuffers* b = nullptr;
  const MtpBinding* mtp = nullptr;
  uint32_t rows = kVerifyRows;
};
inline constexpr uint32_t kHTapCombines = 128;   // ListSpec::h_tap's slots
struct ListSpec {
  ListKind kind = ListKind::Decode;
  uint32_t M = 1;        // Verify: 1..kVerifyRows; Wide: kWideRows or 5..kDfRows; Decode / Draft: 1
  uint32_t draft = 0;    // Draft: the step index (0 reads hh row 0, later steps the previous step's H)
  bool select = true;    // Draft: whether the step scores and selects (step 0; every step under `fresh`)
  // the dense int4 projections and the int8 head bind gemm_sm at M >= 2 (runtime::gemv_kind, as Qwen3.8's
  // capture; kSmallMTuning's Flash-Next rows), gemv / gemv_i8w at M = 1. `opt.force_linear` is the tests' / probes'
  // override only (Gemv: the verify rows bitwise the plain steps, the earlier binding).
  CaptureOptions opt;
  // Probes only: launch i signals prof->events[i] (runtime/capture.h's ProfileEvents; observes only).
  ProfileEvents* prof = nullptr;
  // Diagnosis only (one card, Verify): H copied after every combine, in walk order, into bf16 h_tap[c][M][hc_n]
  // (Qwen4ExpEngine::verify_h; at most kHTapCombines).
  void* h_tap = nullptr;
  // Decode / Verify, one card or tp: each MoE layer with a host mirror hands its host-RAM experts
  // to the CPU (qwen4exp_cpu_experts.h: the copies out, `ready`, gate||up _CPU, the wait on `done`, down _CPU); `card` is
  // this list's part (tp: its rank).
  const CpuExperts* cpu = nullptr;
  uint32_t card = 0;
  // WideCommit: the host Controls its launches read - the main model's {pos, n_active} = {the verify's pos, j + 1} and
  // the verify's wide_cur (the accepted rows' ids, the PLE ring's), and (the last device) the head's {pos - 1, j + 1};
  // the engine writes them before each commit. The list reads no other Control, so it may ride a later submission.
  void* commit_ctl = nullptr;
  void* commit_hctl = nullptr;
  // Verify or Wide, one card, with the DFlash drafter in place of the MTP head (runtime/tap_drafter.h): after the
  // combine that materialises layer l's output, for each l in `df_layers` this device holds, tap_mean writes the mean
  // of H's four streams of the list's M rows into `df_taps` (bf16 [rows][df_layers.size()][hidden], row r at its
  // offset, tap t at t x hidden) - or,
  // where the taps are read at the next layer's attention input (kernels::qwen4exp::taps_at_read), the device holding
  // layer l + 1 copies that layer's x rows there. Such a
  // list has no head's KV pass and needs no MtpBinding.
  void* df_taps = nullptr;
  const std::vector<uint32_t>* df_layers = nullptr;
  // Verify over several requests (one card, the MTP head): `runs`, each kVerifyRows rows (a request's pending id and
  // its drafts), back to back from row 0 of the buffers build() is given; M is kWideRows (the Control's n_active the
  // runs' rows, the hyper-connections idle past them; the binaries are the 16-row list's). The
  // embedding, the hyper-connections, every linear, the router, the MoE (the union read) and the head's logits run once
  // over every row; each run's PLE block, GDN step, attention (its pages, its indexer) and head's KV pass run at
  // kVerifyRows rows on its own buffers - the launches of its own verify list, so each run is bitwise its own verify.
  std::span<const RowRun> runs;
  // ... whose rows all end at this position at most (0: the context): the indexer's scoring launches the work-groups that
  // many positions' blocks fill. At a context of 1M the empty ones took 3.4 ms of a 64-row list's 36.
  uint32_t reach = 0;
};
// The head's pieces the Verify / Draft lists bind (the last device).
struct MtpBinding {
  Qwen4ExpMtpBuffers* bufs = nullptr;
  const void* embed = nullptr;   // the embedding table (host RAM)
};

// a tensor-parallel card's decode list (`tp` non-null; Decode, M = 1, flash attention). The buffers are
// the card's (Qwen4ExpBuffers over `card` = model::q4_tp_card at one card's placement, device 0); the walk is one
// card's over every layer, at the card's widths, with Qwen3.8's crossing (runtime::TpLink, src/kernels/tp.cl) after
// each row-parallel linear, in the slices form (out_proj / o_proj's gemv pushes the card's raw slices into the peer's
// landing buffer, tp_send folded into it; tp_sum waits for the peer's): out_proj / o_proj run at split-K 2 over the card's K half - one card's slices 2r,
// 2r + 1 - and tp_sum adds card 0's two then card 1's into one row (one card's S4 chain), which the next combine folds
// as one slice (_S1); the MoE's down writes each slot's dot over the card's K half (MOE_TP_PART: one card's two DN_KS
// partials) into `slots` and sends it to the peer's landing (`moe`, tp.cl's protocol inside the down), and
// q4_moe_finish waits for the peer's, adds them slot by slot and runs the down's epilogue into y. So every
// value is one card's, bit for bit. Everything
// replicated (the hyper-connections, router and route, the indexer and selection, the PLE) runs on both cards on the
// same bits, so both cards hold the same H. `embed`: the table both cards gather from (in host RAM). The head: the card's vocabulary half and tp_argmax's two stages (Control::out_token / out_value; the
// host merges). Launches: tp_device_launches.
// MTP under tp (`spec.kind` Verify / Draft with `mtp`): the verify list at M rows is the decode list's
// walk at M (the GDN slots build, the PLE layer's q4_pf_ple at M > 1, the crossings at M rows, the gemv linears: every
// row the M = 1 step's arithmetic), the head's vocabulary half and tp_argmax at M (the host merges each row); the head's
// card (part.mtp: card 1) adds the head's KV pass. A draft step on the head's card is at one card's shapes
// (its buffers' scratch is one card's: Qwen4ExpBuffers' `scratch`) up to the head's final mixer, then `draft_ready`
// signalled (its x is the step's normed row), the card's vocabulary half and tp_argmax into the head's Control. On
// the other card a draft step is the head's other half only: wait for `draft_ready`, the peer's x copied in, gemv_i8w
// and tp_argmax into `draft_ctl` (kTpDraftHeadLaunches). Each card's draft step ends with its half's draft_prob (the
// softmax max and normaliser into its Control's draft_stat; the host merges the two).
struct Q4TpBinding {
  const runtime::TpLink* link = nullptr;   // out_proj / o_proj's crossing (and the head's rank, vocabulary half)
  const runtime::TpLink* moe = nullptr;    // the MoE's crossing (its own landing buffer and counters)
  const model::Qwen4ExpDesc* card = nullptr;
  const void* embed = nullptr;
  void* slots = nullptr;                   // fp32 [11][rows][2560]: the MoE's slots
  ze_event_handle_t draft_ready = nullptr; // the head's card signals, the other card waits (draft steps)
  const void* peer_x = nullptr;            // the head card's x (the other card's draft step reads it over peer access)
  void* draft_ctl = nullptr;               // the other card's draft Control (its half's winner)
  // an int3 layer's SwiGLU rotation (q4_exp_rot.cl ROT_TP): the block across the cut crosses through these mailboxes,
  // u32 [rows][10][64] - the card puts into the peer's and takes (and zeroes) its own (null: no int3 layer)
  void* rot_box = nullptr;
  void* peer_rot_box = nullptr;
};

CapturedStep build(l0::Context& ctx, const loader::Q4LoadedModel& m, const loader::Q4DevicePart& part,
                   Qwen4ExpBuffers& b, l0::Mem* tap = nullptr,
                   const l0::Mem* injected = nullptr, const ListSpec& spec = {}, const MtpBinding* mtp = nullptr,
                   const Q4TpBinding* tp = nullptr);

// of `routes` (u32 [layers][32]: the last plain step's route rows, read_routes()), the routed
// experts part P's layers read from host memory - each route's gate||up entry of P's expert table as it stands (read
// back through `imm`; a lent copy points into VRAM) inside the layer's host mirror. 0 without the table form.
uint32_t step_misses(l0::CmdList& imm, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& d,
                     const std::vector<uint32_t>& routes);

std::vector<uint64_t> read_expert_samples(l0::Context& ctx, l0::CmdList& imm, const loader::Q4DevicePart& part);

}  // namespace runtime::qwen4exp
