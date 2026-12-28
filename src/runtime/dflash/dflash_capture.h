#pragma once
#include <cstdint>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/dflash_loader.h"
#include "loader/loader.h"
#include "runtime/capture.h"   // CapturedStep - the same record
#include "runtime/dflash/dflash_buffers.h"
#include "runtime/tap_drafter.h"   // the prefill types project_wide takes

// the DFlash drafter's two lists, each captured once and replayed:
//
// **The draft list** (build_dflash_draft): one block of M = 8 rows at the anchor's position p = ctrl.pos, the anchor
// ctrl.cur_token[0], K = dctl.k drafts (1..7: rows past K are computed and masked - one list for every K), the
// walk's temperature and seed from dctl. Writes the K drafts into ctrl.cur_token[1..K] (what the verify list reads)
// and the readback (DFlashDraftOut: per row the 16 candidates - real ids -, their head logits, the
// selector's scores, the choice). In order (dflash_sizes.h draft_launches: 87 for Qwen3.8's DFlash 2 drafter):
//   df_embed (the target's embedding row of the anchor, the mask row, x input_embedding_scale)
//   per layer   df_norm (input_layernorm) - [v2: attention_conv's kernel projection GEMV, df_conv_prep] - q||k||v
//               GEMV - df_qkv_prep (q / k norms, RoPE at p + r; the block's K / V stay in kb / vb) - df_attn_part +
//               df_attn_reduce (the ring's window + the block, non-causal) - o GEMV - df_conv_add (v1: df_add) -
//               df_norm (post_attention_layernorm) - [v2: mlp_conv's kernel projection, df_conv_prep] - gate||up
//               GEMV - df_silu_mul - down GEMV - df_conv_add (v1: df_add)
//   df_norm (the final norm) - the TARGET's lm_head over rows 1..7 (gemm_sm_i8w / gemv_bf16 at M 7) -
//   df_topk_stage1/2 (the vocab mask) - [v2: the selector's hidden_projection GEMV] - df_select
//
// **The projection list** (build_dflash_project): dctl.proj_n <= 8 tap rows (DFlashBuffers::taps, bf16
// [8][taps x target hidden]) at positions dctl.proj_pos .. + proj_n - 1 into the ring: fc GEMV, df_norm (hidden_norm),
// per layer the k||v rows of its q||k||v weight (the same weight the block uses - no copy), df_ctx_store (k_norm,
// RoPE, bf16, slot pos % ring; rows past proj_n are not stored). 8 launches. It is DFlash's commit-side projection of
// the committed rows and its prefill tail; here it is how a test or the DFlash reference tool fills the ring.
//
// **The projection at prefill width** (project_wide; runtime/tap_drafter.h has the contract): a prompt's staged tap
// rows, any count up to the prefill chunk cap, in one pass over the weights - the same walk with every linear on
// pf_gemm (slabs of its columns from df_w_slab_i8 / df_w_slab_q4 / df_w_slab_bf16) and df_w_norm / df_w_ctx_store
// (src/kernels/dflash/df_proj_wide.cl) around them. int8, int4 and bf16.
//
// The drafter's embedding and head are the TARGET's: DFlashTarget points at them.
namespace runtime::dflash {

struct DFlashTarget {
  const l0::Mem* embed = nullptr;               // bf16 [rows][hidden]
  const loader::DeviceWeight* head = nullptr;   // the lm_head (int8 or bf16)
  uint32_t vocab_rows = 0;                      // the full head's rows (the codebooks' rows)
  uint32_t vocab_used = 0;                      // ids below it are tokens (the full head's mask)
  uint32_t head_rows() const { return head ? head->shape.N : 0; }
};
DFlashTarget dflash_target(const loader::LoadedModel& m);

// the int8 linears (the block's M = 8, the int8 head's 7 rows) bind gemm_sm_i8w (gemm_sm.cl, kSmallMTuning's
// kSmDraft8 / kSmDraft7 rows and Qwen3.8's head row) - the lists are M >= 2, runtime::gemv_kind's rule; the bf16 forms
// stay gemv_bf16. `opt.force_linear` Gemv (tests and probes only) binds gemv_i8w.
// `opt.profile`: per-launch timestamps, reset by the caller before each replay. One ProfileEvents per live list;
// signals add overhead, so profile families separately from the uninstrumented lists' wall timings.
CapturedStep build_dflash_draft(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                DFlashBuffers& b, const l0::Mem& control, const CaptureOptions& opt = {});
// `session` - the drafter session the list binds (DFlashBuffers::session: its control block, readback,
// ring and taps; 0 the buffers' own); a further slot's draft list binds that slot's Control (`control`, a
// runtime::Control in the engine's slot block). Weights and scratch are shared by every session.
CapturedStep build_dflash_draft(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                DFlashBuffers& b, const void* control, uint32_t session, const CaptureOptions& opt = {});
// the batched draft: one block a slot of `controls` (the engine's slots, 2..4; slot z = session z), the rows
// and each block's anchor, pos, K, temperature and seed from DFlashBuffers::seqs (set_draft_rows); the same walk with the
// block-aware launches in their SEQS form (df_embed, the convolutions, df_qkv_prep, df_attn_part / reduce, df_select:
// each block's drafts into its slot's Control and its session's readback). draft_launches(d) launches. `rows`:
// the list's M - kM, or kSeqsRowsHalf / kSeqsRows (the int4 drafter with the 2-bit candidate head, its head at the
// rows - 1 rows past row 0; the scratch sized for it, DFlashBuffers::draft_rows); the blocks packed into its 8-row
// blocks (runtime/dflash/dflash_rows.h).
CapturedStep build_dflash_draft_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                     DFlashBuffers& b, const std::vector<const void*>& controls,
                                     const CaptureOptions& opt = {}, uint32_t rows = kernels::dflash::kM,
                                     uint32_t z0 = 0);
// the rows projection: build_dflash_project's walk over DFlashBuffers::rows_taps (the row lists' taps), its
// ring store in the SEQS form - each row of DFlashBuffers::proj_seqs' slots committed into that slot's session ring.
// `rows`: kM, or kSeqsRows (the int4 drafter's) - the row steps' rows it projects. Over every one of the `slots`
// sessions (block z is session z; past kSeqs the store binds eight rings, runtime::dflash::proj_blocks); past
// kSeqsWide sessions `half` h's `slots` from session 8 h, its row taps from row kSeqsRows h.
CapturedStep build_dflash_project_rows(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                       uint32_t slots, const CaptureOptions& opt = {},
                                       uint32_t rows = kernels::dflash::kM, uint32_t half = 0);
// ... past kSeqsWide sessions also over any `sessions` of them (up to kSeqsWide; block z is session sessions[z]), whose
// rows are anywhere in the row taps' first `rows`: a step whose requests are in no one half. Its table is `image`'s of
// the two, so two such lists may follow one another.
CapturedStep build_dflash_project_rows_of(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                          std::span<const uint32_t> sessions, uint32_t image,
                                          const CaptureOptions& opt = {}, uint32_t rows = kernels::dflash::kSeqsRows);
CapturedStep build_dflash_project(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                  const CaptureOptions& opt = {}, uint32_t session = 0);
bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const loader::DFlashWeights& w,
                  DFlashBuffers& b, const void* taps, uint32_t pos, uint32_t n, uint32_t session = 0);
// the same in TapDrafter::WideScratch (the PrefillScratch form names its partials past the rows step_head still
// reads, its x and its slab buffer at the chunk cap); false when the drafter's hidden has no df_proj_wide binary
bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, const TapDrafter::WideScratch& s,
                  const loader::DFlashWeights& w, DFlashBuffers& b, const void* taps, uint32_t pos, uint32_t n,
                  uint32_t session = 0);

// the draft split over two cards (Qwen3.8-Flash-Next tp: the drafter's layers beside card 0's free memory, the whole
// int8 head the rerank reads on card 1). `DFlashHeadSide`: the head card's own rows the head's list reads - x (the
// final norm's rows, as DFlashBuffers::x), the candidates, cand / unary / hid (DFlashBuffers' shapes).
//   build_dflash_draft_layers  on the layers' card: build_dflash_draft's walk up to the candidates (df_candidate_select2),
//                              then x and the candidates copied into the head side; draft_launches - head_launches.
//   build_dflash_draft_head    on the head's card: df_rerank over the head side, (v2) the selector's projection and
//                              df_select - drafts into `control` (the head card's), the control block and readback
//                              read and written in `b`'s session on the layers' card. head_launches.
// Run the layers' list, then the head's after it (the batched pair is submitted together: DFlashHeadSide::rows_ready);
// the projection list stays on the layers' card. `session`: the
// drafter session both lists bind (DFlashBuffers::session; 0 the buffers' own), `control` its request's Control on
// that list's card; the head side's rows are scratch every session shares.
// With `heads` (`--parallel tp`: each card's int8 vocabulary half of the target head, rows [124160 r, + 124160)) the
// candidate head is split by those halves, the two cards' halves at once (one block, not the batched form):
//   layers  after the final norm, x into the head side and `x_ready` signalled; the 2-bit pass over card 0's rows (the
//           whole copy's first half), its 64 candidates a row and their rescore on its half - its top 16 a row into the
//           head side's cand0 / unary0 - and `c_ready` signalled. draft_launches - head_launches + 2.
//   head    waits for `x_ready`; the same over card 1's rows (`rows1`, the copy's second half; its own logits, tpart
//           and candidates) into cand1 / unary1; waits for `c_ready`; df_rerank_merge of the two halves' 16 into
//           cand / unary, then the selector as above. head_launches + 4.
// So the head's list is submitted beside the layers' (it waits on the device), and the merged 16 are the whole head's
// rescore over the union of both halves' 64: a superset of the one-card form's 64 candidates.
struct DFlashHeadSide {
  l0::Mem *x = nullptr, *candidate = nullptr, *cand = nullptr, *unary = nullptr, *hid = nullptr;
  const loader::DeviceWeight* heads[2] = {};
  const l0::Mem* rows1 = nullptr;
  l0::Mem *logits = nullptr, *tpart = nullptr, *cand0 = nullptr, *unary0 = nullptr, *cand1 = nullptr,
          *unary1 = nullptr;
  ze_event_handle_t x_ready = nullptr, c_ready = nullptr;
  // the batched draft's row table on the head's card (DFlashBuffers::seqs is the layers' card's) and the host's image of
  // it, which the head's list copies in
  l0::Mem *seqs = nullptr, *seqs_host = nullptr;
  // the batched draft: its row table on the layers' card with its host image (null: DFlashBuffers::seqs), and the event the layers' list
  // signals once x and the candidates are on the head's card, which the head's list waits for on the device
  l0::Mem *layers_seqs = nullptr, *layers_seqs_host = nullptr;
  ze_event_handle_t rows_ready = nullptr;
  bool halves() const { return heads[0] != nullptr; }
};
CapturedStep build_dflash_draft_layers(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                       DFlashBuffers& b, const l0::Mem& control, const DFlashHeadSide& hs,
                                       uint32_t session = 0, const CaptureOptions& opt = {});
CapturedStep build_dflash_draft_head(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                     DFlashBuffers& b, const l0::Mem& control, const DFlashHeadSide& hs,
                                     uint32_t session = 0, const CaptureOptions& opt = {});
// the split draft's batched form (several requests: their blocks in the row table, DFlashBuffers::seqs): the layers'
// list over the slots' Controls on the layers' card, the head's over theirs on the head's card - up to eight at
// kSeqsRows rows, sixteen at kSeqsRowsWide. `z0`: the first session (a list a group: block z is session z0 + z);
// `rows` build_dflash_draft_seqs' (both lists at the same rows). Submit both at once: the head's list waits for
// `hs.rows_ready` (the host resets it before the pair) and alone hands the sessions' readbacks to the host. Two pairs
// may be on the cards at once when each has its own x, candidates, row tables and event: the rest is scratch of one
// card's lists, which run one after the other.
CapturedStep build_dflash_draft_layers_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                            DFlashBuffers& b, const std::vector<const void*>& controls,
                                            const DFlashHeadSide& hs, const CaptureOptions& opt = {}, uint32_t z0 = 0,
                                            uint32_t rows = kernels::dflash::kM);
CapturedStep build_dflash_draft_head_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                          DFlashBuffers& b, const std::vector<const void*>& controls,
                                          const DFlashHeadSide& hs, const CaptureOptions& opt = {}, uint32_t z0 = 0,
                                          uint32_t rows = kernels::dflash::kM);

// a `--parallel tp` card's half of the drafter (runtime::dflash::TpDFlashDrafter; `w` loaded with
// load_drafter's tp_rank, `b` at its descriptor with host candidates, `t` the card's target: the whole embedding, its
// vocabulary half of the int8 head).
//   build_dflash_draft_tp  the draft list's walk at the card's shapes up to the candidates - after o and down the
//                          crossing (tp_send, then tp_sum: the wait and card 0's part + card 1's into the fp32 output,
//                          through `link`'s landing buffers and counters - the target's, so a round's lists keep one
//                          call count) and the conv's finish over the whole output; the head is the card's half of the
//                          candidate head, its top C and the exact re-rank against its int8 head half, its top 16 with
//                          their global ids and exact scores into cand / unary. tp_draft_launches(d) launches.
//   build_dflash_tail      the selector over cand / unary (the host's merge of both halves) and the final norm's rows
//                          the draft list left in x: [v2: the selector's projection], df_select - drafts into
//                          `control`.cur_token[1..k] and the readback. tail_launches(d) launches.
// The projection list is build_dflash_project's at the card's shapes (the replicated fc, the card's k||v columns into
// its half of the ring).
CapturedStep build_dflash_draft_tp(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                   DFlashBuffers& b, const l0::Mem& control, const TpLink& link,
                                   const CaptureOptions& opt = {});
CapturedStep build_dflash_tail(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                               const l0::Mem& control, const CaptureOptions& opt = {});
// a TpEngine sequence slot's: `session` the drafter session the list binds (DFlashBuffers::session: its control block,
// readback and ring; 0 the buffers' own), `control` the slot's runtime::Control on this card.
CapturedStep build_dflash_draft_tp(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                   DFlashBuffers& b, const void* control, uint32_t session, const TpLink& link,
                                   const CaptureOptions& opt = {});
CapturedStep build_dflash_tail(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                               const void* control, uint32_t session, const CaptureOptions& opt = {});
// The batched draft under tp (TpDFlashDrafter's several slots): build_dflash_draft_seqs' up to four blocks at `rows`
// rows (kSeqsRowsHalf or kSeqsRows, the int4 drafter with the 2-bit candidate head) at a card's half, up to its
// candidates as build_dflash_draft_tp's - the all-reduces at those rows through `link` (the target's 32-row landing) -
// and its tail: the selector over the host's merge of both halves' candidates of every block's rows, each block's
// drafts into its slot's Control (`controls`, this card's) and its session's readback - block z session sessions[z].
// Past four sessions a round may run two of them, `image` 0 and then 1, each with a row table and candidates of its own
// on the host: both draft lists may run before either tail, image 0's tail then first. tp_draft_launches / tail_launches
// launches; image 0's selector projection is its draft list's.
// At kSeqsRows also up to eight blocks, its DPAS part kernels::dflash::tp_attn_seqs8_variant.
CapturedStep build_dflash_draft_tp_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                        DFlashBuffers& b, const std::vector<const void*>& controls, const TpLink& link,
                                        const CaptureOptions& opt, uint32_t rows, std::span<const uint32_t> sessions,
                                        uint32_t image);
CapturedStep build_dflash_tail_seqs(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                    const std::vector<const void*>& controls, const CaptureOptions& opt,
                                    uint32_t rows, std::span<const uint32_t> sessions, uint32_t image);

}  // namespace runtime::dflash
