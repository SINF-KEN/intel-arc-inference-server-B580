#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "loader/qwen4exp_loader.h"
#include "model/qwen4exp.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_media.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

// Qwen3.8-Flash-Next's prefill - one chunk of at most kPfC positions (or kPfCWide, the
// scratch's rows; past kPfC the int4 slabs dequantise in the block-store form and the slab GEMMs run N-fastest,
// both bit-identical to the plain pair, so a 4096-row chunk is two 2048-row chunks bitwise) through every layer on the
// Level Zero list. Short prompts with CPU expert offload synchronize at each routed layer. The walk, per chunk (qwen4exp_sizes.h counts it):
//
//   the embedding  pf_embed_gather (the chunk's ids; layer 0's combine _E repeats the rows into the 4 streams)
//   a gated res.   q4_hc_combine_norm (M = C: folds what is pending - _E / _S1 / _Y / _X) · the down||inject slab from
//                  its int8 form, {10240, 336} (q4_hc_slab_i8, one 512-column slab) + pf_gemm · q4_hc_up_mix _D512_Q8 (M = C)
//   GDN layer      HC · qkv||z: 16 slabs (pf_dequant_slab int4 layout 0 | q4_pf_bf16_slab) + pf_gemm (past 1024 rows
//                  pf_gemm_T0_B16: bf16 partials) · a||b
//                  pf_ab_proj (hidden 2560) · gdn_chunk_q4 (Qwen3.8's GDN binaries, the head pf_gated_head_SIG_OB; the
//                  front / head _PB on bf16 partials) ·
//                  out_proj 3 slabs (pf_int4_slab_dequant | q4_pf_bf16_slab) + pf_gemm · HC · the MoE
//   QSA layer      HC · q||gate||k||v 13 slabs + pf_gemm · the indexer bf16 slab {2560, 640} + pf_gemm (pitch 768) ·
//                  pf_attn_prep_q16 _Q24KV2 (q / k (1 + w) norms, partial RoPE, every row's K / V at its position) ·
//                  q4_qsa_prep _PF (M = C: the query heads, every block the chunk completes - its older raw keys from
//                  the tail ring) · q4_qsa_ring (the last 8 raw keys) · [sparse rows: q4_qsa_score + q4_qsa_select
//                  (decode's code at M = C), unless the selection is injected] · [rows <= 2050: pf_flash_attn _Q24KV2]
//                  · [rows >= 2051: q4_pf_sparse_attn over each row's own list] · pf_attn_gate (pf_attn _Q24KV2) ·
//                  o_proj 3 slabs + pf_gemm · HC · the MoE
//   the MoE        the router pf_gemv_bf16 {2560, 528} · q4_route (decode's binary on grid (1, C)) · q4_pf_sort ·
//                  q4_pf_gather_routed · gate||up pf_moe_q4gemm SiLU _SHX (the shared expert's rows from x) · down
//                  pf_moe_q4gemm · q4_pf_moe_combine (y: the next combine folds it)
//   the PLE layer  (before its attn side) combine _Y_NN (materialise H) · q4_ple_gather _PF (the
//                  chunk's ids, the id ring before pos) · key||value 13 bf16 slabs + pf_gemm · q4_pf_ple_gate ·
//                  q4_pf_ple_conv · q4_pf_ple_ring; its attn side's combine is _X
//
// **The rounding chains**, everywhere a decode kernel's twin exists, ARE that kernel's: the HC, the indexer prep /
// score / select, the route, the PLE gather and block (cut in three launches), the combine (q4_moe_down's epilogue
// over sorted rows), the GDN gate (pf_gated_head _SIG = prep_gated_head _SIG). What differs from decode is where the
// linears' sums are formed (DPAS over bf16 slabs against the GEMVs' split-K orders), the GDN's chunked recurrence
// against the step, and the attention's walks (flash tiles against decode's waves) - so prefill's state is decode's
// to a cosine bar, its routes and selections decode's except near-ties.
namespace runtime {
class TapDrafter;
}
namespace runtime::prefill {
class Int8State;
}
namespace runtime::qwen4exp {

class HostPrefill;

// Every allocation runtime::qwen4exp::prefill_sizes names, exactly those (allocated by the first prefill: a
// decode-only engine holds none). One per device, at `rows` chunk rows (kPfC or kPfCWide: Q4LoadedModel::pf_rows).
struct Qwen4ExpPrefillScratch {
  Qwen4ExpPrefillScratch(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kPfC);
  l0::Mem ids;   // host memory: the chunk's ids (the embedding, the PLE gather and ring)
  l0::Mem H, xn, x, down_f32, inj, partials, slab, idx_f32, idx_q, scores, lists, diag, q16, o, attn_out, ab, gdn, logits,
      routes, hdr, tiles, row_tok, pair_row, xg, h, y, w, ple_ids, cnt, items;
  const model::Qwen4ExpDesc& desc;
  uint32_t max_len;
  uint32_t rows;   // a chunk's most rows: every [rows] stride of the walk, the M = rows binaries
  // desc.pf_int8: the device's int8 walk state, owned beside the scratch (its bytes are
  // pf_int8_bytes', not prefill_sizes'); the column scales of every int4 dense linear the walk runs are computed
  // (prepare_pf_int8) before the first chunk is appended. Null: the l0 walk.
  prefill::Int8State* i8 = nullptr;
  size_t bytes() const;
};
// `bytes` (mixer_slab_plan's, or 0: none) of the part's mixer slabs, made now by the walk's own slab kernels: bf16, or
// with `i8` (the int8 walk's state, its scales computed: prepare_pf_int8) the rotated int8 columns of each slab.
void prepare_mixer_slabs(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc,
                         loader::Q4DevicePart& part, size_t bytes, prefill::Int8State* i8 = nullptr);
// `bytes` (hc_slab_plan's, or 0: none) of the part's hyper-connection slabs, made now from the int8 blocks by the
// walk's own slab kernels (q4_hc_slab_i8, q4_hc_up_slab_i8): the same words a chunk would unpack.
void prepare_hc_slabs(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc, const model::Qwen4ExpDesc& d,
                      loader::Q4DevicePart& part, size_t bytes);
// The int8 walk's state for device `part`'s layers at the scratch's rows, with every one of its four int4 dense linears'
// column scales computed now (pf_colmax_rot, one wait each: outside any chunk).
std::unique_ptr<prefill::Int8State> prepare_pf_int8(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc,
                                                    const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                                                    uint32_t rows);
static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpPrefillScratch, PrefillSizes>().empty(),
              gs::buffers_problem<l0::Mem, Qwen4ExpPrefillScratch, PrefillSizes>());

// the MTP head's pass over a chunk (the head's KV is filled for every position the
// main model has), after the layers: combine _Y_NN over the chunk (its rows of R, the main model's
// pre-mixer H, materialised), R into `R` rows 1..C (row 0 is R_{pos-1}: the head's hh row 0, copied in first), then
// the head on (R_q, t_{q+1}) for the head's rows - positions pos - 1 .. pos + C - 2 (pos 0: 0 .. C - 2, C - 1 rows) -
// under the head's Control (the caller sets pos / n_active = mtp_prefill_rows): q4_mtp _PF (norm), fc_embedding /
// fc_hidden as bf16 slabs + pf_gemm, q4_mtp_fuse, the attn side's gated residual (_X), the k||v slab of
// q||gate||k||v, the indexer slab, pf_attn_prep_q16 (the head's K / V), q4_qsa_prep _PF and q4_qsa_ring (its compressed
// keys and tail ring); last, `R` row C into hh row 0 (R_{pos+C-1}: the next chunk's row 0, the first draft's R).
struct Qwen4ExpMtpPrefill {
  Qwen4ExpMtpBuffers* bufs = nullptr;
  l0::Mem* R = nullptr;            // bf16 [rows + 1][10240] (mtp_prefill_R_bytes)
  const void* embed = nullptr;     // the embedding table (host RAM)
  const Control* hctl = nullptr;   // the head's Control for this chunk (its slot: the next chunk's may be written)
  // a tensor-parallel card's pass: its scratch is at the card's widths, the head's layer one card's:
  // the head's own rows for q||gate||k||v's k||v columns (fp32 [kPfC][pf_ld(13312)], also fh) and the attn prep's
  // q16 (bf16 [kPfC][24 x 256]); null: the chunk scratch's
  l0::Mem* partials = nullptr;
  l0::Mem* q16 = nullptr;
};

// a tensor-parallel card's chunk (`--parallel tp`). The walk is one card's over every layer at the
// card's shapes (model::q4_tp_card: its halves of the GDN and QSA heads, of every expert, its K half of out_proj /
// o_proj), with the replicated parts (the hyper-connections, the router and route, the indexer and selection, the PLE)
// run on both cards on the same bits - the selection split by rows between them (`rctl` below). After each
// row-parallel unit - out_proj / o_proj (the GEMM over the card's K
// half: the card's fp32 partial [C][2560]), and the MoE (the down over the card's K half of every expert, bf16 rows,
// then q4_pf_moe_combine_tp - the card's partial of the block's output summed in fp32 and rounded once to bf16
// [C][2560]: half the bytes to write, read and cross of fp32 rows; at q4m's widths past 1024 rows the shared expert's
// down carries that combine as its epilogue) - the partial goes into slice `rank` of the unit's
// fold slot (slot u & 1, u counting the units from 0 each chunk), the card copies it into the same slice of the peer's
// slot, signals sent(rank, u) and waits sent(1 - rank, u); the next combine folds both slices, card 0's first, with one
// rounding (q4_hc_combine_norm _S2 / _B2). Both cards fold the same two rows, so both hold the same
// H. Two slots: the peer's copy of unit u can land only after its own unit u, which waited for this card's copy of unit
// u - 1, which follows this card's fold of unit u - 2 (the slot's last read) on its in-order list. Each card gathers
// the embedding rows itself (from the table in host RAM) and the PLE rows through its own pointer
// table. Not bitwise one card's prefill: the K halves are summed apart and each card's MoE partial is rounded to bf16
// (judged, as prefill against decode is).
struct Q4TpPrefill {
  uint32_t rank = 0;
  // the walk's rows R (every [rows] pitch and the M builds): the scratch's, or kPfC on a wider scratch - a prompt of at
  // most kTpPfChunks x kPfC ids then writes only the bytes a kPfC scratch has (Q4LendState's tails stay lent)
  uint32_t rows = 0;
  const model::Qwen4ExpDesc* card = nullptr;   // model::q4_tp_card(m.desc, rank)
  const void* embed = nullptr;                 // the embedding table this card gathers from
  const void* ple_ptrs = nullptr;              // this card's PLE pointer table
  float* fold[2] = {nullptr, nullptr};         // fp32 [2][rows][hidden] a slot (slice r: card r's partial; a MoE
                                               // block's bf16 [2][rows][hidden] in its first half)
  float* peer_fold[2] = {nullptr, nullptr};    // the peer's slots (this card writes their slice `rank`)
  uint16_t* yf = nullptr;                      // bf16 [tmax x 32][hidden]: the down GEMM's rows
  const l0::SyncEventPool* ev = nullptr;       // sent(card, u) = ev[ev_off + card x units + u]
  uint32_t units = 0;                          // 2 x layers
  // two chunks in flight (prefill_pair_tp): this chunk's events from ev_off (sent as
  // above, ready(card, u) = ev[ev_off + (2 + card) x units + u]); its residual rows and inject weights when not the
  // chunk scratch's (the pair's second chunk: bf16 [kPfC][10240], fp32 [kPfC][4]); `bcs` the card's copy-engine list
  // - the unit's slice is copied there after ready(rank, u), beside the next unit's compute (null: on the compute list)
  uint32_t ev_off = 0;
  void* H = nullptr;
  void* inj = nullptr;
  ze_command_list_handle_t bcs = nullptr;
  // The indexer split by rows (tp_split_rows(pos, C)). Both cards ran the scoring and selection of every row; here
  // each runs it for its rows - card 0 [0, tp_rows_cut(C)), card 1 the rest - under `rctl` (host: the chunk's Control
  // with pos = its first row's, n_active = its rows), after the indexer's keys and queries of every row. Then it
  // copies its selection rows into the same rows of the peer's (on `bcs` after lists_ready(rank, u), signalling
  // lists_sent(rank, u): ev[ev_off + (6 + card) x units + u] and ev[ev_off + (4 + card) x units + u]), runs
  // q||gate||k||v and the attention prep beside the copy, and - in a second part, once the peer's copy is appended
  // (prefill_pair_tp) - the attention: with a copy-engine list its own rows' first, beside the copy still, then the
  // wait for the peer's rows and their attention. Selection rows: the scratch's per-layer rows,
  // or (`lists`, the pair's second chunk) one layer's [kPfC][kListRow] that every QSA layer reuses: the peer copies
  // into them only after its wait for this card's crossing of a unit between, which follows this card's attention.
  // With a copy-engine list the rows cross as their blocks alone (q4_qsa_pack into `packed`, this chunk's u32
  // [tp_packed_rows][kListPacked]; the copy into the peer's rows at their pitch; q4_qsa_unpack there in place).
  Control* rctl = nullptr;
  void* lists = nullptr;
  void* peer_lists = nullptr;   // the peer's selection rows of this chunk (its scratch's lists, or its `lists`)
  void* packed = nullptr;
  // The gated residuals split by rows (Q4TpChunk::rsplit): each card folds, norms and up-mixes its rows only - card 0
  // [0, tp_rows_cut(C)), card 1 the rest - and the cards exchange those rows' x (bf16 [rows][hidden]; on l0-int8's GDN
  // layers a||b's rows in its place, fp32 [rows][256], tp_ab_at) before each block, and at the PLE layer card 0 the
  // residual rows card 1's PLE rows start with (pctl). `x` the chunk's own x rows (the first chunk's: the scratch's x,
  // every chunk its own so a chunk's x outlives the next chunk's gated residual); the peer's x and residual rows of this
  // chunk. Events from ev_off: x ready / sent (8 + card, 10 + card) and the residual rows' (12 + card, 14 + card), each
  // x units.
  void* x = nullptr;
  void* peer_x = nullptr;
  void* peer_H = nullptr;
  // Each card routes its own rows of a MoE block's x (the router and q4_route) and sends those route rows into the
  // peer's landing rows of the chunk, u32 [rows][kRouteWords] (events 16 + card ready, 18 + card sent), copied into the
  // layer's route rows before the block: the peer writes them while this card's earlier chunks still read the layer's.
  void* routes = nullptr;
  void* peer_routes = nullptr;
  // The PLE block split by rows with them (tp_ple_first): each card gathers, projects, gates and convolves its rows under
  // `pctl` (host: the chunk's Control at its PLE rows), card 1 with the kTpPleHalo rows before them, whose residual
  // rows card 0 sends (events 12 + 0 ready, 14 + 0 sent). Card 1 then sends its PLE conv ring into card 0's landing
  // ring of the chunk, bf16 [16][hc_n] (events 20 + 1 ready, 22 + 1 sent), copied over card 0's ring before its block:
  // the rows the ring holds are card 1's.
  Control* pctl = nullptr;
  void* ple_ring = nullptr;
  void* peer_ple_ring = nullptr;
  // An int3 layer's SwiGLU rotation (q4_exp_rot.cl ROT_TP): the block across the cut crosses into this chunk's words,
  // u32 [routed rows][64]. A chunk whose MoE block runs whole uses them as a mailbox, empty from its first unit on: each
  // card's kernel puts into the peer's and takes (and zeroes) its own, at the link's rate. With other chunks enough in
  // flight the copy engine carries them beside the other chunks' parts (prefill_pair_tp; events 12 + card ready,
  // 14 + card sent at the MoE's unit). `state` the card's first-failure record, `spin_limit` a
  // wait's rounds of loads (0: its form's, tp::spin_rounds)
  uint32_t* rot_box = nullptr;
  uint32_t* peer_rot_box = nullptr;
  uint32_t* state = nullptr;
  uint32_t spin_limit = 0;
};

// The host-memory experts read ahead. With the expert tier a layer's missed experts
// live in its pinned host mirror (Q4Layer::mirror) and the grouped GEMMs read them in place through the layer's table
// row, so every chunk waits on the bus inside its MoE GEMMs. The ring instead copies a layer's mirror blocks - the ones
// the table still reads from the mirror, in mirror order - into one of two device buffers (each the part's largest
// mirror: every layer's misses, pf_ring_buffer) on a
// copy-engine list while the previous layers compute: layer l (the part's l - first) uses buffer (l - first) & 1, its
// copy waits for the MoE of layer l - 2 to release that buffer, and the layer's MoE waits for its copy and reads
// through a staged row (the table row with every copied block pointing into the buffer instead). The table is the lend's
// at the prefill's level (Q4LendState::at, use_level): an expert lent to the scratch is read from its copy there, not
// copied again. The same bytes are read from VRAM instead of host memory: bitwise.
// Under tp the pair's two chunks share each layer's copy (the second chunk releases the buffer).
struct Q4PfRingSeg {
  const void* src;   // a run of mirror blocks
  size_t off;        // its place in the buffer
  size_t bytes;
};
// A piece of a deferred layer copy: after `wait` (or none), `done` signalled by the layer's last piece (or none).
struct Q4PfRingPiece {
  void* dst;
  const void* src;
  size_t bytes;
  ze_event_handle_t wait, done;
};
struct Q4PfRing {
  void* stage[2] = {nullptr, nullptr};
  const uint8_t* rows = nullptr;          // device u64 [the part's layers][1024]: the staged rows
  const std::vector<Q4PfRingSeg>* segs = nullptr;   // host [the part's layers]: its copies (none: reads in place)
  ze_command_list_handle_t list = nullptr;   // the copy-engine list the copies run on
  const l0::SyncEventPool* ev = nullptr;  // staged(l) = ev[2 (l - first)], released(l) = ev[2 (l - first) + 1]
  bool issue_first = true;                // this walk copies the first two layers (tp: the pair's first chunk)
  bool issue_rest = true;                 // this walk releases each buffer and copies the layers after (tp: the last)
  // tp's 8192-row walk with its crossings on the copy-engine list: the layers after the first two copy there, a piece after each
  // crossing or, under the row split, at each block's start (Q4PfRingState::defer), instead of on `list` beside it - the one copy engine time-slices the two lists,
  // and a crossing queued beside a layer's whole copy would wait for it.
  std::deque<Q4PfRingPiece>* defer = nullptr;
};
// The ring's buffers, rows, events and list on one device for its part's layers; null without the expert table (the
// direct form). The events are reset by reset() while every list that signals or waits on them is idle.
struct Q4PfRingState {
  Q4PfRingState(l0::Context& ctx, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card);
  ~Q4PfRingState();
  Q4PfRingState(const Q4PfRingState&) = delete("owns card memory and Level Zero objects; pass it by reference");
  Q4PfRingState& operator=(const Q4PfRingState&) = delete("owns card memory and Level Zero objects; pass it by reference");
  Q4PfRing view(bool issue_first, bool issue_rest, bool deferred = false);
  void reset();
  void read_all();   // every layer's copies into its buffer on the list, no events (the caller waits)
  // the staged rows and copies over each table the lend's levels hold (Q4LendState::at); level 0 until then
  static constexpr uint32_t kLendLevels = 6;
  void plan_levels(const std::array<std::vector<uint64_t>, kLendLevels>& at);
  // before a prefill, every list idle: the staged rows of the lend's level `level` onto the device
  void use_level(uint32_t level);
  std::unique_ptr<l0::Mem> stage[2], rows;   // the stages: none when every expert is resident
  size_t buffer = 0;                         // each stage's bytes: the part's largest mirror
  std::unique_ptr<l0::SyncEventPool> ev;
  std::deque<Q4PfRingPiece> defer;   // the deferred pieces not yet on the crossing list (Q4PfRing::defer)
  ze_command_list_handle_t list = nullptr;
  l0::Context& ctx;
  l0::CmdList imm_;                   // persistent synchronous immediate list for staged row table uploads
  std::vector<const void*> mirror;    // each layer's mirror (null: none)
  std::vector<size_t> mirror_bytes;
  std::vector<size_t> gu, dn;         // each layer's gate||up and down block bytes (an int3 layer's are smaller)
  uint32_t E = 0;
  std::array<std::vector<uint64_t>, kLendLevels> rows_at;                 // host: the staged rows over each level's table
  std::array<std::vector<std::vector<Q4PfRingSeg>>, kLendLevels> segs_at;   // each level's copies, a layer each
  uint32_t level = 0;                                           // the level whose rows the device holds
  void plan(uint32_t level, std::vector<uint64_t> table);
};
static_assert(gs::buffers_problem<l0::Mem, Q4PfRingState, RingSizes>().empty(),
              gs::buffers_problem<l0::Mem, Q4PfRingState, RingSizes>());
std::unique_ptr<Q4PfRingState> make_pf_ring(l0::Context& ctx, const loader::Q4DevicePart& part,
                                            const model::Qwen4ExpDesc& card);
// the prefill scratch lent to the expert tier between prefills. The scratch (and the
// read ahead's buffers) sits idle while a request decodes, so after each prefill the next-ranked missed experts of every
// layer (layers in turn by default, or by profile count across layers with B70_Q4_LEND) are copied from their
// host mirrors into it on a copy-engine list, and as each batch of that copy lands - checked before each decode step,
// never waited for - the table rows point at its copies (lend). Before the next prefill the rows are put back (reclaim,
// after any copy still running): the prefill overwrites the scratch and reads those experts from host memory again.
// A prefill that does not use the read ahead (fewer than kPfRingMinRows ids: the short prompt) overwrites neither its
// buffers nor `w`: the experts lent there stay (reclaim(false); the regions marked `keep`, placed first so they hold
// the highest-ranked of the lent experts), and the next fill copies only the others. The fill runs in batches of
// kLendBatchBytes, two on the list at a time (lend() appends the next as each lands), so a prompt that arrives during a
// fill waits for two batches, not the whole copy (~1 GB, ~0.1 s on the link), and the link never idles between
// decode steps while a fill runs. Its first two go on the list at the first decode step, not at the prefill's end: the
// copies of the prompt's snapshot, which that step waits for, are on the same copy engine and would run behind them.
// The same bytes either way: bitwise.
// Under tp a scratch wider than kPfC rows also lends its tails (the bytes past what a kPfC-row walk writes, `tail`
// regions) and, wider than kPfCWide, its far tails (past what a kPfCWide-row walk writes, `far`), placed first: a
// prompt short enough for kPfC-row chunks (Q4TpPrefill::rows) leaves both, a kPfCWide-row walk the far tails, only the
// widest walk takes them all back (reclaim(staged, walk rows)).
struct Q4LendState {
  static constexpr uint32_t kLevels = Q4PfRingState::kLendLevels;
  static constexpr uint32_t kMaxLevel = kLevels - 1;
  struct Region {
    void* ptr;
    size_t bytes;
    bool keep = false;        // no prefill without the read ahead writes it
    bool tail = false;        // only a walk wider than kPfC rows writes it
    bool far = false;         // only a walk wider than kPfCWide rows writes it
    bool short_tail = false;  // only a walk with > kPfCShort rows writes it
  };
  // `regions`: the idle buffers, the far tails first, then the tails, then the kept ones; `tier`: the device's (rank
  // empty: nothing lent); `list`: the copy-engine list. `segments`: the KV pool's segments (runtime::ElasticKv's
  // runs, each in its arena), placed before the regions - the next-ranked experts after the residents, segment 0 the
  // highest - their rows in every level (a prompt reads them in place, as residents'); the last `borrowed` of them
  // are the pool's now and hold nothing until lend_segment.
  Q4LendState(l0::Context& ctx, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card,
              const ExpertTier& tier, const std::vector<Region>& regions, ze_command_list_handle_t list,
              const std::vector<std::vector<std::pair<void*, size_t>>>& segments = {}, uint32_t borrowed = 0);
  ~Q4LendState();   // a segment's copy still in flight is waited for (it writes the arena)
  Q4LendState(const Q4LendState&) = delete("its copy ops point at its list and events");
  Q4LendState& operator=(const Q4LendState&) = delete("its copy ops point at its list and events");
  void fill();      // after a prefill: the next lend() starts it
  void fill_now();  // at load: every copy, waited for, the rows in
  // before a decode step, when ready(): each landed batch's rows in and the next batch appended (the fill's, and a
  // segment's coming back: its rows once its last batch has landed). True when the table's rows changed (rows() to the
  // CPU's copy; with `replan` the levels changed too: the read ahead plans them again, Q4PfRingState::plan_levels).
  bool lend();
  // the fill's and the segments' batches waited for until the last has landed, every copied row in (lend()'s end state
  // at once); true when the table's rows changed
  bool finish();
  bool ready() const;   // a fill has not started, or its or a segment's oldest batch has landed: lend() has work
  // before a prefill: `staged` it may use the read ahead (else the kept regions' experts stay); `walk` its rows (up to
  // kPfC the tails' and far tails' experts stay, up to kPfCWide the far tails'); `short_walk` true when an unstaged
  // non-MTP prompt runs <= kPfCShort rows (the short-tail regions stay too); true when the table's rows changed
  bool reclaim(bool staged, uint32_t walk = kPfC, bool short_walk = false);
  // Update decayed routing heat from the last prefill pass, swap cold permanent VRAM experts with hotter
  // same-layer host experts in-place (bounded by max_swaps), and retarget reclaimed scratch slots globally
  // when B70_Q4_DYNAMIC_LEND=1. Returns true if level_ or table rows changed.
  bool dynamic_on() const { return dynamic_; }
  bool decode_promote_on() const { return promo_stride_ > 0; }
  bool stats_on() const { return stats_enabled_; }
  bool sample_decode_step(uint32_t rows);
  void observe_routes(const model::Qwen4ExpDesc& d, l0::CmdList& imm, const Qwen4ExpBuffers& bufs,
                      uint32_t rows, uint64_t cut_rows);
  void observe_decode(std::span<const uint32_t> counts, uint32_t rows);
  bool retarget_routes(const Qwen4ExpPrefillScratch& s, const model::Qwen4ExpDesc& d,
                       uint32_t wrows, uint32_t nrows, uint32_t max_swaps);
  bool retarget(std::span<const uint32_t> counts, uint32_t sample_rows = 1, uint32_t max_swaps = 0);
  void reset_to_load();
  const std::vector<uint64_t>& rows() const;   // the rows the table holds now
  // Several requests: an idle request's own buffers lent too - add_request places the next-ranked missed experts past
  // every expert already placed (the scratch's, earlier requests') into `regions` and returns the group;
  // lend_request(g) copies them in (waited for) and points the table at them while the request is idle;
  // reclaim_request(g) points the table back before the request uses its buffers (the caller zeroes them). The table
  // and rows() are the level's table with every lent group's rows laid over it.
  uint32_t add_request(const std::vector<Region>& regions);
  void lend_request(uint32_t g);
  void reclaim_request(uint32_t g);
  uint32_t request_experts(uint32_t g) const { return uint32_t(reqs_[g].copies.size() / 2); }
  // The KV pool borrows segment j: every row into it back to its host mirror, in every level (the caller re-plans
  // the read ahead: Q4PfRingState::plan_levels); a copy of it still coming back is waited for or dropped first.
  // lend_segment(j) when it comes back (mapped into its arena again): its experts' copy starts on the list beside
  // decode (SegmentReturns), nothing waited for; lend() moves the rows to them once it has landed.
  void unlend_segment(uint32_t j);
  void lend_segment(uint32_t j);
  uint32_t segment_experts() const;   // the experts the segments hold now (their rows at them)
  bool segments_copying() const { return ret_ && ret_->busy(); }
  bool replan = false;   // a segment's rows moved, in every level: the read ahead plans again (the caller clears it)
  bool all_lent() const { return level_ == kMaxLevel; }   // every copy in place, the table pointing at them
  uint32_t experts() const { return n_; }   // the experts lent (both blocks each)
  uint32_t short_experts() const { return s_; }  // of them kept across <= kPfCShort-row unstaged prompts (cls >= 1)
  uint32_t kept_experts() const { return k_; }   // of them in the kept regions, the tails or the far tails (cls >= 2)
  uint32_t tail_experts() const { return t_; }   // of them in the tails or the far tails (cls >= 3)
  uint32_t far_experts() const { return f_; }    // of them in the far tails (cls == 4)
  struct Copy {
    void* dst;
    const void* src;
    size_t bytes;
    uint8_t cls;   // the lowest of its expert's blocks' regions: 4 far tails, 3 tails, 2 kept, 1 short tails, 0 else
    size_t row;    // the table entry that points at it once lent
  };
  l0::Context& ctx;
  void* table = nullptr;
  // the table at each level: [0] orig, [1] far tails lent, [2] + tails, [3] + kept regions, [4] + short tails,
  // [5] every lent one - level L holds the copies of class >= kMaxLevel - L
  std::array<std::vector<uint64_t>, kLevels> at;
  std::vector<Copy> copies;
  std::unique_ptr<l0::SyncEventPool> ev;   // [b]: batch slot b landed
  ze_command_list_handle_t list = nullptr;
  uint32_t level_ = 0;      // the table's level (while filling: the level the fill began from)
  bool filling_ = false;
  size_t next_ = 0;         // the running fill's next copy (copies [0, next_) appended)
  size_t pub_ = 0;          // the running fill's copies [0, pub_) landed: their rows in the table
  uint32_t head_ = 0, inflight_ = 0;   // the oldest batch's slot, the batches on the list
  std::array<size_t, 2> end_{};        // [slot]: the copy past its batch's last
  uint32_t n_ = 0, s_ = 0, k_ = 0, t_ = 0, f_ = 0;
  void append_batch();
  void set_level(uint32_t level);
  struct Group {
    std::vector<Copy> copies;
    std::vector<std::pair<size_t, uint64_t>> rows;   // table entry -> its copy
    bool lent = false;
  };
  std::vector<Group> reqs_;
  std::vector<Group> segs_;       // the KV pool's segments (`lent`: in the arena, holding their experts)
  // the segments' copies in: the list and two events of their own (SegmentReturns)
  struct SegOps final : CopyOps {
    ze_command_list_handle_t list = nullptr;
    l0::SyncEventPool* ev = nullptr;
    void copy(void* dst, const void* src, size_t bytes) override;
    void fence(uint32_t slot) override;
    bool landed(uint32_t slot) override;
    void wait(uint32_t slot) override;
  } seg_ops_;
  std::unique_ptr<l0::SyncEventPool> seg_ev_;
  std::unique_ptr<SegmentReturns> ret_;
  std::vector<std::chrono::steady_clock::time_point> seg_t0_;   // [segment]: when its copy in began
  bool land(const std::vector<uint32_t>& done);   // those segments' rows at their copies; true when any moved
  std::vector<uint64_t> host_;    // the load's table: each row's home (its mirror, or its resident slot)
  Group place(const std::vector<Region>& regions);   // the next-ranked experts no region holds yet, into `regions`
  void set_rows(const Group& g, bool in);              // g's rows in every level: at its copies, or at home
  std::vector<uint8_t> placed_;   // [layer][expert]: copied into some region (the scratch's or a group's)
  std::vector<uint8_t> pinned_;   // [layer][expert]: held by a KV segment or idle-request group (never swapped)
  std::vector<uint8_t> perm_;     // [layer][expert]: currently resident in a permanent VRAM slot
  std::vector<uint8_t> eligible_; // [layer][expert]: currently in host RAM (eligible for swap or lending)
  std::vector<float> dyn_score_;     // [layer][expert]: decayed L2 routing rate (%) + startup prior
  std::mutex dec_mu_;                // guards dec_step_, dec_counts_, and dec_rows_ across concurrent decode threads
  uint32_t dec_step_ = 0;            // single-row decode sampling stride counter
  std::vector<uint32_t> dec_counts_; // [layer][expert]: accumulated decode-step routing hits since last retarget
  uint32_t dec_rows_ = 0;            // decode rows sampled into dec_counts_
  struct SwapPair {
    float gain;
    uint32_t vc, hh;
  };
  struct PromoSlot {
    size_t k;         // even index into copies (k = gate_up, k + 1 = down)
    uint32_t new_j;   // expert (layer * E_ + expert) copying into copies[k..k+1]
  };
  bool shared_mirror(uint32_t layer) const;
  void execute_swaps(const std::vector<SwapPair>& swaps, size_t nswap);
  bool publish_promotions(bool write);
  bool finish_promotions(bool write);
  bool launch_decode_promotions();
  std::array<std::unique_ptr<l0::Mem>, 2> swap_stage_;   // double-buffered lazy pinned host staging for BCS swaps
  std::unique_ptr<l0::SyncEventPool> promo_ev_;          // [0]: async decode-promotion BCS batch landed
  std::vector<PromoSlot> promo_inflight_;                // victims detached, hot experts copying on BCS
  std::atomic<bool> promo_pending_{false};               // decode miss window ready for between-step check
  uint32_t promo_stride_ = 0;                            // decode rows per promotion window (0: off)
  uint32_t promo_step_ = 1;                              // monotonic promotion-window counter (0: never hit)
  uint32_t promo_rows_ = 0;                              // decode rows accumulated since last promotion check
  float promo_churn_ = 0.0f;                             // EMA [0..1] of prompt domain-shift churn
  std::vector<uint32_t> promo_miss_;                     // [layer][expert]: host misses in current window
  std::vector<float> promo_req_miss_;                    // [layer][expert]: decayed decode miss heat
  std::vector<int32_t> slot_of_expert_;                  // [layer][expert]: L1 scratch slot index, or -1
  std::vector<uint32_t> slot_last_hit_;                  // [slot]: last promo_step_ this L1 slot was routed
  std::vector<float> slot_heat_;                         // [slot]: decayed decode hit heat of this L1 slot
  bool stats_enabled_ = false;
  uint64_t stat_promo_batches_ = 0;
  uint64_t stat_promo_experts_ = 0;
  uint64_t stat_promo_bytes_ = 0;
  uint64_t stat_promo_skipped_churn_ = 0;
  uint64_t stat_l2_swaps_ = 0;
  uint64_t stat_l2_bytes_ = 0;
  uint64_t stat_retarget_calls_ = 0;
  uint64_t stat_decode_obs_rows_ = 0;
  uint64_t stat_decode_obs_hits_ = 0;
  uint64_t stat_decode_obs_misses_ = 0;
  const loader::Q4DevicePart* part_ = nullptr;
  std::vector<uint8_t> orig_perm_;
  std::vector<uint32_t> slot_;   // load-time owner of each expert's current physical slot
  std::vector<float> orig_dyn_score_;
  std::vector<Copy> orig_copies_;
  bool shared_warned_ = false;
  bool dynamic_ = false;
  bool dynamic_lru_ = false;
  const ExpertTier* tier_ = nullptr;
  uint32_t first_ = 0, layers_ = 0, E_ = 0;
  std::vector<size_t> gu_, dn_;   // [layer of the part]: its blocks' bytes (an int3 layer's are smaller)
  std::vector<uint64_t> cur_;     // the table as written: at[level_], a fill's landed copies, the lent groups' rows
  l0::CmdList table_imm_;         // persistent synchronous immediate list for expert table uploads
  void write_table();
};
// After a lend state's rows moved in every level (Q4LendState::replan): the read ahead plans its copies again.
inline void replan_levels(Q4LendState& L, Q4PfRingState& ring) {
  if (!L.replan) return;
  ring.plan_levels(L.at);
  L.replan = false;
}
// The buffers of a device's prefill that hold nothing between prefills: the read ahead's two buffers and `w` (kept:
// no prefill without the read ahead writes them), then the scratch's working rows (not its routes, selections, scores
// or H, which the accessors read after a prefill).
std::vector<Q4LendState::Region> lend_regions(const Qwen4ExpPrefillScratch& s, const Q4PfRingState* ring);
// A scratch wider than its narrow walks lends what they do not write: `bufs` each buffer a walk writes, with the bytes a
// kPfC-row and a kPfCWide-row walk write there (its size where the scratch is not wider). The regions: first the far
// tails (each buffer past the kPfCWide walk's bytes), then the tails (past the kPfC walk's, up to the far tail), then
// `base` - the regions lent on a kPfC scratch (lend_regions' and the walk's own buffers) - each cut to the kPfC walk's
// bytes where it is one of `bufs`.
struct Q4WalkBytes {
  const l0::Mem* m;
  size_t narrow, wide;   // the bytes a kPfC-row / a kPfCWide-row walk writes
};
std::vector<Q4LendState::Region> lend_tail_regions(const std::vector<Q4WalkBytes>& bufs,
                                                   std::vector<Q4LendState::Region> base);
// Carve the untouched row-major tails past `short_bufs` (bytes used by a <= kPfCShort-row walk) out of the cls-0
// regions of `regions`, placing them as short_tail (cls = 1) regions before the remaining cls-0 heads.
std::vector<Q4LendState::Region> lend_short_tail_regions(const std::vector<std::pair<const l0::Mem*, size_t>>& short_bufs,
                                                         std::vector<Q4LendState::Region> regions);

// the DFlash drafter's taps of a chunk (one card, and tp's card 1; the drafter in place of the MTP head): after
// the combine that materialises layer l's output, for each l in `layers` the device holds, tap_mean writes the mean of
// H's four streams of the chunk's rows [r0, C) into `dst` (that row r0's [taps][hidden] in the drafter's staging,
// bf16, tap t at t x hidden, rows at `stride` elements) - or,
// read at the next layer's attention input (kernels::qwen4exp::taps_at_read), layer l + 1's x rows from its device.
// r0 >= C: none.
struct Q4PfTaps {
  void* dst = nullptr;
  uint32_t r0 = 0, stride = 0;
  const std::vector<uint32_t>* layers = nullptr;
};
// n staged tap rows (`taps`, [row][tap][hidden], rows up to n padded to 256 readable) at positions pos .. pos + n - 1
// into the drafter's ring at prefill width (TapDrafter::project_wide) on `cx`, in the finished chunk's scratch: its
// partials, x and slab up to what a walk of `rows` rows writes (past them a tp card's lent tails); the rows the head
// reads (H, y, inj) are not touched. Nothing is waited for. False, nothing appended, where it is not built.
bool q4_project_wide(TapDrafter& d, prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s,
                     const model::Qwen4ExpDesc& card, uint32_t max_len, uint32_t rows, const void* taps, uint32_t pos,
                     uint32_t n);

// The prompt pass's list on a card, by measurement (two cards, l0-int8, 32k): with a group's launches side by side
// Qwen4-35B-A3B's pass gains 0.2 % (0.7 % at 4k), Flash-Next's loses 0.4 %.
prefill::Context::Groups pf_groups(const model::Qwen4ExpDesc& d);

// A chunk's images (qwen4exp_media.h; a shape set with M-RoPE bound - Flash-Next's or Qwen4-35B-A3B's loaded with the
// vision tower - whose _MR binaries read it: every chunk carries one, a text chunk's with the index as positions; every
// other set none): `pos3` in device memory (copied there once a chunk), `rows` in host memory.
// `pos3`: u32 [pos % kMediaBlock + C][3], (t, h, w) of tokens pos - pos % kMediaBlock .. pos + C - 1 (the attention
// prep's rows and the indexer's group start before the chunk); `rows`: bf16 [C][hidden] with the chunk's row r at r,
// valid in the chunk rows `runs` name ({first, count}, ascending): after the embedding gather the walk copies them over x.
struct Q4PfMedia {
  const uint32_t* pos3 = nullptr;
  const uint16_t* rows = nullptr;
  std::span<const std::array<uint32_t, 2>> runs;
};

// A chunk's (a run's) PLE q rows the host reads from the drive (--n-gram-location ssd): host rows [C][16][160], and the
// event its gather waits for on the device, signalled once they are there (null: they are there already).
struct Q4PleRows {
  const void* rows = nullptr;
  ze_event_handle_t ready = nullptr;
  Q4PleRows() = default;
  Q4PleRows(const void* r, ze_event_handle_t e = nullptr) : rows(r), ready(e) {}
};

// ONE chunk at absolute position `pos`, C rows, through every layer. The caller has written the ids into `ids` (the
// chunk's slot of s.ids) and set `ctl` - this chunk's Control, host memory, a copy of the device's with pos = pos,
// n_active = C (the HC, the prep, the indexer, the PLE kernels read both). The slots let the host write chunk j + 1's
// while chunk j runs. `injected` (a debug input): host-USM rows [qsa layers][kPfC][kListRow] the caller filled for this
// chunk - the sparse rows read their lists there and q4_qsa_score / _select are not launched. Appends exactly
// prefill_device_launches(...) launches; waits only when B70_PREFILL_PROFILE=1. Leaves: the KV rows [pos, pos + C),
// compressed keys and tail rings, GDN state and conv rings, the PLE rings, H (pending the last MoE's y) and the route
// rows / selections of this chunk. `ple_stage` (--n-gram-location ssd): the chunk's PLE q rows the host reads from the
// drive ([C][16][160]); the staged gather reads them, after their event.
// `rows`: the walk's rows (every [rows] pitch and the M builds; 0: the scratch's) - a narrower walk on a wider scratch
// writes only the bytes a scratch of its rows has (Q4LendState's far tails stay lent).
void prefill_chunk(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                   const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t pos, uint32_t C,
                   const l0::Mem* injected, const Qwen4ExpMtpPrefill* mtp, const Control* ctl,
                   const uint32_t* ids, const Q4PfRing* ring = nullptr, const Q4PfTaps* taps = nullptr,
                   Q4PleRows ple_stage = {}, uint32_t rows = 0, const Q4PfMedia* media = nullptr,
                   uint32_t yield_every = 0, const std::function<void()>& on_yield = {}, HostPrefill* host = nullptr);

// One request's piece of a pass (prefill_pass): C rows at its position pos, rows [row0, row0 + C) of the pass.
struct Q4PfRun {
  uint32_t row0 = 0, pos = 0, C = 0;
  Qwen4ExpBuffers* b = nullptr;              // the request's buffers: its KV pages, GDN state and rings, PLE rings
  const Control* ctl = nullptr;              // its Control at pos / C (host memory, its own)
  const uint32_t* ids = nullptr;             // its ids: the pass's ids from row0
  Q4PleRows ple_stage = {};                  // --n-gram-location ssd: its staged PLE q rows, or null
  const Qwen4ExpMtpPrefill* mtp = nullptr;   // its MTP head's pass (every run or none), or null
  const Q4PfTaps* taps = nullptr;            // the drafter's taps of its rows (r0 from its first row), or null
  const Q4PfMedia* media = nullptr;          // its images: pos3 / rows from its own first row (every run's or none's)
};
// Several requests' prompt pieces in ONE pass on one device holding every layer: the embedding, the hyper-connections,
// every linear, the router and the MoE once over the pass's rows; per run, in order, what reads or writes a request's
// own state - the PLE prologue (its n-gram rows, rings), the GDN chain (its state and conv ring), the attention prep
// (its KV pages), the indexer's keys, scoring and selection, the attention over its own rows, the MTP head's pass. The
// pass's rows are the runs' back to back (runs[i].row0 the sum of those before; at most the walk's rows). `ctl`: the
// pass's Control (n_active its rows) for the hyper-connections. Each run's state is what prefill_chunk at its pos / C
// leaves, bitwise where its rows are in the same GEMM classes alone and in the pass (above or at most
// prefill::kPfSmallMaxRows rows both). The MTP head's pass leaves each run's last R row in its head's hh row 0
// (prefill_head's R_last). Runs may be one request's consecutive pieces (its buffers in each): each part of a layer
// that reads or writes the request's state runs a run at a time in run order, so run h reads what run h - 1 left.
// `before`: called with (run h, layer l, ple) right before the list takes run h's own part of layer l - `ple` its PLE
// prologue, l == the layers' count its head's pass - after run h - 1's same part: a copy it appends there holds the
// state run h - 1 left (the prefix cache's snapshot between two pieces of one prompt).
void prefill_pass(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                  const loader::Q4DevicePart& part, const Control* ctl, std::span<const Q4PfRun> runs,
                  const Q4PfRing* ring = nullptr, uint32_t rows = 0,
                  const std::function<void(uint32_t h, uint32_t l, bool ple)>& before = {},
                  uint32_t yield_every = 0, const std::function<void()>& on_yield = {},
                  HostPrefill* host = nullptr);

// B70_MOE_COUNTS=<file>: the MoE blocks' expert row counts this call's walks recorded (card 0's, one card's), appended
// to <file>; call once the call's lists have drained. Nothing without the variable.
void moe_counts_flush();

// a chunk on both tensor-parallel cards (Q4TpPrefill), prefill_chunk's contract per card at the
// card's shapes (each appends prefill_device_launches at its descriptor and one placement). From one host thread, a
// unit at a time, each card's wait for the other's sent(u) appended only after the signal it waits for, and neither
// list more than a unit ahead of its appends (a list blocked on a wait with thousands of commands behind it stalls the
// appends: the driver's command buffer fills). Leaves the last MoE's partials in the last unit's fold slot (crossed) on
// both cards.
struct Q4TpChunk {
  prefill::Context* cx = nullptr;
  prefill::KernelCache* kc = nullptr;
  Qwen4ExpPrefillScratch* s = nullptr;
  const loader::Q4DevicePart* part = nullptr;
  Qwen4ExpBuffers* b = nullptr;
  const Control* ctl = nullptr;
  const uint32_t* ids = nullptr;
  const Q4TpPrefill* tp = nullptr;
  const Qwen4ExpMtpPrefill* mtp = nullptr;   // the MTP head's pass after the card's layers (card 1)
  const Q4PfRing* ring = nullptr;            // the host-memory experts read ahead, or null (read in place)
  const Q4PfTaps* taps = nullptr;            // the drafter's taps of the chunk (card 1 beside the drafter), or null
  Q4PleRows ple_stage = {};                  // --n-gram-location ssd: the chunk's staged PLE rows (both cards read them)
  bool rsplit = false;                       // the gated residuals split by rows (Q4TpPrefill::x; both cards')
  const Q4PfMedia* media = nullptr;          // the chunk's images (both cards read it: each gathers the embedding)
  // a pass of several requests' runs in place of one chunk (prefill_pass' rules on this card's layers; no row split):
  // pos / C / ctl / ids / mtp / ple_stage / taps are then the pass's (C its rows, ctl its Control, ids from its first
  // row) or the runs' own, media the runs' own; each run's state on its own buffers (Q4PfRun::b, this card's)
  std::span<const Q4PfRun> runs = {};
  // the runs' prefill_pass `before` (run h, layer l, ple) on this card: one request's prompt in two runs, the prefix
  // cache's snapshot between them (Qwen4ExpTpEngine::prefill's grid tail)
  std::function<void(uint32_t h, uint32_t l, bool ple)> before = {};
};
// `n` (1 to kTpPfChunks) consecutive chunks in flight on both cards - Qwen3.8's TP prefill
// wavefront: each card appends, for unit u, chunk A's unit then chunk B's, each preceded by the wait for that
// chunk's crossing of unit u - 1; a crossing runs on the card's copy-engine list (Q4TpPrefill::bcs) after the unit's
// ready, so A's crossing of unit u rides beside B's compute of unit u and the reverse. A QSA unit under the indexer's
// row split is appended in two parts: both cards up to their selection rows' copy, then both from the attention, which
// waits for the peer's (each wait after the signal it waits for). Unit u of B follows unit u of A
// on the in-order compute list, so the state (KV, GDN, rings) of a layer is A's when B reads it, as two consecutive
// chunks on one card. Leaves each chunk as Q4TpChunk says (and the head's pass on its card, per chunk in order).
//
// With Q4TpChunk::rsplit (on any chunk of the set) a split chunk's unit is appended in two parts: its gated residual
// (the wait for the unit u - 1 crossing, the PLE layer's residual rows sent (both cards), then its rows' gated residual
// and their x sent (both cards)) and later its block (the wait for the peer's x rows, the block, the row split's second
// part), the other chunks' parts between them (each chunk a part behind the one before; a chunk not split runs its
// unit whole in its block's place). A chunk's x is its own (Q4TpPrefill::x), so another chunk's gated residual does
// not overwrite the x a block reads.
//
// An int3 layer's MoE block is itself appended in two parts where the other chunks (split or not, a pass too) hold at
// least half the largest one's rows: up to the SwiGLU rows, with this card's half of the rotation block across the cut
// sent on the copy engine; then, the other chunks' parts between, from the wait for the peer's half on. An unsplit
// chunk's gated residual and block are then parts of their own too. The same arithmetic, so the same bits; the
// rotation's words (256 B a routed row and layer each way: 4.0 GB at 32k ids) no longer hold the compute lists.
//
// `before`: called with (chunk h, card r, unit u, ple) right before card r's list takes chunk h's unit u (u < 2 x
// layers; where the unit is appended in parts ple names the gated residual's - the PLE layer's block runs there - and
// !ple the block's; otherwise both, ple first, before the whole unit) and with (h, r, 2 x layers, false) before its tail (the
// head's pass) - after chunk h - 1's same part on that list: a copy it appends there holds the state chunk h - 1 left
// (the prefix cache's snapshot at a block end inside the set).
void prefill_pair_tp(const loader::Q4LoadedModel& m, const std::array<std::array<Q4TpChunk, 2>, kTpPfChunks>& chunks,
                     const uint32_t* pos, const uint32_t* C, uint32_t n,
                     std::optional<std::function_ref<void(uint32_t h, uint32_t r, uint32_t u, bool ple)>> before = {},
                     uint32_t yield_every = 0, const std::function<void()>& on_yield = {});
// A chunk of C rows whose gated residuals can be split by rows (Q4TpChunk::rsplit): at least 1024 rows. Card 0's rows
// are whole 256-row tiles (tp_rows_cut: the up-mix GEMM pads its M, card 0's padding would write card 1's x rows);
// card 1's may be ragged (a prefix-cache walk's last chunk ends at the prompt), its padding past C in the chunk's x.
bool tp_rsplit_rows(uint32_t C);

// The tail only the LAST chunk runs: decode's final mixer over row `last_row` (its H, the pending
// y and inject weights), lm_head and the two argmax stages - decode's binaries, so the first generated id is chosen
// exactly as every later one. The caller sets the device's Control::{pos = base + L - 1, n_active = 1};
// argmax_stage2 leaves pos = base + L and the id in cur_token[0]. kPrefillHeadLaunches launches. With the
// MTP head the chunk's rows were materialised for the head's pass, so the final mixer reads `R_last` (that row of R,
// nothing pending: combine _X) instead.
void prefill_head(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                  const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t last_row, const void* R_last = nullptr);
// a tensor-parallel card's tail - the last row's two partials (`fold`: the last unit's slot,
// fp32 [2][kPfC][hidden]) copied side by side into b.partials and folded by combine _S2 at M = 1 with the final mixer's
// norm, the mixer, the card's vocabulary half of lm_head and tp_argmax's two stages (the card's best id and its value
// into b.control's out_token / out_value; the host merges the two cards'). kPrefillHeadLaunches launches.
// `H` / `inj`: the last chunk's rows when not the chunk scratch's (Q4TpPrefill::H / inj). `R_last` (the MTP head's
// card): the head's pass materialised the rows and then wrote the head's input over H, so the final mixer reads that
// row of R with nothing pending (combine _X), as prefill_head's R_last. `i8_sums` (tp_i8_sums of the last chunk): the
// slot holds the two halves added, one bf16 row set (tp_i8_slot), folded by combine _Y.
void prefill_head_tp(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                     const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t last_row, const float* fold,
                     uint32_t rows, uint32_t rank, const model::Qwen4ExpDesc& card, const void* H = nullptr, const void* inj = nullptr,
                     const void* R_last = nullptr, bool i8_sums = false);

}  // namespace runtime::qwen4exp
