#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/dflash.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/dflash/pair_host.h"

// the DFlash drafter's device buffers, allocated exactly as runtime::dflash::sizes() says (the
// planner's formula; dflash_sizes.h lists every buffer and its layout). Owned beside the drafter's weights; the draft
// and projection lists (dflash_capture.h) bind them once.
namespace runtime::dflash {

// one sequence's drafter state - its control block and readback (shared memory), its context ring and
// its tap buffer - sized as DFlashSizes' terms of those names. DFlashBuffers' own members are the first sequence's;
// every further sequence slot of the engine holds one of these (DFlashBuffers::add_sessions).
struct DFlashSession {
  DFlashSession(l0::Context& ctx, const DFlashSizes& sz, bool host_copies = false);
  l0::Mem dctl, out, ring_k, ring_v, taps;
  // host_copies: dctl and out in device memory, the host's copies here (see DFlashBuffers)
  [[=gs::Outside("host memory: the host's copies of the control block and readback")]] std::unique_ptr<l0::Mem> dctl_host;
  [[=gs::Outside("host memory: the host's copies of the control block and readback")]] std::unique_ptr<l0::Mem> out_host;
  DFlashCtl* ctl() const { return (dctl_host ? *dctl_host : dctl).as<DFlashCtl>(); }
  const DFlashDraftOut* readback() const { return (out_host ? *out_host : out).as<DFlashDraftOut>(); }
  size_t bytes() const;
  void zero(l0::CmdList& imm);   // ring and taps zeroed, control and readback reset
};

struct DFlashBuffers {
  // head_rows: the target's lm_head rows (the head GEMV's N).
  // `host_candidates` (a TP card's half): cand and unary (and DSpine's ds_base) with host copies (cand_host ...) - the host
  // merges the two cards' top-16 lists there between the draft list and the tail. `draft_rows`: the scratch's rows -
  // the block's kM, or the batched pass's seqs_rows() beside several sequences.
  DFlashBuffers(l0::Context& ctx, const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows,
                uint32_t max_len, loader::DraftFormat format = loader::DraftFormat::Int8, bool candidate_head = false,
                bool host_candidates = false, uint32_t draft_rows = kernels::dflash::kM, bool host_copies = false);

  model::DFlashDesc desc;
  uint32_t target_hidden, head_rows, max_len, draft_rows;
  DFlashSizes sz;
  // shared memory; `host_copies`: device memory, and the host reads and writes dctl_host / out_host - every list the
  // capture builds copies the host's control block in before its first launch and both blocks back after its last,
  // so no page the host touches migrates between lists.
  l0::Mem dctl, out;
  bool host_copies = false;
  [[=gs::Outside("host memory: the host's copies of the control block and readback")]] std::unique_ptr<l0::Mem> dctl_host;
  [[=gs::Outside("host memory: the host's copies of the control block and readback")]] std::unique_ptr<l0::Mem> out_host;
  l0::Mem rope, ring_k, ring_v, taps, resid, h, x, xa, gout, q, kb, vb, part, kv, logits, tpart, cand, unary;
  std::unique_ptr<l0::Mem> co, hid, candidate;   // DFlash 2 only (hid also Kolibri DSpark's: ones, its Markov walk)
  std::unique_ptr<l0::Mem> rowsum;               // the candidate head past 8 head rows
  std::unique_ptr<l0::Mem> ds_raw, ds_packed, ds_rms, ds_base, ds_tree;   // DSpine only
  // host_candidates: cand, unary and ds_base stay in device memory; a TP half's draft list copies them here after its
  // last launch and its tail copies them back before its first, so the host's merge touches no shared page
  [[=gs::Outside("host memory: the host's copies of the candidates the TP merge reads and writes")]]
  std::unique_ptr<l0::Mem> cand_host, unary_host, ds_base_host;

  // sessions 1..n-1 for an engine of n sequence slots (session 0 is the members above).
  std::vector<std::unique_ptr<DFlashSession>> sessions;
  void add_sessions(l0::Context& ctx, uint32_t n);
  // Session s's buffers (0: the members above) and its reset - ring and taps zeroed, control and readback reset.
  struct Session {
    l0::Mem *dctl, *out, *ring_k, *ring_v, *taps;
    l0::Mem *dctl_host = nullptr, *out_host = nullptr;   // host_copies
    DFlashCtl* ctl() const { return (dctl_host ? dctl_host : dctl)->as<DFlashCtl>(); }
    const DFlashDraftOut* readback() const { return (out_host ? out_host : out)->as<DFlashDraftOut>(); }
  };
  Session session(uint32_t s);
  void zero_session(l0::CmdList& imm, uint32_t s);
  // the batched draft's row table (uint [M + 8 blocks] for the list's M rows, room for the widest list: rows_sizes;
  // per row its slot or 0xFFFFFFFF, then per slot row0, rows, pos, K, anchor, temperature bits, seed lo, seed hi -
  // df_prep.cl's SEQS) - with sessions only.
  std::unique_ptr<l0::Mem> seqs;
  // the row lists' taps (every row's, [kM][taps][hidden] bf16 as `taps`) and the rows projection's table
  // (`seqs`' layout: per slot row0, its committed rows, its first position) - with sessions only.
  std::unique_ptr<l0::Mem> rows_taps, proj_seqs;
  // The host writes the two tables here and every list that reads one copies it in before its first launch, so no
  // shared page migrates between the host's write and the card's read (90 us a table).
  [[=gs::Outside("host memory: the host's images of the batched lists' row tables")]]
  std::unique_ptr<l0::Mem> seqs_host, proj_seqs_host;
  // A TP half past kSeqs sessions: the second group's seqs_host, cand_host and unary_host, so both groups' draft lists
  // run before either's merge. The first group's list then also writes hid (its rows' selector projection), which its
  // tail reads: x holds the second's rows by then.
  [[=gs::Outside("host memory: the second group's images of the row table and of the candidates")]]
  std::unique_ptr<l0::Mem> seqs_host1, cand_host1, unary_host1;
  // DFlash 2: its candidates scored after any sender, on the host; on where the target verifies draft trees
  PairHost pairs;
  uint32_t hid_slices() const {   // the slices of the selector's projection in `hid`
    return uint32_t(sz.hid / (size_t(draft_rows) * desc.sel_rank * 4));
  }
  // The scores' keeping begins, before the draft lists are captured: `pred` / `succ` the selector's codebooks.
  void keep_pairs(l0::Context& ctx, const l0::Mem& pred, const l0::Mem& succ) {
    pairs.keep(ctx, pred.ptr(), succ.ptr(), desc.vocab, desc.sel_rank, sz.hid);
  }

  DFlashCtl* ctl() const { return (dctl_host ? *dctl_host : dctl).as<DFlashCtl>(); }
  const DFlashDraftOut* readback() const { return (out_host ? *out_host : out).as<DFlashDraftOut>(); }
  size_t bytes() const;   // == sz.total() + the further sessions'
  // Zero the ring and every scratch, reset the control block and the readback. The immutable RoPE table is
  // uploaded once at construction; a session reset leaves it alone (the ring then holds no position).
  void zero(l0::CmdList& imm);
};

// one allocation of each sizes member's name (runtime/gpu_state.h).
static_assert(gs::buffers_problem<l0::Mem, DFlashSession, SessionSizes>().empty(),
              gs::buffers_problem<l0::Mem, DFlashSession, SessionSizes>());
static_assert(gs::buffers_problem<l0::Mem, DFlashBuffers, SessionSizes, DFlashSizes, RowsSizes>().empty(),
              gs::buffers_problem<l0::Mem, DFlashBuffers, SessionSizes, DFlashSizes, RowsSizes>());

}  // namespace runtime::dflash
