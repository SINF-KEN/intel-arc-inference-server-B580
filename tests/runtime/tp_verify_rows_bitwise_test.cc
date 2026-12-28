// on the cards: Qwen3.8-27B under tp, a verified row's bits against the plain step's at every list width - what
// `b70-serve --parallel tp` promises (runtime::TpOptions::deterministic): a request's ids do not depend
// on the lists that compute its rows, so greedy speculative text is the plain greedy text and several requests at once
// write what each writes alone.
//
// The pairs as b70-serve builds them (cli::TpPair: the plan, the int8 head, the drafter's halves or the MTP head, the
// slots' KV page pool). Per prompt (code, prose, cjk; and a 4,096-id one, past every depth switch of the attention):
//   the plain run - a pair without a proposer, one sequence: the prompt prefilled, then `--steps` plain steps (the
//     decode list, TpEngine::generate): each step's logits row and argmax - what `--spec off` writes;
//   one sequence with the proposer: S0 = the prompt prefilled, then for every list width M = 1..max_draft() + 1 (1:
//     verify(0), the proposer's plain step; 2..8 the verify lists; 16 a block of 16's tap list) the plain run's ids
//     walked M at a time - verify(M - 1) with the plain run's next M - 1 ids as the drafts, commit(M - 1) - and every
//     row's logits and argmax must equal the plain step's at that position, bit for bit;
//   with --seqs N (2..8): N slots on one KV page pool, each holding the prompt - slot 0's own lists at M = 1..8, then
//     the row lists across slots (TpEngine::verify_rows: R runs of W rows each, every run the plain run's ids) at 2..8,
//     16 and 32 rows, every row against the plain step's;
//   with --seqs N --trees only draft trees over the slots (tree_walks.h), in a build with their kernels.
//
// usage: tp_verify_rows_bitwise_test <target snapshot> <drafter snapshot | mtp> [--no-deterministic] [--seqs N [--trees]]
//        [--steps N (256)] [--prompts code,prose,cjk,long4k,page] [kv8]
// --no-deterministic walks the lists in their fastest forms, which part (printed; the exit is 1 where one parts).
// SKIP (77) when a checkpoint is missing or two cards with peer access are not visible.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "cli/tp_pair.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/snapshot.h"
#include "loader/trained_context.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/tp_engine.h"
#include "runtime/tree_walks.h"

namespace {
using Ids = std::vector<uint32_t>;
constexpr size_t V = model::Qwen35::kVocab;

uint64_t row_hash(const float* row) {   // FNV-1a over the row's bytes
  const auto* p = reinterpret_cast<const uint8_t*>(row);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < V * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}
double distance(const float* a, const float* b) {   // 1 - cosine
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < V; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return 1 - ab / std::sqrt(aa * bb);
}

// rows [row0, row0 + rows) of the last list's logits, each card's vocabulary half gathered into full rows (any width:
// the 16- and 32-row lists' too)
void logits(runtime::TpEngine& e, uint32_t row0, uint32_t rows, std::vector<float>& out) {
  out.resize(size_t(rows) * V);
  const size_t N = V / model::kTpSize;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    l0::CmdList imm = l0::CmdList::immediate(e.context(r));
    for (uint32_t m = 0; m < rows; ++m)
      imm.copy(out.data() + size_t(m) * V + r * N, e.buffers(r).logits.as<float>() + size_t(row0 + m) * N,
               N * sizeof(float));
  }
}

struct Ref {
  Ids g;                                  // g[0] = the pending id after the prefill, g[i + 1] = step i's argmax
  std::vector<std::vector<float>> rows;   // step i's logits row
};

// A session snapshot of the selected slot: the state (with the drafter's ring), KV [0, pos) and the pending id.
struct Snap {
  std::vector<uint8_t> st, kv;
  uint32_t pos, pending;
  explicit Snap(runtime::TpEngine& e)
      : st(e.state_bytes()), kv(std::max(size_t(1), e.kv_bytes(e.pos()))), pos(e.pos()), pending(e.pending()) {
    e.save_state(st.data());
    e.save_kv(0, pos, kv.data());
  }
  void restore(runtime::TpEngine& e) const {
    e.load_state(st.data(), pos);
    e.load_kv(0, pos, kv.data());
    e.set_token(pending);
  }
};

struct Walk {
  uint32_t rows = 0, bad_h = 0, bad_id = 0, first = UINT32_MAX;
  double far = 0;   // the most a row's cosine distance from the plain step's
  void row(const Ref& ref, uint32_t i, const float* h, uint32_t id) {
    ++rows;
    const bool dh = row_hash(h) != row_hash(ref.rows[i].data()), di = id != ref.g[i + 1];
    far = std::max(far, distance(h, ref.rows[i].data()));
    bad_h += dh;
    bad_id += di;
    if ((dh || di) && first == UINT32_MAX) first = i;
  }
};

// the selected slot's own lists: the plain run's ids M at a time from S0
Walk walk(runtime::TpEngine& e, const Snap& s0, const Ref& ref, uint32_t M, std::vector<float>& buf) {
  s0.restore(e);
  Walk w;
  for (uint32_t i = 0; i + M <= ref.rows.size(); i += M) {
    for (uint32_t r = 1; r < M; ++r) e.set_draft_input(r - 1, ref.g[i + r]);
    e.verify(M - 1);
    logits(e, 0, M, buf);
    for (uint32_t r = 0; r < M; ++r) w.row(ref, i + r, buf.data() + r * V, e.verify_ids()[r]);
    e.commit(M - 1, ref.g[i + M]);
  }
  return w;
}

// the row lists: R slots (each at S0, its own snapshot) as R runs of W rows, every run the plain run's ids
Walk walk_rows(runtime::TpEngine& e, const std::vector<Snap>& s0, const Ref& ref, uint32_t R, uint32_t W,
               std::vector<float>& buf) {
  for (uint32_t s = 0; s < R; ++s) {
    e.select(s);
    s0[s].restore(e);
  }
  Walk w;
  std::vector<runtime::TpEngine::Run> runs;
  for (uint32_t s = 0; s < R; ++s) runs.push_back({s, W - 1});
  for (uint32_t i = 0; i + W <= ref.rows.size(); i += W) {
    for (uint32_t s = 0; s < R; ++s) {
      e.select(s);
      for (uint32_t r = 1; r < W; ++r) e.set_draft_input(r - 1, ref.g[i + r]);
    }
    e.verify_rows(runs);
    logits(e, 0, R * W, buf);
    for (uint32_t s = 0; s < R; ++s)
      for (uint32_t r = 0; r < W; ++r) w.row(ref, i + r, buf.data() + (s * W + r) * V, e.rows_ids()[s * W + r]);
    for (uint32_t s = 0; s < R; ++s) {
      e.select(s);
      e.commit(W - 1, ref.g[i + W]);
    }
  }
  e.select(0);
  return w;
}

// Draft trees over the slots at their snapshots.
uint32_t walk_trees(runtime::TpEngine& e, const std::string& what, const std::vector<Snap>& s0, const Ref& ref) {
  std::vector<float> buf;
  const auto row = [&](const float* h, uint32_t id) {
    const uint64_t x = row_hash(h);
    const auto* p = reinterpret_cast<const uint8_t*>(&x);
    return tree_walks::Row{id, {p, p + sizeof(x)}};
  };
  tree_walks::Ops ops;
  ops.restore = [&](uint32_t q) {
    e.select(q);
    s0[q].restore(e);
  };
  ops.step = [&](const std::vector<tree_walks::Run>& runs) {
    std::vector<runtime::TpEngine::Run> r;
    uint32_t n = 0;
    for (const auto& x : runs) {
      r.push_back({x.slot, uint32_t(x.ids.size()) - 1, x.ids, x.parent});
      n += uint32_t(x.ids.size());
    }
    e.verify_rows(r);
    logits(e, 0, n, buf);
    std::vector<tree_walks::Row> out;
    for (uint32_t i = 0; i < n; ++i) out.push_back(row(buf.data() + size_t(i) * V, e.rows_ids()[i]));
    return out;
  };
  ops.chain = [&](uint32_t q, const std::vector<uint32_t>& ids) {
    e.select(q);
    const uint32_t pos = e.pos(), pending = e.pending();
    const tree_walks::Row last = ops.step({{q, ids, {}}}).back();
    for (uint32_t r = 0; r < model::kTpSize; ++r) {   // one chain's list, the request's own, leaves it behind its rows
      auto& ctl = const_cast<runtime::Control&>(e.control(r));
      ctl.pos = pos;
      ctl.cur_token[0] = pending;
    }
    return last;
  };
  ops.commit = [&](uint32_t q, const std::vector<uint8_t>& path, uint32_t next) {
    e.select(q);
    e.commit_path(path, next, /*defer_projection=*/true);
  };
  ops.state = [&](uint32_t q) {
    e.select(q);
    Snap s(e);
    s.st.insert(s.st.end(), s.kv.begin(), s.kv.end());
    const auto* p = reinterpret_cast<const uint8_t*>(&s.pending);
    s.st.insert(s.st.end(), p, p + 4);
    tree_walks::clear_stale_ring(s.st, model::qwen38(), s.pos);   // the one-card layout (TpEngine::save_state)
    return s.st;
  };
  const tree_walks::Reference r{ref.g, [&](uint32_t i) { return row(ref.rows[i].data(), 0).bits; }};
  uint32_t bad = 0;
  if (!e.tap_drafter()->card(0).wide_block()) {   // DFlash 2
    std::vector<runtime::TpEngine::DraftRun> runs;
    for (uint32_t q = 0; q < e.slots(); ++q) {
      ops.restore(q);
      runs.push_back({q, e.slots() > 4 ? 3u : 7u, q % 2 ? 0.7f : 0.0f, 5 + q});
    }
    e.draft_tap_rows(runs);
    for (const auto& x : runs)
      bad += tree_walks::check_pairs(what + ", request " + std::to_string(x.slot), e.tap_readback(x.slot),
                                     e.tap_drafter()->slot_pairs(x.slot), x.k);
  }
  bad += tree_walks::walk(what + ", one request", ops, r, e.max_rows(), tree_walks::lone_lists());
  if (e.slots() > 1)
    bad += tree_walks::walk(what + ", several", ops, r, e.max_rows(), tree_walks::shared_lists(e.slots()));
  e.select(0);
  return bad;
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  std::stringstream in(s);
  for (std::string t; std::getline(in, t, ',');) v.push_back(t);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <target> <drafter|mtp> [--deterministic] [--seqs N] [--steps N] [--prompts a,b] "
                         "[kv8]\n", argv[0]);
    return 2;
  }
  if (l0::Context::gpu_count() < 2 || !l0::Context::peer_access(0, 1) || !l0::Context::peer_access(1, 0)) {
    std::printf("SKIP: two cards with peer access both ways\n");
    return 77;
  }
  const std::string proposer = argv[2];
  cli::TpServe a;
  try {
    a.snapshot_dir = loader::resolve_snapshot(argv[1]);
    if (proposer != "mtp") {
      a.dflash.on = true;
      a.dflash.model = loader::resolve_snapshot(proposer);
      a.dflash.have_model = true;
    }
  } catch (const std::exception& ex) {
    std::printf("SKIP: %s\n", ex.what());
    return 77;
  }
  uint32_t steps = 256, seqs = 0;
  bool trees = false;
  std::vector<std::string> prompts{"code", "prose", "cjk", "long4k"};
  for (int i = 3; i < argc; ++i) {
    const std::string o = argv[i];
    if (o == "--deterministic") a.deterministic = true;   // the default
    else if (o == "--no-deterministic") a.deterministic = false;
    else if (o == "--trees") trees = true;
    else if (o == "kv8") a.kv_cache = runtime::KvCache::Int8;
    else if (i + 1 >= argc) throw std::runtime_error("option " + o + " needs a value");
    else if (o == "--steps") steps = uint32_t(std::stoul(argv[++i]));
    else if (o == "--seqs") seqs = uint32_t(std::stoul(argv[++i]));
    else if (o == "--prompts") prompts = split(argv[++i]);
    else throw std::runtime_error("unknown option " + o);
  }
  if (a.snapshot_dir.back() != '/') a.snapshot_dir += '/';
  a.max_len_arg = {false, 8192};
  a.mem_reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  a.trained = loader::trained_context(a.snapshot_dir);
  a.backend = runtime::PrefillBackend::L0;
  if (a.dflash.on) cli::dflash::resolve_format(a.dflash);
  const uint32_t vocab_used = model::qwen38().vocab_used;
  std::vector<Ids> ids;
  for (const std::string& p : prompts) {
    if (p == "long4k" || p == "page") {
      ids.push_back(golden::read_ids("tests/golden/prompts/long32k.ids"));
      ids.back().resize(p == "page" ? 2040 : 4096);
    } else {
      ids.push_back(golden::read_ids("tests/golden/prompts/" + p + ".ids"));
    }
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);

  // the plain run: no proposer, one sequence
  std::vector<Ref> refs;
  {
    cli::TpServe plain = a;
    plain.dflash = {};
    plain.mtp_k = 0;
    plain.max_num_seqs = 1;
    cli::TpPair pair(d0, d1, plain, vocab_used, false, "plain: ");
    runtime::TpEngine& e = *pair.engine;
    for (const Ids& p : ids) {
      e.reset();
      e.prefill(p);
      Ref r;
      r.g.push_back(e.pending());
      for (uint32_t i = 0; i < steps; ++i) {
        e.generate(1);
        r.rows.push_back(e.read_logits());
        r.g.push_back(e.pending());
      }
      refs.push_back(std::move(r));
    }
  }
  if (proposer == "mtp") a.mtp_k = runtime::TpEngine::kMaxDraft;
  std::printf("%s, %s, kv cache %s, %u plain steps a prompt\n", proposer == "mtp" ? "the MTP head" : "the drafter",
              a.deterministic ? "--deterministic" : "the default lists", runtime::kv_cache_name(a.kv_cache), steps);

  bool ok = true;
  std::vector<float> buf;
  const auto t0 = std::chrono::steady_clock::now();   // each line's time since here: where a long run spends it
  const auto report = [&](const std::string& p, const std::string& list, const Walk& w) {
    const bool same = w.bad_h == 0 && w.bad_id == 0;
    std::printf("  %7.1f s %-6s %-14s %4u rows: ", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                p.c_str(), list.c_str(), w.rows);
    if (same)
      std::printf("bitwise the plain steps\n");
    else
      std::printf("%u logits rows and %u ids differ, the first at step %u; the farthest row %.3g\n", w.bad_h, w.bad_id,
                  w.first, w.far);
    ok &= same;
  };
  const auto check_pending = [&](const std::string& p, uint32_t got, uint32_t want) {
    if (got == want) return true;
    std::printf("  %-6s the prefill's pending id %u, the plain run's %u\n", p.c_str(), got, want);
    ok = false;
    return false;
  };

  if (!trees) {   // one sequence with the proposer
    a.max_num_seqs = 1;
    cli::TpPair pair(d0, d1, a, vocab_used, false, "one: ");
    runtime::TpEngine& e = *pair.engine;
    std::vector<uint32_t> widths;
    for (uint32_t M = 1; M <= std::min(e.max_draft() + 1, runtime::TpEngine::kMaxRows); ++M) widths.push_back(M);
    if (e.tap_wide()) widths.push_back(16);
    for (size_t p = 0; p < ids.size(); ++p) {
      e.reset();
      e.prefill(ids[p]);
      const Snap s0(e);
      if (!check_pending(prompts[p], s0.pending, refs[p].g[0])) continue;
      for (uint32_t M : widths) report(prompts[p], "M " + std::to_string(M), walk(e, s0, refs[p], M, buf));
    }
  }

  // slots on one KV page pool (one request: its own cache): a slot's own lists, then the row lists across slots
  if (seqs >= 2 || (seqs == 1 && trees)) {
    a.max_num_seqs = seqs;
    cli::TpPair pair(d0, d1, a, vocab_used, false, "slots: ");
    runtime::TpEngine& e = *pair.engine;
    const uint32_t own = std::min(e.max_draft() + 1, runtime::TpEngine::kMaxRows);
    if (trees && !(e.takes_trees(8) && e.takes_trees(16))) {
      std::printf("SKIP: no kernels for draft trees in this build\n");
      return 77;
    }
    // (runs, rows a run): 2..8 rows, and 16 and 32 where the wide lists are built
    std::vector<std::pair<uint32_t, uint32_t>> combos;
    for (uint32_t M = 2; M <= runtime::TpEngine::kMaxRows; ++M)
      for (uint32_t R = 2; R <= std::min(seqs, M); ++R)
        if (M % R == 0 && M / R <= own) combos.push_back({R, M / R});
    for (uint32_t M : {16u, 32u})
      if (M <= e.max_rows())
        for (uint32_t R = 2; R <= seqs; R *= 2)
          if (M % R == 0 && M / R <= own) combos.push_back({R, M / R});
    for (size_t p = 0; p < ids.size(); ++p) {
      std::vector<Snap> s0;
      bool same = true;
      for (uint32_t s = 0; s < seqs; ++s) {
        e.select(s);
        e.reset();
        e.prefill(ids[p]);
        s0.emplace_back(e);
        same &= check_pending(prompts[p], s0.back().pending, refs[p].g[0]);
      }
      if (!same) continue;
      if (trees) {
        ok &= walk_trees(e, prompts[p], s0, refs[p]) == 0;
        continue;
      }
      e.select(0);
      for (uint32_t M = 1; M <= own; ++M) report(prompts[p], "slot M " + std::to_string(M), walk(e, s0[0], refs[p], M, buf));
      for (const auto& [R, W] : combos)
        report(prompts[p], "rows " + std::to_string(R) + "x" + std::to_string(W),
               walk_rows(e, s0, refs[p], R, W, buf));
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
