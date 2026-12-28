// on the card: Qwen3.8 one card, a verified row's bits do not depend on the list that computes it. Greedy
// speculative decoding is then lossless: its text is the plain greedy text.
//
// The engine as b70-decode and b70-serve build it for a greedy request: the int8 head, the drafter given (its packed
// int4 linears where it ships them, its 2-bit candidate head), the default KV cache, the verify lists' greedy head.
// Per prompt (code, prose, cjk; and a 4,096-id one, past every depth switch of the attention): S0 = the prompt
// prefilled, then the reference - `--steps` plain steps (verify(0) + commit(0)): their ids and each step's head input
// (the final norm's bf16 row). Then from S0 again, for every list width M the drafter reaches (2..8, and 16 for a block
// of 16: its tap list), the same ids walked M at a time - verify(M - 1) with the reference's next M - 1 ids as the
// drafts, commit(M - 1) - and every row's head input and argmax must equal the plain step's at that position, bit for
// bit. With a draft tree (tree_built()), chains of 16 through verify_tree / commit_tree likewise.
//
// `images`: the code prompt with two images in it (media_prompt.h: an 8 x 8 merged grid at 16, one image token at
// 104; random rows), the model loaded with the vision tower (the _MR builds: every list, the tree's included, at the
// media's rope shift). `kv8` / `l0-int8`: the int8 KV cache, the int8 prompt pass.
//
// `--seqs N` (2..8): in place of the one-request engine, N slots on one KV page pool (each up to 8192), each holding
// the prompt - the reference slot 0's own plain steps (a pool binds its one form, so a one-request engine's lists
// round apart by design); slot 0's own lists at M = 2..8 (MTP: 2..4), then the row lists across slots
// (Engine::verify_rows: R runs of W rows each, every run the reference's ids) at 2..8, 16 and 32 rows, every row's
// head input and argmax against the plain step's. `mtp` in place of the drafter: the MTP head as the proposer.
// With `--trees` these slots only walk draft trees (tree_walks.h), one request alone and several in a list, in a build with
// the trees' kernels, `--seqs 1` over the one-request engine; the prompt `page` (2,040 ids) stores their rows across a
// page's end.
//
// usage: verify_rows_bitwise_test <target snapshot> <drafter | mtp> [--steps N (256)] [--seqs N [--trees]]
//        [--prompts code,prose,cjk,long4k,images] [kv8] [l0-int8]
// SKIP (77) when either checkpoint is missing.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "media_prompt.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/draft_tree.h"
#include "runtime/engine.h"
#include "runtime/gemv_kind.h"
#include "runtime/tree_walks.h"

namespace {

struct Ctx {
  l0::Context& ctx;
  runtime::Engine& e;
  runtime::Control* ctl;
  l0::CmdList imm;
  size_t hidden;
  // the head input of rows [0, m): bf16 [m][hidden]
  std::vector<uint16_t> rows(uint32_t m) {
    std::vector<uint16_t> v(size_t(m) * hidden);
    imm.copy(v.data(), e.buffers().x.ptr(), v.size() * 2);
    return v;
  }
};

// A session snapshot: state (with the drafter's ring) + KV [0, pos) + the pending id.
struct Snap {
  l0::Mem st, kv;
  uint32_t pos, pending;
  explicit Snap(Ctx& c)
      : st(c.ctx, l0::MemKind::Host, c.e.state_bytes()),
        kv(c.ctx, l0::MemKind::Host, std::max(size_t(1), c.e.kv_bytes(c.e.pos()))),
        pos(c.e.pos()),
        pending(c.ctl->cur_token[0]) {
    c.e.save_state(st.ptr());
    c.e.save_kv(0, pos, kv.ptr());
  }
  void restore(Ctx& c) const {
    c.e.load_state(st.ptr(), pos);
    c.e.load_kv(0, pos, kv.ptr());
    c.ctl->cur_token[0] = pending;
    c.ctl->n_active = 1;
  }
};

struct Ref {
  std::vector<uint32_t> g;                 // g[0] = the pending id at S0, g[i + 1] = step i's argmax
  std::vector<std::vector<uint16_t>> h;    // step i's head input
};

Ref plain(Ctx& c, const Snap& s0, uint32_t steps) {
  s0.restore(c);
  Ref r;
  r.g.push_back(c.ctl->cur_token[0]);
  for (uint32_t i = 0; i < steps; ++i) {
    c.e.verify(0);
    r.h.push_back(c.rows(1));
    const uint32_t t = c.e.verify_ids()[0];
    c.e.commit(0, t);
    r.g.push_back(t);
  }
  return r;
}

// One width's walk against the reference: rows differing from the plain step (head input or argmax) and the first.
struct Walk {
  uint32_t rows = 0, bad_h = 0, bad_id = 0, first = UINT32_MAX;
};
void check_row(Walk& w, const Ref& ref, const uint16_t* h, size_t hidden, uint32_t id, uint32_t i) {
  ++w.rows;
  const bool dh = std::memcmp(h, ref.h[i].data(), hidden * 2) != 0, di = id != ref.g[i + 1];
  w.bad_h += dh;
  w.bad_id += di;
  if ((dh || di) && w.first == UINT32_MAX) w.first = i;
}

Walk walk(Ctx& c, const Snap& s0, const Ref& ref, uint32_t M) {
  s0.restore(c);
  Walk w;
  const uint32_t k = M - 1;
  for (uint32_t i = 0; i + M <= ref.h.size(); i += M) {
    uint32_t* drafts = k >= runtime::DecodeBuffers::kM ? c.ctl->wide_cur : c.ctl->cur_token;
    for (uint32_t r = 1; r <= k; ++r) drafts[r] = ref.g[i + r];
    c.e.verify(k);
    const std::vector<uint16_t> h = c.rows(M);
    for (uint32_t r = 0; r < M; ++r) check_row(w, ref, h.data() + r * c.hidden, c.hidden, c.e.verify_ids()[r], i + r);
    c.e.commit(k, ref.g[i + M]);
  }
  return w;
}

// chains of 16 through the tree list: tree_desc of a chain, the reference's ids as the drafts, commit_tree on the path
Walk tree_chain(Ctx& c, runtime::dflash::DFlashDrafter& d, const Snap& s0, const Ref& ref) {
  s0.restore(c);
  Walk w;
  constexpr uint32_t M = 16;
  std::vector<uint8_t> path(M);
  for (uint32_t r = 0; r < M; ++r) path[r] = uint8_t(r);
  for (uint32_t i = 0; i + M <= ref.h.size(); i += M) {
    d.draft(c.e, M - 1, 0.0f, 0);   // the tree list reads the drafter's saved states
    runtime::tree_desc(c.ctl->tree, runtime::chain_tree(M));
    for (uint32_t r = 1; r < M; ++r) c.ctl->wide_cur[r] = ref.g[i + r];
    c.e.verify_tree();
    const std::vector<uint16_t> h = c.rows(M);
    for (uint32_t r = 0; r < M; ++r) check_row(w, ref, h.data() + r * c.hidden, c.hidden, c.e.verify_ids()[r], i + r);
    c.e.commit_tree(path, ref.g[i + M]);
  }
  return w;
}

// diagnosis: at the first differing step s of width M, each FA layer's attention inputs and output (CaptureOptions::
// attn_dump) of the plain step at s against those of the M-row list's row at s - the first FA layer where they part.
void dump(Ctx& c, const Snap& s0, const Ref& ref, uint32_t M, uint32_t s, runtime::CaptureOptions opt) {
  const uint32_t fa = c.e.model().desc->fa_layers;
  l0::Mem dev(c.ctx, l0::MemKind::Device, size_t(fa) * runtime::kAttnDumpLayerBytes);
  const runtime::CaptureOptions base = opt;
  opt.attn_dump = dev.ptr();
  c.e.recapture_verify(opt);
  auto run = [&](uint32_t from, uint32_t k) {
    s0.restore(c);
    for (uint32_t i = 0; i < from; ++i) {
      c.e.verify(0);
      c.e.commit(0, ref.g[i + 1]);
    }
    for (uint32_t r = 1; r <= k; ++r) c.ctl->cur_token[r] = ref.g[from + r];
    c.e.verify(k);
    std::vector<uint8_t> v(dev.size());
    c.imm.copy(v.data(), dev.ptr(), v.size());
    return v;
  };
  const uint32_t g0 = s - s % M, row = s - g0;
  const std::vector<uint8_t> a = run(s, 0), b = run(g0, M - 1);
  constexpr size_t R = runtime::kAttnDumpRow;
  for (uint32_t f = 0; f < fa; ++f) {
    const uint8_t* la = a.data() + size_t(f) * runtime::kAttnDumpLayerBytes;
    const uint8_t* lb = b.data() + size_t(f) * runtime::kAttnDumpLayerBytes;
    const bool q = std::memcmp(la, lb + row * R * 4, R * 4) != 0;
    const bool g = std::memcmp(la + 8 * R * 4, lb + 8 * R * 4 + row * R * 4, R * 4) != 0;
    const bool o = std::memcmp(la + 16 * R * 4, lb + 16 * R * 4 + row * R * 2, R * 2) != 0;
    if (q || g || o) {
      std::printf("    dump M %u step %u (row %u): FA layer %u (layer %u) parts first: q %s, gate %s, out %s\n", M, s,
                  row, f, 4 * f + 3, q ? "differs" : "same", g ? "differs" : "same", o ? "differs" : "same");
      break;
    }
    if (f + 1 == fa) std::printf("    dump M %u step %u (row %u): every FA layer's q, gate and out the same\n", M, s, row);
  }
  c.e.recapture_verify(base);
}

// the row lists: R slots (each at its snapshot) as R runs of W rows, every run the reference's ids
Walk walk_rows(Ctx& c, const std::vector<Snap>& s0, const Ref& ref, uint32_t R, uint32_t W) {
  for (uint32_t q = 0; q < R; ++q) {
    c.e.select(q);
    c.ctl = c.e.control();
    s0[q].restore(c);
  }
  Walk w;
  std::vector<runtime::Engine::Run> runs;
  for (uint32_t q = 0; q < R; ++q) runs.push_back({q, W - 1});
  for (uint32_t i = 0; i + W <= ref.h.size(); i += W) {
    for (uint32_t q = 0; q < R; ++q) {
      c.e.select(q);
      for (uint32_t r = 1; r < W; ++r) c.e.control()->cur_token[r] = ref.g[i + r];
    }
    c.e.verify_rows(runs);
    const std::vector<uint16_t> h = c.rows(R * W);
    for (uint32_t q = 0; q < R; ++q)
      for (uint32_t r = 0; r < W; ++r)
        check_row(w, ref, h.data() + size_t(q * W + r) * c.hidden, c.hidden, c.e.rows_ids()[q * W + r], i + r);
    for (uint32_t q = 0; q < R; ++q) {
      c.e.select(q);
      c.e.commit(W - 1, ref.g[i + W]);
    }
  }
  c.e.select(0);
  c.ctl = c.e.control();
  return w;
}

// Request 0's rows of a list against the plain steps', and the pending id's K and V a full-attention layer: layer n's come
// from the layers before it alone, so the first that differs says where the list's first wrong value is. The plain lists
// first (8 rows, and two requests' 8 each in 16), then chains through the lists of trees, then a tree, and one whose side
// rows hold ids of elsewhere in the text; the first list that differs ends it.
uint32_t first_layers(Ctx& c, const std::string& what, const std::vector<Snap>& s0, const Ref& ref) {
  runtime::Engine& e = c.e;
  const uint32_t layers = e.model().desc->fa_layers;
  const auto restore = [&](uint32_t q) {
    e.select(q);
    c.ctl = e.control();
    s0[q].restore(c);
  };
  const auto kv = [&] {
    e.select(0);
    l0::Mem host(c.ctx, l0::MemKind::Host, e.kv_bytes(1));
    e.save_kv(s0[0].pos, s0[0].pos + 1, host.ptr());
    const auto* h = static_cast<const uint8_t*>(host.ptr());
    return std::vector<uint8_t>(h, h + host.size());
  };
  restore(0);
  e.verify(0);
  const std::vector<uint8_t> want = kv();
  struct List {
    const char* name;
    uint32_t n, own;   // request 0's rows, and how many of them are a chain
    std::vector<uint8_t> parent, other;   // request 1's rows (empty: it is not in the list)
    bool ids = false;   // of elsewhere, past the pending id
  };
  const std::vector<uint8_t> line8 = {0, 0, 1, 2, 3, 4, 5, 6}, tree4 = {0, 0, 0, 2},
                             tree8 = {0, 0, 1, 0, 3, 4, 3, 2};
  const List lists[] = {{"plain, a chain of 8", 8, 8, {}, {}},
                        {"plain, two chains of 8", 8, 8, {}, line8},
                        {"trees, a chain of 16", 16, 16, {}, {}},
                        {"trees, a chain of 4 beside a tree", 4, 4, {}, tree4},
                        {"trees, a tree of 8", 8, 1, tree8, {}},
                        {"trees, a tree of 8, other ids", 8, 1, tree8, {}, true}};
  for (const List& l : lists) {
    if (e.slots() == 1 && !l.other.empty()) continue;
    if (e.slots() > 1) restore(1);
    restore(0);
    std::vector<runtime::Engine::Run> runs = {{0, l.n - 1, {ref.g.begin(), ref.g.begin() + l.n}, l.parent}};
    if (l.ids)
      for (uint32_t r = 1; r < l.n; ++r) runs[0].ids[r] = ref.g[r * 13 + 2];
    if (!l.other.empty()) {
      const uint32_t n = uint32_t(l.other.size());
      runs.push_back({1, n - 1, {ref.g.begin(), ref.g.begin() + n}, n == 8 ? std::vector<uint8_t>{} : l.other});
    }
    e.verify_rows(runs);
    const std::vector<uint16_t> h = c.rows(l.own);
    std::string rows, pieces;
    for (uint32_t r = 0; r < l.own; ++r)
      if (std::memcmp(h.data() + size_t(r) * c.hidden, ref.h[r].data(), c.hidden * 2) != 0) rows += " " + std::to_string(r);
    const std::vector<uint8_t> got = kv();
    const size_t piece = got.size() / (2 * layers);
    for (uint32_t i = 0; i < 2 * layers; ++i)
      if (std::memcmp(&got[i * piece], &want[i * piece], piece) != 0)
        pieces += " " + std::string(i < layers ? "K" : "V") + std::to_string(i % layers);
    std::printf("  %s, %-34s rows that differ:%s; the pending id's layers of %u that differ:%s\n", what.c_str(), l.name,
                rows.empty() ? " none" : rows.c_str(), layers, pieces.empty() ? " none" : pieces.c_str());
    if (!rows.empty() || !pieces.empty()) return 1;
  }
  return 0;
}

// Draft trees over the slots at their snapshots.
uint32_t walk_trees(Ctx& c, const std::string& what, const std::vector<Snap>& s0, const Ref& ref) {
  runtime::Engine& e = c.e;
  const auto on = [&](uint32_t q) {
    e.select(q);
    c.ctl = e.control();
  };
  const auto row = [&](const std::vector<uint16_t>& h, uint32_t r, uint32_t id) {
    const auto* p = reinterpret_cast<const uint8_t*>(h.data() + size_t(r) * c.hidden);
    return tree_walks::Row{id, {p, p + c.hidden * 2}};
  };
  tree_walks::Ops ops;
  ops.restore = [&](uint32_t q) {
    on(q);
    s0[q].restore(c);
  };
  ops.chain = [&](uint32_t q, const std::vector<uint32_t>& ids) {
    on(q);
    const uint32_t k = uint32_t(ids.size()) - 1, pos = e.pos(), pending = c.ctl->cur_token[0];
    for (uint32_t r = 1; r <= k; ++r) c.ctl->cur_token[r] = ids[r];
    e.verify(k);
    c.ctl->pos = pos;   // the list leaves the request behind its rows, where a commit would put it back
    c.ctl->cur_token[0] = pending;
    return row(c.rows(k + 1), k, e.verify_ids()[k]);
  };
  ops.step = [&](const std::vector<tree_walks::Run>& runs) {
    std::vector<runtime::Engine::Run> r;
    uint32_t n = 0;
    for (const auto& x : runs) {
      r.push_back({x.slot, uint32_t(x.ids.size()) - 1, x.ids, x.parent});
      n += uint32_t(x.ids.size());
    }
    e.verify_rows(r);
    const std::vector<uint16_t> h = c.rows(n);
    std::vector<tree_walks::Row> out;
    for (uint32_t i = 0; i < n; ++i) out.push_back(row(h, i, e.rows_ids()[i]));
    return out;
  };
  ops.commit = [&](uint32_t q, const std::vector<uint8_t>& path, uint32_t next) {
    on(q);
    e.commit_path(path, next, /*defer_projection=*/true);
  };
  ops.state = [&](uint32_t q) {
    on(q);
    const Snap s(c);
    tree_walks::Bytes b(s.st.size() + s.kv.size() + 4);
    std::memcpy(b.data(), s.st.ptr(), s.st.size());
    std::memcpy(b.data() + s.st.size(), s.kv.ptr(), s.kv.size());
    std::memcpy(b.data() + b.size() - 4, &s.pending, 4);
    tree_walks::clear_stale_ring(b, *e.model().desc, s.pos);
    return b;
  };
  const tree_walks::Reference r{ref.g, [&](uint32_t i) {
                                  const auto* p = reinterpret_cast<const uint8_t*>(ref.h[i].data());
                                  return tree_walks::Bytes{p, p + c.hidden * 2};
                                }};
  uint32_t bad = 0;
  if (runtime::TapDrafter* d = e.tap_drafter(); !d->wide_block()) {   // DFlash 2
    std::vector<runtime::TapDrafter::DraftRun> runs;
    for (uint32_t q = 0; q < e.slots(); ++q) {
      ops.restore(q);
      runs.push_back({q, std::min(7u, e.slots() > 4 ? 3u : d->max_k()), q % 2 ? 0.7f : 0.0f, 5 + q});
    }
    d->draft_rows(e, runs);
    for (const auto& x : runs)
      bad += tree_walks::check_pairs(what + ", request " + std::to_string(x.slot), d->readback(x.slot), d->slot_pairs(x.slot), x.k);
  }
  if (e.kv_cache() == runtime::KvCache::Bf16 && first_layers(c, what, s0, ref)) return 1;
  bad += tree_walks::walk(what + ", one request", ops, r, e.max_rows(), tree_walks::lone_lists());
  if (e.slots() > 1)
    bad += tree_walks::walk(what + ", several", ops, r, e.max_rows(), tree_walks::shared_lists(e.slots()));
  on(0);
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
  std::string snap, dsnap;
  const bool mtp = argc > 2 && std::string(argv[2]) == "mtp";
  try {
    snap = loader::resolve_snapshot(argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ");
    if (!mtp) dsnap = loader::resolve_snapshot(argc > 2 ? argv[2] : "urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound");
  } catch (const std::exception& ex) {
    std::printf("SKIP: %s\n", ex.what());
    return 77;
  }
  uint32_t steps = 256, seqs = 0;
  std::vector<std::string> prompts{"code", "prose", "cjk", "long4k"};
  runtime::CaptureOptions opt;   // diagnosis: --force-linear gemv|smallm, --force-attn v2|dpas
  bool diag = false, kv8 = false, pf_int8 = false, trees = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dump") diag = true;
    else if (a == "kv8") kv8 = true;
    else if (a == "--trees") trees = true;
    else if (a == "l0-int8") pf_int8 = true;
    else if (i + 1 >= argc) throw std::runtime_error("option " + a + " needs a value");
    else if (a == "--steps") steps = uint32_t(std::stoul(argv[++i]));
    else if (a == "--seqs") seqs = uint32_t(std::stoul(argv[++i]));
    else if (a == "--prompts") prompts = split(argv[++i]);
    else if (a == "--force-linear") opt.force_linear = std::string(argv[++i]) == "gemv" ? runtime::LinearForce::Gemv
                                                                                       : runtime::LinearForce::SmallM;
    else if (a == "--force-attn") opt.force_attn = std::string(argv[++i]) == "v2" ? runtime::VerifyAttnForce::V2
                                                                                 : runtime::VerifyAttnForce::Dpas;
    else throw std::runtime_error("unknown option " + a);
  }
  if (mtp && seqs < 2) throw std::runtime_error("mtp: the slots' lists only (--seqs N)");
  if ((seqs == 1 && !trees) || seqs > runtime::SlotDims::kMaxSeqs)
    throw std::runtime_error("--seqs 2.." + std::to_string(runtime::SlotDims::kMaxSeqs) + ", with --trees 1 too");
  if (trees && (seqs < 1 || mtp)) throw std::runtime_error("--trees: a drafter and --seqs N");
  constexpr uint32_t kMaxLen = 8192;
  // with --seqs, a pool of every slot's kMaxLen
  const uint32_t pages = seqs >= 2 ? seqs * (kMaxLen / runtime::kKvPage) : 0;
  const uint32_t len = pages != 0 ? pages * runtime::kKvPage : kMaxLen;
  l0::Context ctx(0);
  loader::LoadedModel model = loader::load(ctx, snap, len, mtp, loader::LmHeadForm::Int8);
  model.mrope = std::find(prompts.begin(), prompts.end(), "images") != prompts.end();   // the vision tower's builds
  std::unique_ptr<runtime::dflash::DFlashDrafter> dp;
  uint32_t max_k = runtime::Engine::kMaxDraft;
  if (!mtp) {
    const loader::DFlashCheckpoint ck(dsnap);
    const loader::DraftFormat format = ck.packed() ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8;
    loader::DFlashWeights w = loader::load_drafter(ctx, dsnap, model, format, 0, /*candidate_head=*/true);
    max_k = w.desc.max_k();
    const uint32_t head_rows = model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
    dp = std::make_unique<runtime::dflash::DFlashDrafter>(ctx, std::move(w), head_rows, len, max_k,
                                                          std::max(seqs, 1u));
  }
  runtime::Engine e(ctx, std::move(model), len, /*debug_resid=*/false,
                    kv8 ? runtime::KvCache::Int8 : runtime::default_kv_cache(), dp.get(),
                    pages != 0 ? std::vector<uint32_t>(seqs, kMaxLen) : std::vector<uint32_t>{}, pages);
  if (dp) dp->attach(e);
  if (pf_int8) e.set_prefill_backend(runtime::PrefillBackend::L0Int8);
  e.greedy_head(true);
  if (opt.force_linear != runtime::LinearForce::Auto || opt.force_attn != runtime::VerifyAttnForce::Auto)
    e.recapture_verify(opt);
  Ctx c{ctx, e, e.buffers().control.as<runtime::Control>(), l0::CmdList::immediate(ctx), e.model().desc->hidden};
  std::vector<uint32_t> widths;
  for (uint32_t M = 2; M <= std::min(std::min(max_k, e.max_draft()) + 1, runtime::DecodeBuffers::kM); ++M)
    widths.push_back(M);
  if (max_k >= 15 && seqs < 2 && e.wide_built()) widths.push_back(16);   // not on the int8 KV cache
  // --seqs: (runs, rows a run) - 2..8 rows, and 16 and 32 where the wide lists are built
  const uint32_t own = std::min(e.max_draft() + 1, runtime::DecodeBuffers::kM);
  std::vector<std::pair<uint32_t, uint32_t>> combos;
  for (uint32_t M = 2; seqs >= 2 && M <= runtime::Engine::kMaxRows; ++M)
    for (uint32_t R = 2; R <= std::min(seqs, M); ++R)
      if (M % R == 0 && M / R <= own) combos.push_back({R, M / R});
  for (uint32_t M : {16u, 32u})
    if (seqs >= 2 && M <= e.max_rows())
      for (uint32_t R = 2; R <= seqs; R *= 2)
        if (M % R == 0 && M / R <= own) combos.push_back({R, M / R});
  std::printf("%s max_k %u, kv cache %s, tree list %s, %u plain steps a prompt, %u slots\n",
              mtp ? "MTP head" : "drafter", max_k, runtime::kv_cache_name(e.kv_cache()),
              e.tree_built() ? "built" : "none", steps, e.slots());

  if (trees && !(e.takes_trees(8) && e.takes_trees(16))) {
    std::printf("SKIP: no kernels for draft trees in this build\n");
    return 77;
  }
  bool ok = true;
  for (const std::string& p : prompts) {
    std::vector<uint32_t> ids;
    std::shared_ptr<const runtime::PromptMedia> media;
    if (p == "images") {
      media_prompt::Prompt m = media_prompt::two_images(golden::read_ids("tests/golden/prompts/code.ids"), c.hidden);
      ids = std::move(m.ids);
      media = std::move(m.media);
    } else if (p == "long4k" || p == "page") {
      ids = golden::read_ids("tests/golden/prompts/long32k.ids");
      ids.resize(p == "page" ? 2040 : 4096);
    } else {
      ids = golden::read_ids("tests/golden/prompts/" + p + ".ids");
    }
    std::vector<Snap> slots;   // --seqs: every slot at the prompt's end
    slots.reserve(e.slots());
    for (uint32_t q = 0; q < e.slots(); ++q) {
      e.select(q);
      c.ctl = e.control();
      e.set_media(media);   // held through the walks' restores (load_state keeps it)
      e.reset();
      e.prefill(ids);
      if (e.slots() > 1 || trees) slots.emplace_back(c);
    }
    e.select(0);
    c.ctl = e.control();
    const Snap s0(c);
    const Ref ref = plain(c, s0, steps);
    auto report = [&](const std::string& list, const Walk& wk) {
      const bool same = wk.bad_h == 0 && wk.bad_id == 0;
      std::printf("  %-6s %-8s %3u rows: %s", p.c_str(), list.c_str(), wk.rows, same ? "bitwise the plain steps" : "");
      if (!same)
        std::printf("%u head inputs and %u ids differ, the first at step %u (position %u)", wk.bad_h, wk.bad_id,
                    wk.first, s0.pos + wk.first);
      std::printf("\n");
      ok &= same;
    };
    if (trees) {
      ok &= walk_trees(c, p, slots, ref) == 0;
      if (!ok) break;
      continue;
    }
    for (uint32_t M : widths) {
      const Walk wk = walk(c, s0, ref, M);
      report("M " + std::to_string(M), wk);
      if (diag && wk.first != UINT32_MAX && M <= runtime::DecodeBuffers::kM) dump(c, s0, ref, M, wk.first, opt);
    }
    if (dp && e.tree_built()) report("tree 16", tree_chain(c, *dp, s0, ref));
    for (const auto& [R, W] : combos)
      report("rows " + std::to_string(R) + "x" + std::to_string(W), walk_rows(c, slots, ref, R, W));
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
