// runtime::Engine::prefill_runs - several sequence slots' prompt rows in ONE prompt pass (prefill::step_pass).
//
// Qwen3.8 (int8 head, the KV form B70_KV_CACHE's), its MTP head unless `--mtp off`, the drafter with `--dflash DSNAP`
// (then no MTP head), the prompt pass `--backend l0|l0-int8`. A slot's record: its Control's pos and pending id, its
// GDN state and conv ring, its hh rows (MTP), its drafter session (ring and taps), its KV rows (main and head, in
// position order through the page table) and the logits row its head wrote.
//
// One engine of 4 sequences up to 36864 on a pool of 20 pages, 2,048-row chunks:
//   B1  one run is Engine::prefill: a 1,200-id prompt prefilled in slot 0 and as one run in slot 1 (prefill_runs +
//       prefill_head) - the same record, bitwise; and a 300-id turn after 1,500 ids the same way.
//   B3  runs across a kernel class edge, each request's 48 greedy ids against its alone run at the same cuts: four
//       runs of 128 into a 512-row pass (pf_gemm_q4 alone, pf_gemm_small batched) and two of 512 into 1,024 (on
//       l0-int8 the MLP's bf16 walk alone, h8 batched; l0: one class, bitwise) - identical, or the f32 judge where they
//       part (spec_judge::streams; a part without its reference AWAITS it: 77).
//   B4  isolation: slot 3's record is unchanged by a pass of slots 0..2.
// One engine of 4 sequences with 4,096-row chunks:
//   B2  runs on one side of every class edge: two runs of 1,536 into a 3,072-row pass and three of 1,280 into 3,840
//       (alone and batched above 1,024 rows: the slab walk, bf16 qkv||z partials, h8 on l0-int8) - every slot's record
//       bitwise its alone prefill at the same cuts.
//   B5  a run ending at a block end (2,048) beside a run of 1,536: its slot's snapshot (state and KV) restored into
//       another slot continues (a 500-id run and its head) bitwise as the alone prefill of the same cuts.
//   B8  a snapshot point inside a run (PrefillRunIn::snap), of a lone run of 1,500 ids and of two runs in one pass: the
//       state save_state gives there is bitwise that of a prefill that ends at the point; restored into another slot, the
//       ids behind it give the record of the prefill cut there, and the run's own first id.
// One engine of 4 sequences built with the vision tower (LoadedModel::mrope), 2,048-row chunks:
//   B6  a call whose second run ends inside an image's last 4-token group is refused before any run takes pages: the
//       pool's free pages and slot 0's position are what they were.
//   B7  two requests with different images (slot 0 media_prompt.h's two images, shift -56; slot 1 a 4 x 16 grid at
//       100, shift -48) in one pass: each slot's record bitwise its alone prefill (the _RUNS4 writers read each run's
//       positions); then a verify of 2 drafts each in one row step (verify_rows: the _ROWS forms, each row at its own
//       slot's shift) - every row's logits and argmax bitwise the slot's row step alone and its own verify(2) from the
//       prompt again (the verify list's attention prep, not the row build).
// Without a proposer every pass's launches are step_pass_launches' (and the ending runs' head norms).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "greedy_tie.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "media_prompt.h"
#include "model/qwen35.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/engine.h"
#include "runtime/prompt_media.h"
#include "runtime/prefill/step.h"
#include "runtime/prefill_chunks.h"
#include "spec_judge.h"

namespace {
using runtime::Engine;
constexpr size_t V = model::Qwen35::kVocab;
constexpr uint32_t kSeqs = 4, kPoolPages = 20, kCap = 36864;

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

struct Options {
  std::string snap, dsnap;
  bool mtp = true;
  runtime::PrefillBackend backend = runtime::PrefillBackend::L0;
};

// The engine (and the drafter it borrows) of one section group.
struct Rig {
  l0::Context& ctx;
  std::unique_ptr<runtime::dflash::DFlashDrafter> d;
  std::unique_ptr<Engine> e;
  l0::CmdList imm;
  l0::Mem host;
  uint32_t VU = 0;
  Rig(l0::Context& c, const Options& o, uint32_t chunk_cap, bool tower = false)
      : ctx(c), imm(l0::CmdList::immediate(c)), host(c, l0::MemKind::Host, size_t(160) << 20) {
    const uint32_t max_len = kPoolPages * runtime::kKvPage;
    const bool df = !o.dsnap.empty();
    loader::LoadedModel model = loader::load(ctx, o.snap, max_len, o.mtp && !df, loader::LmHeadForm::Int8);
    model.mrope = tower;
    if (df) {
      const bool packed = loader::DFlashCheckpoint(o.dsnap).packed();
      loader::DFlashWeights w = loader::load_drafter(
          ctx, o.dsnap, model, packed ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8, 0, packed);
      const uint32_t rows = model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
      d = std::make_unique<runtime::dflash::DFlashDrafter>(ctx, std::move(w), rows, max_len, 7, kSeqs);
    }
    e = std::make_unique<Engine>(ctx, std::move(model), max_len, false, runtime::default_kv_cache(), d.get(),
                                 std::vector<uint32_t>(kSeqs, kCap), kPoolPages);
    if (d) d->attach(*e);
    e->set_prefill_backend(o.backend);
    e->set_prefill_chunk_cap(chunk_cap);
    e->prepare_prefill();
    VU = e->model().desc->vocab_used;
    std::printf("engine: %u sequences, %s KV, %s pass, %u-row chunks, %s; %s\n", e->slots(),
                runtime::kv_cache_name(e->kv_cache()), runtime::prefill_backend_name(o.backend), chunk_cap,
                d ? "DFlash" : e->mtp() ? "MTP" : "no proposer", e->memory_line().c_str());
  }
  uint64_t dev(const void* p, size_t n, uint64_t h) {
    const size_t chunk = host.size();
    for (size_t off = 0; off < n; off += chunk) {
      const size_t m = std::min(chunk, n - off);
      imm.copy(host.ptr(), static_cast<const uint8_t*>(p) + off, m);
      h = fnv(host.ptr(), m, h);
    }
    return h;
  }
  // KV rows [0, n) of slot q in position order, every layer, main and head, rows and scales.
  uint64_t kv_hash(uint32_t q, uint32_t n, uint64_t h) {
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    for (uint32_t i = 0; i < n;) {
      const uint32_t m = std::min(n, (i / runtime::kKvPage + 1) * runtime::kKvPage) - i;
      runs.push_back({e->kv_row(q, i), m});
      i += m;
    }
    const auto one = [&](const runtime::KvLayout& L, void* k, void* vv) {
      for (uint32_t l = 0; l < L.layers; ++l) {
        const runtime::KvLayer x = L.layer(k, vv, l);
        for (int t = 0; t < 4; ++t)
          for (const auto& [row, m] : runs) {
            const runtime::KvLayer y = L.at_base(x, row);
            void* ptr = t == 0 ? y.k : t == 1 ? y.v : t == 2 ? y.ks : y.vs;
            if (ptr) h = dev(ptr, size_t(m) * (t < 2 ? L.row_bytes() : L.scale_row_bytes()), h);
          }
      }
    };
    one(e->buffers().kv_lay, e->buffers().kv_k.ptr(), e->buffers().kv_v.ptr());
    if (e->mtp_buffers()) one(e->mtp_buffers()->kv_lay, e->mtp_buffers()->kv_k.ptr(), e->mtp_buffers()->kv_v.ptr());
    return h;
  }
  // slot q's record (the header); `logits`: its head's row is the last one written.
  struct Record {
    uint32_t pos = 0, id = 0;
    uint64_t state = 0, logits = 0;
    bool operator==(const Record&) const = default;
  };
  Record record(uint32_t q, bool logits = true) {
    const Engine::SlotView v = e->slot_view(q);
    Record r;
    r.pos = v.control->pos;
    r.id = v.control->cur_token[0];
    uint64_t h = dev(v.state0, e->buffers().gdn_state.size(), 1469598103934665603ull);
    h = dev(v.ring, e->buffers().conv_ring.size(), h);
    if (v.hh) h = dev(v.hh, e->model().desc->hidden * 2, h);   // row 0: h_{pos-1}
    if (d) {
      const runtime::dflash::DFlashBuffers::Session s = d->buffers().session(q);
      h = dev(s.ring_k->ptr(), s.ring_k->size(), dev(s.ring_v->ptr(), s.ring_v->size(), h));
    }
    r.state = kv_hash(q, r.pos, h);
    if (logits) r.logits = dev(e->prefill_scratch()->logits.ptr(), V * 4, 1469598103934665603ull);
    return r;
  }
  // The alone prefill: slot q reset, then each cut as its own Engine::prefill call.
  Record alone(uint32_t q, const std::vector<std::vector<uint32_t>>& cuts) {
    e->select(q);
    e->reset();
    for (const auto& c : cuts) e->prefill(c);
    return record(q);
  }
};

void print(const char* what, const Rig::Record& r) {
  std::printf("    %s: pos %u, id %u, state %016llx, logits %016llx\n", what, r.pos, r.id,
              (unsigned long long)r.state, (unsigned long long)r.logits);
}

std::vector<uint32_t> cut(const std::vector<uint32_t>& src, size_t from, size_t n) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < n; ++i) out.push_back(src[(from + i) % src.size()]);
  return out;
}

// One pass over `runs` (slot, ids, last); every ending run's head after it, its record taken right after its head.
std::vector<Rig::Record> pass(Rig& r, const std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>>& runs,
                              const std::vector<bool>& last) {
  std::vector<Engine::PrefillRunIn> in;
  std::vector<std::pair<uint32_t, uint32_t>> shape;   // each run's (pos, rows)
  size_t ending = 0;
  for (size_t k = 0; k < runs.size(); ++k) {
    in.push_back({runs[k].first, runs[k].second->data(), uint32_t(runs[k].second->size()), bool(last[k])});
    r.e->select(runs[k].first);
    shape.push_back({r.e->pos(), uint32_t(runs[k].second->size())});
    ending += last[k] ? 1 : 0;
  }
  const size_t before = r.e->prefill_launches();
  r.e->prefill_runs(in);
  if (!r.e->mtp() && !r.d) {   // the pass's launches, and the ending runs' head norms (2 each)
    const size_t want = runtime::prefill::step_pass_launches(*r.e->model().desc, r.e->prefill_backend(), shape,
                                                              r.e->kv_cache(), true) + 2 * ending;
    if (r.e->prefill_launches() - before != want) {
      std::printf("    the pass appended %zu launches, step_pass_launches + the head norms say %zu - FAIL\n",
                  r.e->prefill_launches() - before, want);
      CHECK(false);
    }
  }
  std::vector<Rig::Record> out;
  for (size_t k = 0; k < runs.size(); ++k) {
    if (last[k]) r.e->prefill_head(runs[k].first);
    out.push_back(r.record(runs[k].first, last[k]));
  }
  return out;
}

// 48 plain greedy steps of the selected slot: the ids (the pending one first) and each step's row for the tie rule.
void plain(Rig& r, std::vector<uint32_t>& ids, std::vector<greedy_tie::RefStep>& steps) {
  Engine& e = *r.e;
  ids.push_back(e.control()->cur_token[0]);
  std::vector<float> row(V);
  for (int i = 0; i < 48; ++i) {
    if (e.mtp()) {
      e.verify(0);
      r.imm.copy(row.data(), e.verify_logits_device(), V * 4);
      steps.push_back(greedy_tie::ref_step(row.data(), r.VU));
      e.commit(0, e.verify_ids()[0]);
    } else {
      e.generate(1);
      r.imm.copy(row.data(), e.buffers().logits.ptr(), V * 4);
      steps.push_back(greedy_tie::ref_step(row.data(), r.VU));
    }
    ids.push_back(e.control()->cur_token[0]);
  }
}

bool b1(Rig& r, const std::vector<uint32_t>& code) {
  bool ok = true;
  const std::vector<uint32_t> p = cut(code, 0, 1200);
  const Rig::Record a = r.alone(0, {p});
  r.e->select(1);
  r.e->reset();
  const Rig::Record b = pass(r, {{1, &p}}, {true})[0];
  bool same = a == b;
  std::printf("B1 one run of 1,200 ids against Engine::prefill: %s\n", same ? "bitwise (PASS)" : "DIFFERS - FAIL");
  print("prefill", a);
  print("one run", b);
  ok &= same;
  // a 300-id turn after 1,500 ids
  const std::vector<uint32_t> head = cut(code, 0, 1500), turn = cut(code, 1500, 300);
  const Rig::Record c = r.alone(0, {head, turn});
  r.e->select(1);
  r.e->reset();
  r.e->prefill(head);
  const Rig::Record d = pass(r, {{1, &turn}}, {true})[0];
  same = c == d;
  std::printf("B1 a 300-id run after 1,500 ids against Engine::prefill: %s\n", same ? "bitwise (PASS)" : "DIFFERS - FAIL");
  print("prefill", c);
  print("one run", d);
  return ok && same;
}

// B3: the slots' prompts' heads prefilled alone, their last `n` ids as one pass of runs - each request's 48 greedy ids
// against the same cuts alone.
bool b3(Rig& r, const std::vector<std::vector<uint32_t>>& prompts, uint32_t n, const std::string& tag) {
  Engine& e = *r.e;
  const size_t S = prompts.size();
  const golden::ForcedJudge fj;
  std::vector<std::vector<uint32_t>> head(S), tail(S), a(S), b(S);
  std::vector<std::vector<greedy_tie::RefStep>> sa(S), sb(S);
  for (size_t q = 0; q < S; ++q) {
    head[q].assign(prompts[q].begin(), prompts[q].end() - n);
    tail[q].assign(prompts[q].end() - n, prompts[q].end());
    r.alone(uint32_t(q), {head[q], tail[q]});
    plain(r, a[q], sa[q]);
  }
  std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>> runs;
  for (size_t q = 0; q < S; ++q) {
    e.select(uint32_t(q));
    e.reset();
    e.prefill(head[q]);
    runs.push_back({uint32_t(q), &tail[q]});
  }
  pass(r, runs, std::vector<bool>(S, true));
  for (size_t q = 0; q < S; ++q) {
    e.select(uint32_t(q));
    plain(r, b[q], sb[q]);
  }
  bool ok = true;
  for (size_t q = 0; q < S; ++q) {
    std::vector<uint32_t> ctx = prompts[q];
    ctx.push_back(a[q][0]);
    const std::vector<uint32_t> pa(a[q].begin() + 1, a[q].end()), pb(b[q].begin() + 1, b[q].end());
    const spec_judge::StreamVerdict v =
        a[q][0] == b[q][0] ? spec_judge::streams(fj, tag + "_" + std::to_string(q), ctx, pa, sa[q], pb, uint32_t(V), r.VU)
                           : spec_judge::StreamVerdict{};
    if (a[q][0] != b[q][0])
      std::printf("B3 %s slot %zu: the first ids part (%u alone, %u batched) - FAIL\n", tag.c_str(), q, a[q][0], b[q][0]);
    else
      std::printf("B3 %s slot %zu (%zu runs of %u): %s\n", tag.c_str(), q, S, n, v.line().c_str());
    ok &= a[q][0] == b[q][0] && v.pass;
  }
  return ok;
}

bool b4(Rig& r, const std::vector<std::vector<uint32_t>>& prompts) {
  Engine& e = *r.e;
  for (uint32_t q = 0; q < kSeqs; ++q) {
    e.select(q);
    e.reset();
  }
  e.select(3);
  e.prefill(prompts[3]);
  const Rig::Record before = r.record(3, false);
  std::vector<std::vector<uint32_t>> p(3);
  std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>> runs;
  for (uint32_t q = 0; q < 3; ++q) {
    p[q] = cut(prompts[q], 0, 600);
    runs.push_back({q, &p[q]});
  }
  pass(r, runs, {true, false, true});
  const bool same = r.record(3, false) == before;
  std::printf("B4 a pass of slots 0..2: slot 3 %s\n", same ? "byte-identical (PASS)" : "MOVED - FAIL");
  return same;
}

// B2: S runs of `n` ids each in one pass, each slot bitwise its alone prefill.
bool b2(Rig& r, const std::vector<std::vector<uint32_t>>& prompts, size_t S, uint32_t n) {
  Engine& e = *r.e;
  std::vector<std::vector<uint32_t>> p(S);
  std::vector<Rig::Record> alone(S);
  for (size_t q = 0; q < S; ++q) {
    p[q] = cut(prompts[q], 0, n);
    alone[q] = r.alone(uint32_t(q), {p[q]});
  }
  std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>> runs;
  for (size_t q = 0; q < S; ++q) {
    e.select(uint32_t(q));
    e.reset();
    runs.push_back({uint32_t(q), &p[q]});
  }
  const std::vector<Rig::Record> got = pass(r, runs, std::vector<bool>(S, true));
  bool ok = true;
  for (size_t q = 0; q < S; ++q) {
    const bool same = got[q] == alone[q];
    std::printf("B2 %zu runs of %u into %zu rows, slot %zu: %s\n", S, n, S * n, q,
                same ? "bitwise its alone prefill (PASS)" : "DIFFERS - FAIL");
    if (!same) {
      print("alone", alone[q]);
      print("batched", got[q]);
    }
    ok &= same;
  }
  return ok;
}

bool b5(Rig& r, const std::vector<std::vector<uint32_t>>& prompts) {
  Engine& e = *r.e;
  const std::vector<uint32_t> a = cut(prompts[0], 0, Engine::kBlock), rest = cut(prompts[0], Engine::kBlock, 500),
                              other = cut(prompts[1], 0, 1536);
  const Rig::Record ref = r.alone(3, {a, rest});
  for (uint32_t q = 0; q < kSeqs; ++q) {
    e.select(q);
    e.reset();
  }
  pass(r, {{0, &a}, {1, &other}}, {false, true});
  e.select(0);
  l0::Mem st(r.ctx, l0::MemKind::Host, e.state_bytes()), kv(r.ctx, l0::MemKind::Host, e.kv_bytes(Engine::kBlock));
  e.save_state(st.ptr());
  e.save_kv(0, Engine::kBlock, kv.ptr());
  e.select(2);
  e.reset();
  e.load_state(st.ptr(), Engine::kBlock);
  e.load_kv(0, Engine::kBlock, kv.ptr());
  const Rig::Record got = pass(r, {{2, &rest}}, {true})[0];
  const bool same = got.pos == ref.pos && got.id == ref.id && got.logits == ref.logits;
  std::printf("B5 a run ending at the block end, its snapshot restored, then 500 ids: %s\n",
              same ? "bitwise the alone prefill (PASS)" : "DIFFERS - FAIL");
  if (!same) {
    print("alone", ref);
    print("restored", got);
  }
  return same;
}

bool b8(Rig& r, const std::vector<std::vector<uint32_t>>& prompts, const std::vector<uint32_t>& rows) {
  Engine& e = *r.e;
  const uint32_t S = uint32_t(rows.size());
  std::vector<std::vector<uint32_t>> p(S), upto(S), rest(S);
  std::vector<uint32_t> at(S);
  std::vector<std::vector<uint8_t>> want(S, std::vector<uint8_t>(e.state_bytes()));
  std::vector<Rig::Record> cuts(S);
  for (uint32_t q = 0; q < S; ++q) {
    p[q] = cut(prompts[q], 0, rows[q]);
    at[q] = uint32_t(runtime::prefill_grid_point(rows[q]));
    upto[q] = cut(p[q], 0, at[q]);
    rest[q] = cut(p[q], at[q], rows[q] - at[q]);
    r.alone(3, {upto[q]});
    e.save_state(want[q].data());
    cuts[q] = r.alone(3, {upto[q], rest[q]});
  }
  std::vector<Engine::PrefillRunIn> in;
  for (uint32_t q = 0; q < S; ++q) {
    e.select(q);
    e.reset();
    in.push_back({.slot = q, .ids = p[q].data(), .n = rows[q], .last = true, .snap = at[q]});
  }
  e.prefill_runs(in);
  bool ok = true;
  for (uint32_t q = 0; q < S; ++q) {
    e.prefill_head(q);
    const uint32_t id = r.record(q).id;
    std::vector<uint8_t> state(e.state_bytes()), kv(e.kv_bytes(at[q]));
    e.snap_view(true);
    e.save_state(state.data());
    e.snap_view(false);
    e.save_kv(0, at[q], kv.data());
    e.select(3);
    e.reset();
    e.load_state(state.data(), at[q]);
    e.load_kv(0, at[q], kv.data());
    e.prefill(rest[q]);
    const Rig::Record got = r.record(3);
    const bool same = state == want[q], on = got == cuts[q], first = id == cuts[q].id;
    std::printf("B8 %u runs, the point %u of %u ids: its state %s, restored and read on %s, the run's first id %s\n", S, at[q],
                rows[q], same ? "bitwise (PASS)" : "DIFFERS - FAIL", on ? "bitwise (PASS)" : "DIFFERS - FAIL",
                first ? "the same (PASS)" : "ANOTHER - FAIL");
    if (!on) {
      print("cut there", cuts[q]);
      print("restored", got);
    }
    ok &= same && on && first;
  }
  return ok;
}

bool b6(Rig& r, const std::vector<std::vector<uint32_t>>& prompts) {
  Engine& e = *r.e;
  for (uint32_t q = 0; q < 2; ++q) {
    e.select(q);
    e.set_media(nullptr);
    e.reset();
  }
  // slot 1's image over tokens 100..161: it ends inside the group 160..163, so a prompt ending at 162 is refused
  auto m = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < 162; ++t)
    m->pos.push_back(t < 100 ? std::array<uint32_t, 3>{t, t, t}
                             : std::array<uint32_t, 3>{100, 100 + (t - 100) / 8, 100 + (t - 100) % 8});
  m->shift = 108 - 162;
  e.select(1);
  e.set_media(m);
  const uint32_t free_before = e.pages_free();
  const std::vector<uint32_t> a = cut(prompts[0], 0, 300), b = cut(prompts[1], 0, 162);
  std::string why;
  try {
    pass(r, {{0, &a}, {1, &b}}, {true, true});
  } catch (const std::exception& ex) {
    why = ex.what();
  }
  e.select(0);
  const uint32_t pos0 = e.pos(), held0 = e.pages_held(0), free_after = e.pages_free();
  const bool ok = why.find("ends inside an image") != std::string::npos && free_after == free_before && held0 == 0 &&
                  pos0 == 0;
  std::printf("B6 slot 1's run ends inside an image: %s; free pages %u -> %u, slot 0 holds %u at pos %u - %s\n",
              why.empty() ? "not refused" : why.c_str(), free_before, free_after, held0, pos0, ok ? "PASS" : "FAIL");
  e.select(1);
  e.set_media(nullptr);
  e.reset();
  return ok;
}
bool b7(Rig& r, const std::vector<std::vector<uint32_t>>& prompts) {
  Engine& e = *r.e;
  const uint32_t hidden = e.model().desc->hidden;
  const media_prompt::Prompt a = media_prompt::two_images(cut(prompts[1], 0, 200), hidden);
  // slot 1: a 4 x 16 grid over tokens 100..163 of 300, the text after it at 116 + i
  std::vector<uint32_t> b = cut(prompts[2], 0, 300);
  auto m = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < 164; ++t) {
    m->pos.push_back(t < 100 ? std::array<uint32_t, 3>{t, t, t}
                             : std::array<uint32_t, 3>{100, 100 + (t - 100) / 16, 100 + (t - 100) % 16});
    if (t >= 100) b[t] = media_prompt::kPad;
  }
  m->shift = 116 - 164;
  m->rows.push_back({100, std::make_shared<const std::vector<uint16_t>>(media_prompt::random_rows(64, hidden, 777))});
  const std::shared_ptr<const runtime::PromptMedia> media[2] = {a.media, m};
  const std::vector<uint32_t>* ids[2] = {&a.ids, &b};
  for (uint32_t q = 0; q < 2; ++q) {
    e.select(q);
    e.set_media(media[q]);
  }
  const Rig::Record alone0 = r.alone(0, {a.ids}), alone1 = r.alone(1, {b});
  for (uint32_t q = 0; q < 2; ++q) {
    e.select(q);
    e.reset();
  }
  const std::vector<Rig::Record> got = pass(r, {{0, ids[0]}, {1, ids[1]}}, {true, true});
  bool ok = true;
  for (uint32_t q = 0; q < 2; ++q) {
    const bool same = got[q] == (q ? alone1 : alone0);
    std::printf("B7 two requests with different images in one pass, slot %u: %s\n", q,
                same ? "bitwise its alone prefill (PASS)" : "DIFFERS - FAIL");
    if (!same) {
      print("alone", q ? alone1 : alone0);
      print("batched", got[q]);
    }
    ok &= same;
  }
  // each slot's verify of 2 drafts (its pending id twice: any ids, the bits are compared) in a row step of its own,
  // then both in one step (pool_test's S3 with images); then each slot's own verify(2) from its prompt again
  constexpr uint32_t k = 2;
  std::vector<float> single(2 * (k + 1) * V), rows(2 * (k + 1) * V), own((k + 1) * V);
  std::vector<uint32_t> single_ids;
  for (uint32_t q = 0; q < 2; ++q) {
    runtime::Control* c = e.slot_view(q).control;
    for (uint32_t i = 1; i <= k; ++i) c->cur_token[i] = c->cur_token[0];
    e.select(q);
    e.verify_rows({{q, k}});
    r.imm.copy(single.data() + q * (k + 1) * V, e.rows_logits_device(), (k + 1) * V * 4);
    single_ids.insert(single_ids.end(), e.rows_ids(), e.rows_ids() + k + 1);
  }
  e.verify_rows({{0, k}, {1, k}});
  r.imm.copy(rows.data(), e.rows_logits_device(), rows.size() * 4);
  const std::vector<uint32_t> rows_ids(e.rows_ids(), e.rows_ids() + 2 * (k + 1));
  const auto bits = [&](const float* x, const float* y) {   // one row's logits below vocab_used, bit for bit
    return std::memcmp(x, y, size_t(r.VU) * 4) == 0;
  };
  for (uint32_t q = 0; q < 2; ++q) {
    r.alone(q, {*ids[q]});   // the prompt again: the verify below starts where the row steps did
    runtime::Control* c = e.slot_view(q).control;
    for (uint32_t i = 1; i <= k; ++i) c->cur_token[i] = c->cur_token[0];
    e.verify(k);
    r.imm.copy(own.data(), e.verify_logits_device(), own.size() * 4);
    bool alone = true, list = true;
    for (uint32_t row = 0; row <= k; ++row) {
      const size_t i = size_t(q) * (k + 1) + row, at = i * V;
      alone &= bits(rows.data() + at, single.data() + at) && rows_ids[i] == single_ids[i];
      list &= bits(rows.data() + at, own.data() + size_t(row) * V) && rows_ids[i] == e.verify_ids()[row];
    }
    std::printf("B7 slot %u's verify of %u drafts in one row step beside the other: %s its row step alone, %s its own "
                "verify list - %s\n", q, k, alone ? "bitwise" : "NOT bitwise", list ? "bitwise" : "NOT bitwise",
                alone && list ? "PASS" : "FAIL");
    ok &= alone && list;
  }
  for (uint32_t q = 0; q < 2; ++q) {
    e.select(q);
    e.set_media(nullptr);
    e.reset();
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  Options o;
  try {
    o.snap = loader::resolve_snapshot(argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ");
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--mtp" && i + 1 < argc)
        o.mtp = std::string(argv[++i]) != "off";
      else if (a == "--dflash" && i + 1 < argc)
        o.dsnap = loader::resolve_snapshot(argv[++i]);
      else if (a == "--backend" && i + 1 < argc)
        CHECK(runtime::parse_prefill_backend(argv[++i], o.backend));
      else
        CHECK(false);
    }
  } catch (const std::exception& ex) {
    std::printf("SKIP: %s\n", ex.what());
    return 77;
  }
  golden::load_end_of_turn(o.snap);
  const auto code = golden::read_ids("tests/golden/prompts/code.ids");
  const auto prose = golden::read_ids("tests/golden/prompts/prose.ids");
  const auto lng = golden::read_ids("tests/golden/prompts/long.ids");
  const auto long32k = golden::read_ids("tests/golden/prompts/long32k.ids");
  CHECK(!code.empty() && !prose.empty() && !lng.empty() && long32k.size() > 9000);
  const std::vector<std::vector<uint32_t>> prompts = {cut(long32k, 0, 4000), cut(code, 0, 4000), cut(prose, 0, 4000),
                                                      cut(lng, 0, 4000)};
  l0::Context ctx(0);
  const std::string tag = std::string("prefill_runs_") + runtime::kv_cache_name(runtime::default_kv_cache()) + "_" +
                          runtime::prefill_backend_name(o.backend) +
                          (!o.dsnap.empty() ? "_dflash" : o.mtp ? "" : "_nomtp");
  bool ok = true;
  {
    Rig r(ctx, o, 2048);
    ok &= b1(r, code);
    std::vector<std::vector<uint32_t>> short4, short2;
    for (uint32_t q = 0; q < 4; ++q) short4.push_back(cut(prompts[q], 0, 900));
    for (uint32_t q = 0; q < 2; ++q) short2.push_back(cut(prompts[q], 0, 1400));
    ok &= b3(r, short4, 128, tag + "_4x128");
    ok &= b3(r, short2, 512, tag + "_2x512");
    ok &= b4(r, prompts);
  }
  {
    Rig r(ctx, o, 4096);
    ok &= b2(r, prompts, 2, 1536);
    ok &= b2(r, prompts, 3, 1280);
    ok &= b5(r, prompts);
    ok &= b8(r, prompts, {1500});
    ok &= b8(r, prompts, {1500, 1700});
  }
  {
    Rig r(ctx, o, 2048, /*tower=*/true);
    ok &= b6(r, prompts);
    if (r.e->mtp()) ok &= b7(r, prompts);
  }
  std::printf("prefill_runs_test: %s\n", ok ? "PASS" : "FAIL");
  return spec_judge::exit_code(ok, "prefill_runs_test");
}
