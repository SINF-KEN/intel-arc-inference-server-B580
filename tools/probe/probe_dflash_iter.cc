// production DFlash list costs, and engine taps on recorded continuations.
// probe_dflash_iter TARGET DRAFTER [--depth 4096] [--calls 16] [--rounds 3]
// probe_dflash_iter TARGET DRAFTER --verify-profile [--depth 4096]: verify at 1 / 2 / 4 / 8 rows
//   by kernel family (VPROFILE_* lines); --verify-pairs: only the uninstrumented pairs (VPROFILE_PAIR)
// probe_dflash_iter TARGET DRAFTER --engine-taps SOURCES.json OUT_DIR [--anchors 16] [--generate T [--seed S]] [--tap-layers L,...]
// SOURCES: [{name, prompt_ids, cont_ids}]. Taps use dump_taps.py's safetensors format.
//   --generate T: each source's continuation is the target's own, generated up to the source's max_ids (256 when
//   absent; cont_ids not read) to its first EOS - T 0 greedy (DFlash rounds), T > 0 plain steps sampled at T, top-p
//   0.95, top-k 20 (--seed S plus the source's index; the first id is the prompt pass's argmax) - and the taps are
//   dumped over the prompt and that text. --tap-layers L,L,...: the taps after these target layers in place of the
//   drafter's (as many as it has: a drafter whose taps differ from the loaded one's)
// probe_dflash_iter TARGET DRAFTER --candidate-head --main-rank SOURCES.json: 2-bit rank of the main argmax
// --greedy-head: the verify lists take the main head's candidate pass (runtime::Engine::greedy_head)
// --launches (with --verify-profile): every launch of the last round's lists, its mean device time, in
//   tools/probe/step_budget.py's line form ("launch <M>-row <us> us d0 <layer> <entry> <variant>", "<M>-row list: <ms>
//   ms wall")
// probe_dflash_iter TARGET DRAFTER --list PROMPTS.list [--rounds N]: each prompt of the list generated greedily to its
//   end at the deepest K, every round's drafts' selector probabilities and kept count logged (`rec` lines, the input of
//   tools/oracle/gen_dflash2_seed.py --model qwen38), then with b70-serve's stop over Qwen3.8's seed
//   (tools/probe/dflash_list.h; --rounds N: N blocks of warm-up rounds). As served: --format int4 --candidate-head
//   with our packed drafter, the verify lists' greedy head on.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/loader.h"
#include "runtime/dflash/dflash_drafter.h"
#include "server/qwen38_dflash2_calib_seed.h"
#include "server/spec_accept.h"

#include "dflash_list.h"

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace df = runtime::dflash;

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <class F> double timed(F&& f) {
  const auto start = Clock::now();
  f();
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void write_dump(const std::string& path, const Json& meta, const std::vector<int32_t>& ids,
                const std::vector<int32_t>& greedy, const std::vector<std::vector<uint16_t>>& taps,
                const std::vector<uint32_t>& layers, uint32_t hidden) {
  Json header;
  header["__metadata__"] = meta;
  std::vector<std::pair<const void*, size_t>> data;
  size_t offset = 0;
  auto tensor = [&](const std::string& name, const char* dtype, Json shape, const void* ptr, size_t bytes) {
    header[name] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {offset, offset + bytes}}};
    data.emplace_back(ptr, bytes);
    offset += bytes;
  };
  tensor("ids", "I32", {ids.size()}, ids.data(), ids.size() * 4);
  tensor("greedy", "I32", {greedy.size()}, greedy.data(), greedy.size() * 4);
  for (size_t i = 0; i < layers.size(); ++i)
    tensor("tap.L" + std::to_string(layers[i]), "BF16", {greedy.size(), hidden}, taps[i].data(), taps[i].size() * 2);
  std::string text = header.dump();
  text.append((8 - text.size() % 8) % 8, ' ');
  const uint64_t length = text.size();
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(reinterpret_cast<const char*>(&length), 8);
  out.write(text.data(), text.size());
  for (const auto& [ptr, bytes] : data) out.write(static_cast<const char*>(ptr), bytes);
}

// --rank-margin: after every recorded draft, the exact int8 head over the draft rows' hidden
// (gemm_sm_i8w, the target's head) beside the candidate head's logits: the candidate rank of the exact top-1 and of
// the worst of the exact top-16 (ranks from 1; the candidates re-ranked are the first 64 / 80). Recorded only.
struct RankMargin {
  bool on = false;
  std::unique_ptr<l0::Mem> exact;
  std::unique_ptr<l0::Module> mod;
  std::unique_ptr<l0::Kernel> k;
  std::vector<float> cl, el;
  uint32_t worst1 = 0, worst16 = 0, rows = 0, over64 = 0, over80 = 0;
  std::vector<uint32_t> ranks16;
};
void rank_margin(runtime::Engine& e, df::DFlashDrafter& d, RankMargin& rm, uint32_t k) {
  const uint32_t H = e.model().desc->hidden;
  const auto& head = e.model().linears.at({loader::kTopLevel, model::LinearId::LmHead});
  const uint32_t N = head.shape.N, used = e.model().desc->vocab_used;
  if (!rm.k) {
    const kernels::SmallMTuning* t = kernels::small_m_tuning(H, N, 1, 2);
    rm.exact = std::make_unique<l0::Mem>(e.context(), l0::MemKind::Device, size_t(7) * N * 4);
    rm.mod = std::make_unique<l0::Module>(e.context(), kernels::path(kernels::gemm_sm_variant(7, *t)));
    rm.k = std::make_unique<l0::Kernel>(*rm.mod, kernels::gemm_sm_entry(*t));
    rm.k->group_size(kernels::gemm_sm_wg_size(*t));
    rm.k->arg_ptr(0, head.mem.ptr());
    rm.k->arg_ptr(1, head.scales->ptr());
    rm.k->arg_ptr(2, static_cast<uint8_t*>(d.buffers().x.ptr()) + size_t(H) * 2);
    rm.k->arg_ptr(3, rm.exact->ptr());
    rm.cl.resize(size_t(7) * N);
    rm.el.resize(size_t(7) * N);
  }
  const kernels::SmallMTuning* t = kernels::small_m_tuning(H, N, 1, 2);
  l0::CmdList list = l0::CmdList::regular(e.context());
  list.launch(*rm.k, N / kernels::gemm_sm_cols(*t), kernels::gemm_sm_grid_y(*t));
  list.close();
  e.replay_aux(list);
  l0::CmdList imm = l0::CmdList::immediate(e.context());
  imm.copy(rm.cl.data(), d.buffers().logits.ptr(), rm.cl.size() * 4);
  imm.copy(rm.el.data(), rm.exact->ptr(), rm.el.size() * 4);
  std::vector<uint32_t> idx(used);
  for (uint32_t j = 0; j < k; ++j) {
    const float* c = rm.cl.data() + size_t(j) * N;
    const float* x = rm.el.data() + size_t(j) * N;
    std::iota(idx.begin(), idx.end(), 0u);
    std::nth_element(idx.begin(), idx.begin() + 15, idx.end(), [&](uint32_t a, uint32_t b) { return x[a] > x[b]; });
    uint32_t top1 = idx[0];
    for (uint32_t i = 1; i < 16; ++i)
      if (x[idx[i]] > x[top1]) top1 = idx[i];
    float low = c[idx[0]];
    for (uint32_t i = 1; i < 16; ++i) low = std::min(low, c[idx[i]]);
    uint32_t r1 = 1, r16 = 1;
    for (uint32_t v = 0; v < used; ++v) {
      r1 += c[v] > c[top1];
      r16 += c[v] > low;
    }
    rm.worst1 = std::max(rm.worst1, r1);
    rm.worst16 = std::max(rm.worst16, r16);
    rm.over64 += r16 > 64;
    rm.over80 += r16 > 80;
    rm.ranks16.push_back(r16);
    ++rm.rows;
  }
}

// --main-rank SOURCES: the main model's verify rows of real DFlash rounds (each source's prompt,
// then up to 256 greedy ids, all 8 rows of every round) - the 2-bit candidate head (the drafter's, gemm_sm layout 3)
// over the engine's final-normed rows beside the exact int8 head's logits: the candidate rank of the exact argmax
// (ties in the 2-bit scores counted against it). C candidates are safe when no row's rank exceeds C.
void main_rank(runtime::Engine& e, df::DFlashDrafter& d, const Json& sources) {
  const uint32_t H = e.model().desc->hidden, used = e.model().desc->vocab_used;
  const uint32_t N = e.model().linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  if (!d.weights().candidate_head) throw std::runtime_error("--main-rank needs --candidate-head (the 2-bit head)");
  const kernels::SmallMTuning* t = kernels::small_m_tuning(H, N, 1, 3);
  l0::Mem two(e.context(), l0::MemKind::Device, size_t(2) * 7 * N * 4);
  l0::Module mod(e.context(), kernels::path(kernels::gemm_sm_variant(7, *t)));
  l0::Kernel k(mod, kernels::gemm_sm_entry(*t));
  k.group_size(kernels::gemm_sm_wg_size(*t));
  const void* w = d.weights().candidate_head->mem.ptr();
  std::vector<float> cl(size_t(8) * N), el(size_t(8) * N);
  std::vector<uint32_t> ranks;
  uint32_t worst = 0;
  std::string worst_at;
  l0::CmdList imm = l0::CmdList::immediate(e.context());
  for (const auto& source : sources) {
    const std::string name = source.at("name");
    const auto prompt = source.at("prompt_ids").get<std::vector<uint32_t>>();
    const auto eos = source.at("eos_ids").get<std::vector<uint32_t>>();
    e.reset();
    e.prefill(prompt);
    uint32_t generated = 0, src_worst = 0, src_rows = 0;
    bool ended = false;
    while (generated < 256 && !ended) {
      const uint32_t anchor = e.control()->cur_token[0];
      const auto out = d.draft(e, 7, 0.0f, 0);
      e.verify(7);
      // rows 0..6 in one launch, row 7 in a second (rows 1..7, its last row kept)
      l0::CmdList list = l0::CmdList::regular(e.context());
      for (uint32_t s = 0; s < 2; ++s) {
        k.arg_ptr(0, w);
        k.arg_ptr(1, w);
        k.arg_ptr(2, static_cast<uint8_t*>(e.buffers().x.ptr()) + size_t(s) * H * 2);
        k.arg_ptr(3, static_cast<uint8_t*>(two.ptr()) + size_t(s) * 7 * N * 4);
        list.launch(k, N / kernels::gemm_sm_cols(*t), kernels::gemm_sm_grid_y(*t));
      }
      list.close();
      e.replay_aux(list);
      imm.copy(cl.data(), two.ptr(), size_t(7) * N * 4);
      imm.copy(cl.data() + size_t(7) * N, static_cast<uint8_t*>(two.ptr()) + size_t(13) * N * 4, size_t(N) * 4);
      imm.copy(el.data(), e.verify_logits_device(), el.size() * 4);
      for (uint32_t r = 0; r < 8; ++r) {
        const float* c = cl.data() + size_t(r) * N;
        const float* x = el.data() + size_t(r) * N;
        uint32_t top = 0;
        for (uint32_t v = 1; v < used; ++v)
          if (x[v] > x[top]) top = v;
        if (top != e.verify_ids()[r]) throw std::runtime_error(name + ": the host argmax is not the verify's");
        uint32_t rank = 1;
        for (uint32_t v = 0; v < used; ++v) rank += v != top && c[v] >= c[top];
        ranks.push_back(rank);
        src_worst = std::max(src_worst, rank);
        ++src_rows;
        if (rank > worst) { worst = rank; worst_at = name; }
      }
      const auto accepted = server::accept_greedy(e.verify_ids(), out.ids, 7);
      for (uint32_t j = 0; j <= accepted.accepted && generated < 256; ++j) {
        const uint32_t token = j ? out.ids[j - 1] : anchor;
        ++generated;
        if (std::find(eos.begin(), eos.end(), token) != eos.end()) { ended = true; break; }
      }
      e.commit(accepted.accepted, accepted.next_token);
    }
    std::printf("MAIN_RANK %s rows=%u worst=%u\n", name.c_str(), src_rows, src_worst);
    std::fflush(stdout);
  }
  std::sort(ranks.begin(), ranks.end());
  auto over = [&](uint32_t c) { return size_t(ranks.end() - std::upper_bound(ranks.begin(), ranks.end(), c)); };
  std::printf("MAIN_RANK_TOTAL rows=%zu worst=%u (%s) p99=%u p999=%u over16=%zu over32=%zu over64=%zu over128=%zu "
              "over256=%zu (2-bit candidate rank of the exact int8 argmax at verify)\n",
              ranks.size(), worst, worst_at.c_str(), ranks[size_t(ranks.size() * 0.99)],
              ranks[size_t(ranks.size() * 0.999)], over(16), over(32), over(64), over(128), over(256));
}

void engine_taps(runtime::Engine& e, df::DFlashDrafter& d, const Json& sources, const std::string& dir,
                 unsigned anchors, RankMargin& rm, float gen_t, uint64_t seed) {
  std::filesystem::create_directories(dir);
  l0::CmdList imm = l0::CmdList::immediate(e.context());
  const uint32_t hidden = e.model().desc->hidden;
  const auto& layers = d.tap_layers();
  const size_t width = size_t(layers.size()) * hidden;
  l0::Mem saved(e.context(), l0::MemKind::Host, e.state_bytes());
  std::ofstream records(dir + "/engine.jsonl");
  std::ofstream live(dir + "/live.jsonl");
  records.exceptions(std::ios::failbit | std::ios::badbit);
  live.exceptions(std::ios::failbit | std::ios::badbit);
  records << Json{{"run", {{"format", loader::draft_format_name(d.weights().format)}, {"head", "int8"},
                           {"candidate_head", bool(d.weights().candidate_head)}, {"vocab_used", e.model().desc->vocab_used}}}}.dump() << '\n';
  const bool generate = gen_t >= 0.0f;
  server::Sampling sampling;
  sampling.greedy = false;
  sampling.temperature = gen_t;
  const uint32_t vocab = e.model().desc->vocab_used, top = runtime::Engine::kTopLogits;
  std::vector<uint32_t> top_ids(top);
  std::vector<float> top_logits(top);
  for (size_t si = 0; si < sources.size(); ++si) {
    const auto& source = sources[si];
    const std::string name = source.at("name");
    const auto prompt = source.at("prompt_ids").get<std::vector<uint32_t>>();
    const uint32_t limit = generate ? source.value("max_ids", 256u) : 256u;
    const auto eos = source.at("eos_ids").get<std::vector<uint32_t>>();
    e.reset();
    e.prefill(prompt);
    std::vector<uint32_t> generated;
    uint32_t iterations = 0;
    bool ended = false;
    const uint64_t key = seed + si;
    while (gen_t > 0.0f && generated.size() < limit && !ended) {   // plain sampled steps
      const uint32_t token = e.control()->cur_token[0];
      generated.push_back(token);
      ++iterations;
      if (std::find(eos.begin(), eos.end(), token) != eos.end()) { ended = true; break; }
      e.verify(0);
      e.read_top_logits_into(top_ids.data(), top_logits.data(), 1);
      e.commit(0, server::draw(server::TopRows{top_ids.data(), top_logits.data(), top, top}, 0, vocab, sampling,
                               server::Noise{key, e.pos()}));
    }
    while (gen_t <= 0.0f && generated.size() < limit && !ended) {
      const uint32_t anchor = e.control()->cur_token[0];
      const auto out = d.draft(e, 7, 0.0f, 0);
      e.verify(7);
      const auto accepted = server::accept_greedy(e.verify_ids(), out.ids, 7);
      ++iterations;
      for (uint32_t j = 0; j <= accepted.accepted && generated.size() < limit; ++j) {
        const uint32_t token = j ? out.ids[j - 1] : anchor;
        generated.push_back(token);
        if (std::find(eos.begin(), eos.end(), token) != eos.end()) { ended = true; break; }
      }
      e.commit(accepted.accepted, accepted.next_token);
    }
    live << Json{{"name", name}, {"ids", generated}, {"iterations", iterations}, {"eos", ended}}.dump() << '\n';
    std::printf("DFLASH_EOS %s ids=%zu iterations=%u ids_per_iteration=%.5f eos=%u\n", name.c_str(),
                generated.size(), iterations, double(generated.size()) / iterations, unsigned(ended));
    const auto cont = generate ? generated : source.at("cont_ids").get<std::vector<uint32_t>>();
    std::vector<int32_t> ids(prompt.begin(), prompt.end());
    ids.insert(ids.end(), cont.begin(), cont.end());
    const uint32_t n = ids.size(), np = prompt.size(), from = np > d.window() ? np - d.window() : 0;
    if (np == 0 || cont.size() < 8 || n + 8 > e.max_len())
      throw std::runtime_error(name + ": need a prompt, at least 8 continuation ids, and room in max_len");
    std::vector<uint32_t> ps;
    for (unsigned i = 0; i < anchors; ++i) ps.push_back(np + uint64_t(i) * (n - 8 - np) / std::max(1u, anchors - 1));
    std::sort(ps.begin(), ps.end());
    ps.erase(std::unique(ps.begin(), ps.end()), ps.end());
    std::vector<std::vector<uint16_t>> taps(layers.size(), std::vector<uint16_t>(size_t(n - from) * hidden));
    std::vector<int32_t> greedy(n - from);
    std::vector<uint16_t> row(width);
    e.reset();
    if (from) e.prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + from));
    for (uint32_t p = from; p < n; ++p) {
      e.control()->cur_token[0] = ids[p];
      if (std::binary_search(ps.begin(), ps.end(), p)) {
        e.save_state(saved.ptr());
        for (uint32_t k = 1; k <= 7; ++k) {
          e.load_state(saved.ptr(), p);
          e.control()->cur_token[0] = ids[p];
          const df::DFlashDraftOut out = d.draft(e, k, 0.0f, 0);
          if (rm.on) rank_margin(e, d, rm, k);
          e.verify(k);
          const std::vector<uint32_t> target(e.verify_ids(), e.verify_ids() + k + 1);
          const auto accept = server::accept_greedy(target.data(), out.ids, k);
          Json rec = {{"dump", name}, {"p", p}, {"anchor", ids[p]}, {"k", k},
                      {"ids", std::vector<uint32_t>(out.ids, out.ids + k)}, {"target", target},
                      {"accepted", accept.accepted}};
          for (uint32_t j = 0; j < k; ++j) {
            rec["cand"].push_back(std::vector<uint32_t>(out.cand[j], out.cand[j] + 16));
            rec["unary"].push_back(std::vector<float>(out.unary[j], out.unary[j] + 16));
            rec["scores"].push_back(std::vector<float>(out.scores[j], out.scores[j] + 16));
          }
          records << rec.dump() << '\n';
        }
        e.load_state(saved.ptr(), p);
        e.control()->cur_token[0] = ids[p];
      }
      e.verify(0);
      greedy[p - from] = e.verify_ids()[0];
      imm.copy(row.data(), d.taps().ptr(), row.size() * 2);
      for (size_t i = 0; i < layers.size(); ++i)
        std::copy_n(row.data() + i * hidden, hidden, taps[i].data() + size_t(p - from) * hidden);
      e.commit(0, p + 1 < n ? uint32_t(ids[p + 1]) : uint32_t(greedy.back()));
    }
    std::string file = name;
    for (size_t at = 0; (at = file.find('/', at)) != std::string::npos; at += 2) file.replace(at, 1, "__");
    std::string ls;
    for (auto layer : layers) ls += (ls.empty() ? "" : ",") + std::to_string(layer);
    write_dump(dir + "/" + file + ".taps.safetensors",
               {{"name", name}, {"n_prompt", std::to_string(np)}, {"n", std::to_string(n)},
                {"tap_from", std::to_string(from)}, {"layers", ls}, {"head_stats", "greedy_only"}},
               ids, greedy, taps, layers, hidden);
    std::printf("ENGINE_TAPS %s prompt=%u n=%u from=%u anchors=%zu\n", name.c_str(), np, n, from, ps.size());
    std::fflush(stdout);
  }
  if (rm.on && rm.rows) {
    std::sort(rm.ranks16.begin(), rm.ranks16.end());
    std::printf("RANK_MARGIN rows=%u worst_top1=%u worst_top16=%u p99_top16=%u over64=%u over80=%u (candidate rank of the "
                "exact int8 head's top-1 / worst of its top-16; recorded)\n", rm.rows, rm.worst1, rm.worst16,
                rm.ranks16[size_t(rm.ranks16.size() * 0.99)], rm.over64, rm.over80);
    std::fflush(stdout);
  }
  // The scratch kernel, module and logits go before the Engine and its context (main declares rm before them).
  rm.k.reset();
  rm.mod.reset();
  rm.exact.reset();
}

void costs(runtime::Engine& e, df::DFlashDrafter& d, uint32_t depth, unsigned calls, unsigned rounds, unsigned attn_ks) {
  if (!depth) throw std::runtime_error("cost depth must be positive");
  std::ifstream input("tests/golden/prompts/long32k.ids");
  std::vector<uint32_t> file;
  for (uint32_t id; input >> id;) file.push_back(id);
  if (file.empty()) throw std::runtime_error("no long32k.ids");
  std::vector<uint32_t> prompt(depth);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = file[i % file.size()];
  if (depth > 1) e.prefill(std::vector<uint32_t>(prompt.begin(), prompt.end() - 1));
  else e.reset();
  l0::Mem saved(e.context(), l0::MemKind::Host, e.state_bytes());
  e.save_state(saved.ptr());
  // Recreate the last prompt row outside the clock, leaving its projection pending for a steady-state batch.
  auto restore = [&](bool defer = false) {
    e.load_state(saved.ptr(), depth - 1);
    e.control()->cur_token[0] = prompt.back();
    e.control()->n_active = 1;
    e.verify(0);
    e.commit(0, e.verify_ids()[0], defer);
  };
  auto plain = runtime::build(e.context(), e.model(), e.buffers());
  restore();
  e.verify(0);
  const uint32_t reference = e.verify_ids()[0];
  restore();
  e.replay_aux(plain.list);
  if (e.pos() != depth + 1 || e.control()->out_token[0] != reference)
    throw std::runtime_error("plain baseline did not consume one active row or match verify(1)");
  std::printf("DFLASH_CALIBRATION depth=%u plain row matches verify(1), pos=%u\n", depth, e.pos());
  l0::Queue queue(e.context());
  l0::Fence fence(queue);
  auto empty = l0::CmdList::regular(e.context());
  empty.close();
  std::vector<std::string> names = {"draft"};
  std::vector<std::function<void()>> arms = {[&]() { d.draft(e, d.max_k(), 0.0f, 0); }};
  for (uint32_t m = 1; m <= 8; ++m) {
    names.push_back("verify" + std::to_string(m));
    arms.push_back([&, m]() {
      for (uint32_t j = 1; j < m; ++j) e.control()->cur_token[j] = file[j % file.size()];
      e.verify(m - 1);
    });
  }
  names.push_back("projection");
  arms.push_back([&]() { e.replay_aux(d.projection(depth - 1, 1)); });
  names.push_back("submit_fence");
  arms.push_back([&]() { queue.execute(empty, &fence); fence.wait(); });
  names.push_back("iteration7");
  arms.push_back([&]() {
    const uint64_t before = e.queue_submissions();
    const auto out = d.draft_with([&](l0::CmdList& list) { e.verify(7, &list); }, 7, 0.0f, 0);
    const auto accept = server::accept_greedy(e.verify_ids(), out.ids, 7);
    e.commit(accept.accepted, accept.next_token, true);
    if (e.queue_submissions() != before + 1) throw std::runtime_error("DFlash iteration used more than one submit");
  });
  std::printf("DFLASH_ITER depth=%u calls=%u rounds=%u draft_launches=%zu projection_launches=%zu\n",
              depth, calls, rounds, d.draft_step()->kernel_count, d.project_step().kernel_count);
  for (size_t a = 0; a < arms.size(); ++a) {
    std::vector<double> arm_ms, plain_ms, ratios;
    for (unsigned r = 0; r <= rounds; ++r) {
      double av = 0, pv = 0;
      for (unsigned c = 0; c < calls; ++c) {
        auto one = [&](bool baseline) {
          restore(!baseline && names[a] == "iteration7");
          const double ms = timed([&]() { if (baseline) e.replay_aux(plain.list); else arms[a](); });
          (baseline ? pv : av) += ms;
        };
        one(r % 2 == 0);
        one(r % 2 != 0);
      }
      if (r) {
        arm_ms.push_back(av / calls);
        plain_ms.push_back(pv / calls);
        ratios.push_back(av / pv);
      }
    }
    std::printf("DFLASH_COST depth=%u arm=%s ms=%.6f plain_ms=%.6f ratio=%.6f\n", depth, names[a].c_str(),
                median(arm_ms), median(plain_ms), median(ratios));
    std::fflush(stdout);
  }
  // Profile separate lists: timestamp signals must not contaminate the wall-time medians above.
  runtime::ProfileEvents dp(e.context()), pp(e.context());
  runtime::CaptureOptions opt;
  if (attn_ks) opt.dflash_attn_ks = attn_ks;   // the profiled draft list's DPAS key split (--attn-ks; 0: production)
  opt.profile = &dp;
  auto draft = df::build_dflash_draft(e.context(), d.weights(), df::dflash_target(e.model()), d.buffers(),
                                     e.buffers().control, opt);
  opt.profile = &pp;
  auto project = df::build_dflash_project(e.context(), d.weights(), d.buffers(), opt);
  for (unsigned which = 0; which < 2; ++which) {
    auto& prof = which ? pp : dp;
    auto& list = which ? project : draft;
    std::map<std::string, std::vector<double>> families;
    std::vector<std::vector<double>> launches(prof.events.size());
    std::vector<double> device, walls;
    for (unsigned r = 0; r <= rounds; ++r) {
      restore();
      d.buffers().ctl()->k = d.max_k();
      d.projection(depth - 1, 1);
      for (auto& event : prof.events) event.reset();
      const double wall = timed([&]() { e.replay_aux(list.list); });
      std::map<std::string, double> sums;
      for (size_t i = 0; i < prof.events.size(); ++i) {
        const std::string& label = list.labels[i];
        const auto start = label.find(' ') + 1, end = label.find(' ', start);
        const double ms = prof.events[i].duration_us() / 1000.0;
        sums[label.substr(start, end - start)] += ms;
        if (r) launches[i].push_back(ms);
      }
      if (r) {
        double sum = 0;
        for (const auto& [family, ms] : sums) { families[family].push_back(ms); sum += ms; }
        device.push_back(sum);
        walls.push_back(wall);
      }
    }
    for (const auto& [family, ms] : families)
      std::printf("DFLASH_PROFILE depth=%u list=%s family=%s ms=%.6f\n", depth, which ? "projection" : "draft",
                  family.c_str(), median(ms));
    for (size_t i = 0; i < launches.size(); ++i)
      std::printf("DFLASH_LAUNCH depth=%u list=%s index=%zu ms=%.6f label=%s\n", depth,
                  which ? "projection" : "draft", i, median(launches[i]), list.labels[i].c_str());
    std::printf("DFLASH_PROFILE_TOTAL depth=%u list=%s device_ms=%.6f wall_ms=%.6f (instrumented)\n", depth,
                which ? "projection" : "draft", median(device), median(walls));
  }
  runtime::ProfileEvents vp(e.context());
  opt.profile = &vp;
  opt.profile_m = 8;
  opt.profile_keys = depth + 1;
  opt.profile_projection = &project.list;
  e.recapture_verify(opt);
  std::vector<double> gap, projection_host, outside, projection_outside;
  for (unsigned r = 0; r <= rounds; ++r) {
    restore(true);
    d.buffers().ctl()->k = 7;
    for (auto* prof : {&dp, &vp, &pp})
      for (auto& event : prof->events) event.reset();
    const double wall = timed([&]() {
      e.verify(7, &draft.list);
      const auto& out = *d.buffers().readback();
      const auto accept = server::accept_greedy(e.verify_ids(), out.ids, 7);
      e.commit(accept.accepted, accept.next_token, true);
    });
    double device = 0, projection_ms = 0;
    for (auto* prof : {&dp, &vp, &pp})
      for (auto& event : prof->events) {
        const double ms = event.duration_us() / 1000.0;
        device += ms;
        if (prof == &pp) projection_ms += ms;
      }
    if (r) {
      gap.push_back(wall - device);
      projection_host.push_back(projection_ms + wall - device);
      const double dp_ms = dp.events.back().elapsed_us(dp.events.front()) / 1000.0;
      const double vp_ms = vp.events.back().elapsed_us(vp.events.front()) / 1000.0;
      const double pp_ms = pp.events.back().elapsed_us(pp.events.front()) / 1000.0;
      outside.push_back(wall - dp_ms - vp_ms - pp_ms);
      projection_outside.push_back(pp_ms + outside.back());
    }
  }
  std::printf("DFLASH_GAP depth=%u host_upper_ms=%.6f projection_plus_host_upper_ms=%.6f "
              "(instrumented signals include host-scope flush overhead)\n", depth, median(gap), median(projection_host));
  std::printf("DFLASH_HOST depth=%u outside_lists_ms=%.6f projection_plus_host_ms=%.6f "
              "(wall minus device-list intervals; instrumented, intervals include dispatch and signal flushes)\n",
              depth, median(outside), median(projection_outside));
  e.recapture_verify({});   // the engine's lists must release vp's events before it dies
}

// a verify list's launch -> its kernel family. Linears are named by their order in the layer
// (a GDN layer: qkv||z, a||b, out_proj, gate||up, down; an FA layer: q||k||v, o_proj, gate||up, down).
std::vector<std::string> verify_families(const std::vector<std::string>& labels) {
  std::vector<std::string> out(labels.size());
  for (size_t i = 0; i < labels.size();) {
    const std::string layer = labels[i].substr(0, labels[i].find(' '));
    size_t end = i;
    bool gdn = false;
    while (end < labels.size() && labels[end].compare(0, layer.size() + 1, layer + " ") == 0) {
      gdn |= labels[end].find(" gdn_step ") != std::string::npos;
      ++end;
    }
    static const char* gdn_linears[] = {"qkv||z", "a||b", "out_proj", "gate||up", "down"};
    static const char* fa_linears[] = {"q||k||v", "o_proj", "gate||up (FA)", "down (FA)"};
    unsigned linear = 0;
    for (size_t j = i; j < end; ++j) {
      const auto start = labels[j].find(' ') + 1;
      const std::string entry = labels[j].substr(start, labels[j].find(' ', start) - start);
      std::string& f = out[j];
      if (entry.rfind("gemv", 0) == 0 || entry.rfind("gemm_sm", 0) == 0)
        f = layer == "--" ? "head" : (gdn ? gdn_linears : fa_linears)[std::min(linear++, gdn ? 4u : 3u)];
      else if (entry == "prep_res_fold") f = "residual fold";
      else if (entry == "prep_norm_finish") f = "norm";
      else if (entry == "prep_silu_mul") f = "silu";
      else if (entry == "prep_gated_head") f = "gated head";
      else if (entry == "gdn_step") f = "gdn";
      else if (entry.rfind("attn_prep", 0) == 0) f = "attn prepare";
      else if (entry.rfind("attn_reduce", 0) == 0) f = "attn reduce";
      else if (entry.rfind("attn_", 0) == 0) f = "attention";
      else if (entry.rfind("argmax", 0) == 0) f = "argmax";
      else if (entry == "embed_gather") f = "embedding";
      else f = entry;
    }
    i = end;
  }
  return out;
}

// --verify-profile: the tap verify lists at 1 / 2 / 4 / 8 rows with per-launch events, summed by family, plus the
// gaps between launches (a launch's start minus its predecessor's end; the tap copies sit in the gaps after the
// input norm of every tapped layer's successor, and after the final norm). The widths are captured in turn inside
// every round, each after a warm-up, so clock drift spreads over all of them. Then the same widths uninstrumented
// as interleaved pairs against verify at 1 row.
void verify_profile(runtime::Engine& e, df::DFlashDrafter& d, uint32_t depth, unsigned calls, unsigned rounds,
                    bool pairs_only, const runtime::CaptureOptions& base, bool print_launches) {
  e.recapture_verify(base);
  std::ifstream input("tests/golden/prompts/long32k.ids");
  std::vector<uint32_t> file;
  for (uint32_t id; input >> id;) file.push_back(id);
  if (file.empty()) throw std::runtime_error("no long32k.ids");
  std::vector<uint32_t> prompt(depth);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = file[i % file.size()];
  e.prefill(std::vector<uint32_t>(prompt.begin(), prompt.end() - 1));
  l0::Mem saved(e.context(), l0::MemKind::Host, e.state_bytes());
  e.save_state(saved.ptr());
  auto restore = [&]() {
    e.load_state(saved.ptr(), depth - 1);
    e.control()->cur_token[0] = prompt.back();
    e.control()->n_active = 1;
    e.verify(0);
    e.commit(0, e.verify_ids()[0]);
  };
  auto verify = [&](uint32_t m) {   // a block of 16's 16-row list reads its ids from wide_cur
    for (uint32_t j = 1; j < m; ++j)
      (m > runtime::DecodeScratchDims::kM ? e.control()->wide_cur : e.control()->cur_token)[j] = file[j % file.size()];
    e.verify(m - 1);
  };
  // The sites after which build_verify_taps appends the tap copies: layer t + 1's input norm, or the final norm.
  std::vector<std::string> tap_sites;
  for (uint32_t t : d.tap_layers())
    tap_sites.push_back(t + 1 < e.model().desc->layers ? "L" + std::to_string(t + 1) + " " : std::string("-- "));
  // and the 16-row list where the engine built it (a drafter's block of 16)
  const bool wide = e.max_draft() > runtime::DecodeScratchDims::kM - 1;
  std::vector<uint32_t> widths = {1, 2, 4, 8};
  if (wide) widths.push_back(16);
  std::map<uint32_t, std::map<std::string, std::vector<double>>> fam;   // width -> family -> per-round ms
  std::map<uint32_t, std::vector<double>> walls, devices, gaps, spans;
  std::map<uint32_t, size_t> launches;
  std::map<uint32_t, std::vector<std::pair<std::string, double>>> last;   // --launches: the last round's, by width
  for (unsigned r = 0; !pairs_only && r <= rounds; ++r) {   // --verify-pairs: no instrumented round
    for (uint32_t m : widths) {
      runtime::ProfileEvents vp(e.context());
      runtime::CaptureOptions opt = base;
      opt.profile = &vp;
      opt.profile_m = m;
      opt.profile_keys = depth + 1;
      e.recapture_verify(opt);
      const runtime::CapturedStep& step = e.verify_step_at(m, depth + 1);
      if (vp.events.size() != step.kernel_count) throw std::runtime_error("the profiled list is not the one verify submits");
      const auto families = verify_families(step.labels);
      std::vector<bool> after_tap(step.labels.size(), false);
      for (const auto& site : tap_sites)
        for (size_t i = 0; i + 1 < step.labels.size(); ++i)
          if (step.labels[i].rfind(site, 0) == 0 && families[i] == "norm") { after_tap[i + 1] = true; break; }
      // Every replay of the instrumented list starts from reset events - restore() replays the 1-row list too.
      auto reset = [&]() { for (auto& event : vp.events) event.reset(); };
      for (unsigned w = 0; w < 4; ++w) {   // warm-up after the capture's idle host time
        reset();
        restore();
        reset();
        verify(m);
      }
      std::map<std::string, double> sums;
      std::vector<double> each(vp.events.size(), 0.0);
      double wall = 0, device = 0, gap = 0, span = 0;
      for (unsigned c = 0; c < calls; ++c) {
        reset();
        restore();
        reset();
        wall += timed([&]() { verify(m); });
        double prev_end = 0;
        for (size_t i = 0; i < vp.events.size(); ++i) {
          const double dur = vp.events[i].duration_us() / 1000.0;
          const double end = vp.events[i].elapsed_us(vp.events.front()) / 1000.0;
          sums[families[i]] += dur;
          each[i] += dur;
          device += dur;
          if (i) {
            const double g = end - dur - prev_end;
            sums[after_tap[i] ? "gap: tap copies" : "gap: between launches"] += g;
            gap += g;
          }
          prev_end = end;
        }
        span += prev_end;
      }
      const size_t count = step.kernel_count;
      if (r == rounds) {
        last[m].clear();
        for (size_t i = 0; i < each.size(); ++i) last[m].push_back({step.labels[i], each[i] * 1000.0 / calls});
      }
      e.recapture_verify(base);   // release vp's events before it dies (and `step` with them)
      if (!r) continue;
      for (const auto& [f, ms] : sums) fam[m][f].push_back(ms / calls);
      walls[m].push_back(wall / calls);
      devices[m].push_back(device / calls);
      gaps[m].push_back(gap / calls);
      spans[m].push_back(span / calls);
      launches[m] = count;
    }
  }
  if (!pairs_only) std::printf("VPROFILE depth=%u calls=%u rounds=%u (instrumented: per-launch timestamps)\n", depth, calls, rounds);
  if (!pairs_only) for (const auto& [f, ms] : fam[8]) {
    std::printf("VPROFILE_FAMILY depth=%u family=\"%s\"", depth, f.c_str());
    for (uint32_t m : widths) std::printf(" m%u=%.4f", m, fam[m].count(f) ? median(fam[m][f]) : 0.0);
    std::printf(" excess8=%.4f\n", median(fam[8][f]) - (fam[1].count(f) ? median(fam[1][f]) : 0.0));
  }
  if (!pairs_only) for (uint32_t m : widths)
    std::printf("VPROFILE_TOTAL depth=%u m=%u launches=%zu wall_ms=%.4f device_ms=%.4f gaps_ms=%.4f span_ms=%.4f "
                "host_ms=%.4f\n", depth, m, launches[m], median(walls[m]), median(devices[m]), median(gaps[m]),
                median(spans[m]), median(walls[m]) - median(spans[m]));
  if (print_launches)
    for (uint32_t m : widths) {
      std::printf("%u-row list: %.4f ms wall\n", m, median(walls[m]));
      for (const auto& [label, us] : last[m]) std::printf("launch %u-row %.3f us d0 %s\n", m, us, label.c_str());
    }
  if (!pairs_only) std::printf("VPROFILE_EXCESS depth=%u wall8_minus_wall1=%.4f device_plus_gaps=%.4f\n", depth,
              median(walls[8]) - median(walls[1]),
              median(devices[8]) + median(gaps[8]) - median(devices[1]) - median(gaps[1]));
  // Uninstrumented: each width against verify at 1 row, interleaved pairs, the order flipped every round.
  std::vector<uint32_t> pair_widths = {2, 3, 4, 5, 6, 7, 8};
  if (wide) pair_widths.push_back(16);
  for (uint32_t m : pair_widths) {
    std::vector<double> one_ms, m_ms, excess, ratio;
    for (unsigned r = 0; r <= rounds; ++r) {
      double a = 0, b = 0;
      for (unsigned c = 0; c < calls; ++c)
        for (unsigned side = 0; side < 2; ++side) {
          const bool one = (side == 0) == (r % 2 == 0);
          restore();
          (one ? a : b) += timed([&]() { verify(one ? 1 : m); });
        }
      if (r) {
        one_ms.push_back(a / calls);
        m_ms.push_back(b / calls);
        excess.push_back((b - a) / calls);
        ratio.push_back(b / a);
      }
    }
    std::printf("VPROFILE_PAIR depth=%u m=%u ms=%.4f m1_ms=%.4f excess=%.4f ratio=%.4f (uninstrumented)\n", depth, m,
                median(m_ms), median(one_ms), median(excess), median(ratio));
  }
  // the draft pass at the drafter's deepest K (and, for a block of 16, at K 7: the 8-row lists' deepest) against verify
  // at 1 row (the plain step), the same interleaved pairs
  std::vector<uint32_t> draft_ks = {d.max_k()};
  if (d.max_k() > 7) draft_ks.insert(draft_ks.begin(), 7);
  for (uint32_t k : draft_ks) {
    std::vector<double> one_ms, d_ms, ratio;
    for (unsigned r = 0; r <= rounds; ++r) {
      double a = 0, b = 0;
      for (unsigned c = 0; c < calls; ++c)
        for (unsigned side = 0; side < 2; ++side) {
          const bool one = (side == 0) == (r % 2 == 0);
          restore();
          (one ? a : b) += timed([&]() {
            if (one) verify(1);
            else d.draft(e, k, 0.0f, 0);
          });
        }
      if (r) {
        one_ms.push_back(a / calls);
        d_ms.push_back(b / calls);
        ratio.push_back(b / a);
      }
    }
    std::printf("VPROFILE_DRAFT depth=%u k=%u ms=%.4f m1_ms=%.4f ratio=%.4f (uninstrumented)\n", depth, k,
                median(d_ms), median(one_ms), median(ratio));
  }
}
// the one-sequence verify lists' DPAS attention at each key-block count of `ts` (CaptureOptions::
// probe_attn_tgt; ts[0] the reference), interleaved - every round each count recaptured in turn (rotated), `calls`
// verifies of 2 / 4 / 8 rows from the same state; then one verify of 8 rows a count, its ids and logits against ts[0].
void verify_tgt_ab(runtime::Engine& e, uint32_t depth, unsigned calls, unsigned rounds, const std::vector<uint32_t>& ts,
                   const runtime::CaptureOptions& base) {
  std::ifstream input("tests/golden/prompts/long32k.ids");
  std::vector<uint32_t> file;
  for (uint32_t id; input >> id;) file.push_back(id);
  if (file.empty()) throw std::runtime_error("no long32k.ids");
  std::vector<uint32_t> prompt(depth);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = file[i % file.size()];
  e.recapture_verify(base);
  e.prefill(std::vector<uint32_t>(prompt.begin(), prompt.end() - 1));
  l0::Mem saved(e.context(), l0::MemKind::Host, e.state_bytes());
  e.save_state(saved.ptr());
  auto restore = [&]() {
    e.load_state(saved.ptr(), depth - 1);
    e.control()->cur_token[0] = prompt.back();
    e.control()->n_active = 1;
    e.verify(0);
    e.commit(0, e.verify_ids()[0]);
  };
  auto verify = [&](uint32_t m) {
    for (uint32_t j = 1; j < m; ++j) e.control()->cur_token[j] = file[j % file.size()];
    e.verify(m - 1);
  };
  auto at = [&](uint32_t t) {
    runtime::CaptureOptions opt = base;
    opt.probe_attn_tgt = t;
    e.recapture_verify(opt);
  };
  std::map<uint32_t, std::map<uint32_t, std::vector<double>>> ms;   // t -> m -> per-round ms
  for (unsigned r = 0; r <= rounds; ++r)
    for (size_t i = 0; i < ts.size(); ++i) {
      const uint32_t t = ts[(i + r) % ts.size()];
      at(t);
      for (uint32_t m : {2u, 4u, 8u}) {
        for (unsigned w = 0; w < 2; ++w) {
          restore();
          verify(m);
        }
        double sum = 0;
        for (unsigned c = 0; c < calls; ++c) {
          restore();
          sum += timed([&]() { verify(m); });
        }
        if (r) ms[t][m].push_back(sum / calls);
      }
    }
  for (uint32_t t : ts)
    for (uint32_t m : {2u, 4u, 8u})
      std::printf("VTGT depth=%u blocks=%u m=%u ms=%.4f vs_blocks%u=%.4f\n", depth, t, m, median(ms[t][m]), ts[0],
                  median(ms[t][m]) / median(ms[ts[0]][m]));
  std::vector<std::vector<float>> logits;
  std::vector<std::vector<uint32_t>> ids;
  l0::CmdList imm = l0::CmdList::immediate(e.context());
  for (uint32_t t : ts) {
    at(t);
    restore();
    verify(8);
    ids.emplace_back(e.verify_ids(), e.verify_ids() + 8);
    logits.emplace_back(size_t(8) * model::Qwen35::kVocab);
    imm.copy(logits.back().data(), e.verify_logits_device(), logits.back().size() * 4);
  }
  for (size_t i = 1; i < ts.size(); ++i) {
    uint32_t same = 0;
    double worst = 0;
    for (size_t r = 0; r < 8; ++r) same += ids[i][r] == ids[0][r];
    for (size_t x = 0; x < logits[0].size(); ++x) worst = std::max(worst, double(std::fabs(logits[i][x] - logits[0][x])));
    std::printf("VTGT_ARITH depth=%u blocks=%u against %u: %u of 8 ids equal, max |logit diff| %.3e\n", depth, ts[i],
                ts[0], same, worst);
  }
  e.recapture_verify(base);
}
// the one-card engine and its drafter as one tap-drafter engine (tools/probe/dflash_list.h's calls)
struct TapEngine {
  runtime::Engine& e;
  df::DFlashDrafter& d;
  void reset() { e.reset(); }
  void prefill(const std::vector<uint32_t>& ids) { e.prefill(ids); }
  const df::DFlashDraftOut& draft_tap(uint32_t k, float temperature, uint64_t seed) {
    return d.draft(e, k, temperature, seed);
  }
  void verify(uint32_t k) { e.verify(k); }
  const uint32_t* verify_ids() const { return e.verify_ids(); }
  void commit(uint32_t j, uint32_t next, bool defer = false) { e.commit(j, next, defer); }
  void set_draft_input(uint32_t i, uint32_t id) { e.control()->cur_token[1 + i] = id; }
  uint32_t pos() const { return e.pos(); }
  uint32_t max_draft() const { return e.max_draft(); }
  uint32_t max_verify_k() const { return e.max_verify_k(); }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) throw std::runtime_error("usage: probe_dflash_iter TARGET DRAFTER [--format int8|bf16|int4] [--candidate-head [--candidate-int4] [--candidates-64]] [--attn-ks N] [--depth N] [--calls N] [--rounds N] [--verify-profile | --verify-pairs] [--greedy-head] | --engine-taps SOURCES OUT [--anchors N] [--rank-margin] [--generate T [--seed S]] [--tap-layers L,...] | --main-rank SOURCES");
    uint32_t depth = 4096;
    unsigned calls = 16, rounds = 3, anchors = 16;
    float gen_t = -1.0f;   // --generate T (off)
    uint64_t seed = 0;
    std::vector<uint32_t> tap_layers;
    std::string sources_path, out, list;
    bool candidate_head = false, vprofile = false, vpairs = false, mrank = false, greedy_head = false, launches = false;
    std::vector<uint32_t> tgt_ab;
    RankMargin rm;
    runtime::CaptureOptions vbase;   // --verify-profile / --verify-pairs: the lists' options
    unsigned candidate_bits = 2, attn_ks = 0, candidates = 80;   // the loader's defaults
    auto format = loader::DraftFormat::Int8;
    for (int i = 3; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--candidate-head") { candidate_head = true; continue; }
      if (arg == "--candidate-int4") { candidate_bits = 4; continue; }   // the head's candidate pass at int4
      if (arg == "--candidates-64") { candidates = 64; continue; }
      if (arg == "--verify-profile") { vprofile = true; continue; }
      if (arg == "--verify-pairs") { vprofile = vpairs = true; continue; }
      if (arg == "--rank-margin") { rm.on = true; continue; }   // with --engine-taps
      if (arg == "--probe-one-store") { vbase.probe_gdn_one_store = true; continue; }   // verify-cost-m8: timing only
      if (arg == "--greedy-head") { greedy_head = true; continue; }
      if (arg == "--launches") { launches = true; continue; }   // the verify head's candidate pass
      if (i + 1 >= argc) throw std::runtime_error(arg + ": missing value");
      if (arg == "--depth") depth = std::stoul(argv[++i]);
      else if (arg == "--calls") calls = std::stoul(argv[++i]);
      else if (arg == "--rounds") rounds = std::stoul(argv[++i]);
      else if (arg == "--format") {
        const std::string f = argv[++i];
        if (f == "int4") format = loader::DraftFormat::Int4G64;
        else if (!loader::parse_draft_format(f, format)) throw std::runtime_error("--format int8|bf16|int4");
      }
      else if (arg == "--anchors") anchors = std::stoul(argv[++i]);
      else if (arg == "--attn-tgt") vbase.probe_attn_tgt = std::stoul(argv[++i]);   // verify-cost-m8
      else if (arg == "--attn-tgt-ab") {   // e.g. 32,8,4,2
        std::stringstream list(argv[++i]);
        for (std::string t; std::getline(list, t, ',');) tgt_ab.push_back(std::stoul(t));
      }
      else if (arg == "--ab-ksplit") vbase.probe_ab_ksplit = std::stoul(argv[++i]);   // verify-cost-m8
      else if (arg == "--attn-ks") attn_ks = std::stoul(argv[++i]);   // the profiled list's key split
      else if (arg == "--engine-taps" && i + 2 < argc) { sources_path = argv[++i]; out = argv[++i]; }
      else if (arg == "--main-rank") { sources_path = argv[++i]; mrank = true; }
      else if (arg == "--list") list = argv[++i];
      else if (arg == "--generate") gen_t = std::stof(argv[++i]);
      else if (arg == "--seed") seed = std::stoull(argv[++i]);
      else if (arg == "--tap-layers") {
        std::stringstream list(argv[++i]);
        for (std::string t; std::getline(list, t, ',');) tap_layers.push_back(std::stoul(t));
      }
      else throw std::runtime_error("unknown option: " + arg);
    }
    if (!calls || !rounds || !anchors) throw std::runtime_error("calls, rounds and anchors must be positive");
    Json sources;
    uint32_t max_len = std::max(16384u, depth + 1024);
    if (!sources_path.empty()) {
      std::ifstream in(sources_path);
      in >> sources;
      for (const auto& s : sources)
        max_len = std::max(max_len, uint32_t(s.at("prompt_ids").size() +
                                             (gen_t >= 0.0f ? s.value("max_ids", 256u) : s.at("cont_ids").size()) + 8));
      max_len = (max_len + 7) & ~7u;   // the prefill's row pitch needs a multiple of 8
    }
    l0::Context ctx(0);
    auto model = loader::load(ctx, argv[1], max_len, false, loader::LmHeadForm::Int8);
    auto weights = loader::load_drafter(ctx, argv[2], model, format, 0, candidate_head, candidate_bits, candidates);
    if (!tap_layers.empty()) {
      if (tap_layers.size() != weights.desc.taps.size())
        throw std::runtime_error("--tap-layers names " + std::to_string(tap_layers.size()) + " layers, the drafter taps " +
                                 std::to_string(weights.desc.taps.size()));
      weights.desc.taps = tap_layers;
    }
    const auto rows = model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
    const uint32_t block_k = weights.desc.max_k();   // the drafter's block less one: 7, or 15 for a block of 16
    df::DFlashDrafter drafter(ctx, std::move(weights), rows, max_len, block_k);
    const runtime::KvCache kv = runtime::default_kv_cache();
    runtime::Engine e(ctx, std::move(model), max_len, false, kv, &drafter);
    std::printf("DFLASH_KV cache=%s\n", kv == runtime::KvCache::Int8 ? "int8" : "bf16");
    drafter.attach(e);
    e.greedy_head(greedy_head);
    if (!list.empty()) {
      e.greedy_head(true);   // a greedy request's verify lists, as b70-serve's
      TapEngine t{e, drafter};
      const uint32_t vocab = e.model().desc->vocab_used;
      const auto read = [vocab](const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open " + path);
        std::vector<uint32_t> ids;
        for (uint32_t id; f >> id;) {
          if (id >= vocab) throw std::runtime_error(path + ": id " + std::to_string(id) + " is outside the vocabulary");
          ids.push_back(id);
        }
        return ids;
      };
      probe_dflash::run_list(t, list, read, rounds, {{"q38", &server::kQwen38Dflash2CalibSeed}},
                             server::MtpCost::dflash(true, 2, true));
      return 0;
    }
    if (!tgt_ab.empty()) verify_tgt_ab(e, depth, calls, rounds, tgt_ab, vbase);
    else if (vprofile) verify_profile(e, drafter, depth, calls, rounds, vpairs, vbase, launches);
    else if (sources_path.empty()) costs(e, drafter, depth, calls, rounds, attn_ks);
    else if (mrank) main_rank(e, drafter, sources);
    else engine_taps(e, drafter, sources, out, anchors, rm, gen_t, seed);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "probe_dflash_iter: %s\n", ex.what());
    return 2;
  }
}
