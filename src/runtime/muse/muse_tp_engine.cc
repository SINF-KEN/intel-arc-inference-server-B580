#include "runtime/muse/muse_tp_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "common/json.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "runtime/control.h"
#include "runtime/prefill_chunks.h"
#include "runtime/tp_protocol.h"

namespace runtime::muse {
namespace {

using model::MuseLinearId;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("muse tp: cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

uint32_t merge_argmax_pair(uint32_t id0, uint32_t bits0, uint32_t id1, uint32_t bits1) {
  float v0, v1;
  std::memcpy(&v0, &bits0, 4);
  std::memcpy(&v1, &bits1, 4);
  if (std::isnan(v0)) return id1;
  if (std::isnan(v1)) return id0;
  return (v0 > v1 || (v0 == v1 && id0 < id1)) ? id0 : id1;
}

struct CopyOp {
  void* dst;
  size_t off, bytes;
};

struct StagedDma {
  l0::CmdList imm;
  std::vector<l0::Mem> bufs;
  std::vector<unsigned> free;
  std::deque<std::pair<unsigned, std::vector<CopyOp>>> jobs;
  std::mutex mu;
  std::condition_variable cv;
  std::exception_ptr err;
  bool stop = false;
  double busy = 0.0, waited = 0.0;
  std::thread thread;

  StagedDma(l0::Context& ctx, size_t slot_bytes) : imm(l0::CmdList::immediate(ctx)) {
    for (unsigned i = 0; i < 2; ++i) {
      bufs.emplace_back(ctx, l0::MemKind::Host, slot_bytes);
      free.push_back(i);
    }
    thread = std::thread([this] {
      for (;;) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !jobs.empty() || stop; });
        if (jobs.empty()) return;
        auto job = std::move(jobs.front());
        jobs.pop_front();
        lk.unlock();
        const auto t0 = std::chrono::steady_clock::now();
        std::exception_ptr e;
        try {
          const uint8_t* base = bufs[job.first].as<uint8_t>();
          for (const CopyOp& op : job.second) imm.copy(op.dst, base + op.off, op.bytes);
        } catch (...) {
          e = std::current_exception();
        }
        lk.lock();
        busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (e && !err) err = e;
        free.push_back(job.first);
        cv.notify_all();
      }
    });
  }
  ~StagedDma() {
    {
      const std::lock_guard<std::mutex> g(mu);
      jobs.clear();
      stop = true;
    }
    cv.notify_all();
    thread.join();
  }
  unsigned acquire() {
    std::unique_lock<std::mutex> lk(mu);
    const auto w0 = std::chrono::steady_clock::now();
    cv.wait(lk, [&] { return !free.empty() || err; });
    waited += std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    if (err) std::rethrow_exception(err);
    const unsigned s = free.back();
    free.pop_back();
    return s;
  }
  void submit(unsigned slot, std::vector<CopyOp> ops) {
    {
      const std::lock_guard<std::mutex> g(mu);
      jobs.emplace_back(slot, std::move(ops));
    }
    cv.notify_all();
  }
  void finish() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return (jobs.empty() && free.size() == 2) || err; });
    if (err) std::rethrow_exception(err);
  }
};

void par_memcpy(void* dst, const void* src, size_t bytes) {
  const unsigned nt = bytes >= (size_t(4) << 20) ? 8u : 1u;
  if (nt == 1u) {
    std::memcpy(dst, src, bytes);
    return;
  }
  const size_t chunk = (bytes + nt - 1) / nt;
  std::vector<std::thread> pool;
  pool.reserve(nt - 1);
  for (unsigned t = 1; t < nt; ++t) {
    const size_t off = size_t(t) * chunk;
    if (off < bytes)
      pool.emplace_back([=] {
        std::memcpy(static_cast<uint8_t*>(dst) + off, static_cast<const uint8_t*>(src) + off,
                    std::min(chunk, bytes - off));
      });
  }
  std::memcpy(dst, src, std::min(chunk, bytes));
  for (std::thread& th : pool) th.join();
}

}  // namespace

MuseTpEngine::MuseTpEngine(l0::Context& card0, l0::Context& card1, const std::string& snapshot, uint32_t max_len,
                           bool taps, bool pf_w4a8, bool deterministic, uint32_t max_num_seqs, uint32_t pool_pages,
                           uint32_t pool_base, uint32_t timeout_ms, uint32_t prefill_timeout_ms)
    : timeout_ns_(uint64_t(timeout_ms) * 1000000ull),
      prefill_timeout_ns_(uint64_t(prefill_timeout_ms) * 1000000ull) {
  if (card1.handle() != card0.handle())
    throw std::invalid_argument("muse tp: card 1 is not a view of card 0's Level Zero context");
  if (!card0.can_access_peer(card1) || !card1.can_access_peer(card0))
    throw std::runtime_error("--parallel tp: the cards cannot write each other's memory (zeDeviceCanAccessPeer is "
                             "false), and every all-reduce does. Peer access needs the P2P-capable kernel and both "
                             "cards under one root complex (docs/01-hardware.md)");
  const auto load_t0 = std::chrono::steady_clock::now();
  const std::string dir = snapshot.ends_with("/") ? snapshot : snapshot + "/";
  const model::Muse15Desc d = model::muse15_desc(common::json::parse(slurp(dir + "config.json")));
  if (std::filesystem::exists(dir + "qat_quantization_spec.json"))
    model::check_muse15_qat_spec(d, common::json::parse(slurp(dir + "qat_quantization_spec.json")));

  const std::function<bool(const std::string&)> vision = [this](const std::string& n) {
    if (loader::muse_is_vision_name(n)) {
      ++vision_skipped_;
      return true;
    }
    return false;
  };
  const loader::SafetensorsSet set(dir, vision);
  loader::MuseCheckpoint ck(d, set);
  ck.check_names();
  loader::LayerReadAhead ahead(set, "model.language_model.", d.layers);

  const std::array<l0::Context*, 2> ctxs{&card0, &card1};
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r].reset(new MuseEngine(*ctxs[r], d, max_len, taps, pf_w4a8, deterministic, max_num_seqs,
                                   pool_pages, pool_base, MuseEngine::Tp{r, 2}));
    cards_[r]->vision_skipped_ = vision_skipped_;
  }

  const size_t kSlotBytes = std::max<size_t>(size_t(140) << 20, loader::muse_layer_tp_bytes(d, 2) + 4096);
  std::array<std::unique_ptr<StagedDma>, 2> dma{std::make_unique<StagedDma>(card0, kSlotBytes),
                                                std::make_unique<StagedDma>(card1, kSlotBytes)};

  // Queue tail read (lm_head + embed_tokens + final norm) beside the final layer's repack/DMA.
  std::vector<const loader::TensorInfo*> tail_ts;
  for (const char* base : {"lm_head", "model.language_model.embed_tokens"})
    for (const char* sfx : {".weight_packed", ".weight_scale", ".weight_offset"})
      tail_ts.push_back(&set.tensors().at(std::string(base) + sfx));
  tail_ts.push_back(&set.tensors().at("model.language_model.norm.weight"));
  const std::vector<loader::FileRange> tail_r = set.ranges(tail_ts);
  std::future<size_t> tail_fut;

  double repack_s = 0.0, tail_disk_s = 0.0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    ahead.before(l);
    if (l + 1 == d.layers)
      tail_fut =
          std::async(std::launch::async, [&] { return set.read_mapped(tail_r, loader::LayerReadAhead::kReaders); });
    for (uint32_t r = 0; r < 2; ++r) {
      const unsigned slot = dma[r]->acquire();
      uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
      size_t off = 0;
      auto bump = [&](size_t bytes) {
        off = (off + 63) & ~size_t(63);
        const size_t at = off;
        off += bytes;
        return at;
      };
      MuseEngine::Layer& L = cards_[r]->layers_[l];
      std::vector<CopyOp> ops;
      ops.reserve(13);
      uint32_t* c_ptrs[4];
      uint16_t *s_ptrs[4], *o_ptrs[4];
      for (size_t i = 0; i < 4; ++i) {
        MuseEngine::Linear& dl = L.lin[i];
        const size_t cb = size_t(dl.K / 8) * dl.N * 4, sb = size_t(dl.K / 256) * dl.N * 2;
        const size_t co = bump(cb), so = bump(sb), oo = bump(sb);
        c_ptrs[i] = reinterpret_cast<uint32_t*>(base + co);
        s_ptrs[i] = reinterpret_cast<uint16_t*>(base + so);
        o_ptrs[i] = reinterpret_cast<uint16_t*>(base + oo);
        ops.push_back({dl.codes->ptr(), co, cb});
        ops.push_back({dl.scale->ptr(), so, sb});
        ops.push_back({dl.offset->ptr(), oo, sb});
      }
      const size_t nb = size_t(4) * d.hidden * 4, no = bump(nb);
      ops.push_back({L.norms->ptr(), no, nb});
      const auto r0 = std::chrono::steady_clock::now();
      ck.repack_layer_tp_into(l, r, 2, c_ptrs, s_ptrs, o_ptrs, reinterpret_cast<float*>(base + no));
      repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
      dma[r]->submit(slot, std::move(ops));
    }
  }
  {
    const auto d0 = std::chrono::steady_clock::now();
    if (tail_fut.valid())
      tail_fut.get();
    else
      set.read_mapped(tail_r, loader::LayerReadAhead::kReaders);
    tail_disk_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
  }

  // lm_head: stripe each vocab half directly into its card's pinned staging slots.
  {
    const common::Fq4Packed hp = ck.lm_head_packed();
    const uint32_t R = hp.K / 8, G = hp.K / 256, vh = hp.N / 2;
    const size_t row_bytes = size_t(vh) * 4, sb = size_t(G) * vh * 2;
    const uint32_t max_rows = std::max(32u, uint32_t(kSlotBytes / row_bytes) & ~31u);
    for (uint32_t r0 = 0; r0 < R; r0 += max_rows) {
      const uint32_t r1 = std::min(R, r0 + max_rows);
      const size_t cb = size_t(r1 - r0) * row_bytes;
      for (uint32_t r = 0; r < 2; ++r) {
        const unsigned slot = dma[r]->acquire();
        uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
        const auto tr0 = std::chrono::steady_clock::now();
        loader::muse_repack_slice_into(hp, r * vh, vh, vh, 0, r0, r1, 0, 0, reinterpret_cast<uint32_t*>(base), nullptr,
                                       nullptr);
        repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
        dma[r]->submit(slot, {{static_cast<uint8_t*>(cards_[r]->head_.codes->ptr()) + size_t(r0) * row_bytes, 0, cb}});
      }
    }
    const size_t oo = (sb + 63) & ~size_t(63);
    for (uint32_t r = 0; r < 2; ++r) {
      const unsigned slot = dma[r]->acquire();
      uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
      const auto tr0 = std::chrono::steady_clock::now();
      loader::muse_repack_slice_into(hp, r * vh, vh, vh, 0, 0, 0, 0, G, nullptr, reinterpret_cast<uint16_t*>(base),
                                     reinterpret_cast<uint16_t*>(base + oo));
      repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
      dma[r]->submit(slot, {{cards_[r]->head_.scale->ptr(), 0, sb}, {cards_[r]->head_.offset->ptr(), oo, sb}});
    }
  }

  // Replicated embed_tokens + final_norm streamed to both cards from one mmap read.
  {
    const loader::MuseEmbedSrc e = ck.embed();
    const size_t ecb = size_t(d.vocab) * d.hidden / 2, esb = size_t(d.vocab) * (d.hidden / 256) * 2;
    for (size_t off = 0; off < ecb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, ecb - off);
      for (uint32_t r = 0; r < 2; ++r) {
        const unsigned slot = dma[r]->acquire();
        par_memcpy(dma[r]->bufs[slot].ptr(), e.codes + off, n);
        dma[r]->submit(slot, {{static_cast<uint8_t*>(cards_[r]->emb_codes_->ptr()) + off, 0, n}});
      }
    }
    const std::vector<float> fn = ck.final_norm();
    const size_t fnb = fn.size() * 4;
    const size_t o1 = (esb + 63) & ~size_t(63), o2 = (o1 + esb + 63) & ~size_t(63);
    for (uint32_t r = 0; r < 2; ++r) {
      const unsigned slot = dma[r]->acquire();
      uint8_t* base = dma[r]->bufs[slot].as<uint8_t>();
      std::memcpy(base, e.scale, esb);
      std::memcpy(base + o1, e.offset, esb);
      std::memcpy(base + o2, fn.data(), fnb);
      dma[r]->submit(slot, {{cards_[r]->emb_scale_->ptr(), 0, esb},
                            {cards_[r]->emb_offset_->ptr(), o1, esb},
                            {cards_[r]->final_norm_->ptr(), o2, fnb}});
    }
  }
  set.release_mapped(tail_r);

  // Replicated RoPE table computed once on host and uploaded to both cards.
  {
    const std::vector<float> rope = loader::muse_rope_table(d, max_len);
    const size_t rb = rope.size() * 4;
    for (size_t off = 0; off < rb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, rb - off);
      for (uint32_t r = 0; r < 2; ++r) {
        const unsigned slot = dma[r]->acquire();
        std::memcpy(dma[r]->bufs[slot].ptr(), reinterpret_cast<const uint8_t*>(rope.data()) + off, n);
        dma[r]->submit(slot, {{static_cast<uint8_t*>(cards_[r]->rope_->ptr()) + off, 0, n}});
      }
    }
  }

  std::string left;
  if (ck.unconsumed(&left) != 0) throw std::runtime_error("load_muse15: tensors nothing read: " + left);
  const size_t want_w = loader::muse_weight_tp_bytes(d, 2) - size_t(d.layers) * loader::muse_norm_bytes(d) -
                        loader::muse_embed_bytes(d) - loader::muse_final_norm_bytes(d);
  for (uint32_t r = 0; r < 2; ++r) {
    if (cards_[r]->weight_bytes_ != want_w)
      throw std::runtime_error("load_muse15 tp: card " + std::to_string(r) + " weight_bytes " +
                               std::to_string(cards_[r]->weight_bytes_) + " != expected " + std::to_string(want_w));
  }

  const auto rec0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < 2; ++r)
    cards_[r]->finish_tp_init(cards_[1 - r]->tp_landing_->ptr());
  const double rec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - rec0).count();
  const auto fin0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < 2; ++r) dma[r]->finish();
  const double fin_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fin0).count();

  lost_.assign(slots(), false);
  load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
  {
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "%s  tail disk   lm_head + embed %.2f s waited\n"
                  "  repack      %.2f s (TP=2 direct into dual pinned host staging)\n"
                  "  upload DMA  card0 %.2f s / card1 %.2f s busy, %.2f s tail drain; record %.2f s\n"
                  "  W cross-check %.3f GB/card read/token (%.3f GB/card total text weights); vision skipped %zu tensors\n",
                  ahead.line().c_str(), tail_disk_s, repack_s, dma[0]->busy, dma[1]->busy, fin_s, rec_s,
                  double(cards_[0]->weight_bytes_) / 1e9, double(loader::muse_weight_tp_bytes(d, 2)) / 1e9,
                  vision_skipped_);
    load_profile_ = buf;
  }
}

MuseTpEngine::~MuseTpEngine() {
  try {
    draft_end();
  } catch (...) {
  }
  for (auto& e : cards_)
    if (e) e->q_.synchronize();
  for (auto& l : compute_)
    if (l) l->host_synchronize();
  for (auto& l : copy_)
    if (l) l->host_synchronize();
  for (auto& l : kv_copy_)
    if (l) l->host_synchronize();
  for (auto& l : state_copy_)
    if (l) l->host_synchronize();
}

void MuseTpEngine::call_failed() {
  broken_ = true;
  if (call_slots_.empty()) lost_[active_slot()] = true;
  for (uint32_t s : call_slots_) lost_[s] = true;
  call_slots_.clear();
}

void MuseTpEngine::fail(const std::string& what) {
  call_failed();
  throw std::runtime_error("muse tp: " + what + ". The call's requests have no valid state; reset or restore each.");
}

void MuseTpEngine::need_state(uint32_t slot) const {
  if (lost_.at(slot))
    throw std::runtime_error("muse tp: the request's state is not valid (an all-reduce failed or its prompt pass was "
                             "stopped); reset or restore it first");
}

void MuseTpEngine::need_pages(uint32_t slot, uint32_t upto, uint32_t from, const char* what) {
  cards_[0]->need_pages(slot, upto, from, what);   // throws with nothing taken; the other card's pool takes the same
  cards_[1]->need_pages(slot, upto, from, what);
}

bool MuseTpEngine::take_pages(uint32_t slot, uint32_t upto) {
  if (!cards_[0]->take_pages(slot, upto)) return false;
  if (!cards_[1]->take_pages(slot, upto)) throw std::logic_error("muse tp: the two cards' KV pools differ");
  return true;
}

bool MuseTpEngine::borrow_pages() {
  if (!cards_[0]->borrow_pages()) return false;
  if (!cards_[1]->borrow_pages()) throw std::logic_error("muse tp: the two cards' KV pools differ");
  return true;
}

bool MuseTpEngine::give_back_pages() {
  if (!cards_[0]->give_back_pages()) return false;
  if (!cards_[1]->give_back_pages()) throw std::logic_error("muse tp: the two cards' KV pools differ");
  return true;
}

bool MuseTpEngine::share_page(uint32_t slot, uint32_t index, uint32_t from) {
  if (!cards_[0]->share_page(slot, index, from)) return false;
  if (!cards_[1]->share_page(slot, index, from)) throw std::logic_error("muse tp: the two cards' KV pools differ");
  return true;
}

void MuseTpEngine::restart_crossings() {
  for (uint32_t r = 0; r < 2; ++r) {
    for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), kv_copy_[r].get()})
      if (l && !l->host_synchronize(prefill_timeout_ns_))
        throw std::runtime_error("muse tp: card " + std::to_string(r) + "'s failed prompt pass is still running");
    if (pending_[r]) {   // a step's waits for the other card are bounded
      if (!cards_[r]->fence_.wait_for(timeout_ns_))
        throw std::runtime_error("muse tp: card " + std::to_string(r) + "'s failed step is still running");
      pending_[r] = false;
    }
  }
  for (auto& e : cards_) e->reset_tp_crossings();
  broken_ = false;
}

void MuseTpEngine::check_crossings(const char* what) {
  for (uint32_t r = 0; r < 2; ++r) {
    const auto* w = cards_[r]->tp_state_host_->as<uint32_t>();
    if (w[tp::kStatus] == tp::kOk) continue;
    fail(std::string(what) + ": card " + std::to_string(r) + "'s all-reduce " +
         (w[tp::kStatus] == tp::kTimeout ? "waited out its bound" : "read a chunk without its data") + " (chunk " +
         std::to_string(w[tp::kChunk]) + ", " + std::to_string(w[tp::kFailed]) + " chunks failed)");
  }
}

void MuseTpEngine::run_lists(std::array<l0::CmdList*, 2> lists, const char* what) {
  run_lists({std::vector{lists[0]->handle()}, std::vector{lists[1]->handle()}}, what);
}

void MuseTpEngine::run_step(std::array<l0::CmdList*, 2> lists, uint32_t M, const char* what) {
  std::array<std::vector<ze_command_list_handle_t>, 2> h;
  for (uint32_t r = 0; r < 2; ++r) h[r] = cards_[r]->step_lists(*lists[r], M);
  run_lists(std::move(h), what, has_drafter() ? M : 0);
}

void MuseTpEngine::commit_drafter(const std::vector<CommitRun>& runs) {
  if (broken_) restart_crossings();
  const int drop = std::exchange(drop_, -1);
  for (uint32_t r = 0; r < 2; ++r) {
    if (int(r) == drop)   // no crossing and no wait: nothing else notices the card that did not run
      fail("dflash commit: card " + std::to_string(drop) + "'s list was not submitted (drop_next)");
    try {
      cards_[r]->store_kept(runs);
    } catch (...) {
      call_failed();
      throw;
    }
  }
}

void MuseTpEngine::run_lists(std::array<std::vector<ze_command_list_handle_t>, 2> lists, const char* what,
                             uint32_t tap_rows) {
  if (held_.on_cards()) draft_end();
  // A call that failed left the crossings out of step: they start from zero once its lists have ended. The requests
  // that were not in it kept their state and go on here.
  if (broken_) restart_crossings();
  const int drop = std::exchange(drop_, -1);
  const int refuse = std::exchange(refuse_, -1);
  auto submit = [&](uint32_t r) {
    if (int(r) == drop) return;
    if (int(r) == refuse)
      throw std::runtime_error("muse tp: card " + std::to_string(r) + "'s list refused (refuse_next)");
    cards_[r]->q_.execute(uint32_t(lists[r].size()), lists[r].data(), &cards_[r]->fence_);
    pending_[r] = true;
    if (tap_rows > 0) cards_[r]->drafter_->project_step(tap_rows);
  };
  side_.start([&] { submit(1); });
  std::exception_ptr err;
  try {
    submit(0);
  } catch (...) {
    err = std::current_exception();
  }
  try {
    side_.join();
  } catch (...) {
    if (!err) err = std::current_exception();
  }
  if (err) {   // one card's list without the other's: the crossings are out of step
    call_failed();
    std::rethrow_exception(err);
  }
  std::exception_ptr held;   // thrown once this call has ended
  if (held_.at == HeldDraft::At::Asked && !held_most_.empty()) {
    try {
      if (drop < 0) submit_behind();
      else held_.at = HeldDraft::At::None;
    } catch (...) {
      held = std::current_exception();
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    if (!pending_[r]) continue;
    bool ended = false;
    try {
      ended = cards_[r]->fence_.wait_for(timeout_ns_);
    } catch (...) {   // the wait itself failed: the list's end is unknown, as after a wait that ran out
      call_failed();
      throw;
    }
    if (!ended)
      fail(std::string(what) + " on card " + std::to_string(r) + " did not finish within " +
           std::to_string(timeout_ns_ / 1000000ull) + " ms");
    pending_[r] = false;
  }
  check_crossings(what);
  call_slots_.clear();
  if (held) std::rethrow_exception(held);
}

// --- the next round's draft behind the running row step (runtime/held_draft.h) --------------------------------------
bool MuseTpEngine::draft_behind(const std::vector<DraftRun>& runs) {
  draft_end();
  std::vector<uint32_t> ks;
  for (const DraftRun& r : runs) ks.push_back(r.k);
  if (draft_pass_rows(ks) == 0) return false;
  held_ = {.at = HeldDraft::At::Asked};
  held_runs_ = runs;
  held_most_.clear();
  return true;
}

void MuseTpEngine::submit_behind() {
  held_.at = HeldDraft::At::None;
  held_kept_.clear();
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_});
  const std::vector<MuseDFlash::SlotDraft> drafts = lead().slot_drafts(held_runs_);
  std::array<std::vector<ze_command_list_handle_t>, 2> h;
  for (uint32_t r = 0; r < 2; ++r) {
    h[r] = cards_[r]->behind_lists(held_most_, drafts, held_trees_);
    h[r].insert(h[r].begin(), gate_->list(r));
    if (!cards_[r]->held_fence_) cards_[r]->held_fence_.emplace(cards_[r]->q_);
  }
  gate_->shut();
  const auto submit = [&](uint32_t r) {
    cards_[r]->q_.execute(uint32_t(h[r].size()), h[r].data(), &*cards_[r]->held_fence_);
  };
  submit(0);
  try {
    submit(1);
  } catch (...) {   // card 0's half alone: released with nothing in it, its waits for the other card are bounded
    cards_[0]->behind_fill(held_most_, {}, drafts, true);
    gate_->open();
    cards_[0]->held_fence_->wait_for(timeout_ns_);
    call_failed();
    throw;
  }
  held_.at = HeldDraft::At::Shut;
}

void MuseTpEngine::release_draft(const std::vector<DraftRun>& runs, bool empty) {
  if (!draft_shut()) throw std::logic_error("muse tp: no draft waits behind the row step");
  if (const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
        const std::vector<MuseDFlash::SlotDraft> drafts = lead().slot_drafts(none ? held_runs_ : runs);
        for (auto& e : cards_) e->behind_fill(held_most_, held_kept_, drafts, none);
      })) {
    draft_end();
    std::rethrow_exception(err);
  }
}

void MuseTpEngine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(held_runs_, true);
  if (held_.at == HeldDraft::At::Asked) {
    held_.at = HeldDraft::At::None;
    return;
  }
  call_slots_.clear();   // a failure of it takes these requests' state
  for (const DraftRun& r : held_runs_) call_slots_.push_back(r.slot);
  for (uint32_t r = 0; r < 2; ++r)
    if (!cards_[r]->held_fence_->wait_for(timeout_ns_))
      fail("the draft behind a row step on card " + std::to_string(r) + " did not finish within " +
           std::to_string(timeout_ns_ / 1000000ull) + " ms");
  held_.at = HeldDraft::At::None;
  if (!held_.empty) check_crossings("a dflash draft pass");
  call_slots_.clear();
}

void MuseTpEngine::recommit(uint32_t slot, uint32_t fewer) {
  draft_end();
  for (auto& e : cards_) e->slots_.at(slot).pos -= fewer;
}

void MuseTpEngine::select_slot(uint32_t slot) {
  for (auto& e : cards_) e->select_slot(slot);
}

void MuseTpEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  for (auto& e : cards_) e->set_media(m);
}

void MuseTpEngine::set_deterministic(bool on) {
  for (auto& e : cards_) e->set_deterministic(on);
}

void MuseTpEngine::reset() {
  draft_end();
  // After a failed call its lists end before any buffer is written, and the crossings start from zero on both cards.
  if (broken_) {
    restart_crossings();
  } else if (slots() == 1) {
    for (auto& e : cards_) e->reset_tp_crossings();
  }
  for (auto& e : cards_) e->reset();
  lost_[active_slot()] = false;
  call_slots_.clear();
}

uint32_t MuseTpEngine::step(uint32_t id, uint32_t pos) {
  need_state(active_slot());
  if (pos >= max_len()) throw std::out_of_range("muse tp: position " + std::to_string(pos) + " past max_len");
  need_pages(active_slot(), pos + 1, pos, "step");
  Control c{};
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = id;
  if (slots() > 1) {
    c.deep_cur[0] = pos;
    c.deep_cur[16] = active_slot();
    c.deep_cur[32] = lead().kv_stride();
  }
  for (auto& e : cards_) {
    std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, pos + 1);   // before the list: it may fail part way
  }
  run_step({cards_[0]->tap_list_ ? cards_[0]->tap_list_.get() : &cards_[0]->list_,
            cards_[1]->tap_list_ ? cards_[1]->tap_list_.get() : &cards_[1]->list_},
           1, "a decode step");
  const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
  const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
  const uint32_t winner =
      merge_argmax_pair(out0->out_token[0], out0->out_value[0], out1->out_token[0], out1->out_value[0]);
  if (has_drafter()) commit_drafter({{active_slot(), 1, 0}});   // at the position the step had
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r]->cur().head_id = winner;
    cards_[r]->cur().pos = pos + 1;
    cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, pos + 1);
  }
  return winner;
}

std::vector<uint32_t> MuseTpEngine::generate(uint32_t n, double* seconds) {
  need_state(active_slot());
  uint32_t pos = position();
  if (pos + n > max_len()) throw std::out_of_range("muse tp: generating past max_len");
  need_pages(active_slot(), pos + n, pos, "generate");
  uint32_t cur_tok = head_id();
  std::vector<uint32_t> out;
  out.reserve(n);
  for (auto& e : cards_) e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, pos + n);
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    Control c{};
    c.pos = pos;
    c.n_active = 1;
    c.cur_token[0] = cur_tok;
    if (slots() > 1) {
      c.deep_cur[0] = pos;
      c.deep_cur[16] = active_slot();
      c.deep_cur[32] = lead().kv_stride();
    }
    for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    run_lists({&cards_[0]->list_, &cards_[1]->list_}, "a generate step");
    const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
    const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
    cur_tok = merge_argmax_pair(out0->out_token[0], out0->out_value[0], out1->out_token[0], out1->out_value[0]);
    out.push_back(cur_tok);
    ++pos;
  }
  for (auto& e : cards_) {
    e->cur().pos = pos;
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, pos);
    if (!out.empty()) e->cur().head_id = out.back();
  }
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

void MuseTpEngine::profile_step(std::map<std::string, double>& profile) {
  need_state(active_slot());
  need_pages(active_slot(), position() + 1, position(), "profile_step");
  Control c{};
  c.pos = position();
  c.n_active = 1;
  c.cur_token[0] = head_id();
  if (slots() > 1) {
    c.deep_cur[0] = c.pos;
    c.deep_cur[16] = active_slot();
    c.deep_cur[32] = lead().kv_stride();
  }
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  l0::CmdList L0 = l0::CmdList::regular(cards_[0]->ctx_);
  l0::CmdList L1 = l0::CmdList::regular(cards_[1]->ctx_);
  MuseEngine::Prof prof0(cards_[0]->ctx_);
  cards_[0]->record(L0, &prof0);
  cards_[1]->record(L1, nullptr);
  run_lists({&L0, &L1}, "a profiled decode step");
  for (size_t i = 0; i < prof0.ev.size(); ++i) profile[prof0.fam[i]] += prof0.ev[i].duration_us();
}

void MuseTpEngine::read_verify_logits_merged(uint32_t rows, std::vector<float>& dst) {
  const uint32_t V = desc().vocab, vh = V / 2;
  dst.resize(size_t(rows) * V);
  std::vector<float> h0(size_t(rows) * vh), h1(size_t(rows) * vh);
  cards_[0]->imm_.copy(h0.data(), cards_[0]->verify_bufs_->logits->ptr(), h0.size() * sizeof(float));
  cards_[1]->imm_.copy(h1.data(), cards_[1]->verify_bufs_->logits->ptr(), h1.size() * sizeof(float));
  for (uint32_t r = 0; r < rows; ++r) {
    std::memcpy(dst.data() + size_t(r) * V, h0.data() + size_t(r) * vh, size_t(vh) * sizeof(float));
    std::memcpy(dst.data() + size_t(r) * V + vh, h1.data() + size_t(r) * vh, size_t(vh) * sizeof(float));
  }
}

void MuseTpEngine::rows_top(bool on) {
  for (auto& e : cards_) e->rows_top(on);
}

void MuseTpEngine::read_rows(uint32_t r0, uint32_t n, float* dst) {
  const uint32_t V = desc().vocab, vh = V / 2;
  std::vector<float> half(size_t(n) * vh);
  for (uint32_t r = 0; r < 2; ++r) {
    const float* from = cards_[r]->rows_logits() + size_t(r0) * vh;
    if (draft_shut()) gate_->read(r, half.data(), from, half.size() * sizeof(float));
    else cards_[r]->imm_.copy(half.data(), from, half.size() * sizeof(float));
    for (uint32_t i = 0; i < n; ++i)
      std::memcpy(dst + size_t(i) * V + r * vh, half.data() + size_t(i) * vh, size_t(vh) * sizeof(float));
  }
}

bool MuseTpEngine::read_top_rows(uint32_t r0, uint32_t n, uint32_t* ids, float* logits) {
  std::array<const StepTopLogits*, 2> top;
  for (uint32_t r = 0; r < 2; ++r) {
    top[r] = cards_[r]->last_rows_ > 1 ? &cards_[r]->top_rows_ : &cards_[r]->top_one_;
    if (!top[r]->has(r0 + n)) return false;
  }
  for (uint32_t r = 0; r < 2; ++r)
    top[r]->take(*cards_[r]->top_, r0, n, r * (desc().vocab / 2), ids + r * kTopLogits, logits + r * kTopLogits,
                 2 * kTopLogits);
  return true;
}

void MuseTpEngine::verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  verify_spec(ids, logits_out);
  commit_spec(uint32_t(ids.size()));
}

void MuseTpEngine::verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  need_state(active_slot());
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse tp: verify expects 1..16 ids");
  if (position() + n > max_len()) throw std::out_of_range("muse tp: verify past max_len");
  need_pages(active_slot(), position() + n, position(), "verify");
  for (auto& e : cards_) {
    e->cur().spec_verified_n = n;
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, position() + n);   // before the list: it may fail part way
  }
  if (n == 1) {
    Control c{};
    c.pos = position();
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (slots() > 1) {
      c.deep_cur[0] = position();
      c.deep_cur[16] = active_slot();
      c.deep_cur[32] = lead().kv_stride();
    }
    for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    run_step({cards_[0]->tap_list_ ? cards_[0]->tap_list_.get() : &cards_[0]->list_,
              cards_[1]->tap_list_ ? cards_[1]->tap_list_.get() : &cards_[1]->list_},
             1, "a verify step");
    logits_out.resize(desc().vocab);
    read_logits(logits_out);
    for (auto& e : cards_) e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, position() + 1);
    return;
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  const bool shared = lead().shares_blocks(M, position(), position() + n - 1);
  std::array<l0::CmdList*, 2> lists{&cards_[0]->ensure_verify_list(M, shared),
                                    &cards_[1]->ensure_verify_list(M, shared)};
  Control c{};
  c.pos = position();
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (slots() > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = position() + i;
      c.deep_cur[16 + i] = active_slot();
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = position();
      c.deep_cur[16 + i] = active_slot();
    }
    c.deep_cur[32] = lead().kv_stride();
  }
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  run_step(lists, M, "a verify step");
  read_verify_logits_merged(n, logits_out);
  for (auto& e : cards_) e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, position() + n);
}

std::vector<uint32_t> MuseTpEngine::verify_spec_greedy(const std::vector<uint32_t>& ids) {
  need_state(active_slot());
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse tp: verify expects 1..16 ids");
  if (position() + n > max_len()) throw std::out_of_range("muse tp: verify past max_len");
  need_pages(active_slot(), position() + n, position(), "verify");
  for (auto& e : cards_) {
    e->cur().spec_verified_n = n;
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, position() + n);   // before the list: it may fail part way
  }
  if (n == 1) {
    Control c{};
    c.pos = position();
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (slots() > 1) {
      c.deep_cur[0] = position();
      c.deep_cur[16] = active_slot();
      c.deep_cur[32] = lead().kv_stride();
    }
    for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
    run_step({cards_[0]->tap_list_ ? cards_[0]->tap_list_.get() : &cards_[0]->list_,
              cards_[1]->tap_list_ ? cards_[1]->tap_list_.get() : &cards_[1]->list_},
             1, "a verify step");
    const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
    const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
    for (uint32_t r = 0; r < 2; ++r)
      cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, position() + 1);
    return {merge_argmax_pair(out0->out_token[0], out0->out_value[0], out1->out_token[0], out1->out_value[0])};
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  const bool shared = lead().shares_blocks(M, position(), position() + n - 1);
  std::array<l0::CmdList*, 2> lists{&cards_[0]->ensure_verify_list(M, shared),
                                    &cards_[1]->ensure_verify_list(M, shared)};
  Control c{};
  c.pos = position();
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (slots() > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = position() + i;
      c.deep_cur[16 + i] = active_slot();
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = position();
      c.deep_cur[16 + i] = active_slot();
    }
    c.deep_cur[32] = lead().kv_stride();
  }
  for (auto& e : cards_) std::memcpy(e->ctrl_in_host_->ptr(), &c, sizeof(Control));
  run_step(lists, M, "a verify step");
  const auto* out0 = cards_[0]->ctrl_out_host_->as<Control>();
  const auto* out1 = cards_[1]->ctrl_out_host_->as<Control>();
  for (uint32_t r = 0; r < 2; ++r)
    cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, position() + n);
  const uint32_t* ids0 = M > 8 ? out0->wide_out : out0->out_token;
  const uint32_t* vals0 = M > 8 ? out0->deep_out : out0->out_value;
  const uint32_t* ids1 = M > 8 ? out1->wide_out : out1->out_token;
  const uint32_t* vals1 = M > 8 ? out1->deep_out : out1->out_value;
  std::vector<uint32_t> merged(n);
  for (uint32_t i = 0; i < n; ++i) merged[i] = merge_argmax_pair(ids0[i], vals0[i], ids1[i], vals1[i]);
  return merged;
}

void MuseTpEngine::commit_spec(uint32_t keep_n) {
  if (keep_n == 0 || keep_n > lead().cur().spec_verified_n)
    throw std::invalid_argument("muse tp: commit_spec keep_n out of range");
  draft_end();
  const uint32_t pos = position();
  if (has_drafter()) commit_drafter({{active_slot(), keep_n, 0}});
  for (auto& e : cards_) {
    e->cur().pos = pos + keep_n;
    e->cur().spec_verified_n = 0;
  }
}

std::vector<uint32_t> MuseTpEngine::verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out) {
  if (held_.on_cards()) draft_end();
  for (const RowRun& r : runs) need_state(r.slot);
  const MuseEngine::RowsCall call = lead().rows_call(runs);
  // before any request's rows are counted: a failed call that still runs refuses this one whole, with no request named
  if (broken_) restart_crossings();
  for (const RowRun& r : runs)
    need_pages(r.slot, position_of(r.slot) + uint32_t(r.ids.size()), position_of(r.slot), "verify_rows");
  for (auto& e : cards_) e->note_rows(runs);
  std::array<l0::CmdList*, 2> lists{&cards_[0]->ensure_verify_list(call.M, call.shared, call.tree),
                                    &cards_[1]->ensure_verify_list(call.M, call.shared, call.tree)};
  for (auto& e : cards_) {
    std::memcpy(e->ctrl_in_host_->ptr(), call.ctrl.data(), call.bytes());
    e->stage_tree(call);
  }
  call_slots_.clear();   // a failure of this step takes these requests' state, no other's
  for (const RowRun& r : runs) call_slots_.push_back(r.slot);
  if (held_.at == HeldDraft::At::Asked) {
    held_most_ = lead().most_rows(runs, held_runs_);
    held_trees_ = MuseEngine::has_trees(runs);
  }
  run_step(lists, call.M, "a batched verify step");
  if (logits_out) read_verify_logits_merged(call.total, *logits_out);
  std::vector<uint32_t> merged(call.total);
  for (uint32_t i = 0; i < call.total; ++i) {
    const auto a = call.out(cards_[0]->ctrl_out_host_->as<Control>(), i);
    const auto b = call.out(cards_[1]->ctrl_out_host_->as<Control>(), i);
    merged[i] = merge_argmax_pair(a.id, a.value, b.id, b.value);
  }
  return merged;
}

void MuseTpEngine::commit_rows(const std::vector<CommitRun>& runs) {
  lead().check_commit(runs);
  if (draft_shut()) {
    const std::vector<MuseDFlash::SlotRows> kept = lead().kept_rows(runs);   // the draft that waits stores them first
    cards_[1]->kept_rows(runs);
    held_kept_.insert(held_kept_.end(), kept.begin(), kept.end());
  } else if (has_drafter() && !runs.empty()) {
    draft_end();
    if (broken_) restart_crossings();
    call_slots_.clear();   // a failure of this commit takes these requests' state
    for (const CommitRun& r : runs) call_slots_.push_back(r.slot);
    commit_drafter(runs);
    call_slots_.clear();
  }
  for (const CommitRun& r : runs) {
    for (auto& e : cards_) {
      e->slots_[r.slot].pos += r.keep_n;
      e->slots_[r.slot].spec_verified_n = 0;
    }
  }
}

void MuseTpEngine::attach_drafter(const std::string& draft_snapshot) {
  // Attach TP-sharded 5-layer DFlash 2 drafters on both cards in parallel, then wire peer mailbox pointers.
  std::exception_ptr e1;
  side_.start([&] {
    try {
      cards_[1]->attach_drafter(draft_snapshot);
    } catch (...) {
      e1 = std::current_exception();
    }
  });
  try {
    cards_[0]->attach_drafter(draft_snapshot);
  } catch (...) {
    side_.join();
    throw;
  }
  side_.join();
  if (e1) std::rethrow_exception(e1);
  cards_[0]->drafter_->finish_tp_init(cards_[1]->drafter_->tp_landing_ptr(), nullptr);
  cards_[1]->drafter_->finish_tp_init(cards_[0]->drafter_->tp_landing_ptr(), cards_[0]->drafter_->topk_box_ptr());
}

const dflash::DFlashDraftOut& MuseTpEngine::propose(uint32_t anchor, uint32_t k, float temperature, uint64_t seed) {
  if (!has_drafter()) throw std::runtime_error("muse tp: propose called without attached drafter");
  draft_end();
  need_state(active_slot());
  const uint32_t pos = position();
  std::array<l0::CmdList*, 2> lists{&cards_[0]->drafter_->prepare_draft(anchor, pos, k, temperature, seed),
                                    &cards_[1]->drafter_->prepare_draft(anchor, pos, k, temperature, seed)};
  run_lists(lists, "a dflash draft pass");
  return cards_[0]->drafter_->draft_out();
}

void MuseTpEngine::draft_rows(const std::vector<DraftRun>& runs) {
  draft_end();
  for (const DraftRun& r : runs) need_state(r.slot);
  if (broken_) restart_crossings();
  const std::vector<MuseDFlash::SlotDraft> drafts = lead().slot_drafts(runs);
  std::array<l0::CmdList*, 2> lists{&cards_[0]->drafter_->prepare_draft_rows(drafts),
                                    &cards_[1]->drafter_->prepare_draft_rows(drafts)};
  call_slots_.clear();   // a failure of this pass takes these requests' state
  for (const DraftRun& r : runs) call_slots_.push_back(r.slot);
  run_lists(lists, "a dflash draft pass");
}

void MuseTpEngine::project_prefill_both(std::span<const PassRun> runs, uint32_t lane) {
  const auto project = [&](uint32_t card) {
    MuseDFlash& d = *cards_[card]->drafter_;
    for (const PassRun& r : runs) {
      if (r.tap_rows == 0) continue;
      d.select_slot(r.slot);
      d.project_prefill(r.pos + r.tap_row0, r.tap_rows, lane, r.tap_at, r.snap);
    }
    d.select_slot(active_slot());
  };
  std::exception_ptr e1;
  side_.start([&] {
    try {
      project(1);
    } catch (...) {
      e1 = std::current_exception();
    }
  });
  try {
    project(0);
  } catch (...) {
    side_.join();
    throw;
  }
  side_.join();
  if (e1) std::rethrow_exception(e1);
}

void MuseTpEngine::invoke_mid_hook(uint32_t hook_pos, const PromptWalk* over) {
  in_mid_hook_ = true;
  mid_hook_pos_ = hook_pos;
  try {
    if (over) over->at(hook_pos);
    else block_hook_(hook_pos, hook_pos % kBlock == 0);
  } catch (...) {
    in_mid_hook_ = false;
    throw;
  }
  in_mid_hook_ = false;
}

uint32_t MuseTpEngine::prefill(const std::vector<uint32_t>& ids, double* seconds,
                               std::map<std::string, double>* profile, uint32_t chunk_rows, bool one_walk,
                               uint32_t reach, uint32_t snap, const PromptWalk* over) {
  need_state(active_slot());
  const uint32_t P = uint32_t(ids.size());
  const uint32_t start = position();
  const uint32_t end = start + P;
  if (P == 0 || end > max_len()) throw std::out_of_range("muse tp: a prompt of " + std::to_string(P) + " ids");
  need_pages(active_slot(), end, start, "prefill");
  // a call read on over its snapshot points: `reach` is the first the drafter goes on from, inside the call or at its end
  if (!over) reach = snap ? snap : std::max(end, reach);
  empty_ring(active_slot(), start, reach);
  const bool hooked = over ? bool(over->at) : bool(block_hook_);
  const bool grid_on = restore_grid_on() && (!over || over->to_end);
  std::vector<ChunkPlan> chunks;
  // A call of 1,024 to 4,096 ids is split in two so two chunks in flight hide the crossings; longer ones give two
  // chunks at 4096 rows anyway (prefill_chunk_limit).
  if (over && over->rows != 0) chunk_rows = over->rows / 2;   // two chunks in flight
  for_prefill_chunks(start, P, chunk_rows, hooked, grid_on, deterministic(), 2,
                     [&](uint32_t off, uint32_t c0, uint32_t C) {
                       const TapRows tap =
                           has_drafter() ? prefill_tap_rows(c0, C, reach, hooked && !over) : TapRows{};
                       const uint32_t c_end = c0 + C;
                       const bool hook =
                           hooked && c_end < end && runtime::prefill_hook_point(c_end, end, kBlock, grid_on);
                       chunks.push_back({off, C, {{active_slot(), c0, C, 0, one_walk, tap.row0, tap.rows, 0, snap}}, hook});
                     });
  if (const uint32_t run = run_pass(ids, chunks, end, seconds, profile, over); run < chunks.size()) {   // stopped
    const PassRun& last = chunks[run - 1].runs.back();
    for (auto& e : cards_) e->cur().pos = last.pos + last.rows;
    return 0;
  }
  const uint32_t winner = take_head(end);
  if (block_hook_) block_hook_(end, end % kBlock == 0);
  return winner;
}

void MuseTpEngine::empty_ring(uint32_t slot, uint32_t base, uint32_t to) {
  if (!has_drafter() || !leaves_rows_out(base, to)) return;
  draft_end();
  for (auto& e : cards_) e->drafter_->empty_ring(slot);
}

void MuseTpEngine::prefill_runs(std::span<const PromptRun> runs) {
  pass_heads_.clear();
  std::vector<CallRun> in;
  for (const PromptRun& r : runs) in.push_back({r.slot, position_of(r.slot), uint32_t(r.ids.size()), r.snap});
  if (const std::string why = call_error(in, call_rules(slots(), kPfC), max_len()); !why.empty())
    throw std::invalid_argument("muse tp: a prompt call: " + why);
  for (const PromptRun& r : runs) cards_[0]->set_snap(r);
  if (runs.size() == 1) {
    const PromptRun& r = runs[0];
    select_slot(r.slot);
    const bool one_walk = lead().walks_whole(r.slot, position(), uint32_t(r.ids.size()), r.cut_end);
    const uint32_t end = position() + uint32_t(r.ids.size());
    const uint32_t id = prefill({r.ids.begin(), r.ids.end()}, nullptr, nullptr, 0, one_walk, r.reach, r.snap, r.walk);
    if (r.head && position() == end) pass_heads_.push_back({r.slot, 0, 0, position(), id});
    return;
  }
  uint32_t total = 0;
  for (const PromptRun& r : runs) total += uint32_t(r.ids.size());
  // Two chunks in flight as a lone prompt's call: a run that crosses from the first to the second is cut a multiple of
  // 64 rows behind its start, and not at all where its rows round by their number (split_rows).
  const uint32_t half = shared_half(total);
  std::vector<uint32_t> ids;
  std::vector<ChunkPlan> chunks(1);
  std::vector<PassHead> heads;
  uint32_t taps = 0;
  const auto add = [&](const PromptRun& r, uint32_t pos, uint32_t rows, bool one_walk, uint32_t reach) {
    ChunkPlan& c = chunks.back();
    const TapRows tap = has_drafter() ? prefill_tap_rows(pos, rows, reach, false) : TapRows{};
    c.runs.push_back({r.slot, pos, rows, c.C, one_walk, tap.row0, tap.rows, taps, r.snap});
    c.C += rows;
    taps += tap.rows;
  };
  for (const PromptRun& r : runs) {
    need_state(r.slot);
    const uint32_t pos = position_of(r.slot), n = uint32_t(r.ids.size()), end = pos + n;
    const bool one_walk = lead().walks_whole(r.slot, pos, n, r.cut_end);
    const uint32_t reach = r.drafts_from(end);
    uint32_t first = n;
    if (chunks.size() == 1 && chunks[0].C + n > half) {
      first = (half - chunks[0].C) / 64u * 64u;
      if (deterministic() || !lead().pf_w4a8() || one_walk) {
        if (first > 0) add(r, pos, first, one_walk, reach);
      } else {
        first = 0;
      }
      if (chunks[0].C > 0) {
        chunks.push_back({uint32_t(ids.size()) + first, 0, {}, false});
        taps = 0;
      }
      if (first < n) add(r, pos + first, n - first, one_walk, reach);
    } else {
      add(r, pos, n, one_walk, reach);
    }
    if (r.head) heads.push_back({r.slot, uint32_t(chunks.size() - 1), chunks.back().C - 1, end, std::nullopt});
    ids.insert(ids.end(), r.ids.begin(), r.ids.end());
  }
  for (const PromptRun& r : runs)
    need_pages(r.slot, position_of(r.slot) + uint32_t(r.ids.size()), position_of(r.slot), "prefill");
  for (const PromptRun& r : runs)
    empty_ring(r.slot, position_of(r.slot), r.drafts_from(position_of(r.slot) + uint32_t(r.ids.size())));
  run_pass(ids, chunks, 0, nullptr, nullptr);
  for (const ChunkPlan& c : chunks)
    for (const PassRun& r : c.runs)
      for (auto& e : cards_) e->slots_[r.slot].pos = r.pos + r.rows;
  pass_heads_ = std::move(heads);
}

uint32_t MuseTpEngine::prefill_head(uint32_t slot) {
  const auto h = std::ranges::find(pass_heads_, slot, &PassHead::slot);
  if (h == pass_heads_.end()) throw std::logic_error("muse tp: prefill_head without an ending run");
  select_slot(slot);
  if (h->id) return *h->id;
  for (uint32_t r = 0; r < 2; ++r) {
    auto* c = pf_ctrl_host_[r]->as<Control>();   // no list of the pass reads it any more
    c[0] = Control{};
    c[0].pos = h->end - 1;
    c[0].n_active = 1;
    cards_[r]->record_tp_prefill_head(*compute_[r], h->lane, h->row, c);
  }
  for (uint32_t r = 0; r < 2; ++r)
    if (!compute_[r]->host_synchronize(prefill_timeout_ns_)) {
      broken_ = true;
      fail("a prompt's head did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
    }
  return take_head(h->end);
}

// Both cards' halves of the head merged: the selected request's first id, its position `end`.
uint32_t MuseTpEngine::take_head(uint32_t end) {
  Control out[2]{};
  for (uint32_t r = 0; r < 2; ++r) cards_[r]->imm_.copy(&out[r], cards_[r]->ctrl_->ptr(), sizeof(Control));
  const uint32_t winner =
      merge_argmax_pair(out[0].out_token[0], out[0].out_value[0], out[1].out_token[0], out[1].out_value[0]);
  for (uint32_t r = 0; r < 2; ++r) {
    out[r].cur_token[0] = winner;
    out[r].out_token[0] = winner;
    out[r].pos = end;
    cards_[r]->imm_.copy(cards_[r]->ctrl_->ptr(), &out[r], sizeof(Control));
    cards_[r]->cur().head_id = winner;
    cards_[r]->cur().pos = end;
    cards_[r]->cur().kv_dirty_pos = std::max(cards_[r]->cur().kv_dirty_pos, end);
  }
  return winner;
}

// Runs `chunks`, `ids` their rows' in order, two in flight; `head_end` > 0: then the last row's head, the prompt end
// there. The caller has taken the requests' pages and moves their positions.
uint32_t MuseTpEngine::run_pass(std::span<const uint32_t> ids, const std::vector<ChunkPlan>& chunks, uint32_t head_end,
                                double* seconds, std::map<std::string, double>* profile, const PromptWalk* over) {
  draft_end();
  if (broken_) restart_crossings();   // another request's failed call: its lists end before this pass starts
  for (auto& e : cards_) e->ensure_tp_prefill_scratch();
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t n = uint32_t(chunks.size());

  // Stage all prompt ids, per-chunk Controls (+ final head Control), and any media rows into host USM once so
  // async 2-chunk-in-flight copies never race with host writes.
  const size_t ids_bytes = ids.size() * 4;
  std::vector<uint32_t> ctrl0(n + 1, 0);   // each chunk's first Control, then the head's
  for (uint32_t j = 0; j < n; ++j) ctrl0[j + 1] = ctrl0[j] + uint32_t(chunks[j].runs.size());
  const size_t ctrl_bytes = size_t(ctrl0[n] + 1) * sizeof(Control);
  for (uint32_t r = 0; r < 2; ++r) {
    if (!pf_ids_host_[r] || pf_ids_host_[r]->size() < ids_bytes)
      pf_ids_host_[r] = std::make_unique<l0::Mem>(cards_[r]->ctx_, l0::MemKind::Host, ids_bytes);
    std::memcpy(pf_ids_host_[r]->ptr(), ids.data(), ids_bytes);
    if (!pf_ctrl_host_[r] || pf_ctrl_host_[r]->size() < ctrl_bytes)
      pf_ctrl_host_[r] = std::make_unique<l0::Mem>(cards_[r]->ctx_, l0::MemKind::Host, ctrl_bytes);
    auto* cs = pf_ctrl_host_[r]->as<Control>();
    std::memset(cs, 0, ctrl_bytes);
    for (uint32_t j = 0; j < n; ++j)
      for (size_t i = 0; i < chunks[j].runs.size(); ++i) {
        cs[ctrl0[j] + i].pos = chunks[j].runs[i].pos;
        cs[ctrl0[j] + i].n_active = chunks[j].runs[i].rows;
      }
    cs[ctrl0[n]].pos = head_end - 1;
    cs[ctrl0[n]].n_active = 1;
  }

  // A chunk's image rows are staged in host memory when its first unit is recorded, in its lane's half of each card's
  // staging (stage_chunk below): the staging holds two chunks' rows, not the prompt's.
  std::vector<std::vector<MuseEngine::MediaSlice>> chunk_media(n);
  size_t media_lane_bytes = 0;
  const auto for_media = [&](uint32_t j, auto&& f) {
    for (const PassRun& r : chunks[j].runs)
      MuseEngine::for_media(lead().slots_[r.slot].media.get(), r, desc().hidden, f);
  };
  for (uint32_t j = 0; j < n; ++j) {
    size_t bytes_j = 0;
    for_media(j, [&](uint32_t row, const void*, size_t bytes) {
      chunk_media[j].push_back({row, bytes_j, bytes});
      bytes_j += bytes;
    });
    media_lane_bytes = std::max(media_lane_bytes, bytes_j);
  }
  for (uint32_t j = 0; j < n; ++j)
    for (MuseEngine::MediaSlice& ms : chunk_media[j]) ms.stage_off += size_t(j & 1u) * media_lane_bytes;
  for (uint32_t r = 0; media_lane_bytes > 0 && r < 2; ++r) {
    if (!cards_[r]->media_stage_ || cards_[r]->media_stage_->size() < 2 * media_lane_bytes)
      cards_[r]->media_stage_ = std::make_unique<l0::Mem>(cards_[r]->ctx_, l0::MemKind::Host, 2 * media_lane_bytes);
  }
  const auto stage_chunk = [&](uint32_t j) {
    size_t idx = 0;
    for_media(j, [&](uint32_t, const void* rows, size_t bytes) {
      const MuseEngine::MediaSlice& ms = chunk_media[j][idx++];
      for (uint32_t r = 0; r < 2; ++r)
        std::memcpy(static_cast<char*>(cards_[r]->media_stage_->ptr()) + ms.stage_off, rows, bytes);
    });
  };

  const uint32_t kCrossings = 2 * desc().layers;
  const uint32_t events = (4 * kCrossings + 2) * n;
  if (!chunk_events_ || chunk_events_->size() < events) {
    chunk_events_ = std::make_unique<l0::SyncEventPool>(
        cards_[0]->ctx_, std::vector<const l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_}, events);
  }
  auto& pool = *chunk_events_;
  for (uint32_t i = 0; i < events; ++i) pool.host_reset(i);
  const auto ready = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + r); };
  const auto sent = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + 2 + r); };
  const auto done_idx = [&](uint32_t j, uint32_t r) { return 4 * kCrossings * n + 2 * j + r; };

  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]) compute_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(cards_[r]->ctx_));
    if (!copy_[r]) copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  }
  // Releases every list that waits on an event that will not come; true once every list, the hooks' K/V stores too,
  // has ended.
  const auto drain = [&] {
    for (uint32_t i = 0; i < events; ++i) pool.host_signal(i);
    bool idle = true;
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), kv_copy_[r].get()})
        if (l) idle = l->host_synchronize(prefill_timeout_ns_) && idle;
    return idle;
  };
  // Every list ended by itself: a unit in flight waits only for rows whose send is recorded too.
  // The first list that runs out of time ends the wait: the events are released next.
  const auto at_rest = [&] {
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), kv_copy_[r].get()})
        if (l && !l->host_synchronize(prefill_timeout_ns_)) return false;
    return true;
  };
  // The chunks write K/V up to their runs' ends whether or not the pass ends: reset() clears that far.
  for (const ChunkPlan& c : chunks)
    for (const PassRun& r : c.runs)
      for (auto& e : cards_)
        e->slots_[r.slot].kv_dirty_pos = std::max(e->slots_[r.slot].kv_dirty_pos, r.pos + r.rows);

  std::array<std::unique_ptr<MuseEngine::Prof>, 2> profs;
  if (profile) profs[0] = std::make_unique<MuseEngine::Prof>(cards_[0]->ctx_, std::max(8192u, 2048u * n));

  struct LaneState {
    uint32_t units = 0;
    bool done = false;
  };
  std::vector<LaneState> lanes(n);
  const auto fail_pass = [&](const std::string& what) {   // it takes the state of every request of the pass
    call_slots_.clear();
    for (const ChunkPlan& c : chunks)
      for (const PassRun& r : c.runs) call_slots_.push_back(r.slot);
    fail(what);
  };
  const uint32_t H = desc().hidden;

  auto unit = [&](uint32_t j) {
    LaneState& st = lanes[j];
    const uint32_t u = st.units++;
    const uint32_t li = j & 1u;
    const ChunkPlan& cp = chunks[j];
    if (u == 0 && !chunk_media[j].empty()) {
      // The lane's staging was chunk j - 2's: both cards have copied its rows once that chunk's first crossing is
      // ready.
      for (uint32_t r = 0; j >= 2 && !chunk_media[j - 2].empty() && r < 2; ++r) {
        if (!pool.host_wait(4 * (kCrossings * (j - 2)) + r, prefill_timeout_ns_)) {
          drain();
          fail_pass("prefill chunk " + std::to_string(j - 2) + " did not start within " +
               std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
        }
      }
      stage_chunk(j);
    }
    for (uint32_t r = 0; r < 2; ++r) {
      if (!walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
        throw std::runtime_error("muse tp: the walk stopped (throw_in_walk)");
      MuseEngine& e = *cards_[r];
      l0::CmdList& cl = *compute_[r];
      // Wait for peer to finish using lane `li` from chunk j - 2 before overwriting peer's lane `li` landing.
      if (u == 0 && j >= 2) cl.wait_event(pool.handle(done_idx(j - 2, 1 - r)));
      if (u > 0) {
        const uint32_t prev = u - 1;
        cl.wait_event(sent(j, prev, 1 - r));
        cl.wait_event(sent(j, prev, r));
      }
      if (walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
        throw std::runtime_error("muse tp: the walk stopped (throw_in_walk)");
      void* part_out = e.record_tp_prefill_unit(
          cl, li, u, cp.runs, cp.C, pf_ids_host_[r]->as<uint32_t>() + cp.off,
          pf_ctrl_host_[r]->as<Control>() + ctrl0[j], chunk_media[j], profs[r].get());
      if (part_out) {
        const uint32_t c = u;
        const size_t wire_bytes = size_t(cp.C) * H * 2u;
        cl.barrier_signal(ready(j, c, r));
        copy_[r]->wait_event(ready(j, c, r));
        copy_[r]->copy(
            static_cast<char*>(cards_[1 - r]->pf_lanes_[li].peer->ptr()) + size_t(c & 1u) * kPfC * H * 2, part_out,
            wire_bytes);
        copy_[r]->barrier_signal(sent(j, c, r));
      } else {
        cl.barrier_signal(pool.handle(done_idx(j, r)));
      }
    }
    if (u == kCrossings) st.done = true;
  };

  // Whatever leaves the walk - the hook's stop (a cancelled request), a wait that ran out, a kernel binary that is
  // missing at its first use, a refused append - leaves chunks in flight over the request's rings and K/V: its state
  // is lost, and every list is waited for before the error goes on. The prompt pass's rows cross on the
  // copy engine, not through the steps' mailboxes, so once both cards are idle no crossing is open and the other
  // requests go on; lists that did not end are waited for again before the next call (restart_crossings).
  uint32_t run = n;   // the chunks that run: fewer once the walk is stopped
  try {
    // Interleave two chunks in flight: lead_j runs unit u (writing layer l's KV and starting P2P DMA), then lag_j runs
    // unit u behind it (reading layer l's KV while lead_j's DMA completes in the background).
    uint32_t lead_j = 0, lag_j = 1;
    while (lead_j < run) {
      if (!lanes[lead_j].done) unit(lead_j);
      if (lanes[lead_j].done) {
        // Bound in-flight chunks and apply prefill_timeout_ns_ per chunk rather than cumulatively across 474k-1M
        // prompts: chunk lead_j - 2 already had to finish before lead_j began lane (lead_j & 1), so waiting here adds
        // zero bubble.
        if (lead_j >= 2u) {
          if (!pool.host_wait(done_idx(lead_j - 2u, 0), prefill_timeout_ns_) ||
              !pool.host_wait(done_idx(lead_j - 2u, 1), prefill_timeout_ns_)) {
            drain();
            fail_pass("prefill chunk " + std::to_string(lead_j - 2u) + " did not finish within " +
                 std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
          }
        }
        const ChunkPlan& cp = chunks[lead_j];
        const bool taps = has_drafter() && std::ranges::any_of(cp.runs, [](const PassRun& r) { return r.tap_rows > 0; });
        const bool need_sync = taps || cp.hook_after;
        if (need_sync) {
          if (!pool.host_wait(done_idx(lead_j, 0), prefill_timeout_ns_) ||
              !pool.host_wait(done_idx(lead_j, 1), prefill_timeout_ns_)) {
            drain();
            fail_pass("prefill chunk " + std::to_string(lead_j) + " did not finish within " +
                 std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
          }
          if (taps) project_prefill_both(cp.runs, lead_j & 1u);
          if (cp.hook_after) invoke_mid_hook(cp.runs.back().pos + cp.runs.back().rows, over);
        }
        lead_j = lag_j;
        lag_j = lag_j + 1;
        if (over && run == n && lead_j < n && over->stop()) run = lanes[lead_j].units != 0 ? lag_j : lead_j;
        continue;
      }
      if (lag_j < run && !lanes[lag_j].done && lanes[lag_j].units < lanes[lead_j].units) unit(lag_j);
    }

    // Final token's head + vocab-sharded argmax on both cards.
    for (uint32_t r = 0; head_end > 0 && run == n && r < 2; ++r) {
      cards_[r]->record_tp_prefill_head(*compute_[r], (n - 1) & 1u, chunks.back().C - 1,
                                        pf_ctrl_host_[r]->as<Control>() + ctrl0[n]);
    }
    for (uint32_t r = 0; r < 2; ++r) {
      if (!compute_[r]->host_synchronize(prefill_timeout_ns_) || !copy_[r]->host_synchronize(prefill_timeout_ns_)) {
        drain();
        fail_pass("the prompt pass did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000ull) + " ms");
      }
    }
  } catch (...) {
    for (const ChunkPlan& c : chunks)
      for (const PassRun& r : c.runs) lost_[r.slot] = true;
    bool idle = false;
    try {   // the lists end by themselves; the events are released only for one that does not
      idle = at_rest() || drain();
    } catch (...) {
    }
    if (!idle) broken_ = true;
    throw;
  }
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (profs[0]) {
    for (size_t i = 0; i < profs[0]->ev.size(); ++i) (*profile)[profs[0]->fam[i]] += profs[0]->ev[i].duration_us();
  }
  return run;
}

size_t MuseTpEngine::state_bytes() const {
  // Card 0 + Card 1 sliding rings + both cards' sharded DFlash 2 KV rings.
  return cards_[0]->rings_state_bytes() + cards_[1]->rings_state_bytes() +
         (has_drafter() ? cards_[0]->drafter_->ring_bytes() + cards_[1]->drafter_->ring_bytes() : 0);
}

size_t MuseTpEngine::kv_bytes(uint32_t positions) const {
  return cards_[0]->kv_bytes(positions) + cards_[1]->kv_bytes(positions);
}

void MuseTpEngine::snap_beside_wait() {
  snap_state_wait();
  for (auto& l : kv_copy_)
    if (l) l->host_synchronize();
}

void MuseTpEngine::snap_state_wait() {
  for (auto& l : state_copy_)
    if (l) l->host_synchronize();
}

bool MuseTpEngine::snap_beside_done() {
  const auto done = [](const std::unique_ptr<l0::CmdList>& l) { return !l || l->host_synchronize(0); };
  return std::ranges::all_of(state_copy_, done) && std::ranges::all_of(kv_copy_, done);
}

std::array<l0::CmdList*, 2> MuseTpEngine::copy_lists() {
  for (uint32_t r = 0; r < 2; ++r)
    if (!kv_copy_[r]) kv_copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  return {kv_copy_[0].get(), kv_copy_[1].get()};
}

std::array<l0::CmdList*, 2> MuseTpEngine::load_lists() {
  return {cards_[0]->load_list(), cards_[1]->load_list()};
}

void MuseTpEngine::save_state(void* host) {
  draft_end();
  need_state(active_slot());
  auto* dst = static_cast<uint8_t*>(host);
  const uint32_t snap = lead().cur().snap_view ? lead().cur().snap_at : 0;
  const uint32_t pos = in_mid_hook_ ? mid_hook_pos_ : snap ? snap : position();
  const size_t rb = cards_[0]->rings_state_bytes();
  if (in_mid_hook_ || snap_beside_) {
    auto lists = copy_lists();
    for (uint32_t r = 0; snap_beside_ && r < 2; ++r) {
      if (!state_copy_[r]) state_copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
      lists[r] = state_copy_[r].get();
    }
    for (uint32_t r = 0; r < 2; ++r) {
      cards_[r]->save_rings(dst + size_t(r) * rb, pos, lists[r]);
    }
    if (has_drafter()) {
      const size_t drb = cards_[0]->drafter_->ring_bytes();
      cards_[0]->drafter_->save_ring(dst + 2 * rb, lists[0], snap);
      cards_[1]->drafter_->save_ring(dst + 2 * rb + drb, lists[1], snap);
    }
    if (!snap_beside_) snap_beside_wait();
  } else {
    cards_[0]->save_rings(dst, pos);
    cards_[1]->save_rings(dst + rb, pos);
    if (has_drafter()) {
      const size_t drb = cards_[0]->drafter_->ring_bytes();
      cards_[0]->drafter_->save_ring(dst + 2 * rb, nullptr, snap);
      cards_[1]->drafter_->save_ring(dst + 2 * rb + drb, nullptr, snap);
    }
  }
}

void MuseTpEngine::load_state(const void* host, uint32_t pos) {
  if (pos > max_len()) throw std::out_of_range("muse tp: load_state pos past max_len");
  draft_end();
  // A restore replaces the request's state, so it ends a failure as reset() does. The K/V rows on the cards stay: the
  // caller loads those it counts on (load_kv), and a failed call wrote only its own requests' rows.
  if (broken_) restart_crossings();
  lost_[active_slot()] = false;
  call_slots_.clear();
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t rb = cards_[0]->rings_state_bytes();
  const auto lists = load_lists();   // both cards at once, waited for once: some 300 small copies and fills
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r]->load_rings(src + r * rb, pos, lists[r]);
    if (has_drafter()) cards_[r]->drafter_->load_ring(src + 2 * rb + r * cards_[0]->drafter_->ring_bytes(), lists[r]);
  }
  for (l0::CmdList* l : lists) l->host_synchronize();
  Control c{};
  c.pos = pos;
  for (auto& e : cards_) {
    e->imm_.copy(e->ctrl_->ptr(), &c, sizeof(Control));
    e->cur().pos = pos;
    e->cur().spec_verified_n = 0;
    e->cur().kv_dirty_pos = std::max(e->cur().kv_dirty_pos, pos);
  }
}

void MuseTpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  if (begin > end || end > max_len()) throw std::out_of_range("muse tp: save_kv range out of bounds");
  draft_end();   // a kept tree path's rows move into the pages as the draft behind its step starts
  need_state(active_slot());
  const uint32_t count = end - begin;
  if (count == 0) return;
  auto* dst = static_cast<uint8_t*>(host);
  const size_t half = cards_[0]->kv_bytes(count);
  if (in_mid_hook_ || snap_beside_) {
    const auto lists = copy_lists();
    for (uint32_t r = 0; r < 2; ++r) {
      cards_[r]->save_global_kv(begin, end, dst + size_t(r) * half, lists[r]);
    }
    if (!snap_beside_) snap_beside_wait();
  } else {
    cards_[0]->save_global_kv(begin, end, dst);
    cards_[1]->save_global_kv(begin, end, dst + half);
  }
}

void MuseTpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  if (begin > end || end > max_len()) throw std::out_of_range("muse tp: load_kv range out of bounds");
  draft_end();
  const uint32_t count = end - begin;
  if (count == 0) return;
  need_pages(active_slot(), end, begin, "load_kv");
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t half = cards_[0]->kv_bytes(count);
  const auto lists = load_lists();
  for (uint32_t r = 0; r < 2; ++r) cards_[r]->load_global_kv(begin, end, src + r * half, lists[r]);
  for (l0::CmdList* l : lists) l->host_synchronize();
}

std::vector<float> MuseTpEngine::logits() {
  std::vector<float> v(desc().vocab);
  read_logits(v);
  return v;
}

void MuseTpEngine::read_logits(std::span<float> dst) {
  const uint32_t V = desc().vocab, vh = V / 2;
  if (dst.size() < V) throw std::out_of_range("muse tp: logits destination too small");
  cards_[0]->read_logits_local(dst.subspan(0, vh));
  cards_[1]->read_logits_local(dst.subspan(vh, vh));
}

std::vector<uint16_t> MuseTpEngine::taps() { return cards_[0]->taps(); }

void MuseTpEngine::poison_scratch() {
  for (auto& e : cards_) e->poison_scratch();
}

void MuseTpEngine::read_persistent_state(std::vector<uint8_t>& out) {
  const size_t sb = state_bytes();
  const size_t kb = kv_bytes(position());
  out.resize(sizeof(Control) + sb + kb);
  cards_[0]->imm_.copy(out.data(), cards_[0]->ctrl_->ptr(), sizeof(Control));
  save_state(out.data() + sizeof(Control));
  save_kv(0, position(), out.data() + sizeof(Control) + sb);
}

}  // namespace runtime::muse
