#include "runtime/muse/muse_engine.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/json.h"
#include "kernels/kernels.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "model/dflash.h"
#include "runtime/control.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill_chunks.h"
#include "runtime/tp_protocol.h"

namespace runtime::muse {
namespace {

using model::MuseLinearId;

// Each linear's split-K slices and column-unroll mode: the fastest of muse_gemv_test's on the card (us):
// q|k|v|g 55.5 at S=2 (b2da4), o_proj 26.0 at S=4 (b2da2), gate|up 239.6 at S=1 (nc2a2), down 119.6 at S=4 (b2da2),
// lm_head 1260.2 at S=4 (nc2a2).
struct LinearCfg {
  uint32_t S;
  bool nc2;
};
LinearCfg linear_cfg(MuseLinearId id) {
  if (id == MuseLinearId::QkvG) return {2, false};
  if (id == MuseLinearId::GateUp) return {1, true};
  if (id == MuseLinearId::LmHead) return {4, true};
  return {4, false};
}

// What a tree list's kernels add to the name of the chain list's.
constexpr const char* kTreeForm = "_TREE";

constexpr uint32_t kArgmaxGroups = (202048 + 1023) / 1024;

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("muse: cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

}  // namespace

std::unique_ptr<l0::Mem> MuseEngine::up(const void* p, size_t bytes) {
  const size_t sz = std::max<size_t>(bytes, 64);
  auto m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, sz);
  vram_used_ += sz;
  if (p && bytes) imm_.copy(m->ptr(), p, bytes);
  return m;
}

namespace {
// The matrix kernel straight from the packed weights for `rows` (whole 64) rows: calls of 256, the size read beside
// running answers, may have a binary of their own (kernels::variant_for).
std::string direct_bin(uint32_t rows) {
  const std::string bin = "muse_pf_gemm_fq4_A8_B1_S4";
  return rows == 256 ? kernels::variant_for("rows256", bin) : bin;
}
}  // namespace

l0::Kernel& MuseEngine::kernel(const std::string& bin, const char* entry) {
  const std::string key = bin + ":" + entry;
  launched_kernels_.insert(key);
  auto it = kers_.find(key);
  if (it != kers_.end()) return it->second;
  auto& mod = mods_[bin];
  if (!mod)   // a card of two may take a binary of its own (kernels::variant_for)
    mod = ctx_.module(kernels::path(is_tp() ? kernels::variant_for("tp", bin) : bin));
  return kers_.emplace(key, mod->kernel(entry)).first->second;
}

namespace {
// An engine's pages for `seqs` requests of up to `max_len` positions: `pages`, or what holds all of them whole.
uint32_t checked_pages(uint32_t max_len, uint32_t seqs, uint32_t pages, uint32_t base, uint32_t world) {
  if (seqs == 0 || seqs > max_seqs(world))
    throw std::invalid_argument("muse: max_num_seqs must be in 1.." + std::to_string(max_seqs(world)));
  if (max_len == 0) throw std::invalid_argument("muse: max_len must be positive");
  const PoolShape whole = whole_pool(max_len, seqs);
  if (pages != 0 && pages < kv_pages(max_len))
    throw std::invalid_argument("muse: a pool of " + std::to_string(pages) + " pages holds no request of max_len " +
                                std::to_string(max_len));
  if (base != 0 && !pool_starts(pages, base))
    throw std::invalid_argument("muse: a pool of " + std::to_string(pages) + " pages, " + std::to_string(base) +
                                " from the start, is not whole segments of " + std::to_string(kPoolSeg));
  return pages ? pages : whole.pages;
}
}  // namespace

MuseEngine::MuseEngine(l0::Context& ctx, const std::string& snapshot, uint32_t max_len, bool taps, bool pf_w4a8,
                       bool deterministic, uint32_t max_num_seqs, uint32_t pool_pages, uint32_t pool_base)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(model::muse15_desc(common::json::parse(slurp(snapshot + "/config.json")))),
      max_len_(max_len),
      seqs_(max_num_seqs),
      slots_(max_num_seqs),
      pool_pages_(checked_pages(max_len, max_num_seqs, pool_pages, pool_base, 1)),
      pool_(pool_base ? pool_base : pool_pages_, max_num_seqs, kv_pages(max_len)),
      pf_w4a8_(pf_w4a8),
      deterministic_(deterministic),
      list_(l0::CmdList::regular_grouped(ctx)) {
  const auto load_t0 = std::chrono::steady_clock::now();
  const std::string dir = snapshot.ends_with("/") ? snapshot : snapshot + "/";
  if (std::filesystem::exists(dir + "qat_quantization_spec.json"))
    model::check_muse15_qat_spec(d_, common::json::parse(slurp(dir + "qat_quantization_spec.json")));
  const std::function<bool(const std::string&)> vision = [this](const std::string& n) {
    if (loader::muse_is_vision_name(n)) {
      ++vision_skipped_;
      return true;
    }
    return false;
  };
  const loader::SafetensorsSet set(dir, vision);   // the vision shard is not opened
  loader::MuseCheckpoint ck(d_, set);
  ck.check_names();
  loader::LayerReadAhead ahead(set, "model.language_model.", d_.layers);

  // Two pinned host staging slots: CPU threads repack directly into one slot while the DMA thread copies the other
  // to Device VRAM and LayerReadAhead O_DIRECT-reads the next layer from disk.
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
  const size_t kSlotBytes = std::max<size_t>(size_t(256) << 20, loader::muse_layer_bytes(d_) + 4096);
  StagedDma dma(ctx_, kSlotBytes);
  auto alloc_dev = [&](size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64);
    vram_used_ += sz;
    return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, sz);
  };
  auto par_memcpy = [](void* dst, const void* src, size_t bytes) {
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
  };

  // Start tail O_DIRECT read (lm_head + embed_tokens + final norm) concurrently with the final layer's repack/DMA.
  std::vector<const loader::TensorInfo*> tail_ts;
  for (const char* base : {"lm_head", "model.language_model.embed_tokens"})
    for (const char* sfx : {".weight_packed", ".weight_scale", ".weight_offset"})
      tail_ts.push_back(&set.tensors().at(std::string(base) + sfx));
  tail_ts.push_back(&set.tensors().at("model.language_model.norm.weight"));
  const std::vector<loader::FileRange> tail_r = set.ranges(tail_ts);
  std::future<size_t> tail_fut;

  const std::vector<MuseLinearId> ids = d_.layer_linears();
  layers_.resize(d_.layers);
  double repack_s = 0.0, tail_disk_s = 0.0;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    ahead.before(l);
    if (l + 1 == d_.layers)
      tail_fut = std::async(std::launch::async, [&] { return set.read_mapped(tail_r, loader::LayerReadAhead::kReaders); });
    const unsigned slot = dma.acquire();
    uint8_t* base = dma.bufs[slot].as<uint8_t>();
    size_t off = 0;
    auto bump = [&](size_t bytes) {
      off = (off + 63) & ~size_t(63);
      const size_t at = off;
      off += bytes;
      return at;
    };
    Layer& L = layers_[l];
    std::vector<CopyOp> ops;
    ops.reserve(13);
    uint32_t* c_ptrs[4];
    uint16_t *s_ptrs[4], *o_ptrs[4];
    for (size_t i = 0; i < ids.size(); ++i) {
      const model::MuseLinear w = d_.linear(ids[i]);
      const LinearCfg cfg = linear_cfg(ids[i]);
      const size_t cb = size_t(w.K / 8) * w.N * 4, sb = size_t(w.K / 256) * w.N * 2;
      Linear& dl = L.lin[i];
      dl.K = w.K;
      dl.N = w.N;
      dl.S = cfg.S;
      dl.nc2 = cfg.nc2;
      dl.codes = alloc_dev(cb);
      dl.scale = alloc_dev(sb);
      dl.offset = alloc_dev(sb);
      const size_t co = bump(cb), so = bump(sb), oo = bump(sb);
      c_ptrs[i] = reinterpret_cast<uint32_t*>(base + co);
      s_ptrs[i] = reinterpret_cast<uint16_t*>(base + so);
      o_ptrs[i] = reinterpret_cast<uint16_t*>(base + oo);
      ops.push_back({dl.codes->ptr(), co, cb});
      ops.push_back({dl.scale->ptr(), so, sb});
      ops.push_back({dl.offset->ptr(), oo, sb});
      weight_bytes_ += cb + 2 * sb;
    }
    const size_t nb = size_t(4) * d_.hidden * 4, no = bump(nb);
    L.norms = alloc_dev(nb);
    ops.push_back({L.norms->ptr(), no, nb});
    const auto r0 = std::chrono::steady_clock::now();
    ck.repack_layer_into(l, c_ptrs, s_ptrs, o_ptrs, reinterpret_cast<float*>(base + no));
    repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
    dma.submit(slot, std::move(ops));
    if (d_.is_sliding(l)) {
      L.k = up(nullptr, size_t(seqs_) * kRing * d_.kv_n() * 2);
      L.v = up(nullptr, size_t(seqs_) * kRing * d_.kv_n() * 2);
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
  // lm_head: stripe directly into pinned staging slots (zero bounce allocation).
  {
    const common::Fq4Packed hp = ck.lm_head_packed();
    const LinearCfg cfg = linear_cfg(MuseLinearId::LmHead);
    const uint32_t R = hp.K / 8;
    const size_t row_bytes = size_t(hp.N) * 4, sb = size_t(hp.K / 256) * hp.N * 2;
    head_.K = hp.K;
    head_.N = hp.N;
    head_.S = cfg.S;
    head_.nc2 = cfg.nc2;
    head_.codes = alloc_dev(size_t(R) * row_bytes);
    head_.scale = alloc_dev(sb);
    head_.offset = alloc_dev(sb);
    weight_bytes_ += size_t(R) * row_bytes + 2 * sb;
    const uint32_t max_rows = std::max(32u, uint32_t(kSlotBytes / row_bytes) & ~31u);
    for (uint32_t r0 = 0; r0 < R; r0 += max_rows) {
      const uint32_t r1 = std::min(R, r0 + max_rows);
      const unsigned slot = dma.acquire();
      uint8_t* base = dma.bufs[slot].as<uint8_t>();
      const size_t cb = size_t(r1 - r0) * row_bytes;
      const auto t_r0 = std::chrono::steady_clock::now();
      loader::muse_repack_rows_into(hp, hp.N, 0, r0, r1, reinterpret_cast<uint32_t*>(base), nullptr, nullptr);
      repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
      dma.submit(slot, {{static_cast<uint8_t*>(head_.codes->ptr()) + size_t(r0) * row_bytes, 0, cb}});
    }
    const unsigned slot = dma.acquire();
    uint8_t* base = dma.bufs[slot].as<uint8_t>();
    const size_t oo = (sb + 63) & ~size_t(63);
    const auto t_r0 = std::chrono::steady_clock::now();
    loader::muse_repack_rows_into(hp, hp.N, 0, 0, 0, nullptr, reinterpret_cast<uint16_t*>(base),
                                  reinterpret_cast<uint16_t*>(base + oo));
    repack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_r0).count();
    dma.submit(slot, {{head_.scale->ptr(), 0, sb}, {head_.offset->ptr(), oo, sb}});
  }
  // embed_tokens + final_norm streamed through pinned slots with parallel memcpy.
  {
    const loader::MuseEmbedSrc e = ck.embed();
    const size_t ecb = size_t(d_.vocab) * d_.hidden / 2, esb = size_t(d_.vocab) * (d_.hidden / 256) * 2;
    emb_codes_ = alloc_dev(ecb);
    emb_scale_ = alloc_dev(esb);
    emb_offset_ = alloc_dev(esb);
    for (size_t off = 0; off < ecb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, ecb - off);
      const unsigned slot = dma.acquire();
      par_memcpy(dma.bufs[slot].ptr(), e.codes + off, n);
      dma.submit(slot, {{static_cast<uint8_t*>(emb_codes_->ptr()) + off, 0, n}});
    }
    const std::vector<float> fn = ck.final_norm();
    const size_t fnb = fn.size() * 4;
    final_norm_ = alloc_dev(fnb);
    const unsigned slot = dma.acquire();
    uint8_t* base = dma.bufs[slot].as<uint8_t>();
    const size_t o1 = (esb + 63) & ~size_t(63), o2 = (o1 + esb + 63) & ~size_t(63);
    std::memcpy(base, e.scale, esb);
    std::memcpy(base + o1, e.offset, esb);
    std::memcpy(base + o2, fn.data(), fnb);
    dma.submit(slot, {{emb_scale_->ptr(), 0, esb}, {emb_offset_->ptr(), o1, esb}, {final_norm_->ptr(), o2, fnb}});
  }
  set.release_mapped(tail_r);
  {
    const std::vector<float> rope = loader::muse_rope_table(d_, max_len);
    const size_t rb = rope.size() * 4;
    rope_ = alloc_dev(rb);
    for (size_t off = 0; off < rb; off += kSlotBytes) {
      const size_t n = std::min(kSlotBytes, rb - off);
      const unsigned slot = dma.acquire();
      std::memcpy(dma.bufs[slot].ptr(), reinterpret_cast<const uint8_t*>(rope.data()) + off, n);
      dma.submit(slot, {{static_cast<uint8_t*>(rope_->ptr()) + off, 0, n}});
    }
  }
  std::string left;
  if (ck.unconsumed(&left) != 0) throw std::runtime_error("load_muse15: tensors nothing read: " + left);
  // W cross-check (docs/13-loader.md): every layer's linears + lm_head equal text_weight_bytes() minus embed_tokens.
  const size_t want_w = d_.text_weight_bytes() - d_.fq4_bytes(d_.hidden, d_.vocab);
  if (weight_bytes_ != want_w)
    throw std::runtime_error("load_muse15: weight_bytes " + std::to_string(weight_bytes_) + " != expected " +
                             std::to_string(want_w));

  init_pool();

  // scratch
  const Control c[2]{};   // a list of 32 rows takes one a half
  ctrl_ = up(c, sizeof(c));
  h_ = up(nullptr, size_t(d_.hidden) * 2);
  xq_ = up(nullptr, size_t(d_.inter) * 2);
  size_t part = 0;
  for (MuseLinearId id : {MuseLinearId::QkvG, MuseLinearId::OProj, MuseLinearId::GateUp, MuseLinearId::Down,
                          MuseLinearId::LmHead})
    part = std::max(part, size_t(linear_cfg(id).S) * d_.linear(id).N);
  part_ = up(nullptr, part * 4);
  qv_ = up(nullptr, size_t(d_.q_n()) * 2);
  g_ = up(nullptr, size_t(d_.q_n()) * 2);
  attn_acc_ = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * d_.head_dim * 4);
  attn_ms_ = up(nullptr, size_t(d_.q_heads) * std::max(kSlidingTgt, kFullTgt) * 8);
  attn_out_ = up(nullptr, size_t(d_.q_n()) * 2);
  logits_ = up(nullptr, size_t(d_.vocab) * 4);
  argmax_part_ = up(nullptr, size_t(kArgmaxGroups) * 2 * 4);
  sw_h_ = up(nullptr, size_t(d_.inter) * 2);
  sw_amax_ = up(nullptr, size_t(d_.inter / 256) * 4);
  post_a_ = up(nullptr, size_t(d_.hidden) * 2);
  post_ssa_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_ssh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mn_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  if (taps) taps_ = up(nullptr, size_t(d_.layers + 1) * d_.hidden * 2);
  const auto rec0 = std::chrono::steady_clock::now();
  record(list_, nullptr);
  load_top();
  const double rec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - rec0).count();
  const auto fin0 = std::chrono::steady_clock::now();
  dma.finish();
  const double fin_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - fin0).count();
  for (uint32_t s = 0; s < seqs_; ++s) {
    select_slot(s);
    reset();
  }
  select_slot(0);
  load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
  {
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "%s  tail disk   lm_head + embed %.2f s waited\n"
                  "  repack      %.2f s (direct into pinned host staging)\n"
                  "  upload DMA  %.2f s busy, %.2f s caller waited, %.2f s tail drain; record %.2f s\n"
                  "  W cross-check %.3f GB read/token (%.3f GB total text weights); vision skipped %zu tensors\n",
                  ahead.line().c_str(), tail_disk_s, repack_s, dma.busy, dma.waited, fin_s, rec_s,
                  double(weight_bytes_) / 1e9, double(d_.text_weight_bytes()) / 1e9, vision_skipped_);
    load_profile_ = buf;
  }
}

// TP=2 per-card constructor: allocates weight, KV, decode scratch and TP mailbox buffers without opening the
// checkpoint (MuseTpEngine streams both cards from one disk read, wires peer pointers, and calls finish_tp_init()).
MuseEngine::MuseEngine(l0::Context& ctx, const model::Muse15Desc& d, uint32_t max_len, bool taps, bool pf_w4a8,
                       bool deterministic, uint32_t max_num_seqs, uint32_t pool_pages, uint32_t pool_base,
                       Tp tp)
    : ctx_(ctx),
      q_(ctx),
      fence_(q_),
      imm_(l0::CmdList::immediate(ctx)),
      d_(d),
      tp_(tp),
      max_len_(max_len),
      seqs_(max_num_seqs),
      slots_(max_num_seqs),
      pool_pages_(checked_pages(max_len, max_num_seqs, pool_pages, pool_base, tp.world)),
      pool_(pool_base ? pool_base : pool_pages_, max_num_seqs, kv_pages(max_len)),
      pf_w4a8_(pf_w4a8),
      deterministic_(deterministic),
      list_(l0::CmdList::regular_grouped(ctx)) {
  if (tp_.world != 2u || tp_.rank >= tp_.world)
    throw std::invalid_argument("muse: TP constructor expects world == 2 and rank in {0, 1}");
  auto alloc_dev = [&](size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64);
    vram_used_ += sz;
    return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, sz);
  };
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  layers_.resize(d_.layers);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& L = layers_[l];
    for (size_t i = 0; i < ids.size(); ++i) {
      const model::MuseLinear w = d_.linear(ids[i]);
      const bool col = (w.id == MuseLinearId::QkvG || w.id == MuseLinearId::GateUp);
      const uint32_t kl = col ? w.K : w.K / tp_.world;
      const uint32_t nl = col ? w.N / tp_.world : w.N;
      const LinearCfg cfg = linear_cfg(ids[i]);
      const size_t cb = size_t(kl / 8) * nl * 4, sb = size_t(kl / 256) * nl * 2;
      Linear& dl = L.lin[i];
      dl.K = kl;
      dl.N = nl;
      dl.S = cfg.S;
      dl.nc2 = cfg.nc2;
      dl.codes = alloc_dev(cb);
      dl.scale = alloc_dev(sb);
      dl.offset = alloc_dev(sb);
      weight_bytes_ += cb + 2 * sb;
    }
    L.norms = alloc_dev(size_t(4) * d_.hidden * 4);
    if (d_.is_sliding(l)) {
      L.k = up(nullptr, size_t(seqs_) * kRing * kv_n_loc() * 2);
      L.v = up(nullptr, size_t(seqs_) * kRing * kv_n_loc() * 2);
    }
  }
  {
    const LinearCfg cfg = linear_cfg(MuseLinearId::LmHead);
    const uint32_t hk = d_.hidden, hn = vocab_loc();
    const size_t cb = size_t(hk / 8) * hn * 4, sb = size_t(hk / 256) * hn * 2;
    head_.K = hk;
    head_.N = hn;
    head_.S = cfg.S;
    head_.nc2 = cfg.nc2;
    head_.codes = alloc_dev(cb);
    head_.scale = alloc_dev(sb);
    head_.offset = alloc_dev(sb);
    weight_bytes_ += cb + 2 * sb;
  }
  emb_codes_ = alloc_dev(size_t(d_.vocab) * d_.hidden / 2);
  emb_scale_ = alloc_dev(size_t(d_.vocab) * (d_.hidden / 256) * 2);
  emb_offset_ = alloc_dev(size_t(d_.vocab) * (d_.hidden / 256) * 2);
  final_norm_ = alloc_dev(size_t(d_.hidden) * 4);
  rope_ = alloc_dev(size_t(max_len) * d_.head_dim * 4);
  init_pool();

  const Control c[2]{};   // a list of 32 rows takes one a half
  ctrl_ = up(c, sizeof(c));
  h_ = up(nullptr, size_t(d_.hidden) * 2);
  xq_ = up(nullptr, size_t(inter_loc()) * 2);
  const size_t part = std::max({size_t(2) * qkvg_n_loc(), size_t(4) * d_.hidden, size_t(2) * inter_loc(),
                                size_t(4) * vocab_loc()});
  part_ = up(nullptr, part * 4);
  qv_ = up(nullptr, size_t(q_n_loc()) * 2);
  g_ = up(nullptr, size_t(q_n_loc()) * 2);
  attn_acc_ = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, kFullTgt) * d_.head_dim * 4);
  attn_ms_ = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, kFullTgt) * 8);
  attn_out_ = up(nullptr, size_t(q_n_loc()) * 2);
  logits_ = up(nullptr, size_t(vocab_loc()) * 4);
  argmax_part_ = up(nullptr, size_t(argmax_groups()) * 2 * 4);
  sw_h_ = up(nullptr, size_t(inter_loc()) * 2);
  sw_amax_ = up(nullptr, size_t(inter_loc() / 256) * 4);
  post_a_ = up(nullptr, size_t(d_.hidden) * 2);
  post_ssa_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_ssh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mh_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  post_mn_ = up(nullptr, size_t(d_.hidden / 256) * 4);
  if (taps) taps_ = up(nullptr, size_t(d_.layers + 1) * d_.hidden * 2);
  const uint32_t mails = seqs_ > 1 ? 2 : 1;   // a mailbox a half of a 32-row list
  tp_landing_ = up(nullptr, mails * tp_mail_bytes(d_.hidden));
  tp_ctr_ = up(nullptr, mails * tp_ctr_bytes(d_.hidden));
  tp_state_ = up(nullptr, size_t(8) * 4);
  tp_state_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, tp_state_->size());
  ctrl_in_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, 2 * sizeof(Control));
  ctrl_out_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, 2 * sizeof(Control));
  std::memset(ctrl_in_host_->ptr(), 0, ctrl_in_host_->size());
  std::memset(ctrl_out_host_->ptr(), 0, ctrl_out_host_->size());
  reset_tp_crossings();
}

void MuseEngine::reset_tp_crossings() {
  if (!is_tp()) return;
  imm_.fill(tp_landing_->ptr(), 0u, tp_landing_->size());
  imm_.fill(tp_ctr_->ptr(), 0u, tp_ctr_->size());
  imm_.fill(tp_state_->ptr(), 0u, tp_state_->size());
  std::memset(tp_state_host_->ptr(), 0, tp_state_host_->size());
  if (drafter_) drafter_->reset_tp_crossings();
}

void MuseEngine::load_top() {
  const std::string variant = is_tp() ? "muse_candidates_K64_TP" : "muse_candidates_K64";
  if (!std::filesystem::exists(kernels::path(variant))) return;
  top_ = std::make_unique<TopLogits>(ctx_, variant, vocab_loc());
  top_->warm(imm_, logits_->ptr(), attn_acc_->ptr(), attn_acc_->size());
}

void MuseEngine::finish_tp_init(void* peer_tp_landing) {
  peer_tp_landing_ = peer_tp_landing;
  record(list_, nullptr);
  load_top();
  for (uint32_t s = 0; s < seqs_; ++s) {
    select_slot(s);
    reset();
  }
  select_slot(0);
  reset_tp_crossings();
}

void MuseEngine::init_pool() {
  const uint32_t base = pool_.pages_total();
  const size_t rows = size_t(pool_pages_) * kKvPage * kv_heads_loc();
  const auto range = [&](size_t bytes) {
    if (base == pool_pages_) return up(nullptr, bytes);
    vram_used_ += bytes;
    return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Reserved, bytes);
  };
  std::vector<KvSlice> slices;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    Layer& L = layers_[l];
    // K, V u32 [16] a KV head's row (8 codes a word), kv_so u32 [8] (4 K + 4 V packed f16 {scale, offset})
    L.k = range(rows * 16 * 4);
    L.v = range(rows * 16 * 4);
    L.kv_so = range(rows * 8 * 4);
    for (const GlobalTensor& t : global_kv(l)) slices.push_back({static_cast<uint8_t*>(t.base), kKvPage * t.row_bytes});
  }
  if (base != pool_pages_) {
    vm_ = std::make_unique<l0::ZeVm>(ctx_);
    elastic_ = std::make_unique<ElasticKv>(*vm_, slices, base, kPoolSeg, (pool_pages_ - base) / kPoolSeg);
  }
  for (const KvSlice& t : slices) imm_.fill(t.va, 0u, base * t.page_bytes);
  page_table_ = up(nullptr, size_t(seqs_) * pool_.max_pages() * sizeof(uint32_t));
  imm_.fill(page_table_->ptr(), 0u, page_table_->size());
}

bool MuseEngine::borrow_pages() {
  if (!elastic_ || elastic_->borrowed() == elastic_->segments()) return false;
  const uint32_t first = elastic_->pages(), j = elastic_->borrow();
  for (Layer& ly : layers_)
    for (Linear& w : ly.lin)
      if (w.lent_w && w.lent_last >= j) w.bf16_ready = false;
  for (const auto& [p, bytes] : elastic_->runs(first, elastic_->seg_pages())) imm_.fill(p, 0u, bytes);
  pool_.grow(elastic_->seg_pages());
  return true;
}

bool MuseEngine::give_back_pages() {
  if (!elastic_ || elastic_->borrowed() == 0 || !pool_.shrink(elastic_->seg_pages())) return false;
  elastic_->give_back();
  return true;
}

void MuseEngine::place_weight_copies() {
  // With the planner's bound (set_weight_cache_budget) the card keeps the reserve every model keeps; without one,
  // 2.5 GiB for what is allocated later (a drafter, the verify scratch).
  const size_t keep = weight_cache_budget_ != SIZE_MAX ? size_t(kDefaultReserveGb * 1e9) : size_t(2560) << 20;
  const size_t total_mem = ctx_.memory_bytes();
  const size_t budget =
      std::min(total_mem > vram_used_ + keep ? total_mem - vram_used_ - keep : 0, weight_cache_budget_);
  // the segments lie back to back in the range that lends them (ElasticKv: every object whole pages of one size)
  uint8_t* lent = nullptr;
  const size_t seg = elastic_ ? elastic_->segment_bytes() : 0;
  for (uint32_t j = 0; elastic_ && j < elastic_->segments(); ++j) {
    const auto runs = elastic_->segment_runs(j);
    if (j == 0) lent = static_cast<uint8_t*>(runs[0].first);
    if (runs.size() != 1 || runs[0].first != lent + j * seg)
      throw std::logic_error("muse: the KV pool's segments are not one range");
  }
  const std::vector<WeightCopy> copies =
      weight_copies(d_, budget, elastic_ ? elastic_->segments() * seg : 0, tp_.world);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    for (size_t i = 0; i < std::size(layers_[l].lin); ++i) {
      Linear& w = layers_[l].lin[i];
      const WeightCopy& c = copies.at(l * std::size(layers_[l].lin) + i);
      if (c.in == WeightCopy::In::Own) w.bf16_w = up(nullptr, c.bytes);
      if (c.in != WeightCopy::In::Segments) continue;
      w.lent_w = lent + c.at;
      w.lent_last = uint32_t((c.at + c.bytes - 1) / seg);
    }
  }
}

std::array<MuseEngine::GlobalTensor, 3> MuseEngine::global_kv(uint32_t l) const {
  const Layer& ly = layers_[l];
  const size_t heads = kv_heads_loc();
  return {{{ly.k->ptr(), heads * 16 * 4}, {ly.v->ptr(), heads * 16 * 4}, {ly.kv_so->ptr(), heads * 8 * 4}}};
}

template <class F>
void MuseEngine::for_runs(uint32_t slot, uint32_t begin, uint32_t end, F&& f) const {
  const std::vector<uint32_t>& held = pool_.pages_of(slot);
  if (uint64_t(end) > uint64_t(held.size()) * kKvPage)
    throw std::out_of_range("muse: positions up to " + std::to_string(end) + " of request " + std::to_string(slot) +
                            ", which holds " + std::to_string(held.size()) + " pages");
  for (uint32_t at = begin; at < end;) {
    const size_t row = size_t(held[at / kKvPage]) * kKvPage + at % kKvPage;
    uint32_t to = std::min(end, (at / kKvPage + 1) * kKvPage);
    while (to < end && held[to / kKvPage] == held[to / kKvPage - 1] + 1) to = std::min(end, to + kKvPage);
    f(at - begin, row, to - at);
    at = to;
  }
}

void MuseEngine::write_table(uint32_t slot, uint32_t index, uint32_t n) {
  const std::vector<uint32_t>& held = pool_.pages_of(slot);
  std::vector<uint32_t> e(n, 0u);   // past the pages held: 0, an entry no kernel reads
  for (uint32_t i = 0; i < n && index + i < held.size(); ++i) e[i] = held[index + i];
  imm_.copy(page_table_->as<uint32_t>() + size_t(slot) * pool_.max_pages() + index, e.data(), e.size() * sizeof(uint32_t));
}

bool MuseEngine::take_pages(uint32_t slot, uint32_t upto, uint32_t from) {
  const uint32_t before = pages_held(slot), want = kv_pages(upto);
  // all or nothing: the new pages, and a fresh one for each shared page the write reaches
  if (want > pool_.max_pages()) return false;
  uint32_t need = want > before ? want - before : 0;
  for (uint32_t i = from / kKvPage; i < std::min(before, want); ++i) need += pool_.refs(pool_.pages_of(slot)[i]) > 1;
  if (need > pool_.pages_free() || !pool_.take(slot, upto)) return false;
  if (const uint32_t now = pages_held(slot); now != before) write_table(slot, before, now - before);
  for (uint32_t i = from / kKvPage; i < std::min(before, want); ++i) {
    uint32_t old = 0, fresh = 0;
    if (!pool_.make_private(slot, i, &old, &fresh)) throw std::logic_error("muse: a page counted free is not");
    if (old == fresh) continue;
    const uint32_t keep = from > i * kKvPage ? std::min(from - i * kKvPage, kKvPage) : 0;
    settle_moves();
    for (uint32_t l = 0; keep != 0 && l < d_.layers; ++l) {
      if (d_.is_sliding(l)) continue;
      for (const GlobalTensor& t : global_kv(l)) {
        auto* b = static_cast<uint8_t*>(t.base);
        imm_.copy(b + size_t(fresh) * kKvPage * t.row_bytes, b + size_t(old) * kKvPage * t.row_bytes, keep * t.row_bytes);
      }
    }
    write_table(slot, i, 1);
  }
  return true;
}

bool MuseEngine::share_page(uint32_t slot, uint32_t index, uint32_t from) {
  if (from == slot || pages_held(slot) != index || pages_held(from) <= index) return false;
  pool_.share(slot, index, from);
  write_table(slot, index, 1);
  return true;
}

void MuseEngine::need_pages(uint32_t slot, uint32_t upto, uint32_t from, const char* what) {
  do {
    if (take_pages(slot, upto, from)) return;
  } while (seqs_ == 1 && borrow_pages());   // several requests: the scheduler decides who gets the next segment
  throw std::runtime_error(std::string("muse: ") + what + ": the KV pool has no free page for request " +
                           std::to_string(slot) + "'s positions up to " + std::to_string(upto) + " (" +
                           std::to_string(pool_.pages_total()) + " pages, " + std::to_string(pool_.pages_free()) +
                           " free) - nothing was written");
}

std::vector<uint32_t> MuseEngine::page_table() {
  std::vector<uint32_t> t(page_table_->size() / sizeof(uint32_t));
  imm_.copy(t.data(), page_table_->ptr(), page_table_->size());
  return t;
}

namespace {
// The linears' forms for a list of 32 rows, the same ten arguments: such lists run where the build holds both.
constexpr const char* kRows32Bins[] = {"muse_sm_fq4_KS3_M32", "muse_sm_fq4_KS4_M32"};
constexpr const char* kRows32Pairs = "muse_sm_fq4_KS4_M32_C2";
}  // namespace

bool MuseEngine::takes_trees(uint32_t rows) const {
  const uint32_t M = std::min(rows, kDflashM);
  if (rows > max_rows()) return false;
  const auto bins = [&](uint32_t m) {
    const std::string ms = std::to_string(m), heads = is_tp() ? "Q16KV1" : "Q32KV2", tp = is_tp() ? "_TP" : "";
    const std::string all[] = {"muse_prep_M" + ms + "_W2048_R8192" + tp, kernels::kv_paged("muse_prep_M" + ms + "_W0" + tp),
                               "muse_attn_M" + ms + "_T34_" + heads + "_W2048_R8192",
                               kernels::kv_paged("muse_attn_M" + ms + "_T" + std::to_string(kFullTgt) + "_" + heads + "_F")};
    return std::ranges::all_of(all, [](const std::string& b) {
      return std::filesystem::exists(kernels::path(b + kTreeForm));
    });
  };
  // asked once, so two cards' engines take the same lists
  static const bool move = RowMover::built();
  static const bool eight = move && bins(8), sixteen = move && bins(16);
  return M == 8 ? eight : M == 16 && sixteen;
}

uint32_t MuseEngine::max_rows() const {
  static const bool wide = std::ranges::all_of(kRows32Bins, [](const char* b) {
    return std::filesystem::exists(kernels::path(b));
  });
  return seqs_ > 1 && wide ? kRowsMost : kDflashM;
}

void MuseEngine::gemv(l0::CmdList& list, Linear& w, const void* x, Prof* prof, const char* fam, uint32_t M,
                      void* part_out) {
  // XMX DPAS muse_sm_fq4 (AHEAD=2 128-K pair loop, single-slice fp32 output) across M in {1, 2, 4, 8, 16, 32}.
  // Uses KS=3 on q|k|v|g (K=6656, N=8704) and TP down_proj (K=9984, N=6656: 78 pairs / 3 = 26 exact) and KS=4 on all
  // other shapes; MAX_M=8 (two 8r reads + ushort2 pack) for M<=8 and MAX_M=16 (single 16r read + ushort16 pack) for
  // M>8 sum the exact same groups in the exact same order (bitwise Property R). An engine with lists of 32 rows takes
  // KS=4 on TP down_proj at every M: 77 us a launch of 32 rows against 104, 16 rows and fewer level.
  const bool ks3 = (w.K == 6656 && w.N == 8704) || (w.K == 9984 && w.N == 6656 && max_rows() <= kDflashM);
  const char* bin = ks3 ? (M <= 8 ? "muse_sm_fq4_KS3_M8" : M <= 16 ? "muse_sm_fq4_KS3_M16" : kRows32Bins[0])
                        : (M <= 8 ? "muse_sm_fq4_M8" : M <= 16 ? "muse_sm_fq4" : kRows32Bins[1]);
  // At 32 rows a form of two 16-column tiles a sub-group, where the build holds it: the wide shapes have tiles enough.
  static const bool pairs = std::filesystem::exists(kernels::path(kRows32Pairs));
  const bool paired = pairs && M > 16 && !ks3 && (!is_tp() || w.N == 6656);   // two cards: o_proj and down
  if (paired) bin = kRows32Pairs;
  l0::Kernel& k = kernel(bin, "muse_sm_fq4");
  k.group_size(ks3 ? 48u : 64u);
  k.arg_ptr(0, x);
  k.arg_ptr(1, w.codes->ptr());
  k.arg_ptr(2, w.scale->ptr());
  k.arg_ptr(3, w.offset->ptr());
  k.arg_ptr(4, part_out ? part_out : part_->ptr());
  k.arg(5, M);
  k.arg(6, w.K);
  k.arg(7, w.N);
  k.arg(8, 0u);
  k.arg(9, w.N);
  list.launch(k, w.N / (paired ? 32 : 16), 1, 1, prof ? prof->next(fam) : nullptr);
}

void MuseEngine::record(l0::CmdList& L, Prof* prof) {
  const RowBufs b{h_->ptr(),        xq_->ptr(),        part_->ptr(),     qv_->ptr(),       g_->ptr(),
                  attn_acc_->ptr(), attn_ms_->ptr(),   attn_out_->ptr(), logits_->ptr(),   argmax_part_->ptr(),
                  sw_h_->ptr(),     sw_amax_->ptr(),   post_a_->ptr(),   post_ssa_->ptr(), post_ssh_->ptr(),
                  post_mh_->ptr(),  post_mn_->ptr()};
  record_rows(L, 1, b, prof);
}

// A list of 32 rows: the linears take all of them, every other launch 16 at a time, each half with its own Control and
// its own mailbox (record_rows' `each`). A half's attention partials are read before the other half writes them.
// A tree list (`tree`): the kernels that place or read a row's keys by its path take each row's TreeRow, last.
void MuseEngine::record_rows(l0::CmdList& L, uint32_t rows, const RowBufs& all, Prof* prof, bool shared, bool tree) {
  const uint32_t M = std::min(rows, kDflashM), halves = rows / M;
  const auto half_of = [&](uint32_t h) {
    RowBufs b = all;
    const auto on = [&](void*& p, size_t row_bytes) { p = static_cast<char*>(p) + size_t(h) * M * row_bytes; };
    on(b.h, size_t(d_.hidden) * 2);
    on(b.qv, size_t(q_n_loc()) * 2);
    on(b.g, size_t(q_n_loc()) * 2);
    on(b.attn_out, size_t(q_n_loc()) * 2);
    on(b.logits, size_t(vocab_loc()) * 4);
    on(b.argmax_part, size_t(argmax_groups()) * 2 * 4);
    on(b.sw_h, size_t(inter_loc()) * 2);
    on(b.sw_amax, size_t(inter_loc() / 256) * 4);
    on(b.post_a, size_t(d_.hidden) * 2);
    for (void** p : {&b.post_ssa, &b.post_ssh, &b.post_mh, &b.post_mn}) on(*p, size_t(d_.hidden / 256) * 4);
    return b;
  };
  // `launches` for each half: its buffers, its Control and its number. `part` holds the rows of a linear of part_n
  // outputs, `xq` those of one of xq_k inputs. beside: a half's launch waits for none of the other's.
  const auto each = [&](uint32_t part_n, uint32_t xq_k, auto&& launches) {
    for (uint32_t h = 0; h < halves; ++h) {
      RowBufs b = half_of(h);
      b.part = static_cast<char*>(all.part) + size_t(h) * M * part_n * 4;
      b.xq = static_cast<char*>(all.xq) + size_t(h) * M * xq_k * 2;
      launches(b, static_cast<char*>(ctrl_->ptr()) + size_t(h) * sizeof(Control), h);
    }
  };
  const auto beside = [&](uint32_t part_n, uint32_t xq_k, auto&& launches) {
    L.group([&] { each(part_n, xq_k, launches); });
  };
  auto launch = [&](l0::Kernel& k, const char* fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string ms = std::to_string(M);
  const std::string tp_sfx = is_tp() ? "_TP" : "";
  const std::string prep_s = "muse_prep_M" + ms + "_W2048_R8192" + tp_sfx;
  const std::string prep_g = kernels::kv_paged("muse_prep_M" + ms + "_W0" + tp_sfx);
  const std::string qkv_tag = is_tp() ? "Q16KV1" : "Q32KV2";
  const std::string attn_s = "muse_attn_M" + ms + "_T34_" + qkv_tag + "_W2048_R8192";
  const std::string attn_g =
      kernels::kv_paged("muse_attn_M" + ms + "_T" + std::to_string(kFullTgt) + "_" + qkv_tag + "_F");
  const std::string form = tree ? kTreeForm : "";
  const auto table = [&](uint32_t h) { return static_cast<char*>(tree_table_->ptr()) + size_t(h) * M * sizeof(TreeRow); };
  const size_t H = d_.hidden;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto tap = [&](uint32_t i) {
    if (M == 1 && taps_) L.copy(static_cast<char*>(taps_->ptr()) + size_t(i) * H * 2, all.h, H * 2);
  };

  // 3-phase multi-WG post-add + norm (26 WGs of 256 across all 26 Xe-cores for cold norm weights): 0.41-0.92 ms
  // across M=1..16 vs 1.75 ms for single-WG on 1 Xe-core. Under TP=2, phase 1 fuses the P2P mailbox all-reduce.
  const uint32_t pg = d_.hidden / 256;
  // The three phases as one launch, a work-group a row, where the build holds it: the same words.
  const std::string row_bin = "muse_post_row_M" + ms + tp_sfx;
  const bool post_row = std::filesystem::exists(kernels::path(row_bin));
  const auto post_add_half = [&](const RowBufs& b, uint32_t half, uint32_t ns, const void* post_w, const void* next_w) {
    void* const peer_mail = static_cast<char*>(peer_tp_landing_) + half * tp_mail_bytes(d_.hidden);
    if (post_row) {
      l0::Kernel& k = kernel(row_bin, is_tp() ? "muse_post_row_tp" : "muse_post_row");
      k.group_size(832);
      uint32_t a = 0;
      k.arg_ptr(a++, b.part);
      if (is_tp()) {
        k.arg_ptr(a++, peer_mail);
        k.arg_ptr(a++, static_cast<char*>(tp_landing_->ptr()) + half * tp_mail_bytes(d_.hidden));
        k.arg_ptr(a++, static_cast<char*>(tp_ctr_->ptr()) + half * tp_ctr_bytes(d_.hidden));
        k.arg_ptr(a++, tp_state_->ptr());
        k.arg(a++, tp::spin_rounds(tp::Wait::Word));
        k.arg(a++, tp_.rank);
      }
      k.arg_ptr(a++, post_w);
      k.arg_ptr(a++, b.h);
      k.arg_ptr(a++, next_w);
      k.arg_ptr(a++, b.xq);
      launch(k, is_tp() ? "tp all-reduce + post_a" : "post-add + norm", 1, M);
      return;
    }
    if (is_tp()) {
      l0::Kernel& ka = kernel(prep_s, "muse_post_a_tp");
      ka.group_size(128);
      ka.arg_ptr(0, b.part);
      ka.arg(1, ns);
      ka.arg_ptr(2, peer_mail);
      ka.arg_ptr(3, static_cast<char*>(tp_landing_->ptr()) + half * tp_mail_bytes(d_.hidden));
      ka.arg_ptr(4, static_cast<char*>(tp_ctr_->ptr()) + half * tp_ctr_bytes(d_.hidden));
      ka.arg_ptr(5, tp_state_->ptr());
      ka.arg(6, tp::spin_rounds(tp::Wait::Word));
      ka.arg(7, tp_.rank);
      ka.arg_ptr(8, b.post_a);
      ka.arg_ptr(9, b.post_ssa);
      launch(ka, "tp all-reduce + post_a", pg, M);
    } else {
      l0::Kernel& ka = kernel(prep_s, "muse_post_a");
      ka.group_size(256);
      ka.arg_ptr(0, b.part);
      ka.arg(1, ns);
      ka.arg_ptr(2, b.post_a);
      ka.arg_ptr(3, b.post_ssa);
      launch(ka, "post-add + norm", pg, M);
    }
    l0::Kernel& kh = kernel(prep_s, "muse_post_h");
    kh.group_size(256);
    kh.arg_ptr(0, b.post_a);
    kh.arg_ptr(1, b.post_ssa);
    kh.arg(2, pg);
    kh.arg_ptr(3, post_w);
    kh.arg_ptr(4, b.h);
    kh.arg_ptr(5, next_w);
    kh.arg_ptr(6, b.post_ssh);
    kh.arg_ptr(7, b.post_mh);
    kh.arg_ptr(8, b.post_mn);
    launch(kh, "post-add + norm", pg, M);
    l0::Kernel& kn = kernel(prep_s, "muse_post_norm_q");
    kn.group_size(256);
    kn.arg_ptr(0, b.h);
    kn.arg_ptr(1, next_w);
    kn.arg_ptr(2, b.post_ssh);
    kn.arg_ptr(3, b.post_mh);
    kn.arg_ptr(4, b.post_mn);
    kn.arg(5, pg);
    kn.arg_ptr(6, b.xq);
    launch(kn, "post-add + norm", pg, M);
  };
  const auto post_add = [&](const void* post_w, const void* next_w) {
    const auto half = [&](const RowBufs& b, char*, uint32_t h) { post_add_half(b, h, 1u, post_w, next_w); };
    if (post_row)
      beside(uint32_t(H), uint32_t(H), half);
    else
      each(uint32_t(H), uint32_t(H), half);
  };

  if (is_tp()) L.copy(ctrl_->ptr(), ctrl_in_host_->ptr(), halves * sizeof(Control));
  if (tree) L.copy(tree_table_->ptr(), tree_host_->ptr(), rows * sizeof(TreeRow));
  beside(uint32_t(H), uint32_t(H), [&](const RowBufs& b, char* ctrl, uint32_t) {
    l0::Kernel& emb = kernel(prep_s, "muse_embed");
    emb.group_size(512);
    emb.arg_ptr(0, ctrl + (M > 8 ? offsetof(Control, wide_cur) : offsetof(Control, cur_token)));
    emb.arg_ptr(1, emb_codes_->ptr());
    emb.arg_ptr(2, emb_scale_->ptr());
    emb.arg_ptr(3, emb_offset_->ptr());
    emb.arg_ptr(4, b.h);
    launch(emb, "embed + norm", 1, M);
  });
  tap(0);
  beside(uint32_t(H), uint32_t(H), [&](const RowBufs& b, char*, uint32_t) {
    l0::Kernel& nq = kernel(prep_s, "muse_norm_q");
    nq.group_size(512);
    nq.arg_ptr(0, b.h);
    nq.arg_ptr(1, norm_at(0, 0));
    nq.arg_ptr(2, b.xq);
    launch(nq, "embed + norm", 1, M);
  });

  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    gemv(L, ly.lin[0], all.xq, prof, "gemv q|k|v|g", rows, all.part);
    // every row's K and V are written before a row reads them
    beside(qkvg_n_loc(), q_n_loc(), [&](const RowBufs& b, char* ctrl, uint32_t h) {
      l0::Kernel& ap = kernel((sl ? prep_s : prep_g) + form, "muse_attn_prep");
      ap.group_size(128);
      ap.arg_ptr(0, ctrl);
      ap.arg_ptr(1, b.part);
      ap.arg(2, 1u);
      ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
      ap.arg_ptr(4, b.qv);
      ap.arg_ptr(5, ly.k->ptr());
      ap.arg_ptr(6, ly.v->ptr());
      ap.arg_ptr(7, b.g);
      if (!sl) ap.arg_ptr(8, pages_ptr());
      if (tree) ap.arg_ptr(sl ? 8 : 9, table(h));
      launch(ap, "attn prep", 2 * q_heads_loc() + 2 * kv_heads_loc(), M);
    });
    // shared: a global layer's K/V unpacked once a work-group for all M rows (shares_blocks()).
    const bool use_shared = !sl && shared;
    each(qkvg_n_loc(), q_n_loc(), [&](const RowBufs& b, char* ctrl, uint32_t h) {
      l0::Kernel& dec = kernel((sl ? attn_s : attn_g) + form, use_shared ? "muse_attn_decode_shared" : "muse_attn_decode");
      dec.group_size(use_shared ? 32u * M : 32u);
      dec.arg_ptr(0, ctrl);
      dec.arg_ptr(1, b.qv);
      dec.arg_ptr(2, ly.k->ptr());
      dec.arg_ptr(3, ly.v->ptr());
      if (sl) {
        dec.arg_ptr(4, b.attn_acc);
        dec.arg_ptr(5, b.attn_ms);
      } else {
        dec.arg_ptr(4, ly.kv_so->ptr());
        dec.arg_ptr(5, b.attn_acc);
        dec.arg_ptr(6, b.attn_ms);
        dec.arg_ptr(7, pages_ptr());
      }
      if (tree) dec.arg_ptr(sl ? 6 : 8, table(h));
      const uint32_t blocks = sl ? kSlidingTgt : M <= 2 ? kFullGroups / kv_heads_loc() : kFullTgt;
      launch(dec, sl ? "attn sliding" : "attn global", kv_heads_loc(), blocks, use_shared ? 1u : M);
      if (sl) {
        l0::Kernel& red = kernel(attn_s, "muse_attn_reduce_gate_q");
        red.group_size(q_heads_loc() * 32u);
        red.arg_ptr(0, ctrl);
        red.arg_ptr(1, b.attn_acc);
        red.arg_ptr(2, b.attn_ms);
        red.arg_ptr(3, b.g);
        red.arg_ptr(4, b.xq);
        launch(red, "attn reduce + gate", 1, M);
      } else {
        l0::Kernel& red = kernel(attn_g, "muse_attn_reduce_gate_h2");
        red.group_size(64);
        red.arg_ptr(0, ctrl);
        red.arg_ptr(1, b.attn_acc);
        red.arg_ptr(2, b.attn_ms);
        red.arg_ptr(3, b.g);
        red.arg_ptr(4, b.attn_out);
        red.arg_ptr(5, b.sw_amax);
        launch(red, "attn reduce + gate", 2u * q_heads_loc(), M);
        l0::Kernel& qr = kernel(prep_s, "muse_quant_row");
        qr.group_size(256);
        qr.arg_ptr(0, b.attn_out);
        qr.arg_ptr(1, b.sw_amax);
        qr.arg(2, 2u * q_heads_loc());
        qr.arg(3, q_n_loc());
        qr.arg_ptr(4, b.xq);
        launch(qr, "attn reduce + gate", q_n_loc() / 256u, M);
      }
    });
    gemv(L, ly.lin[1], all.xq, prof, "gemv o_proj", rows, all.part);
    post_add(norm_at(l, 1), norm_at(l, 2));
    gemv(L, ly.lin[2], all.xq, prof, "gemv gate|up", rows, all.part);
    beside(2 * inter_loc(), inter_loc(), [&](const RowBufs& b, char*, uint32_t) {
      l0::Kernel& sw = kernel(prep_s, "muse_swiglu_q_sg");
      sw.group_size(1024);
      sw.arg_ptr(0, b.part);
      sw.arg_ptr(1, b.xq);
      launch(sw, "swiglu", 1, M);
    });
    gemv(L, ly.lin[3], all.xq, prof, "gemv down", rows, all.part);
    post_add(norm_at(l, 3), l + 1 < d_.layers ? norm_at(l + 1, 0) : final_norm_->ptr());
    tap(l + 1);
    if (drafter_) {
      const auto& tl = drafter_->desc().taps;
      for (uint32_t ti = 0; ti < tl.size(); ++ti) {
        if (tl[ti] == l) {
          beside(uint32_t(H), uint32_t(H), [&](const RowBufs& b, char*, uint32_t h) {
            l0::Kernel& tc = kernel("muse_df_embed", "muse_df_tap_copy");
            tc.group_size(256);
            tc.arg_ptr(0, b.h);
            tc.arg_ptr(1, drafter_->step_taps_ptr());
            tc.arg(2, ti);
            tc.arg(3, uint32_t(tl.size()));
            tc.arg(4, h * M);
            launch(tc, "dflash tap", (d_.hidden + 255u) / 256u, M);
          });
          break;
        }
      }
    }
  }
  gemv(L, head_, all.xq, prof, "gemv lm_head", rows, all.part);
  each(vocab_loc(), uint32_t(H), [&](const RowBufs& b, char* ctrl, uint32_t) {
    l0::Kernel& hd = kernel(prep_s, "muse_head");
    hd.group_size(256);
    hd.arg_ptr(0, b.part);
    hd.arg(1, 1u);
    hd.arg_ptr(2, b.logits);
    launch(hd, "head + argmax", (vocab_loc() + 255) / 256, M);
    if (is_tp()) {
      const std::string abin =
          (M > 8 ? "muse_tp_argmax_W16_B" : "muse_tp_argmax_B") + std::to_string(tp_.rank * vocab_loc());
      l0::Kernel& a1 = kernel(abin, "tp_argmax_stage1");
      a1.group_size(256);
      a1.arg_ptr(0, b.logits);
      a1.arg_ptr(1, b.argmax_part);
      launch(a1, "head + argmax", argmax_groups(), M);
      l0::Kernel& a2 = kernel(abin, "tp_argmax_stage2");
      a2.group_size(256);
      a2.arg_ptr(0, ctrl);
      a2.arg_ptr(1, b.argmax_part);
      launch(a2, "head + argmax", 1, 1);
    } else {
      l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
      a1.group_size(256);
      a1.arg_ptr(0, b.logits);
      a1.arg_ptr(1, b.argmax_part);
      launch(a1, "head + argmax", argmax_groups(), M);
      l0::Kernel& a2 = kernel(M > 8 ? "muse_argmax_stage2_W16" : "muse_argmax_stage2", "argmax_stage2");
      a2.group_size(256);
      a2.arg_ptr(0, ctrl);
      a2.arg_ptr(1, b.argmax_part);
      launch(a2, "head + argmax", 1, 1);
    }
  });
  if (is_tp()) {
    L.copy(ctrl_out_host_->ptr(), ctrl_->ptr(), halves * sizeof(Control));
    L.copy(tp_state_host_->ptr(), tp_state_->ptr(), tp_state_->size());
  }
  L.close();
}

void MuseEngine::ensure_verify_scratch() {
  if (verify_bufs_) return;
  const uint32_t kMaxM = seqs_ > 1 ? kRowsMost : kDflashM;
  auto vb = std::make_unique<VerifyBufs>();
  vb->h = up(nullptr, size_t(kMaxM) * d_.hidden * 2);
  vb->xq = up(nullptr, size_t(kMaxM) * inter_loc() * 2);
  const size_t part = std::max({size_t(2) * qkvg_n_loc(), size_t(4) * d_.hidden, size_t(2) * inter_loc(),
                                size_t(4) * vocab_loc()});
  vb->part = up(nullptr, part * kMaxM * 4);
  vb->qv = up(nullptr, size_t(kMaxM) * q_n_loc() * 2);
  vb->g = up(nullptr, size_t(kMaxM) * q_n_loc() * 2);
  vb->attn_acc = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, kFullTgt) * kDflashM * d_.head_dim * 4);
  vb->attn_ms = up(nullptr, size_t(q_heads_loc()) * std::max(kSlidingTgt, kFullTgt) * kDflashM * 8);
  vb->attn_out = up(nullptr, size_t(kMaxM) * q_n_loc() * 2);
  vb->logits = up(nullptr, size_t(kMaxM) * vocab_loc() * 4);
  vb->argmax_part = up(nullptr, size_t(kMaxM) * argmax_groups() * 2 * 4);
  vb->sw_h = up(nullptr, size_t(kMaxM) * inter_loc() * 2);
  vb->sw_amax = up(nullptr, size_t(kMaxM) * (inter_loc() / 256) * 4);
  vb->post_a = up(nullptr, size_t(kMaxM) * d_.hidden * 2);
  vb->post_ssa = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_ssh = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_mh = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  vb->post_mn = up(nullptr, size_t(kMaxM) * (d_.hidden / 256) * 4);
  verify_bufs_ = std::move(vb);
  tree_table_ = up(nullptr, kMaxM * sizeof(TreeRow));
  tree_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, tree_table_->size());
}

void MuseEngine::verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  verify_spec(ids, logits_out);
  commit_spec(uint32_t(ids.size()));
}

void MuseEngine::attach_drafter(const std::string& draft_snapshot, bool pairs) {
  if (drafter_) throw std::runtime_error("muse: drafter already attached");
  // Read mask token row (id 201818) from device embed_tokens and dequantize raw bf16((q + o) * s) -> fp32.
  const std::string dir = loader::resolve_snapshot(draft_snapshot);
  const model::DFlashDesc df = model::dflash_desc_from_config(loader::read_json(dir + "config.json"));
  model::check_muse_dflash2(df);
  const uint32_t H = d_.hidden, G = H / d_.group;
  std::vector<uint8_t> codes(H / 2);
  std::vector<uint16_t> scale(G), offset(G);
  imm_.copy(codes.data(), static_cast<const uint8_t*>(emb_codes_->ptr()) + size_t(df.mask_id) * (H / 2), H / 2);
  imm_.copy(scale.data(), static_cast<const uint16_t*>(emb_scale_->ptr()) + size_t(df.mask_id) * G, G * 2);
  imm_.copy(offset.data(), static_cast<const uint16_t*>(emb_offset_->ptr()) + size_t(df.mask_id) * G, G * 2);
  std::vector<float> mask_row(H);
  for (uint32_t i = 0; i < H; ++i) {
    const uint8_t b = codes[i >> 1];
    const float q = float((i & 1u) ? (b >> 4) : (b & 0xFu));
    const float s = common::f16_to_f32(scale[i / d_.group]);
    const float o = common::f16_to_f32(offset[i / d_.group]);
    mask_row[i] = common::bf16_to_f32(common::f32_to_bf16((q + o) * s));
  }
  MuseDFlash::TargetView tv;
  tv.ctrl = ctrl_->ptr();
  tv.emb_codes = emb_codes_->ptr();
  tv.emb_scale = emb_scale_->ptr();
  tv.emb_offset = emb_offset_->ptr();
  tv.head_codes = head_.codes->ptr();
  tv.head_scale = head_.scale->ptr();
  tv.head_offset = head_.offset->ptr();
  tv.head_K = head_.K;
  tv.head_N = head_.N;
  tv.tp_rank = tp_.rank;
  tv.tp_world = tp_.world;
  if (is_tp()) {
    tv.ctrl_in_host = ctrl_in_host_->ptr();
    tv.tp_state = tp_state_->ptr();
    tv.tp_state_host = tp_state_host_->ptr();
    tv.tp_state_bytes = tp_state_->size();
  }
  tv.mask_row = std::move(mask_row);
  tv.pairs = pairs || takes_trees(kDflashM);
  drafter_ = std::make_unique<MuseDFlash>(ctx_, q_, imm_, dir, tv, seqs_);
  vram_used_ += drafter_->device_bytes();
  // Record dedicated M=1 step list with tap copies and clear cached verify lists so tap copies are included.
  for (auto* lists : {&verify_lists_, &shared_verify_lists_, &tree_lists_, &shared_tree_lists_}) lists->clear();
  tap_list_ = std::make_unique<l0::CmdList>(l0::CmdList::regular_grouped(ctx_));
  record(*tap_list_, nullptr);
}

void MuseEngine::select_slot(uint32_t slot) {
  if (slot >= seqs_) throw std::out_of_range("muse: slot out of range");
  cur_slot_ = slot;
  if (drafter_) drafter_->select_slot(slot);
}

void* MuseEngine::ring_k(uint32_t l, uint32_t s) const {
  return static_cast<uint8_t*>(layers_[l].k->ptr()) + size_t(s) * kRing * kv_n_loc() * 2;
}

void* MuseEngine::ring_v(uint32_t l, uint32_t s) const {
  return static_cast<uint8_t*>(layers_[l].v->ptr()) + size_t(s) * kRing * kv_n_loc() * 2;
}

l0::CmdList& MuseEngine::ensure_verify_list(uint32_t M, bool shared, bool tree) {
  ensure_verify_scratch();
  auto& cache = tree ? (shared ? shared_tree_lists_ : tree_lists_) : shared ? shared_verify_lists_ : verify_lists_;
  auto it = cache.find(M);
  if (it != cache.end()) return it->second;
  l0::CmdList L = l0::CmdList::regular_grouped(ctx_);
  const RowBufs b{verify_bufs_->h->ptr(),        verify_bufs_->xq->ptr(),          verify_bufs_->part->ptr(),
                  verify_bufs_->qv->ptr(),       verify_bufs_->g->ptr(),           verify_bufs_->attn_acc->ptr(),
                  verify_bufs_->attn_ms->ptr(),  verify_bufs_->attn_out->ptr(),    verify_bufs_->logits->ptr(),
                  verify_bufs_->argmax_part->ptr(), verify_bufs_->sw_h->ptr(),     verify_bufs_->sw_amax->ptr(),
                  verify_bufs_->post_a->ptr(),   verify_bufs_->post_ssa->ptr(),    verify_bufs_->post_ssh->ptr(),
                  verify_bufs_->post_mh->ptr(),  verify_bufs_->post_mn->ptr()};
  record_rows(L, M, b, nullptr, shared, tree);
  return cache.emplace(M, std::move(L)).first->second;
}

std::vector<ze_command_list_handle_t> MuseEngine::step_lists(l0::CmdList& list, uint32_t M) {
  std::vector<ze_command_list_handle_t> h{list.handle()};
  last_rows_ = M;
  StepTopLogits& top = M > 1 ? top_rows_ : top_one_;
  top.drop();
  if (!rows_top_ || !top_) return h;
  const l0::Mem& logits = M > 1 ? *verify_bufs_->logits : *logits_;
  const l0::Mem& scratch = M > 1 ? *verify_bufs_->attn_acc : *attn_acc_;
  if (l0::CmdList* l = top.list(ctx_, *top_, logits.ptr(), logits.size(), M, scratch.ptr(), scratch.size()))
    h.push_back(l->handle());
  return h;
}

void MuseEngine::execute(l0::CmdList& list, uint32_t M, const std::vector<RowRun>* rows) {
  if (held_.on_cards()) draft_end();
  std::vector<ze_command_list_handle_t> h = step_lists(list, M);
  if (rows) {
    if (!rows_out_) {
      ctrl_out_host_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, 2 * sizeof(Control));
      rows_out_.emplace(l0::CmdList::regular(ctx_));
      rows_out_->copy(ctrl_out_host_->ptr(), ctrl_->ptr(), 2 * sizeof(Control));
      rows_out_->close();
    }
    h.push_back(rows_out_->handle());
  }
  q_.execute(uint32_t(h.size()), h.data(), &fence_);
  if (drafter_) drafter_->project_step(M);
  std::exception_ptr behind;   // thrown once the step has ended
  if (rows && held_.at == HeldDraft::At::Asked) {
    try {
      submit_behind(*rows);
    } catch (...) {
      behind = std::current_exception();
    }
  }
  fence_.wait();
  if (behind) std::rethrow_exception(behind);
}

// --- the next round's draft behind the running row step (runtime/held_draft.h) --------------------------------------
bool MuseEngine::draft_behind(const std::vector<DraftRun>& runs) {
  draft_end();
  std::vector<uint32_t> ks;
  for (const DraftRun& r : runs) ks.push_back(r.k);
  if (draft_pass_rows(ks) == 0) return false;
  held_ = {.at = HeldDraft::At::Asked};
  held_runs_ = runs;
  return true;
}

std::vector<MuseDFlash::SlotRows> MuseEngine::most_rows(const std::vector<RowRun>& runs,
                                                        const std::vector<DraftRun>& drafts) const {
  std::vector<MuseDFlash::SlotRows> most;
  uint32_t row = 0;
  for (const RowRun& r : runs) {
    if (std::ranges::find(drafts, r.slot, &DraftRun::slot) != drafts.end())
      most.push_back({r.slot, slots_[r.slot].pos, uint32_t(r.ids.size()), row});
    row += uint32_t(r.ids.size());
  }
  return most;
}

std::vector<ze_command_list_handle_t> MuseEngine::behind_lists(const std::vector<MuseDFlash::SlotRows>& most,
                                                               const std::vector<MuseDFlash::SlotDraft>& drafts, bool trees) {
  std::vector<ze_command_list_handle_t> h = drafter_->behind_lists(most, drafts);   // the last moves have ended too
  held_moves_ = trees;
  if (!trees) return h;
  if (!moves_) record_moves();
  h.insert(h.begin(), moves_->list().handle());
  return h;
}

void MuseEngine::behind_fill(const std::vector<MuseDFlash::SlotRows>& most, const std::vector<MuseDFlash::SlotRows>& kept,
                             const std::vector<MuseDFlash::SlotDraft>& drafts, bool none) {
  if (none && moves_) moves_->clear();
  if (held_moves_) moves_->fill();
  drafter_->behind_fill(most, kept, drafts, none);
}

void MuseEngine::submit_behind(const std::vector<RowRun>& runs) {
  held_.at = HeldDraft::At::None;
  held_most_ = most_rows(runs, held_runs_);
  held_kept_.clear();
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&ctx_});
  std::vector<ze_command_list_handle_t> h = behind_lists(held_most_, slot_drafts(held_runs_), has_trees(runs));
  h.insert(h.begin(), gate_->list(0));
  if (!held_fence_) held_fence_.emplace(q_);
  gate_->shut();
  q_.execute(uint32_t(h.size()), h.data(), &*held_fence_);
  held_.at = HeldDraft::At::Shut;
}

void MuseEngine::release_draft(const std::vector<DraftRun>& runs, bool empty) {
  if (!draft_shut()) throw std::logic_error("muse: no draft waits behind the row step");
  if (const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
        behind_fill(held_most_, held_kept_, slot_drafts(none ? held_runs_ : runs), none);
      })) {
    draft_end();
    std::rethrow_exception(err);
  }
}

void MuseEngine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(held_runs_, true);
  if (std::exchange(held_.at, HeldDraft::At::None) == HeldDraft::At::Runs) held_fence_->wait();
}

void MuseEngine::recommit(uint32_t slot, uint32_t fewer) {
  draft_end();
  slots_.at(slot).pos -= fewer;
}

void MuseEngine::read_rows(uint32_t r0, uint32_t n, float* dst) {
  const float* from = rows_logits() + size_t(r0) * d_.vocab;
  const size_t bytes = size_t(n) * d_.vocab * sizeof(float);
  if (draft_shut()) gate_->read(0, dst, from, bytes);
  else imm_.copy(dst, from, bytes);
}

bool MuseEngine::read_top_rows(uint32_t r0, uint32_t n, uint32_t* ids, float* logits) {
  const StepTopLogits& top = last_rows_ > 1 ? top_rows_ : top_one_;
  if (!top.has(r0 + n)) return false;
  top.take(*top_, r0, n, 0, ids, logits, kTopLogits);
  return true;
}

const dflash::DFlashDraftOut& MuseEngine::propose(uint32_t anchor, uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("muse: propose called without attached drafter");
  draft_end();
  return drafter_->draft(anchor, cur().pos, k, temperature, seed);
}

std::vector<MuseDFlash::SlotDraft> MuseEngine::slot_drafts(const std::vector<DraftRun>& runs) const {
  if (!drafter_) throw std::runtime_error("muse: draft_rows called without attached drafter");
  std::vector<MuseDFlash::SlotDraft> out;
  for (const DraftRun& r : runs) out.push_back({r.slot, r.anchor, slots_.at(r.slot).pos, r.k, r.temperature, r.seed});
  return out;
}

void MuseEngine::draft_rows(const std::vector<DraftRun>& runs) {
  draft_end();
  const std::vector<MuseDFlash::SlotDraft> drafts = slot_drafts(runs);
  drafter_->draft_rows(drafts);
}

void MuseEngine::verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse: verify expects 1..16 ids");
  if (cur().pos + n > max_len_) throw std::out_of_range("muse: verify past max_len");
  need_pages(cur_slot_, cur().pos + n, cur().pos, "verify");
  logits_out.resize(size_t(n) * d_.vocab);
  cur().spec_verified_n = n;
  if (n == 1) {
    Control c{};
    c.pos = cur().pos;
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (seqs_ > 1) {
      c.deep_cur[0] = cur().pos;
      c.deep_cur[16] = cur_slot_;
      c.deep_cur[32] = kv_stride();
    }
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    execute(tap_list_ ? *tap_list_ : list_, 1);
    read_logits(logits_out);
    cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + 1);
    return;
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  l0::CmdList& vl = ensure_verify_list(M, shares_blocks(M, cur().pos, cur().pos + n - 1));
  Control c{};
  c.pos = cur().pos;
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (seqs_ > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = cur().pos + i;
      c.deep_cur[16 + i] = cur_slot_;
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = cur().pos;
      c.deep_cur[16 + i] = cur_slot_;
    }
    c.deep_cur[32] = kv_stride();
  }
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  execute(vl, M);
  imm_.copy(logits_out.data(), verify_bufs_->logits->ptr(), size_t(n) * d_.vocab * sizeof(float));
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + n);
}

std::vector<uint32_t> MuseEngine::verify_spec_greedy(const std::vector<uint32_t>& ids) {
  const uint32_t n = uint32_t(ids.size());
  if (n == 0 || n > 16) throw std::invalid_argument("muse: verify expects 1..16 ids");
  if (cur().pos + n > max_len_) throw std::out_of_range("muse: verify past max_len");
  need_pages(cur_slot_, cur().pos + n, cur().pos, "verify");
  cur().spec_verified_n = n;
  if (n == 1) {
    Control c{};
    c.pos = cur().pos;
    c.n_active = 1;
    c.cur_token[0] = ids[0];
    if (seqs_ > 1) {
      c.deep_cur[0] = cur().pos;
      c.deep_cur[16] = cur_slot_;
      c.deep_cur[32] = kv_stride();
    }
    imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
    execute(tap_list_ ? *tap_list_ : list_, 1);
    imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
    cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + 1);
    return {c.out_token[0]};
  }
  uint32_t M = 2;
  while (M < n) M <<= 1;
  l0::CmdList& vl = ensure_verify_list(M, shares_blocks(M, cur().pos, cur().pos + n - 1));
  Control c{};
  c.pos = cur().pos;
  c.n_active = n;
  uint32_t* tok_dst = M > 8 ? c.wide_cur : c.cur_token;
  for (uint32_t i = 0; i < n; ++i) tok_dst[i] = ids[i];
  for (uint32_t i = n; i < M; ++i) tok_dst[i] = ids[0];
  if (seqs_ > 1) {
    for (uint32_t i = 0; i < n; ++i) {
      c.deep_cur[i] = cur().pos + i;
      c.deep_cur[16 + i] = cur_slot_;
    }
    for (uint32_t i = n; i < M; ++i) {
      c.deep_cur[i] = cur().pos;
      c.deep_cur[16 + i] = cur_slot_;
    }
    c.deep_cur[32] = kv_stride();
  }
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  execute(vl, M);
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos + n);
  const uint32_t* out_src = M > 8 ? c.wide_out : c.out_token;
  return std::vector<uint32_t>(out_src, out_src + n);
}

void MuseEngine::commit_spec(uint32_t keep_n) {
  if (keep_n == 0 || keep_n > cur().spec_verified_n)
    throw std::invalid_argument("muse: commit_spec keep_n out of range");
  draft_end();
  if (drafter_) drafter_->commit({{cur_slot_, cur().pos, keep_n, 0}});
  cur().pos += keep_n;
  cur().spec_verified_n = 0;
  Control c{};
  c.pos = cur().pos;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
}

MuseEngine::RowsCall MuseEngine::place_rows(const std::vector<RowRun>& runs, std::span<const uint32_t> at,
                                            uint32_t max_len, uint32_t max_rows, uint32_t stride) {
  RowsCall call;
  for (const RowRun& r : runs) {
    if (r.slot >= at.size()) throw std::out_of_range("muse: verify_rows slot out of range");
    if (r.ids.empty()) throw std::invalid_argument("muse: verify_rows empty run");
    if (at[r.slot] + uint32_t(r.ids.size()) > max_len)
      throw std::out_of_range("muse: verify_rows past max_len");
    if (!r.parent.empty() && (r.parent.size() != r.ids.size() || r.ids.size() > kDflashM))
      throw std::invalid_argument("muse: verify_rows expects a parent for each of a tree's 1..16 rows");
    call.tree = call.tree || !is_chain(r.parent);
    call.total += uint32_t(r.ids.size());
  }
  if (call.total == 0 || call.total > max_rows)
    throw std::invalid_argument("muse: verify_rows expects 1.." + std::to_string(max_rows) + " total rows");
  while (call.M < call.total || (call.tree && call.M < 8)) call.M <<= 1;   // trees have lists of 8 rows and more
  const uint32_t per = std::min(call.M, kDflashM);   // a Control's rows
  uint32_t row = 0;
  const auto put = [&](uint32_t id, uint32_t pos, uint32_t slot) {
    Control& c = call.ctrl[row / per];
    const uint32_t i = row++ % per;
    (call.M > 8 ? c.wide_cur : c.cur_token)[i] = id;
    c.deep_cur[i] = pos;
    c.deep_cur[16 + i] = slot;
  };
  for (const RowRun& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    if (call.tree) {   // a chain beside a tree has a table too
      std::vector<uint8_t> line(n);
      for (uint32_t j = 1; j < n; ++j) line[j] = uint8_t(j - 1);
      runtime::tree_rows(r.parent.empty() ? line : r.parent, &call.table[row]);
    }
    for (uint32_t j = 0; j < n; ++j) {   // a row's position is its depth's
      const uint32_t depth = call.tree ? call.table[row].depth : j;
      call.deepest = std::max(call.deepest, depth);
      put(r.ids[j], at[r.slot] + depth, r.slot);
    }
  }
  while (row < call.M) put(runs[0].ids[0], at[runs[0].slot], runs[0].slot);
  for (uint32_t h = 0; h < call.M / per; ++h) {
    call.ctrl[h].n_active = std::min(per, call.total - h * per);
    call.ctrl[h].deep_cur[32] = stride;
  }
  return call;
}

MuseEngine::RowsCall MuseEngine::rows_call(const std::vector<RowRun>& runs) const {
  std::vector<uint32_t> at;
  for (const SlotState& s : slots_) at.push_back(s.pos);
  RowsCall call = place_rows(runs, at, max_len_, max_rows(), kv_stride());
  if (call.tree && !takes_trees(call.M))
    throw std::invalid_argument("muse: verify_rows: no kernels for draft trees in a list of " + std::to_string(call.M) +
                                " rows");
  // one request's rows, a run of positions
  call.shared = runs.size() == 1 && call.M <= kDflashM &&
                shares_blocks(call.M, at[runs[0].slot], at[runs[0].slot] + call.deepest);
  return call;
}

void MuseEngine::note_rows(const std::vector<RowRun>& runs) {
  for (const RowRun& r : runs) {
    SlotState& st = slots_[r.slot];
    st.kv_dirty_pos = std::max(st.kv_dirty_pos, st.pos + uint32_t(r.ids.size()));
    st.spec_verified_n = uint32_t(r.ids.size());
  }
}

void MuseEngine::stage_tree(const RowsCall& call) {
  if (call.tree) std::memcpy(tree_host_->ptr(), call.table.data(), tree_host_->size());
}

std::vector<uint32_t> MuseEngine::verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out) {
  RowsCall call = rows_call(runs);
  for (const RowRun& r : runs)
    need_pages(r.slot, slots_[r.slot].pos + uint32_t(r.ids.size()), slots_[r.slot].pos, "verify_rows");
  note_rows(runs);
  l0::CmdList& vl = ensure_verify_list(call.M, call.shared, call.tree);
  stage_tree(call);
  imm_.copy(ctrl_->ptr(), call.ctrl.data(), call.bytes());
  execute(vl, call.M, &runs);
  std::memcpy(call.ctrl.data(), ctrl_out_host_->ptr(), call.bytes());
  if (logits_out) {
    logits_out->resize(size_t(call.total) * d_.vocab);
    imm_.copy(logits_out->data(), verify_bufs_->logits->ptr(), size_t(call.total) * d_.vocab * sizeof(float));
  }
  std::vector<uint32_t> ids(call.total);
  for (uint32_t i = 0; i < call.total; ++i) ids[i] = call.out(call.ctrl.data(), i).id;
  return ids;
}

void MuseEngine::record_moves() {
  moves_ = std::make_unique<RowMover>(ctx_);
  std::vector<void*> rings, codes, scales;   // of one row size each
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const Layer& ly = layers_[l];
    for (void* p : {ly.k->ptr(), ly.v->ptr()}) (d_.is_sliding(l) ? rings : codes).push_back(p);
    if (!d_.is_sliding(l)) scales.push_back(ly.kv_so->ptr());
  }
  const auto kind = [&](std::vector<void*> bufs, size_t row) { return moves_->kind(std::move(bufs), row, row); };
  move_ring_ = kind(std::move(rings), ring_row());
  move_codes_ = kind(std::move(codes), codes_row());
  move_scales_ = kind(std::move(scales), scales_row());
  move_draft_ = kind(drafter_->step_rows(), drafter_->step_row_bytes());
  moves_->record();
}

MuseEngine::RowPlace MuseEngine::row_place(uint32_t slot, uint32_t pos, std::span<const uint32_t> held) {
  if (pos / kKvPage >= held.size()) throw std::out_of_range("muse: a row past its request's pages");
  return {uint64_t(slot) * kRing + pos % kRing, uint64_t(held[pos / kKvPage]) * kKvPage + pos % kKvPage};
}

void MuseEngine::add_moves(const CommitRun& r) {
  path_moves(r.path, [&](uint32_t from, uint32_t to) {
    if (!moves_) record_moves();
    const uint32_t pos = slots_[r.slot].pos;
    const RowPlace a = row_place(r.slot, pos + from, pool_.pages_of(r.slot)),
                   b = row_place(r.slot, pos + to, pool_.pages_of(r.slot));
    moves_->add(r.slot, move_ring_, a.ring * ring_row(), b.ring * ring_row());
    moves_->add(r.slot, move_codes_, a.pool * codes_row(), b.pool * codes_row());
    moves_->add(r.slot, move_scales_, a.pool * scales_row(), b.pool * scales_row());
    moves_->add(r.slot, move_draft_, drafter_->step_row_at(r.row_off + from), drafter_->step_row_at(r.row_off + to));
  });
}

std::vector<MuseDFlash::SlotRows> MuseEngine::kept_rows(const std::vector<CommitRun>& runs) {
  std::vector<MuseDFlash::SlotRows> rows;
  for (const CommitRun& r : runs) {
    add_moves(r);
    rows.push_back({r.slot, slots_[r.slot].pos, r.keep_n, r.row_off});
  }
  return rows;
}

void MuseEngine::store_kept(const std::vector<CommitRun>& runs) {
  const std::vector<MuseDFlash::SlotRows> rows = kept_rows(runs);
  if (moves_ && !moves_->empty()) {
    drafter_->commit_wait();   // the moves before these have read their tables
    moves_->fill();
    q_.execute(moves_->list());   // the drafter's store runs behind it, with the fence of both
  }
  drafter_->commit(rows);
}

void MuseEngine::commit_rows(const std::vector<CommitRun>& runs) {
  check_commit(runs);
  if (draft_shut()) {
    for (const MuseDFlash::SlotRows& r : kept_rows(runs)) held_kept_.push_back(r);   // the draft that waits stores them first
  } else if (drafter_) {
    draft_end();
    store_kept(runs);
  }
  for (const CommitRun& r : runs) {
    slots_[r.slot].pos += r.keep_n;
    slots_[r.slot].spec_verified_n = 0;
  }
}

void MuseEngine::check_commit(const std::vector<CommitRun>& runs) const {
  for (const CommitRun& r : runs) {
    if (r.slot >= seqs_) throw std::out_of_range("muse: commit_rows slot out of range");
    const uint32_t verified = slots_[r.slot].spec_verified_n;
    if (r.keep_n == 0 || (verified > 0 && r.keep_n > verified))
      throw std::invalid_argument("muse: commit_rows keep_n out of range");
    if (r.path.empty()) continue;
    if (!drafter_ || r.path.size() != r.keep_n || r.path[0] != 0 || !std::ranges::is_sorted(r.path, std::less_equal<>{}) ||
        r.path.back() >= verified)
      throw std::invalid_argument("muse: commit_rows expects a path of keep_n verified rows, the anchor's first");
  }
}

void MuseEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (m && (!m->pos.empty() || m->shift != 0))
    throw std::invalid_argument("muse: PromptMedia must carry 1D image rows only (no M-RoPE positions)");
  cur().media = std::move(m);
}

void MuseEngine::record_chunk(l0::CmdList& L, std::span<const PassRun> runs, uint32_t C, Prof* prof,
                              const std::vector<MediaSlice>& media_slices) {
  auto launch = [&](l0::Kernel& k, const std::string& fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M4096_W2048_R8192", prep_g = kernels::kv_paged("muse_prep_M4096_W0");
  const std::string prep_i8 = "muse_prep_M4096_I8";
  const uint32_t H = d_.hidden, Mp = (C + 255) / 256 * 256, Mp128 = (C + 127) / 128 * 128,
                 Mp64 = (C + 63) / 64 * 64;
  // Short chunks (direct_rows) under l0: direct on-the-fly FQ4 GEMM (zero dequant, zero pf_w_). Under l0-int8, W4A8
  // runs at every chunk width (2.1-2.5x faster than direct FQ4 on C = 32..320 and chunk-width deterministic).
  const bool direct_fq4 = C <= direct_rows(1) && !pf_w4a8_;
  const bool use_w4a8 = pf_w4a8_;
  const std::string flash_s = "muse_pf_attn_Q32KV2_W2048_R8192";
  const std::string flash_g = "muse_pf_attn_Q32KV2_F";
  const std::string flash_g_split = "muse_pf_attn_Q32KV2_F_SPLIT";
  const uint32_t Mp_i8 = Mp128;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto linear = [&](Linear& w, uint32_t lda, const std::string& name) {
    if (direct_fq4) {
      l0::Kernel& gm = kernel(direct_bin(Mp64), "muse_pf_gemm_fq4");
      gm.group_size(64);
      gm.arg_ptr(0, pf_xq_->ptr());
      gm.arg_ptr(1, w.codes->ptr());
      gm.arg_ptr(2, w.scale->ptr());
      gm.arg_ptr(3, w.offset->ptr());
      gm.arg_ptr(4, pf_part_->ptr());
      gm.arg(5, Mp64);
      gm.arg(6, w.K);
      gm.arg(7, w.N);
      gm.arg(8, lda);
      gm.arg(9, w.N);
      launch(gm, "gemm " + name, Mp64 / 64, w.N / 64);
      return;
    }
    if (use_w4a8) {
      l0::Kernel& gm = kernel("muse_pf_gemm_w4a8_RG8", "muse_pf_gemm_w4a8");
      gm.group_size(512);
      gm.arg_ptr(0, pf_xq_i8_->ptr());
      gm.arg_ptr(1, pf_xs_->ptr());
      gm.arg_ptr(2, pf_xsum_->ptr());
      gm.arg_ptr(3, w.codes->ptr());
      gm.arg_ptr(4, w.scale->ptr());
      gm.arg_ptr(5, w.offset->ptr());
      gm.arg_ptr(6, pf_part_->ptr());
      gm.arg(7, Mp_i8);
      gm.arg(8, w.K);
      gm.arg(9, w.N);
      gm.arg(10, w.N);
      launch(gm, "gemm " + name, Mp_i8 / 128, w.N / 256);
      return;
    }
    void* const copy = weight_copy(w);
    void* const w_ptr = copy ? copy : pf_w_->ptr();
    if (!copy || !w.bf16_ready) {
      l0::Kernel& dq = kernel(prep_s, "muse_dequant");
      dq.group_size(256);
      dq.arg_ptr(0, w.codes->ptr());
      dq.arg_ptr(1, w.scale->ptr());
      dq.arg_ptr(2, w.offset->ptr());
      dq.arg_ptr(3, w_ptr);
      dq.arg(4, w.K);
      dq.arg(5, w.N);
      launch(dq, "dequant " + name, w.N / 256, w.K / 8);
      w.bf16_ready = copy != nullptr;
    }
    l0::Kernel& gm = kernel("pf_gemm_T0_B16_RG8", "pf_gemm");
    gm.group_size(512);
    gm.arg_ptr(0, pf_xq_->ptr());
    gm.arg_ptr(1, w_ptr);
    gm.arg_ptr(2, pf_part_->ptr());
    gm.arg(3, Mp);
    gm.arg(4, w.K);
    gm.arg(5, w.N);
    gm.arg(6, lda);
    gm.arg(7, w.N);
    gm.arg(8, w.N);
    gm.arg(9, uint64_t(0));
    gm.arg(10, uint64_t(0));
    gm.arg(11, uint64_t(0));
    launch(gm, "gemm " + name, Mp / 256, w.N / 256);
  };
  l0::Kernel& emb = kernel(prep_s, "muse_embed");
  emb.group_size(512);
  emb.arg_ptr(0, pf_ids_->ptr());
  emb.arg_ptr(1, emb_codes_->ptr());
  emb.arg_ptr(2, emb_scale_->ptr());
  emb.arg_ptr(3, emb_offset_->ptr());
  emb.arg_ptr(4, pf_h_->ptr());
  launch(emb, "embed + norm", 1, C);
  if (!media_slices.empty()) {
    for (const MediaSlice& ms : media_slices) {
      L.copy(static_cast<char*>(pf_h_->ptr()) + size_t(ms.chunk_row) * H * 2,
             static_cast<const char*>(media_stage_->ptr()) + ms.stage_off, ms.bytes);
    }
  }
  l0::Kernel& nq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_norm_q");
  nq.group_size(512);
  nq.arg_ptr(0, pf_h_->ptr());
  nq.arg_ptr(1, norm_at(0, 0));
  if (use_w4a8) {
    nq.arg_ptr(2, pf_xq_i8_->ptr());
    nq.arg_ptr(3, pf_xs_->ptr());
    nq.arg_ptr(4, pf_xsum_->ptr());
    nq.arg(5, Mp_i8);
  } else {
    nq.arg_ptr(2, pf_xq_->ptr());
  }
  launch(nq, "embed + norm", 1, C);
  const uint32_t one = 1;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    linear(ly.lin[0], H, "q|k|v|g");
    // Each request's rows of the pass: their rotary positions, cache rows and gates, then its attention.
    const auto row = [](void* p, uint32_t r, size_t n) { return static_cast<char*>(p) + size_t(r) * n * 2u; };
    const auto kv_of = [&](const PassRun& r) {
      return sl ? std::pair{ring_k(l, r.slot), ring_v(l, r.slot)} : std::pair<void*, void*>{ly.k->ptr(), ly.v->ptr()};
    };
    for (size_t i = 0; i < runs.size(); ++i) {
      const PassRun& r = runs[i];
      const auto [k_ptr, v_ptr] = kv_of(r);
      const void* ctrl = pf_ctrl_->as<Control>() + i;
      void* const part = row(pf_part_->ptr(), r.row0, qkvg_n_loc());
      void* const q = row(pf_q_->ptr(), r.row0, d_.q_n());
      void* const g = row(pf_g_->ptr(), r.row0, d_.q_n());
      if (use_w4a8 && sl) {
        l0::Kernel& ap = kernel(prep_i8, "muse_attn_prep_sl");
        ap.group_size(128);
        ap.arg_ptr(0, ctrl);
        ap.arg_ptr(1, part);
        ap.arg_ptr(2, rope_->ptr());
        ap.arg_ptr(3, q);
        ap.arg_ptr(4, k_ptr);
        ap.arg_ptr(5, v_ptr);
        ap.arg_ptr(6, g);
        launch(ap, "attn prep", (2 * d_.q_heads + 2 * d_.kv_heads) / 4, r.rows);
      } else {
        l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
        ap.group_size(128);
        ap.arg_ptr(0, ctrl);
        ap.arg_ptr(1, part);
        ap.arg(2, one);
        ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
        ap.arg_ptr(4, q);
        ap.arg_ptr(5, k_ptr);
        ap.arg_ptr(6, v_ptr);
        ap.arg_ptr(7, g);
        if (!sl) ap.arg_ptr(8, slot_pages_ptr(r.slot));
        launch(ap, "attn prep", 2 * d_.q_heads + 2 * d_.kv_heads, r.rows);
      }
    }
    for (const PassRun& r : runs) {
      const auto [k_ptr, v_ptr] = kv_of(r);
      const uint32_t depth = r.pos + r.rows;
      if (!sl) {
        // One-pass widen of the request's packed 4-bit K/V [0, depth) of this global layer into reusable bf16 scratch.
        l0::Kernel& wd = kernel(prep_g, "muse_kv_widen");
        wd.group_size(256);
        wd.arg_ptr(0, k_ptr);
        wd.arg_ptr(1, v_ptr);
        wd.arg_ptr(2, ly.kv_so->ptr());
        wd.arg_ptr(3, pf_wk_->ptr());
        wd.arg_ptr(4, pf_wv_->ptr());
        wd.arg(5, depth);
        wd.arg_ptr(6, slot_pages_ptr(r.slot));
        launch(wd, "kv widen", (depth + 15) / 16, d_.kv_heads, 1);
      }
      // l0-int8's global short chunks at deep context split the key range across grid.z into dead pf_part_ scratch
      // (zero extra VRAM). The split's spans follow the chunk's length and depth, so its rows round as no other chunk's
      // do: l0, and l0-int8 under --deterministic, keep the single-pass walk, whose rows are a function of their
      // position alone, and a prefix cache hit's tail is then a cold run's bit for bit.
      if (!sl && pf_w4a8_ && !deterministic_ && !r.one_walk && r.rows <= split_rows(1) && depth >= 4096u) {
        const uint32_t nsp_tgt = std::clamp(256u / std::max(r.rows, 1u), 2u, 16u);
        const uint32_t span = ((depth + nsp_tgt - 1u) / nsp_tgt + 63u) / 64u * 64u;
        const uint32_t nsp = (depth + span - 1u) / span;
        const size_t op_bytes = size_t(nsp) * r.rows * d_.q_n() * 4;
        const size_t ml_off = (op_bytes + 255u) & ~size_t(255u);
        void* op_ptr = pf_part_->ptr();
        void* ml_ptr = static_cast<char*>(pf_part_->ptr()) + ml_off;
        l0::Kernel& fa = kernel(flash_g_split, "muse_pf_flash_attn");
        fa.group_size(64);
        fa.arg_ptr(0, row(pf_q_->ptr(), r.row0, d_.q_n()));
        fa.arg_ptr(1, pf_wk_->ptr());
        fa.arg_ptr(2, pf_wv_->ptr());
        fa.arg_ptr(3, op_ptr);
        fa.arg_ptr(4, ml_ptr);
        fa.arg(5, r.pos);
        fa.arg(6, r.rows);
        fa.arg(7, span);
        launch(fa, "flash global", (r.rows + 1) / 2, d_.kv_heads, nsp);
        l0::Kernel& mg = kernel(flash_g_split, "muse_pf_attn_merge");
        mg.group_size(d_.head_dim);
        mg.arg_ptr(0, op_ptr);
        mg.arg_ptr(1, ml_ptr);
        mg.arg_ptr(2, row(pf_attn_->ptr(), r.row0, d_.q_n()));
        mg.arg(3, r.pos);
        mg.arg(4, r.rows);
        mg.arg(5, nsp);
        mg.arg(6, span);
        launch(mg, "flash global", d_.q_heads, r.rows, 1);
      } else {
        // Split global layers into 256-row sub-launches (= 1 full GPU wave of 256 WGs) so every WG walks KV tiles in
        // lockstep inside L2 (-10% at 128k, -16% at 336k on BF16).
        const uint32_t sub_rows = sl ? r.rows : 256u;
        for (uint32_t r0 = 0; r0 < r.rows; r0 += sub_rows) {
          const uint32_t rc = std::min(sub_rows, r.rows - r0);
          l0::Kernel& fa = kernel(sl ? flash_s : flash_g, "muse_pf_flash_attn");
          fa.group_size(64);
          fa.arg_ptr(0, row(pf_q_->ptr(), r.row0 + r0, d_.q_n()));
          fa.arg_ptr(1, sl ? k_ptr : pf_wk_->ptr());
          fa.arg_ptr(2, sl ? v_ptr : pf_wv_->ptr());
          fa.arg_ptr(3, row(pf_attn_->ptr(), r.row0 + r0, d_.q_n()));
          fa.arg(4, r.pos + r0);
          fa.arg(5, rc);
          launch(fa, sl ? "flash sliding" : "flash global", (rc + 1) / 2, d_.kv_heads, 1);
        }
      }
    }
    l0::Kernel& gq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_gate_q_tab");
    gq.group_size(512);
    gq.arg_ptr(0, pf_attn_->ptr());
    gq.arg_ptr(1, pf_g_->ptr());
    gq.arg_ptr(2, pf_sig_tab_->ptr());
    if (use_w4a8) {
      gq.arg_ptr(3, pf_xq_i8_->ptr());
      gq.arg_ptr(4, pf_xs_->ptr());
      gq.arg_ptr(5, pf_xsum_->ptr());
      gq.arg(6, Mp_i8);
    } else {
      gq.arg_ptr(3, pf_xq_->ptr());
    }
    launch(gq, "gate", 1, C);
    linear(ly.lin[1], d_.q_n(), "o_proj");
    l0::Kernel& pa = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_post_add_q");
    pa.group_size(512);
    pa.arg_ptr(0, pf_part_->ptr());
    pa.arg(1, one);
    pa.arg_ptr(2, norm_at(l, 1));
    pa.arg_ptr(3, pf_h_->ptr());
    pa.arg_ptr(4, norm_at(l, 2));
    if (use_w4a8) {
      pa.arg_ptr(5, pf_xq_i8_->ptr());
      pa.arg_ptr(6, pf_xs_->ptr());
      pa.arg_ptr(7, pf_xsum_->ptr());
      pa.arg(8, Mp_i8);
    } else {
      pa.arg_ptr(5, pf_xq_->ptr());
    }
    launch(pa, "post-add + norm", 1, C);
    linear(ly.lin[2], H, "gate|up");
    l0::Kernel& sw = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_swiglu_q_tab");
    sw.group_size(512);
    sw.arg_ptr(0, pf_part_->ptr());
    sw.arg_ptr(1, pf_silu_tab_->ptr());
    if (use_w4a8) {
      sw.arg_ptr(2, pf_xq_i8_->ptr());
      sw.arg_ptr(3, pf_xs_->ptr());
      sw.arg_ptr(4, pf_xsum_->ptr());
      sw.arg(5, Mp_i8);
    } else {
      sw.arg_ptr(2, pf_xq_->ptr());
    }
    launch(sw, "swiglu", 1, C);
    linear(ly.lin[3], d_.inter, "down");
    const bool final_bf16 = (l + 1 == d_.layers);
    l0::Kernel& pa2 = kernel(use_w4a8 && !final_bf16 ? prep_i8 : prep_s, "muse_post_add_q");
    pa2.group_size(512);
    pa2.arg_ptr(0, pf_part_->ptr());
    pa2.arg(1, one);
    pa2.arg_ptr(2, norm_at(l, 3));
    pa2.arg_ptr(3, pf_h_->ptr());
    pa2.arg_ptr(4, !final_bf16 ? norm_at(l + 1, 0) : final_norm_->ptr());
    if (use_w4a8 && !final_bf16) {
      pa2.arg_ptr(5, pf_xq_i8_->ptr());
      pa2.arg_ptr(6, pf_xs_->ptr());
      pa2.arg_ptr(7, pf_xsum_->ptr());
      pa2.arg(8, Mp_i8);
    } else {
      pa2.arg_ptr(5, pf_xq_->ptr());
    }
    launch(pa2, "post-add + norm", 1, C);
    if (drafter_) {
      const auto& tl = drafter_->desc().taps;
      for (uint32_t ti = 0; ti < tl.size(); ++ti) {
        if (tl[ti] == l) {
          for (const PassRun& r : runs) {
            if (r.tap_rows == 0) continue;
            l0::Kernel& tc = kernel("muse_df_embed", "muse_df_tap_copy");
            tc.group_size(256);
            tc.arg_ptr(0, static_cast<const char*>(pf_h_->ptr()) + size_t(r.row0 + r.tap_row0) * H * 2);
            tc.arg_ptr(1, drafter_->pf_taps_ptr(0, r.tap_at));
            tc.arg(2, ti);
            tc.arg(3, uint32_t(tl.size()));
            tc.arg(4, 0u);
            launch(tc, "dflash tap", (H + 255u) / 256u, r.tap_rows);
          }
          break;
        }
      }
    }
  }
}

bool MuseEngine::walks_whole(uint32_t slot, uint32_t pos, uint32_t rows, uint32_t cut_end) {
  SlotState& st = slots_.at(slot);
  if (cut_end == 0) cut_end = pos + rows;
  if (st.cut_end != cut_end || st.cut_at != pos) st.cut_from = pos;
  st.cut_end = cut_end;
  st.cut_at = pos + rows;
  return cut_end - st.cut_from > split_rows(tp_.world);
}

void MuseEngine::ensure_prefill_scratch(uint32_t rows) {
  if (!pf_ids_) {
    pf_ids_ = up(nullptr, size_t(kPfC) * 4);
    pf_ctrl_ = up(nullptr, seqs_ * sizeof(Control));
    pf_h_ = up(nullptr, size_t(kPfC) * d_.hidden * 2);
    pf_xq_ = up(nullptr, size_t(kPfC) * d_.inter * 2);
    imm_.fill(pf_xq_->ptr(), 0u, size_t(kPfC) * d_.inter * 2);
    pf_part_ = up(nullptr, size_t(kPfC) * 2 * d_.inter * 2);
    pf_q_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_g_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_attn_ = up(nullptr, size_t(kPfC) * d_.q_n() * 2);
    pf_wk_ = up(nullptr, size_t(max_len_) * d_.kv_n() * 2);
    pf_wv_ = up(nullptr, size_t(max_len_) * d_.kv_n() * 2);
    pf_silu_tab_ = up(nullptr, 65536 * 4);
    pf_sig_tab_ = up(nullptr, 65536 * 2);
    {
      l0::CmdList tab_l = l0::CmdList::regular(ctx_);
      l0::Kernel& st = kernel("muse_prep_M4096_W2048_R8192", "muse_silu_table");
      st.group_size(256);
      st.arg_ptr(0, pf_silu_tab_->ptr());
      tab_l.launch(st, 256, 1);
      l0::Kernel& gt = kernel("muse_prep_M4096_W2048_R8192", "muse_sig_table");
      gt.group_size(256);
      gt.arg_ptr(0, pf_sig_tab_->ptr());
      tab_l.launch(gt, 256, 1);
      tab_l.close();
      q_.execute(tab_l, &fence_);
      fence_.wait();
    }
  }
  if (pf_w4a8_ && !pf_xq_i8_) {
    pf_xq_i8_ = up(nullptr, size_t(kPfC) * d_.inter);
    imm_.fill(pf_xq_i8_->ptr(), 0u, size_t(kPfC) * d_.inter);
    pf_xs_ = up(nullptr, size_t(kPfC) * 4);
    imm_.fill(pf_xs_->ptr(), 0u, size_t(kPfC) * 4);
    pf_xsum_ = up(nullptr, size_t(kPfC) * (d_.inter / 256) * 4);
    imm_.fill(pf_xsum_->ptr(), 0u, size_t(kPfC) * (d_.inter / 256) * 4);
  }
  if (!pf_w4a8_ && !pf_w_ && rows > direct_rows(1)) {
    size_t wmax = 0;
    for (const Linear& w : layers_[0].lin) wmax = std::max(wmax, size_t(w.K) * w.N);
    pf_w_ = up(nullptr, wmax * 2);
    place_weight_copies();
  }
}

void MuseEngine::run_chunk(const uint32_t* ids, std::span<const PassRun> runs, uint32_t C,
                           std::map<std::string, double>* profile) {
  imm_.copy(pf_ids_->ptr(), ids, size_t(C) * 4);
  std::vector<Control> c(runs.size());
  std::vector<MediaSlice> media_slices;
  size_t media_bytes = 0;
  for (size_t i = 0; i < runs.size(); ++i) {
    c[i].pos = runs[i].pos;
    c[i].n_active = runs[i].rows;
    for_media(slots_[runs[i].slot].media.get(), runs[i], d_.hidden, [&](uint32_t row, const void*, size_t bytes) {
      media_slices.push_back({row, media_bytes, bytes});
      media_bytes += bytes;
    });
  }
  imm_.copy(pf_ctrl_->ptr(), c.data(), c.size() * sizeof(Control));
  if (media_bytes > 0) {
    if (!media_stage_ || media_stage_->size() < media_bytes)
      media_stage_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, media_bytes);
    size_t idx = 0;
    for (const PassRun& r : runs)
      for_media(slots_[r.slot].media.get(), r, d_.hidden, [&](uint32_t, const void* rows, size_t bytes) {
        std::memcpy(static_cast<char*>(media_stage_->ptr()) + media_slices[idx++].stage_off, rows, bytes);
      });
  }
  l0::CmdList L = l0::CmdList::regular(ctx_);
  std::unique_ptr<Prof> prof = profile ? std::make_unique<Prof>(ctx_, 8192) : nullptr;
  record_chunk(L, runs, C, prof.get(), media_slices);
  L.close();
  for (const PassRun& r : runs)
    slots_[r.slot].kv_dirty_pos = std::max(slots_[r.slot].kv_dirty_pos, r.pos + r.rows);
  q_.execute(L, &fence_);
  fence_.wait();
  for (const PassRun& r : runs) {
    if (r.tap_rows > 0) {   // the rows projected into the request's DFlash 2 ring
      drafter_->select_slot(r.slot);
      drafter_->project_prefill(r.pos + r.tap_row0, r.tap_rows, 0, r.tap_at, r.snap);
    }
    slots_[r.slot].pos = r.pos + r.rows;
  }
  if (drafter_) drafter_->select_slot(cur_slot_);
  if (prof)
    for (size_t i = 0; i < prof->ev.size(); ++i) (*profile)[prof->fam[i]] += prof->ev[i].duration_us();
}

// The activation row through lm_head, the cap and argmax (which leaves pos = end and the id)
uint32_t MuseEngine::head_of_row(uint32_t row, uint32_t end) {
  Control c{};
  c.pos = end - 1;
  c.n_active = 1;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  l0::CmdList L = l0::CmdList::regular(ctx_);
  gemv(L, head_, static_cast<char*>(pf_xq_->ptr()) + size_t(row) * d_.hidden * 2, nullptr, "");
  l0::Kernel& hd = kernel("muse_prep_M1_W2048_R8192", "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, part_->ptr());
  hd.arg(1, 1u);
  hd.arg_ptr(2, logits_->ptr());
  L.launch(hd, (d_.vocab + 255) / 256, 1);
  l0::Kernel& a1 = kernel("muse_argmax_stage1_M1", "argmax_stage1");
  a1.group_size(256);
  a1.arg_ptr(0, logits_->ptr());
  a1.arg_ptr(1, argmax_part_->ptr());
  L.launch(a1, kArgmaxGroups, 1);
  l0::Kernel& a2 = kernel("muse_argmax_stage2", "argmax_stage2");
  a2.group_size(256);
  a2.arg_ptr(0, ctrl_->ptr());
  a2.arg_ptr(1, argmax_part_->ptr());
  L.launch(a2, 1, 1);
  L.close();
  q_.execute(L, &fence_);
  fence_.wait();
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  cur().head_id = c.out_token[0];
  cur().pos = end;
  return cur().head_id;
}

uint32_t MuseEngine::prefill(const std::vector<uint32_t>& ids, double* seconds,
                             std::map<std::string, double>* profile, uint32_t chunk_rows, bool one_walk,
                             uint32_t reach, uint32_t snap) {
  const uint32_t P = uint32_t(ids.size());
  const uint32_t start = cur().pos;
  const uint32_t end = start + P;
  if (P == 0 || end > max_len_) throw std::out_of_range("muse: a prompt of " + std::to_string(P) + " ids");
  draft_end();
  need_pages(cur_slot_, end, start, "prefill");
  reach = snap ? snap : std::max(end, reach);
  if (drafter_ && leaves_rows_out(start, reach)) drafter_->empty_ring(cur_slot_);
  const uint32_t chunk_limit = prefill_chunk_limit(P, chunk_rows, bool(block_hook_), deterministic_, 1);
  ensure_prefill_scratch(P);
  const bool grid_on = restore_grid_on();
  const auto t0 = std::chrono::steady_clock::now();
  uint32_t C = 0;
  for (uint32_t off = 0; off < P; off += C) {
    const uint32_t c0 = start + off;
    C = prefill_rows(c0, P - off, chunk_limit, bool(block_hook_), grid_on);
    const TapRows tap = drafter_ ? prefill_tap_rows(c0, C, reach, bool(block_hook_)) : TapRows{};
    const PassRun run{cur_slot_, c0, C, 0, one_walk, tap.row0, tap.rows, 0, snap};
    run_chunk(ids.data() + off, {&run, 1}, C, profile);
    if (block_hook_ && cur().pos < end && runtime::prefill_hook_point(cur().pos, end, kBlock, grid_on))
      block_hook_(cur().pos, cur().pos % kBlock == 0);
  }
  const uint32_t id = head_of_row(C - 1, end);
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (block_hook_) block_hook_(end, end % kBlock == 0);
  return id;
}

void MuseEngine::set_snap(const PromptRun& r) {
  slots_.at(r.slot).snap_at = r.snap;
  slots_[r.slot].snap_view = false;
}

void MuseEngine::snap_view(bool on) {
  if (on && cur().snap_at == 0) throw std::logic_error("muse: snap_view: the last pass had no snapshot point inside");
  cur().snap_view = on;
}

void MuseEngine::prefill_runs(std::span<const PromptRun> runs) {
  pass_heads_.clear();
  std::vector<CallRun> in;
  for (const PromptRun& r : runs) in.push_back({r.slot, slots_.at(r.slot).pos, uint32_t(r.ids.size()), r.snap});
  if (const std::string why = call_error(in, call_rules(seqs_, kPfC), max_len_); !why.empty())
    throw std::invalid_argument("muse: a prompt call: " + why);
  for (const PromptRun& r : runs) set_snap(r);
  if (runs.size() == 1) {
    const PromptRun& r = runs[0];
    select_slot(r.slot);
    const bool one_walk = walks_whole(r.slot, cur().pos, uint32_t(r.ids.size()), r.cut_end);
    const uint32_t id = prefill({r.ids.begin(), r.ids.end()}, nullptr, nullptr, 0, one_walk, r.reach, r.snap);
    if (r.head) pass_heads_.push_back({r.slot, 0, cur().pos, id});
    return;
  }
  std::vector<uint32_t> ids;
  std::vector<PassRun> pass;
  std::vector<PassHead> heads;
  uint32_t taps = 0;
  for (const PromptRun& r : runs) {
    const uint32_t pos = slots_.at(r.slot).pos, n = uint32_t(r.ids.size()), end = pos + n, row0 = uint32_t(ids.size());
    const TapRows tap = drafter_ ? prefill_tap_rows(pos, n, r.drafts_from(end), false) : TapRows{};
    pass.push_back({r.slot, pos, n, row0, walks_whole(r.slot, pos, n, r.cut_end), tap.row0, tap.rows, taps, r.snap});
    taps += tap.rows;
    if (r.head) heads.push_back({r.slot, row0 + n - 1, end, std::nullopt});
    ids.insert(ids.end(), r.ids.begin(), r.ids.end());
  }
  for (const PassRun& r : pass) need_pages(r.slot, r.pos + r.rows, r.pos, "prefill");
  draft_end();
  for (const PromptRun& r : runs)
    if (const uint32_t pos = slots_[r.slot].pos;
        drafter_ && leaves_rows_out(pos, r.drafts_from(pos + uint32_t(r.ids.size()))))
      drafter_->empty_ring(r.slot);
  ensure_prefill_scratch(uint32_t(ids.size()));
  run_chunk(ids.data(), pass, uint32_t(ids.size()), nullptr);
  pass_heads_ = std::move(heads);
}

uint32_t MuseEngine::prefill_head(uint32_t slot) {
  const auto h = std::ranges::find(pass_heads_, slot, &PassHead::slot);
  if (h == pass_heads_.end()) throw std::logic_error("muse: prefill_head without an ending run");
  select_slot(slot);
  return h->id ? *h->id : head_of_row(h->row, h->end);
}

void MuseEngine::ensure_tp_prefill_scratch() {
  if (!pf_lanes_[0].ids) {
    try {
      for (uint32_t li = 0; li < 2; ++li) {
        PfLane& ln = pf_lanes_[li];
        ln.ctrl = up(nullptr, seqs_ * sizeof(Control));
        ln.ids = up(nullptr, size_t(kPfC) * 4);
        ln.h = up(nullptr, size_t(kPfC) * d_.hidden * 2);
        ln.xq = up(nullptr, size_t(kPfC) * inter_loc() * 2);
        imm_.fill(ln.xq->ptr(), 0u, ln.xq->size());
        ln.part = up(nullptr, size_t(kPfC) * 2 * inter_loc() * 2);
        ln.q = up(nullptr, size_t(kPfC) * q_n_loc() * 2);
        ln.g = up(nullptr, size_t(kPfC) * q_n_loc() * 2);
        ln.attn = up(nullptr, size_t(kPfC) * q_n_loc() * 2);
        ln.peer = up(nullptr, size_t(2) * kPfC * d_.hidden * 2);
      }
      pf_wk_ = up(nullptr, size_t(max_len_) * kv_n_loc() * 2);
      pf_wv_ = up(nullptr, size_t(max_len_) * kv_n_loc() * 2);
      pf_silu_tab_ = up(nullptr, 65536 * 4);
      pf_sig_tab_ = up(nullptr, 65536 * 2);
      l0::CmdList tab_l = l0::CmdList::regular(ctx_);
      l0::Kernel& st = kernel("muse_prep_M4096_W2048_R8192_TP", "muse_silu_table");
      st.group_size(256);
      st.arg_ptr(0, pf_silu_tab_->ptr());
      tab_l.launch(st, 256, 1);
      l0::Kernel& gt = kernel("muse_prep_M4096_W2048_R8192_TP", "muse_sig_table");
      gt.group_size(256);
      gt.arg_ptr(0, pf_sig_tab_->ptr());
      tab_l.launch(gt, 256, 1);
      tab_l.close();
      q_.execute(tab_l, &fence_);
      fence_.wait();
    } catch (...) {   // allocated in part: the next call allocates the whole group again
      pf_lanes_[0].ids.reset();
      throw;
    }
  }
  if (pf_w4a8_ && !pf_lanes_[0].xq_i8) {
    try {
      for (uint32_t li = 0; li < 2; ++li) {
        PfLane& ln = pf_lanes_[li];
        ln.xq_i8 = up(nullptr, size_t(kPfC) * inter_loc());
        imm_.fill(ln.xq_i8->ptr(), 0u, ln.xq_i8->size());
        ln.xs = up(nullptr, size_t(kPfC) * 4);
        imm_.fill(ln.xs->ptr(), 0u, ln.xs->size());
        ln.xsum = up(nullptr, size_t(kPfC) * (inter_loc() / 256) * 4);
        imm_.fill(ln.xsum->ptr(), 0u, ln.xsum->size());
      }
    } catch (...) {   // allocated in part: the next call allocates the whole group again
      pf_lanes_[0].xq_i8.reset();
      throw;
    }
  }
  if (!pf_w4a8_ && !pf_w_) {
    size_t wmax = 0;
    for (const Linear& w : layers_[0].lin) wmax = std::max(wmax, size_t(w.K) * w.N);
    pf_w_ = up(nullptr, wmax * 2);
    place_weight_copies();
  }
}

void* MuseEngine::record_tp_prefill_unit(l0::CmdList& L, uint32_t lane_idx, uint32_t unit_idx,
                                         std::span<const PassRun> runs, uint32_t C, const void* ids_src,
                                         const void* ctrl_src, const std::vector<MediaSlice>& media_slices, Prof* prof) {
  PfLane& ln = pf_lanes_[lane_idx];
  auto launch = [&](l0::Kernel& k, const std::string& fam, uint32_t gx, uint32_t gy, uint32_t gz = 1) {
    L.launch(k, gx, gy, gz, prof ? prof->next(fam) : nullptr);
  };
  const std::string prep_s = "muse_prep_M4096_W2048_R8192_TP";
  const std::string prep_g = kernels::kv_paged("muse_prep_M4096_W0_TP");
  const std::string prep_i8 = "muse_prep_M4096_I8_TP";
  const uint32_t H = d_.hidden, Mp = (C + 255) / 256 * 256, Mp128 = (C + 127) / 128 * 128, Mp64 = (C + 63) / 64 * 64;
  const bool direct_fq4 = C <= direct_rows(2) && !pf_w4a8_;
  const bool use_w4a8 = pf_w4a8_;
  const std::string flash_s = "muse_pf_attn_Q16KV1_W2048_R8192";
  const std::string flash_g = "muse_pf_attn_Q16KV1_F";
  const std::string flash_g_split = "muse_pf_attn_Q16KV1_F_SPLIT";
  const uint32_t Mp_i8 = Mp128;
  auto norm_at = [&](uint32_t l, int j) { return static_cast<char*>(layers_[l].norms->ptr()) + size_t(j) * H * 4; };
  auto linear = [&](Linear& w, uint32_t lda, const std::string& name) {
    if (direct_fq4) {
      l0::Kernel& gm = kernel(direct_bin(Mp64), "muse_pf_gemm_fq4");
      gm.group_size(64);
      gm.arg_ptr(0, ln.xq->ptr());
      gm.arg_ptr(1, w.codes->ptr());
      gm.arg_ptr(2, w.scale->ptr());
      gm.arg_ptr(3, w.offset->ptr());
      gm.arg_ptr(4, ln.part->ptr());
      gm.arg(5, Mp64);
      gm.arg(6, w.K);
      gm.arg(7, w.N);
      gm.arg(8, lda);
      gm.arg(9, w.N);
      launch(gm, "gemm " + name, Mp64 / 64, w.N / 64);
      return;
    }
    if (use_w4a8) {
      l0::Kernel& gm = kernel("muse_pf_gemm_w4a8_RG8", "muse_pf_gemm_w4a8");
      gm.group_size(512);
      gm.arg_ptr(0, ln.xq_i8->ptr());
      gm.arg_ptr(1, ln.xs->ptr());
      gm.arg_ptr(2, ln.xsum->ptr());
      gm.arg_ptr(3, w.codes->ptr());
      gm.arg_ptr(4, w.scale->ptr());
      gm.arg_ptr(5, w.offset->ptr());
      gm.arg_ptr(6, ln.part->ptr());
      gm.arg(7, Mp_i8);
      gm.arg(8, w.K);
      gm.arg(9, w.N);
      gm.arg(10, w.N);
      launch(gm, "gemm " + name, Mp_i8 / 128, w.N / 256);
      return;
    }
    void* const copy = weight_copy(w);
    void* const w_ptr = copy ? copy : pf_w_->ptr();
    if (!copy || !w.bf16_ready) {
      l0::Kernel& dq = kernel(prep_s, "muse_dequant");
      dq.group_size(256);
      dq.arg_ptr(0, w.codes->ptr());
      dq.arg_ptr(1, w.scale->ptr());
      dq.arg_ptr(2, w.offset->ptr());
      dq.arg_ptr(3, w_ptr);
      dq.arg(4, w.K);
      dq.arg(5, w.N);
      launch(dq, "dequant " + name, w.N / 256, w.K / 8);
      w.bf16_ready = copy != nullptr;
    }
    l0::Kernel& gm = kernel("pf_gemm_T0_B16_RG8", "pf_gemm");
    gm.group_size(512);
    gm.arg_ptr(0, ln.xq->ptr());
    gm.arg_ptr(1, w_ptr);
    gm.arg_ptr(2, ln.part->ptr());
    gm.arg(3, Mp);
    gm.arg(4, w.K);
    gm.arg(5, w.N);
    gm.arg(6, lda);
    gm.arg(7, w.N);
    gm.arg(8, w.N);
    gm.arg(9, uint64_t(0));
    gm.arg(10, uint64_t(0));
    gm.arg(11, uint64_t(0));
    launch(gm, "gemm " + name, Mp / 256, w.N / 256);
  };
  auto post_add_tp = [&](const void* post_w, const void* next_w, bool out_i8) {
    const void* peer_ptr = static_cast<const char*>(ln.peer->ptr()) + size_t((unit_idx - 1u) & 1u) * kPfC * H * 2;
    const void* p0 = tp_.rank == 0 ? ln.part->ptr() : peer_ptr;
    const void* p1 = tp_.rank == 0 ? peer_ptr : ln.part->ptr();
    l0::Kernel& pa = kernel(out_i8 ? prep_i8 : prep_s, "muse_post_add_q_tp");
    pa.group_size(512);
    pa.arg_ptr(0, p0);
    pa.arg_ptr(1, p1);
    pa.arg_ptr(2, post_w);
    pa.arg_ptr(3, ln.h->ptr());
    pa.arg_ptr(4, next_w);
    if (out_i8) {
      pa.arg_ptr(5, ln.xq_i8->ptr());
      pa.arg_ptr(6, ln.xs->ptr());
      pa.arg_ptr(7, ln.xsum->ptr());
      pa.arg(8, Mp_i8);
    } else {
      pa.arg_ptr(5, ln.xq->ptr());
    }
    launch(pa, "post-add + norm", 1, C);
  };
  auto record_attn_and_oproj = [&](uint32_t l) {
    Layer& ly = layers_[l];
    const bool sl = d_.is_sliding(l);
    const uint32_t one = 1;
    linear(ly.lin[0], H, "q|k|v|g");
    // Each request's rows of the pass: their rotary positions, cache rows and gates, then its attention.
    const auto row = [](void* p, uint32_t r, size_t n) { return static_cast<char*>(p) + size_t(r) * n * 2u; };
    const auto kv_of = [&](const PassRun& r) {
      return sl ? std::pair{ring_k(l, r.slot), ring_v(l, r.slot)} : std::pair<void*, void*>{ly.k->ptr(), ly.v->ptr()};
    };
    const uint32_t heads_all = 2 * q_heads_loc() + 2 * kv_heads_loc();
    for (size_t i = 0; i < runs.size(); ++i) {
      const PassRun& r = runs[i];
      const auto [k_ptr, v_ptr] = kv_of(r);
      const void* ctrl = ln.ctrl->as<Control>() + i;
      void* const part = row(ln.part->ptr(), r.row0, qkvg_n_loc());
      void* const q = row(ln.q->ptr(), r.row0, q_n_loc());
      void* const g = row(ln.g->ptr(), r.row0, q_n_loc());
      if (use_w4a8 && sl) {
        l0::Kernel& ap = kernel(prep_i8, "muse_attn_prep_sl");
        ap.group_size(128);
        ap.arg_ptr(0, ctrl);
        ap.arg_ptr(1, part);
        ap.arg_ptr(2, rope_->ptr());
        ap.arg_ptr(3, q);
        ap.arg_ptr(4, k_ptr);
        ap.arg_ptr(5, v_ptr);
        ap.arg_ptr(6, g);
        launch(ap, "attn prep", (heads_all + 3u) / 4u, r.rows);
      } else {
        l0::Kernel& ap = kernel(sl ? prep_s : prep_g, "muse_attn_prep");
        ap.group_size(128);
        ap.arg_ptr(0, ctrl);
        ap.arg_ptr(1, part);
        ap.arg(2, one);
        ap.arg_ptr(3, sl ? rope_->ptr() : ly.kv_so->ptr());
        ap.arg_ptr(4, q);
        ap.arg_ptr(5, k_ptr);
        ap.arg_ptr(6, v_ptr);
        ap.arg_ptr(7, g);
        if (!sl) ap.arg_ptr(8, slot_pages_ptr(r.slot));
        launch(ap, "attn prep", heads_all, r.rows);
      }
    }
    for (const PassRun& r : runs) {
      const auto [k_ptr, v_ptr] = kv_of(r);
      const uint32_t depth = r.pos + r.rows;
      if (!sl) {
        // One-pass widen of the request's packed 4-bit K/V [0, depth) of this global layer into reusable bf16 scratch.
        l0::Kernel& wd = kernel(prep_g, "muse_kv_widen");
        wd.group_size(256);
        wd.arg_ptr(0, k_ptr);
        wd.arg_ptr(1, v_ptr);
        wd.arg_ptr(2, ly.kv_so->ptr());
        wd.arg_ptr(3, pf_wk_->ptr());
        wd.arg_ptr(4, pf_wv_->ptr());
        wd.arg(5, depth);
        wd.arg_ptr(6, slot_pages_ptr(r.slot));
        launch(wd, "kv widen", (depth + 15) / 16, kv_heads_loc(), 1);
      }
      // The split global attention as record_chunk's: l0-int8 without --deterministic only.
      if (!sl && pf_w4a8_ && !deterministic_ && !r.one_walk && r.rows <= split_rows(2) && depth >= 4096u) {
        const uint32_t nsp_tgt = std::clamp((512u / kv_heads_loc()) / std::max(r.rows, 1u), 2u, 16u);
        const uint32_t span = ((depth + nsp_tgt - 1u) / nsp_tgt + 63u) / 64u * 64u;
        const uint32_t nsp = (depth + span - 1u) / span;
        const size_t op_bytes = size_t(nsp) * r.rows * q_n_loc() * 4;
        const size_t ml_off = (op_bytes + 255u) & ~size_t(255u);
        void* op_ptr = ln.part->ptr();
        void* ml_ptr = static_cast<char*>(ln.part->ptr()) + ml_off;
        l0::Kernel& fa = kernel(flash_g_split, "muse_pf_flash_attn");
        fa.group_size(64);
        fa.arg_ptr(0, row(ln.q->ptr(), r.row0, q_n_loc()));
        fa.arg_ptr(1, pf_wk_->ptr());
        fa.arg_ptr(2, pf_wv_->ptr());
        fa.arg_ptr(3, op_ptr);
        fa.arg_ptr(4, ml_ptr);
        fa.arg(5, r.pos);
        fa.arg(6, r.rows);
        fa.arg(7, span);
        launch(fa, "flash global", (r.rows + 1) / 2, kv_heads_loc(), nsp);
        l0::Kernel& mg = kernel(flash_g_split, "muse_pf_attn_merge");
        mg.group_size(d_.head_dim);
        mg.arg_ptr(0, op_ptr);
        mg.arg_ptr(1, ml_ptr);
        mg.arg_ptr(2, row(ln.attn->ptr(), r.row0, q_n_loc()));
        mg.arg(3, r.pos);
        mg.arg(4, r.rows);
        mg.arg(5, nsp);
        mg.arg(6, span);
        launch(mg, "flash global", q_heads_loc(), r.rows, 1);
      } else {
        // At KV_HEADS=1, 512 rows / 2 = 256 WGs = 1 exact full GPU wave for L2 lockstep.
        const uint32_t sub_rows = sl ? r.rows : 512u;
        for (uint32_t r0 = 0; r0 < r.rows; r0 += sub_rows) {
          const uint32_t rc = std::min(sub_rows, r.rows - r0);
          l0::Kernel& fa = kernel(sl ? flash_s : flash_g, "muse_pf_flash_attn");
          fa.group_size(64);
          fa.arg_ptr(0, row(ln.q->ptr(), r.row0 + r0, q_n_loc()));
          fa.arg_ptr(1, sl ? k_ptr : pf_wk_->ptr());
          fa.arg_ptr(2, sl ? v_ptr : pf_wv_->ptr());
          fa.arg_ptr(3, row(ln.attn->ptr(), r.row0 + r0, q_n_loc()));
          fa.arg(4, r.pos + r0);
          fa.arg(5, rc);
          launch(fa, sl ? "flash sliding" : "flash global", (rc + 1) / 2, kv_heads_loc(), 1);
        }
      }
    }
    l0::Kernel& gq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_gate_q_tab");
    gq.group_size(512);
    gq.arg_ptr(0, ln.attn->ptr());
    gq.arg_ptr(1, ln.g->ptr());
    gq.arg_ptr(2, pf_sig_tab_->ptr());
    if (use_w4a8) {
      gq.arg_ptr(3, ln.xq_i8->ptr());
      gq.arg_ptr(4, ln.xs->ptr());
      gq.arg_ptr(5, ln.xsum->ptr());
      gq.arg(6, Mp_i8);
    } else {
      gq.arg_ptr(3, ln.xq->ptr());
    }
    launch(gq, "gate", 1, C);
    linear(ly.lin[1], q_n_loc(), "o_proj");
  };
  auto maybe_tap = [&](uint32_t l) {
    if (!drafter_) return;
    const auto& tl = drafter_->desc().taps;
    for (uint32_t ti = 0; ti < tl.size(); ++ti) {
      if (tl[ti] == l) {
        for (const PassRun& r : runs) {
          if (r.tap_rows == 0) continue;
          l0::Kernel& tc = kernel("muse_df_embed", "muse_df_tap_copy");
          tc.group_size(256);
          tc.arg_ptr(0, static_cast<const char*>(ln.h->ptr()) + size_t(r.row0 + r.tap_row0) * H * 2);
          tc.arg_ptr(1, drafter_->pf_taps_ptr(lane_idx, r.tap_at));
          tc.arg(2, ti);
          tc.arg(3, uint32_t(tl.size()));
          tc.arg(4, 0u);
          launch(tc, "dflash tap", (H + 255u) / 256u, r.tap_rows);
        }
        break;
      }
    }
  };

  if (unit_idx == 0) {
    L.copy(ln.ids->ptr(), ids_src, size_t(C) * 4);
    L.copy(ln.ctrl->ptr(), ctrl_src, runs.size() * sizeof(Control));
    l0::Kernel& emb = kernel(prep_s, "muse_embed");
    emb.group_size(512);
    emb.arg_ptr(0, ln.ids->ptr());
    emb.arg_ptr(1, emb_codes_->ptr());
    emb.arg_ptr(2, emb_scale_->ptr());
    emb.arg_ptr(3, emb_offset_->ptr());
    emb.arg_ptr(4, ln.h->ptr());
    launch(emb, "embed + norm", 1, C);
    for (const MediaSlice& ms : media_slices) {
      L.copy(static_cast<char*>(ln.h->ptr()) + size_t(ms.chunk_row) * H * 2,
             static_cast<const char*>(media_stage_->ptr()) + ms.stage_off, ms.bytes);
    }
    l0::Kernel& nq = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_norm_q");
    nq.group_size(512);
    nq.arg_ptr(0, ln.h->ptr());
    nq.arg_ptr(1, norm_at(0, 0));
    if (use_w4a8) {
      nq.arg_ptr(2, ln.xq_i8->ptr());
      nq.arg_ptr(3, ln.xs->ptr());
      nq.arg_ptr(4, ln.xsum->ptr());
      nq.arg(5, Mp_i8);
    } else {
      nq.arg_ptr(2, ln.xq->ptr());
    }
    launch(nq, "embed + norm", 1, C);
    record_attn_and_oproj(0);
    return ln.part->ptr();
  }
  if (unit_idx == 2 * d_.layers) {
    const uint32_t last_l = d_.layers - 1;
    post_add_tp(norm_at(last_l, 3), final_norm_->ptr(), /*out_i8=*/false);
    maybe_tap(last_l);
    return nullptr;
  }
  if (unit_idx & 1u) {
    const uint32_t l = (unit_idx - 1) / 2;
    Layer& ly = layers_[l];
    post_add_tp(norm_at(l, 1), norm_at(l, 2), use_w4a8);
    linear(ly.lin[2], H, "gate|up");
    l0::Kernel& sw = kernel(use_w4a8 ? prep_i8 : prep_s, "muse_swiglu_q_tab");
    sw.group_size(512);
    sw.arg_ptr(0, ln.part->ptr());
    sw.arg_ptr(1, pf_silu_tab_->ptr());
    if (use_w4a8) {
      sw.arg_ptr(2, ln.xq_i8->ptr());
      sw.arg_ptr(3, ln.xs->ptr());
      sw.arg_ptr(4, ln.xsum->ptr());
      sw.arg(5, Mp_i8);
    } else {
      sw.arg_ptr(2, ln.xq->ptr());
    }
    launch(sw, "swiglu", 1, C);
    linear(ly.lin[3], inter_loc(), "down");
    return ln.part->ptr();
  } else {
    const uint32_t prev_l = unit_idx / 2 - 1;
    const uint32_t next_l = prev_l + 1;
    post_add_tp(norm_at(prev_l, 3), norm_at(next_l, 0), use_w4a8);
    maybe_tap(prev_l);
    record_attn_and_oproj(next_l);
    return ln.part->ptr();
  }
}

void MuseEngine::record_tp_prefill_head(l0::CmdList& L, uint32_t lane_idx, uint32_t last_row, const void* ctrl_src) {
  PfLane& ln = pf_lanes_[lane_idx];
  L.copy(ctrl_->ptr(), ctrl_src, sizeof(Control));
  gemv(L, head_, static_cast<char*>(ln.xq->ptr()) + size_t(last_row) * d_.hidden * 2, nullptr, "");
  l0::Kernel& hd = kernel("muse_prep_M1_W2048_R8192_TP", "muse_head");
  hd.group_size(256);
  hd.arg_ptr(0, part_->ptr());
  hd.arg(1, 1u);
  hd.arg_ptr(2, logits_->ptr());
  L.launch(hd, (vocab_loc() + 255) / 256, 1);
  const std::string abin = "muse_tp_argmax_B" + std::to_string(tp_.rank * vocab_loc());
  l0::Kernel& a1 = kernel(abin, "tp_argmax_stage1");
  a1.group_size(256);
  a1.arg_ptr(0, logits_->ptr());
  a1.arg_ptr(1, argmax_part_->ptr());
  L.launch(a1, argmax_groups(), 1);
  l0::Kernel& a2 = kernel(abin, "tp_argmax_stage2");
  a2.group_size(256);
  a2.arg_ptr(0, ctrl_->ptr());
  a2.arg_ptr(1, argmax_part_->ptr());
  L.launch(a2, 1, 1);
}

void MuseEngine::reset() {
  draft_end();
  settle_moves();
  Control c{};
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  const size_t ring_bytes = size_t(kRing) * kv_n_loc() * 2;
  l0::CmdList zero = l0::CmdList::immediate_async(ctx_);
  for (uint32_t l = 0; l < d_.layers; ++l)
    if (d_.is_sliding(l)) {
      zero.fill(ring_k(l, cur_slot_), 0u, ring_bytes);
      zero.fill(ring_v(l, cur_slot_), 0u, ring_bytes);
    }
  give_back(0);
  zero.host_synchronize();
  while (seqs_ == 1 && give_back_pages()) {
  }
  cur().pos = 0;
  cur().kv_dirty_pos = 0;
  cur().spec_verified_n = 0;
  cur().cut_end = 0;
  if (drafter_) drafter_->reset();
}

void MuseEngine::keep_pages(uint32_t upto) {
  draft_end();
  settle_moves();
  give_back(kv_pages(upto));
}

// The pages go back to the pool, the rows the request wrote zeroed on each that no other request holds.
void MuseEngine::give_back(uint32_t keep) {
  const uint32_t held = pages_held(cur_slot_);
  if (keep >= held) return;
  const uint32_t written = uint32_t(std::min<uint64_t>(cur().kv_dirty_pos, uint64_t(held) * kKvPage));
  std::vector<std::pair<size_t, size_t>> freed;   // runs of the pool's rows: the first, how many
  for (const KvPool::Zero& z : pool_.release(cur_slot_, written, keep)) {
    const size_t row = size_t(z.page) * kKvPage;
    if (!freed.empty() && freed.back().first + freed.back().second == row) freed.back().second += z.rows;
    else freed.push_back({row, z.rows});
  }
  cur().kv_dirty_pos = std::min(written, keep * kKvPage);
  write_table(cur_slot_, keep, held - keep);
  l0::CmdList zero = l0::CmdList::immediate_async(ctx_);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    for (const GlobalTensor& t : global_kv(l))
      for (const auto& [row, rows] : freed)
        zero.fill(static_cast<uint8_t*>(t.base) + row * t.row_bytes, 0u, rows * t.row_bytes);
  }
  zero.host_synchronize();
}

size_t MuseEngine::rings_state_bytes() const {
  return size_t(d_.sliding_before(d_.layers)) * kRingKeep * 2 * kv_n_loc() * 2;
}

size_t MuseEngine::state_bytes() const {
  return rings_state_bytes() + (drafter_ ? drafter_->ring_bytes() : 0);
}

size_t MuseEngine::kv_bytes(uint32_t positions) const {
  return size_t(d_.global_before(d_.layers)) * positions * global_kv_bytes_loc();
}

void MuseEngine::save_rings(void* host, uint32_t pos, l0::CmdList* copy_list) {
  settle_moves();
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  auto* dst = static_cast<uint8_t*>(host);
  const size_t row_bytes = size_t(kv_n_loc()) * 2;
  const size_t layer_half = size_t(kRingKeep) * row_bytes;
  const uint32_t keep = std::min(pos, kRingKeep);
  const uint32_t p0 = pos - keep;
  const size_t pad_bytes = size_t(kRingKeep - keep) * row_bytes;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (!d_.is_sliding(l)) continue;
    for (const void* buf : {ring_k(l, cur_slot_), ring_v(l, cur_slot_)}) {
      if (keep > 0) {   // a context shorter than the window leaves the bytes before its rows: load_rings skips them
        const uint32_t s0 = p0 % kRing;
        const uint32_t first = std::min(keep, kRing - s0);
        const uint32_t second = keep - first;
        const auto* src = static_cast<const uint8_t*>(buf);
        cl.copy(dst + pad_bytes, src + size_t(s0) * row_bytes, size_t(first) * row_bytes);
        if (second > 0) cl.copy(dst + pad_bytes + size_t(first) * row_bytes, src, size_t(second) * row_bytes);
      }
      dst += layer_half;
    }
  }
}

void MuseEngine::load_rings(const void* host, uint32_t pos, l0::CmdList* copy_list) {
  settle_moves();
  if (pos > max_len_) throw std::out_of_range("muse: load_state pos past max_len");
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  const auto* src = static_cast<const uint8_t*>(host);
  const size_t row_bytes = size_t(kv_n_loc()) * 2;
  const size_t ring_bytes = size_t(kRing) * row_bytes;
  const size_t layer_half = size_t(kRingKeep) * row_bytes;
  const uint32_t keep = std::min(pos, kRingKeep);
  const uint32_t p0 = pos - keep;
  const size_t pad_bytes = size_t(kRingKeep - keep) * row_bytes;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (!d_.is_sliding(l)) continue;
    for (void* buf : {ring_k(l, cur_slot_), ring_v(l, cur_slot_)}) {
      cl.fill(buf, 0u, ring_bytes);
      if (keep > 0) {
        const uint32_t s0 = p0 % kRing;
        const uint32_t first = std::min(keep, kRing - s0);
        const uint32_t second = keep - first;
        auto* dst = static_cast<uint8_t*>(buf);
        cl.copy(dst + size_t(s0) * row_bytes, src + pad_bytes, size_t(first) * row_bytes);
        if (second > 0) cl.copy(dst, src + pad_bytes + size_t(first) * row_bytes, size_t(second) * row_bytes);
      }
      src += layer_half;
    }
  }
}

void MuseEngine::save_global_kv(uint32_t begin, uint32_t end, void* host, l0::CmdList* copy_list) {
  settle_moves();
  if (begin > end || end > max_len_) throw std::out_of_range("muse: save_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  auto* dst = static_cast<uint8_t*>(host);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    for (const GlobalTensor& t : global_kv(l)) {
      for_runs(cur_slot_, begin, end, [&](uint32_t off, size_t row, uint32_t n) {
        cl.copy(dst + off * t.row_bytes, static_cast<const uint8_t*>(t.base) + row * t.row_bytes, n * t.row_bytes);
      });
      dst += count * t.row_bytes;
    }
  }
}

void MuseEngine::load_global_kv(uint32_t begin, uint32_t end, const void* host, l0::CmdList* copy_list) {
  settle_moves();
  if (begin > end || end > max_len_) throw std::out_of_range("muse: load_kv range out of bounds");
  const uint32_t count = end - begin;
  if (count == 0) return;
  l0::CmdList& cl = copy_list ? *copy_list : imm_;
  need_pages(cur_slot_, end, begin, "load_kv");   // a shared page the restore writes becomes the request's own
  const auto* src = static_cast<const uint8_t*>(host);
  for (uint32_t l = 0; l < d_.layers; ++l) {
    if (d_.is_sliding(l)) continue;
    for (const GlobalTensor& t : global_kv(l)) {
      for_runs(cur_slot_, begin, end, [&](uint32_t off, size_t row, uint32_t n) {
        cl.copy(static_cast<uint8_t*>(t.base) + row * t.row_bytes, src + off * t.row_bytes, n * t.row_bytes);
      });
      src += count * t.row_bytes;
    }
  }
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, end);
}

void MuseEngine::snap_beside_wait() {
  if (snap_copy_) snap_copy_->host_synchronize();
  if (snap_rows_) snap_rows_->host_synchronize();
}

void MuseEngine::snap_state_wait() {
  if (snap_copy_) snap_copy_->host_synchronize();
}

bool MuseEngine::snap_beside_done() {
  return (!snap_copy_ || snap_copy_->host_synchronize(0)) && (!snap_rows_ || snap_rows_->host_synchronize(0));
}

l0::CmdList* MuseEngine::load_list() {
  if (!load_) load_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(ctx_));
  return load_.get();
}

void MuseEngine::save_state(void* host) {
  draft_end();
  if (snap_beside_ && !snap_copy_) snap_copy_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  l0::CmdList* const list = snap_beside_ ? snap_copy_.get() : nullptr;
  // the sliding rings hold kRing positions: a window before a snapshot point is still there after the rows behind it
  const uint32_t snap = cur().snap_view ? cur().snap_at : 0;
  save_rings(host, snap ? snap : cur().pos, list);
  if (drafter_) drafter_->save_ring(static_cast<uint8_t*>(host) + rings_state_bytes(), list, snap);
}

void MuseEngine::load_state(const void* host, uint32_t pos) {
  draft_end();
  load_rings(host, pos, load_list());   // some 160 small copies and fills, waited for once
  if (drafter_) drafter_->load_ring(static_cast<const uint8_t*>(host) + rings_state_bytes(), load_list());
  load_list()->host_synchronize();
  Control c{};
  c.pos = pos;
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  cur().pos = pos;
  cur().spec_verified_n = 0;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, pos);
}

void MuseEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  draft_end();   // a kept tree path's rows move into the pages as the draft behind its step starts
  if (snap_beside_ && !snap_rows_) snap_rows_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  save_global_kv(begin, end, host, snap_beside_ ? snap_rows_.get() : nullptr);
}

void MuseEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  draft_end();
  load_global_kv(begin, end, host, load_list());
  load_list()->host_synchronize();
}

void MuseEngine::read_linear_device(uint32_t layer, model::MuseLinearId id, std::vector<uint32_t>& codes,
                                    std::vector<uint16_t>& scale, std::vector<uint16_t>& offset) {
  const Linear& w = (id == model::MuseLinearId::LmHead) ? head_ : layers_.at(layer).lin[size_t(id)];
  codes.resize(size_t(w.K / 8) * w.N);
  scale.resize(size_t(w.K / d_.group) * w.N);
  offset.resize(scale.size());
  imm_.copy(codes.data(), w.codes->ptr(), codes.size() * 4);
  imm_.copy(scale.data(), w.scale->ptr(), scale.size() * 2);
  imm_.copy(offset.data(), w.offset->ptr(), offset.size() * 2);
}

void MuseEngine::read_embed_device(std::vector<uint8_t>& codes, std::vector<uint16_t>& scale,
                                   std::vector<uint16_t>& offset) {
  codes.resize(size_t(d_.vocab) * d_.hidden / 2);
  scale.resize(size_t(d_.vocab) * (d_.hidden / d_.group));
  offset.resize(scale.size());
  imm_.copy(codes.data(), emb_codes_->ptr(), codes.size());
  imm_.copy(scale.data(), emb_scale_->ptr(), scale.size() * 2);
  imm_.copy(offset.data(), emb_offset_->ptr(), offset.size() * 2);
}

void MuseEngine::read_persistent_state(std::vector<uint8_t>& out) {
  settle_moves();
  const size_t sb = state_bytes();
  const size_t kb = kv_bytes(cur().pos);
  out.resize(sizeof(Control) + sb + kb);
  imm_.copy(out.data(), ctrl_->ptr(), sizeof(Control));
  save_state(out.data() + sizeof(Control));
  save_kv(0, cur().pos, out.data() + sizeof(Control) + sb);
}

void MuseEngine::poison_scratch() {
  constexpr uint32_t kPoison = 0xA5A5A5A5u;
  auto fill = [&](const std::unique_ptr<l0::Mem>& m) {
    if (m && m->size()) imm_.fill(m->ptr(), kPoison, m->size());
  };
  for (const auto* m : {&h_, &xq_, &part_, &qv_, &g_, &attn_acc_, &attn_ms_, &attn_out_, &logits_, &argmax_part_,
                        &sw_h_, &sw_amax_, &post_a_, &post_ssa_, &post_ssh_, &post_mh_, &post_mn_, &pf_ids_, &pf_h_,
                        &pf_xq_, &pf_part_, &pf_q_, &pf_g_, &pf_attn_, &pf_w_, &pf_wk_, &pf_wv_, &pf_xq_i8_, &pf_xs_,
                        &pf_xsum_}) {
    fill(*m);
  }
  for (const PfLane& ln : pf_lanes_) {
    for (const auto* m : {&ln.h, &ln.part, &ln.q, &ln.g, &ln.attn, &ln.peer}) fill(*m);
  }
}

uint32_t MuseEngine::step(uint32_t id, uint32_t pos) {
  if (pos >= max_len_) throw std::out_of_range("muse: position " + std::to_string(pos) + " past max_len");
  need_pages(cur_slot_, pos + 1, pos, "step");
  Control c{};
  c.pos = pos;
  c.n_active = 1;
  c.cur_token[0] = id;
  if (seqs_ > 1) {
    c.deep_cur[0] = pos;
    c.deep_cur[16] = cur_slot_;
    c.deep_cur[32] = kv_stride();
  }
  imm_.copy(ctrl_->ptr(), &c, sizeof(Control));
  execute(tap_list_ ? *tap_list_ : list_, 1);
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  if (drafter_) drafter_->commit({{cur_slot_, pos, 1, 0}});
  cur().head_id = c.out_token[0];
  cur().pos = pos + 1;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos);
  return cur().head_id;
}

std::vector<uint32_t> MuseEngine::generate(uint32_t n, double* seconds) {
  Control c{};
  imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
  if (c.pos + n > max_len_) throw std::out_of_range("muse: generating past max_len");
  need_pages(cur_slot_, c.pos + n, c.pos, "generate");
  std::vector<uint32_t> out;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    q_.execute(list_, &fence_);
    fence_.wait();
    imm_.copy(&c, ctrl_->ptr(), sizeof(Control));
    out.push_back(c.out_token[0]);
  }
  cur().pos = c.pos;
  cur().kv_dirty_pos = std::max(cur().kv_dirty_pos, cur().pos);
  if (seconds) *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

std::vector<uint16_t> MuseEngine::taps() {
  if (!taps_) return {};
  std::vector<uint16_t> v(size_t(d_.layers + 1) * d_.hidden);
  imm_.copy(v.data(), taps_->ptr(), v.size() * 2);
  return v;
}

std::vector<float> MuseEngine::logits() {
  std::vector<float> v(d_.vocab);
  read_logits(v);
  return v;
}

void MuseEngine::read_logits(std::span<float> dst) {
  if (dst.size() < d_.vocab) throw std::out_of_range("muse: logits destination too small");
  imm_.copy(dst.data(), logits_->ptr(), size_t(d_.vocab) * 4);
}

void MuseEngine::read_logits_local(std::span<float> dst) {
  if (dst.size() < vocab_loc()) throw std::out_of_range("muse: local logits destination too small");
  imm_.copy(dst.data(), logits_->ptr(), size_t(vocab_loc()) * 4);
}

}  // namespace runtime::muse

namespace runtime::muse {

void MuseEngine::profile_step(std::map<std::string, double>& profile) {
  need_pages(cur_slot_, cur().pos + 1, cur().pos, "profile_step");
  l0::CmdList L = l0::CmdList::regular(ctx_);
  Prof prof(ctx_);
  record(L, &prof);
  q_.execute(L, &fence_);
  fence_.wait();
  for (size_t i = 0; i < prof.ev.size(); ++i) profile[prof.fam[i]] += prof.ev[i].duration_us();
}

}  // namespace runtime::muse
