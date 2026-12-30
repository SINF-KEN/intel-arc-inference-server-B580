#include "loader/mistral5_loader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <memory>
#include <numeric>
#include <print>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/chrome_trace.h"
#include "common/parallel_for.h"
#include "l0/cmdlist.h"
#include "loader/lm_head_funnel.h"
#include "loader/lm_head_int8.h"
#include "loader/snapshot.h"

namespace loader {
namespace {

constexpr size_t kPage = 4096;

inline size_t align_up_page(size_t n) { return (n + kPage - 1u) & ~(kPage - 1u); }

void pread_all(int fd, void* dst, size_t n, uint64_t off) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < n) {
    ssize_t r = ::pread(fd, p + done, n - done, off_t(off + done));
    if (r <= 0) throw std::runtime_error("pread failed on safetensors shard");
    done += size_t(r);
  }
}

uint16_t f32_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant = (mant | 0x800000u) >> (1 - exp);
    return uint16_t(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

l0::Mem make_dev_upload(l0::Context& ctx, l0::CmdList& cl, const void* src, size_t bytes) {
  l0::Mem m(ctx, l0::MemKind::Device, bytes, 256);
  cl.copy(m.ptr(), src, bytes);
  return m;
}

// Quantize BF16 [N][K] into 16x16 INT8 tiles + fp32 scales[N]. Wide projections keep
// four consecutive K tiles together, then advance N so adjacent subgroups read adjacent KiB.
void upload_linear_int8(l0::Context& ctx, l0::CmdList& cl, const uint16_t* bf16_w, uint32_t K, uint32_t N,
                        M5Linear& out) {
  out.K = K;
  out.N = N;
  out.kind = model::M5DenseWeights::Int8;

  const size_t q_bytes = size_t(K) * N;
  std::vector<int8_t> q_tiled(q_bytes);
  std::vector<float> scales(N);
  const uint32_t k16 = K / 16;

  common::parallel_for(N / 16, 0, [&](size_t nt) {
    std::vector<int8_t> row_q(K);
    for (uint32_t lane = 0; lane < 16; ++lane) {
      const uint32_t n = nt * 16 + lane;
      scales[n] = quantise_row_int8(bf16_w + size_t(n) * K, K, row_q.data());
      for (uint32_t kb = 0; kb < k16; ++kb) {
        const size_t tile = ((N >= 4096 || (N >= 3072 && K >= 1536)) && K % 64 == 0) ? (size_t(kb / 4) * (N / 16) + nt) * 4 + kb % 4 : nt * k16 + kb;
        int8_t* dst = q_tiled.data() + tile * 256 + lane;
        for (uint32_t j = 0; j < 16; ++j) {
          dst[j * 16] = row_q[kb * 16 + j];
        }
      }
    }
  });

  l0::Mem w = make_dev_upload(ctx, cl, q_tiled.data(), q_bytes);
  l0::Mem s = make_dev_upload(ctx, cl, scales.data(), size_t(N) * sizeof(float));
  out.weight.swap(w);
  out.scales.swap(s);
}

// Quantize BF16 [N][K] into 512B-aligned symmetric INT4 g64 tiles + separate coalesced fp16 scales.
// Wide projections (N >= 3072, ng % 4 == 0) use K-major 2 KiB runs ([g/4][nt][g%4]) for GDDR6 coalescing.
void upload_linear_int4(l0::Context& ctx, l0::CmdList& cl, const uint16_t* bf16_w, uint32_t K, uint32_t N,
                        M5Linear& out) {
  out.K = K;
  out.N = N;
  out.kind = model::M5DenseWeights::Int4;

  const uint32_t ng = K / 64;
  const size_t n_tiles = N / 16;
  const bool kmajor = (N >= 3072) && ((ng & 3u) == 0u);
  const size_t n_blocks = n_tiles * ng;
  std::vector<uint32_t> packed(n_blocks * 128, 0);
  std::vector<uint16_t> scales(n_blocks * 16, 0);

  common::parallel_for(n_tiles, 0, [&](size_t nt) {
    for (uint32_t g = 0; g < ng; ++g) {
      const size_t tidx = kmajor ? ((size_t(g >> 2) * n_tiles + nt) * 4u + (g & 3u)) : (nt * ng + g);
      uint32_t* blk = packed.data() + tidx * 128;
      uint16_t* sc_f16 = scales.data() + tidx * 16;
      for (uint32_t lane = 0; lane < 16; ++lane) {
        const uint32_t n = nt * 16 + lane;
        const uint16_t* row = bf16_w + size_t(n) * K + size_t(g) * 64;
        float amax = 0.0f;
        float vals[64];
        for (uint32_t i = 0; i < 64; ++i) {
          vals[i] = common::bf16_to_f32(row[i]);
          amax = std::max(amax, std::fabs(vals[i]));
        }
        const float sc = amax > 0.0f ? (amax / 7.0f) : 0.0f;
        const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
        sc_f16[lane] = f32_to_f16(sc);
        for (uint32_t w8 = 0; w8 < 8; ++w8) {
          uint32_t word = 0;
          for (uint32_t j = 0; j < 8; ++j) {
            int q = int(std::nearbyint(vals[w8 * 8 + j] * inv));
            q = std::clamp(q, -8, 7);
            word |= uint32_t(q + 8) << (j * 4);
          }
          blk[w8 * 16 + lane] = word;
        }
      }
    }
  });

  l0::Mem w = make_dev_upload(ctx, cl, packed.data(), packed.size() * sizeof(uint32_t));
  l0::Mem s = make_dev_upload(ctx, cl, scales.data(), scales.size() * sizeof(uint16_t));
  out.weight.swap(w);
  out.scales.swap(s);
}

void upload_linear(l0::Context& ctx, l0::CmdList& cl, const uint16_t* bf16_w, uint32_t K, uint32_t N,
                   model::M5DenseWeights kind, M5Linear& out) {
  if (kind == model::M5DenseWeights::Int4) upload_linear_int4(ctx, cl, bf16_w, K, N, out);
  else upload_linear_int8(ctx, cl, bf16_w, K, N, out);
}

void upload_bf16_linear(l0::Context& ctx, l0::CmdList& cl, const uint16_t* bf16_w, uint32_t K, uint32_t N,
                        M5Bf16Linear& out) {
  out.K = K;
  out.N = N;
  l0::Mem w = make_dev_upload(ctx, cl, bf16_w, size_t(K) * N * sizeof(uint16_t));
  out.weight.swap(w);
}

const TensorInfo* req_tensor(const SafetensorsSet& set, const std::string& name) {
  auto it = set.tensors().find(name);
  if (it == set.tensors().end()) throw std::runtime_error("mistral5 checkpoint missing tensor: " + name);
  return &it->second;
}

void upload_bf16_vec(l0::Context& ctx, l0::CmdList& cl, const SafetensorsSet& set, const std::string& name,
                     l0::Mem& dst) {
  const TensorInfo& t = *req_tensor(set, name);
  const size_t nb = set.bytes(t);
  std::vector<uint8_t> buf(nb);
  set.read_bytes(t, 0, nb, buf.data());
  l0::Mem m = make_dev_upload(ctx, cl, buf.data(), nb);
  dst.swap(m);
}

void upload_as_f32_vec(l0::Context& ctx, l0::CmdList& cl, const SafetensorsSet& set, const std::string& name,
                       l0::Mem& dst) {
  const TensorInfo& t = *req_tensor(set, name);
  const size_t nb = set.bytes(t);
  std::vector<uint8_t> raw(nb);
  set.read_bytes(t, 0, nb, raw.data());
  std::vector<float> f32;
  if (t.dtype == "F32") {
    f32.resize(nb / 4);
    std::memcpy(f32.data(), raw.data(), nb);
  } else if (t.dtype == "BF16") {
    const size_t n = nb / 2;
    f32.resize(n);
    const auto* u16 = reinterpret_cast<const uint16_t*>(raw.data());
    for (size_t i = 0; i < n; ++i) f32[i] = common::bf16_to_f32(u16[i]);
  } else {
    throw std::runtime_error("unexpected dtype " + t.dtype + " for " + name);
  }
  l0::Mem m = make_dev_upload(ctx, cl, f32.data(), f32.size() * sizeof(float));
  dst.swap(m);
}

std::vector<uint16_t> read_bf16_concat(const SafetensorsSet& set, const std::vector<std::string>& names) {
  size_t total_u16 = 0;
  for (const auto& n : names) total_u16 += set.bytes(*req_tensor(set, n)) / 2;
  std::vector<uint16_t> buf(total_u16);
  size_t off = 0;
  for (const auto& n : names) {
    const TensorInfo& t = *req_tensor(set, n);
    const size_t nb = set.bytes(t);
    if (nb >= (8ULL << 20)) set.read_into(t, buf.data() + off, 4);
    else set.read_bytes(t, 0, nb, buf.data() + off);
    off += nb / 2;
  }
  return buf;
}

void load_wide_conn(l0::Context& ctx, l0::CmdList& cl, const SafetensorsSet& set, const std::string& prefix,
                    M5WideConn& c) {
  upload_as_f32_vec(ctx, cl, set, prefix + ".reader.read_logit", c.read_logit);
  upload_as_f32_vec(ctx, cl, set, prefix + ".writer.write_logit", c.write_logit);
  upload_as_f32_vec(ctx, cl, set, prefix + ".writer.discount.retention_logit", c.ret_logit);
}

size_t detect_safe_host_ram_budget() {
  struct sysinfo si{};
  const size_t total = (::sysinfo(&si) == 0) ? (size_t(si.totalram) * size_t(si.mem_unit)) : (24ULL << 30);
  // Read MemAvailable so the host expert slab stays completely in physical RAM rather than
  // spilling early layers and the funnel INT8 head into zram/disk swap during inference.
  size_t avail = 0;
  if (std::ifstream mi("/proc/meminfo"); mi) {
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (mi >> key >> kb >> unit) {
      if (key == "MemAvailable:") {
        avail = kb << 10;
        break;
      }
    }
  }
  // Reserve 5.5 GiB below MemAvailable (for Level Zero GTT/driver buffers, temporary load
  // buffers, slab alignment, and OS headroom) and at least 6.5 GiB below total RAM.
  const size_t by_total = total > (6500ULL << 20) ? (total - (6500ULL << 20)) : (4ULL << 30);
  if (avail > 0) {
    const size_t reserve = 5632ULL << 20;
    const size_t by_avail = avail > reserve ? (avail - reserve) : (4ULL << 30);
    return std::min(by_total, by_avail);
  }
  return by_total;
}

}  // namespace

bool is_mistral5_checkpoint(const std::string& snapshot_dir) {
  try {
    const common::json::Value p = read_json(snapshot_dir + "params.json");
    if (!p.is_object()) return false;
    return p.find("hybrid_layer_pattern") != nullptr && p.find("gdp") != nullptr && p.find("residual") != nullptr;
  } catch (const std::exception&) {
    return false;
  }
}

model::Mistral5Desc mistral5_checkpoint_desc(const std::string& snapshot_dir, uint32_t blocks_limit) {
  const common::json::Value p = read_json(snapshot_dir + "params.json");
  return model::parse_mistral5_params(p, blocks_limit);
}

// --- M5HostExpertStore ---

M5HostExpertStore::~M5HostExpertStore() {
  drain_prefetch();
  if (slab_) std::free(slab_);
  for (int fd : fds_) {
    if (fd >= 0) ::close(fd);
  }
}

M5HostExpertStore::M5HostExpertStore(M5HostExpertStore&& o) noexcept
    : moe_layers_(o.moe_layers_),
      num_experts_(o.num_experts_),
      latent_(o.latent_),
      inter_(o.inter_),
      w1_q_bytes_(o.w1_q_bytes_),
      w1_s_bytes_(o.w1_s_bytes_),
      w2_q_bytes_(o.w2_q_bytes_),
      w2_s_bytes_(o.w2_s_bytes_),
      exp_bytes_(o.exp_bytes_),
      slot_stride_(o.slot_stride_),
      ram_slots_(o.ram_slots_),
      slab_(o.slab_),
      slot_lead_(std::move(o.slot_lead_)),
      fds_(std::move(o.fds_)),
      uring_(std::move(o.uring_)),
      disk_(std::move(o.disk_)),
      layer_preloaded_(std::move(o.layer_preloaded_)),
      layer_ram_count_(std::move(o.layer_ram_count_)),
      eval_pf_ready_(std::move(o.eval_pf_ready_)),
      eval_pf_inflight_(std::move(o.eval_pf_inflight_)),
      eval_pf_adopted_(std::move(o.eval_pf_adopted_)),
      free_slots_(std::move(o.free_slots_)),
      layout_(std::move(o.layout_)),
      pin_count_(std::move(o.pin_count_)),
      probation_(std::move(o.probation_)),
      lru_(std::move(o.lru_)),
      cache_map_(std::move(o.cache_map_)),
      eval_index_(std::move(o.eval_index_)),
      eval_cold_(std::move(o.eval_cold_)),
      eval_views_(std::move(o.eval_views_)),
      eval_slots_(std::move(o.eval_slots_)),
      eval_reqs_(std::move(o.eval_reqs_)),
      eval_req_cold_idx_(std::move(o.eval_req_cold_idx_)),
      eval_req_stage_(std::move(o.eval_req_stage_)),
      eval_cold_view_idx_(std::move(o.eval_cold_view_idx_)),
      eval_cold_w1_left_(std::move(o.eval_cold_w1_left_)),
      eval_cold_w2_left_(std::move(o.eval_cold_w2_left_)),
      eval_fallback_(std::move(o.eval_fallback_)),
      eval_promote_(std::move(o.eval_promote_)),
      bg_promote_(std::move(o.bg_promote_)),
      promote_tmp_(std::move(o.promote_tmp_)),
      ram_hits_(o.ram_hits_),
      nvme_misses_(o.nvme_misses_),
      pf_submitted_(o.pf_submitted_),
      pf_hits_(o.pf_hits_),
      pf_ready_hits_(o.pf_ready_hits_) {
  for (uint32_t r = 0; r < kPfRings; ++r) pf_rings_[r] = std::move(o.pf_rings_[r]);
  o.slab_ = nullptr;
}

M5HostExpertStore& M5HostExpertStore::operator=(M5HostExpertStore&& o) noexcept {
  if (this == &o) return *this;
  this->~M5HostExpertStore();
  new (this) M5HostExpertStore(std::move(o));
  return *this;
}

void M5HostExpertStore::init(uint32_t moe_layers, uint32_t num_experts, uint32_t latent, uint32_t inter,
                             size_t w1_q_bytes, size_t w1_s_bytes, size_t w2_q_bytes, size_t w2_s_bytes,
                             uint32_t ram_slots, std::vector<std::string> shard_paths) {
  moe_layers_ = moe_layers;
  num_experts_ = num_experts;
  latent_ = latent;
  inter_ = inter;
  w1_q_bytes_ = w1_q_bytes;
  w1_s_bytes_ = w1_s_bytes;
  w2_q_bytes_ = w2_q_bytes;
  w2_s_bytes_ = w2_s_bytes;
  exp_bytes_ = w1_q_bytes + w1_s_bytes + w2_q_bytes + w2_s_bytes;
  // Each slot reserves one extra page so an unaligned safetensors expert offset (lead < 4096)
  // can DMA straight into slab_ + slot * slot_stride_ with O_DIRECT and zero bounce copy.
  slot_stride_ = align_up_page(exp_bytes_ + (kPage - 1u));
  ram_slots_ = std::max<uint32_t>(ram_slots, 40u);
  const uint32_t extra_pf = shard_paths.empty() ? 0u : kPfSlots;
  const uint32_t total_slots = ram_slots_ + extra_pf;
  layout_.resize(total_slots);
  pin_count_.assign(total_slots, 0);
  slot_lead_.assign(total_slots, 0);
  eval_index_.assign(num_experts_, -1);
  promote_tmp_.resize(w2_q_bytes_ + w2_s_bytes_);

  const size_t slab_bytes = size_t(total_slots) * slot_stride_;
  slab_ = static_cast<uint8_t*>(std::aligned_alloc(kPage, slab_bytes));
  if (!slab_) throw std::runtime_error("failed to allocate host RAM slab for MXFP4 experts");
#ifdef MADV_NOHUGEPAGE
  // With transparent huge pages set to always, compaction pushed 1.5 GiB
  // of the B580 server into zram during preload despite 5 GiB available.
  (void)::madvise(slab_, slab_bytes, MADV_NOHUGEPAGE);
#endif

  free_slots_.resize(ram_slots_);
  for (uint32_t i = 0; i < ram_slots_; ++i) free_slots_[i] = ram_slots_ - 1 - i;
  for (uint32_t i = 0; i < extra_pf; ++i) {
    pf_rings_[i / kPfSlotsPerRing].slab_slots[i % kPfSlotsPerRing] = ram_slots_ + i;
  }

  disk_.resize(size_t(moe_layers) * num_experts);
  layer_preloaded_.assign(moe_layers, 0);
  layer_ram_count_.assign(moe_layers, 0);
  fds_.reserve(shard_paths.size());
  for (const auto& sp : shard_paths) {
    int fd = ::open(sp.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open shard for Tier-3 NVMe backing: " + sp);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    fds_.push_back(fd);
  }
  if (!shard_paths.empty()) {
    uring_ = std::make_unique<NvmeUringReader>(shard_paths, 128, true);
    for (uint32_t r = 0; r < kPfRings; ++r) {
      pf_rings_[r].uring = std::make_unique<NvmeUringReader>(shard_paths, 32, true);
    }
  }
}

void M5HostExpertStore::register_disk(uint32_t moe_layer, uint32_t exp_id, uint32_t file_idx,
                                      uint64_t w1_q_off, uint64_t w1_s_off, uint64_t w2_q_off, uint64_t w2_s_off) {
  M5DiskExpert& d = disk_[size_t(moe_layer) * num_experts_ + exp_id];
  d.fd = fds_[file_idx];
  d.file_idx = file_idx;
  d.w1_q_off = w1_q_off;
  d.w1_s_off = w1_s_off;
  d.w2_q_off = w2_q_off;
  d.w2_s_off = w2_s_off;
  d.contiguous = (w1_q_off + w1_q_bytes_ == w1_s_off && w1_s_off + w1_s_bytes_ == w2_q_off &&
                  w2_q_off + w2_q_bytes_ == w2_s_off);
}

void M5HostExpertStore::preload_ram(uint32_t moe_layer, uint32_t exp_id, const uint8_t* w1_q, const uint8_t* w1_s,
                                    const uint8_t* w2_q, const uint8_t* w2_s) {
  if (free_slots_.empty()) return;
  const uint32_t slot = free_slots_.back();
  free_slots_.pop_back();
  slot_lead_[slot] = 0;
  uint8_t* dst = slot_ptr(slot);
  std::memcpy(dst, w1_q, w1_q_bytes_);
  std::memcpy(dst + w1_q_bytes_, w1_s, w1_s_bytes_);
  cpu::transpose_w2_mxfp4(w2_q, w2_s, dst + w1_q_bytes_ + w1_s_bytes_,
                          dst + w1_q_bytes_ + w1_s_bytes_ + w2_q_bytes_, latent_, inter_);
  const uint64_t k = key_of(moe_layer, exp_id);
  layout_[slot] = Layout::TransposedW2;
  lru_.emplace_front(k, slot);
  cache_map_[k] = lru_.begin();
  if (moe_layer < layer_preloaded_.size()) ++layer_preloaded_[moe_layer];
  if (moe_layer < layer_ram_count_.size()) ++layer_ram_count_[moe_layer];
}

void M5HostExpertStore::preload_ram_batch(uint32_t moe_layer, const std::vector<PreloadEntry>& entries,
                                          NvmeUringReader& reader, const SafetensorsSet& set,
                                          const std::vector<const TensorInfo*>& t_w1q,
                                          const std::vector<const TensorInfo*>& t_w1s,
                                          const std::vector<const TensorInfo*>& t_w2q,
                                          const std::vector<const TensorInfo*>& t_w2s) {
  const size_t n = std::min(entries.size(), free_slots_.size());
  if (n == 0) return;

  std::vector<uint32_t> slots(n);
  std::vector<NvmeReadReq> reqs;
  reqs.reserve(n);
  std::vector<size_t> non_contig;

  for (size_t i = 0; i < n; ++i) {
    const uint32_t slot = free_slots_.back();
    free_slots_.pop_back();
    slots[i] = slot;
    const PreloadEntry& e = entries[i];
    if (e.contiguous && reader.o_direct_active(e.file_idx)) {
      const uint64_t off_a = e.w1_q_off & ~(uint64_t(kPage) - 1u);
      const uint16_t lead = uint16_t(e.w1_q_off - off_a);
      const uint32_t len_a = uint32_t(align_up_page(size_t(lead) + exp_bytes_));
      slot_lead_[slot] = lead;
      reqs.push_back({off_a, len_a, slot_raw(slot), e.file_idx, uint32_t(size_t(lead) + exp_bytes_)});
    } else if (e.contiguous) {
      slot_lead_[slot] = 0;
      reqs.push_back({e.w1_q_off, uint32_t(exp_bytes_), slot_raw(slot), e.file_idx, uint32_t(exp_bytes_)});
    } else {
      slot_lead_[slot] = 0;
      non_contig.push_back(i);
    }
  }

  if (!reqs.empty()) reader.read_batch(reqs.data(), reqs.size());
  for (size_t i : non_contig) {
    uint8_t* dst = slot_ptr(slots[i]);
    set.read_bytes(*t_w1q[i], 0, w1_q_bytes_, dst);
    set.read_bytes(*t_w1s[i], 0, w1_s_bytes_, dst + w1_q_bytes_);
    set.read_bytes(*t_w2q[i], 0, w2_q_bytes_, dst + w1_q_bytes_ + w1_s_bytes_);
    set.read_bytes(*t_w2s[i], 0, w2_s_bytes_, dst + w1_q_bytes_ + w1_s_bytes_ + w2_q_bytes_);
  }

  // Pair W1 only for BF16 preloads, reusing the W2 transpose scratch.
  // First touches and promotions keep W1 in checkpoint order.
  const bool pair = cpu::mxfp4_bf16(cpu::best_isa());
  const size_t w2_off = w1_q_bytes_ + w1_s_bytes_;
  const size_t w2_bytes = w2_q_bytes_ + w2_s_bytes_;
  common::parallel_for(n, 0, [&](size_t i) {
    thread_local std::vector<uint8_t> tmp;
    if (tmp.size() < w2_bytes) tmp.resize(w2_bytes);
    if (pair) cpu::pair_w1_mxfp4(slot_ptr(slots[i]), tmp.data(), latent_, inter_);
    uint8_t* w2 = slot_ptr(slots[i]) + w2_off;
    std::memcpy(tmp.data(), w2, w2_bytes);
    cpu::transpose_w2_mxfp4(tmp.data(), tmp.data() + w2_q_bytes_, w2, w2 + w2_q_bytes_, latent_, inter_);
  });

  // Preserve exact initial LRU order (entries ordered by ascending exp_id).
  for (size_t i = 0; i < n; ++i) {
    const uint64_t k = key_of(moe_layer, entries[i].exp_id);
    const uint32_t slot = slots[i];
    layout_[slot] = pair ? Layout::PairedW1TransposedW2 : Layout::TransposedW2;
    lru_.emplace_front(k, slot);
    cache_map_[k] = lru_.begin();
  }
  if (moe_layer < layer_preloaded_.size()) layer_preloaded_[moe_layer] += uint32_t(n);
  if (moe_layer < layer_ram_count_.size()) layer_ram_count_[moe_layer] += uint32_t(n);
}

// Preloads arrive in layer order. Evict the least frequent untouched experts first,
// then let normal hits move them to the front. List sorting preserves cache_map_ iterators.
void M5HostExpertStore::rank_preloads(std::span<const uint32_t> counts) {
  const auto frequency = [&](uint64_t key) { return counts[(key >> 32) * num_experts_ + uint32_t(key)]; };
  lru_.sort([&](const auto& a, const auto& b) { return frequency(a.first) > frequency(b.first); });
}

cpu::Mxfp4ExpertView M5HostExpertStore::make_view(uint32_t slot, float weight) const {
  const uint8_t* base = slot_ptr(slot);
  cpu::Mxfp4ExpertView v;
  v.w1_q = base;
  v.w1_s = base + w1_q_bytes_;
  v.w2_q = base + w1_q_bytes_ + w1_s_bytes_;
  v.w2_s = base + w1_q_bytes_ + w1_s_bytes_ + w2_q_bytes_;
  v.route_weight = weight;
  v.w2_transposed = layout_[slot] == Layout::TransposedW2 || layout_[slot] == Layout::PairedW1TransposedW2;
  v.w1_paired = layout_[slot] == Layout::PairedW1TransposedW2;
  return v;
}

void M5HostExpertStore::read_from_disk_fallback(const M5DiskExpert& d, uint8_t* dst) const {
  const size_t w1 = w1_q_bytes_ + w1_s_bytes_;
  if (d.contiguous) {
    pread_all(d.fd, dst, exp_bytes_, d.w1_q_off);
  } else {
    pread_all(d.fd, dst, w1_q_bytes_, d.w1_q_off);
    pread_all(d.fd, dst + w1_q_bytes_, w1_s_bytes_, d.w1_s_off);
    pread_all(d.fd, dst + w1, w2_q_bytes_, d.w2_q_off);
    pread_all(d.fd, dst + w1 + w2_q_bytes_, w2_s_bytes_, d.w2_s_off);
  }
}

void M5HostExpertStore::drain_prefetch() noexcept {
  for (auto& pr : pf_rings_) {
    if (pr.uring && pr.uring->uring_active() && pr.uring->inflight() > 0) {
      pr.uring->drain_inflight(pr.reqs.data(), pr.reqs.size());
    }
    pr.entries.clear();
    pr.reqs.clear();
    pr.req_entry_idx.clear();
    pr.req_stage.clear();
    pr.layer = UINT32_MAX;
    pr.busy_in_eval = false;
  }
}

bool M5HostExpertStore::try_prefetch(uint32_t next_layer, std::span<const uint32_t> pred_ids, uint32_t rows,
                                     uint32_t top_k, std::span<const int32_t> next_vram_map) {
  if (next_layer >= moe_layers_) return false;
  auto& pr = pf_rings_[next_layer & 1u];
  if (!pr.uring || !pr.uring->uring_active() || pr.busy_in_eval) return false;
  if (pr.uring->inflight() > 0) {
    uint32_t done_ids[32];
    while (pr.uring->inflight() > 0) {
      const uint32_t got = pr.uring->poll_some_async(pr.reqs.data(), pr.reqs.size(), done_ids, 32u);
      if (got == 0) break;
      for (uint32_t i = 0; i < got; ++i) {
        const uint8_t ei = pr.req_entry_idx[done_ids[i]];
        const uint8_t st = pr.req_stage[done_ids[i]];
        if (ei < pr.entries.size()) {
          if (st == 0 && pr.entries[ei].w1_left > 0) --pr.entries[ei].w1_left;
          else if (st == 1 && pr.entries[ei].w2_left > 0) --pr.entries[ei].w2_left;
        }
      }
    }
    if (pr.uring->inflight() > 0) return false;
  }

  pr.entries.clear();
  pr.reqs.clear();
  pr.req_entry_idx.clear();
  pr.req_stage.clear();
  pr.layer = next_layer;

  static const uint32_t kMaxRank = [] {
    if (const char* e = std::getenv("B70_M5_PF_RANK"); e && *e) {
      unsigned long v = std::strtoul(e, nullptr, 10);
      if (v >= 1 && v <= 10) return uint32_t(v);
    }
    return 6u;
  }();
  static const uint32_t kMaxPf = [] {
    if (const char* e = std::getenv("B70_M5_PF_MAX"); e && *e) {
      unsigned long v = std::strtoul(e, nullptr, 10);
      if (v >= 1 && v <= kPfSlotsPerRing) return uint32_t(v);
    }
    return kPfSlotsPerRing;
  }();

  struct Cand {
    uint32_t id;
    uint16_t hits;
    uint16_t best_rank;
  };
  Cand cands[64];
  uint32_t n_cands = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t rk = 0; rk < top_k; ++rk) {
      const uint32_t id = pred_ids[size_t(r) * top_k + rk];
      if (id >= num_experts_) continue;
      if (id < next_vram_map.size() && next_vram_map[id] >= 0) continue;
      if (cache_map_.find(key_of(next_layer, id)) != cache_map_.end()) continue;
      const M5DiskExpert& d = disk_[size_t(next_layer) * num_experts_ + id];
      if (!d.contiguous || !pr.uring->o_direct_active(d.file_idx)) continue;
      uint32_t ci = 0;
      for (; ci < n_cands; ++ci) {
        if (cands[ci].id == id) {
          ++cands[ci].hits;
          if (rk < cands[ci].best_rank) cands[ci].best_rank = uint16_t(rk);
          break;
        }
      }
      if (ci == n_cands && n_cands < 64u) {
        cands[n_cands++] = {id, 1u, uint16_t(rk)};
      }
    }
  }
  // Keep only high-confidence predictions (multi-row consensus or top-kMaxRank) and sort by confidence.
  uint32_t keep = 0;
  for (uint32_t i = 0; i < n_cands; ++i) {
    if (cands[i].hits >= 2u || cands[i].best_rank < kMaxRank) cands[keep++] = cands[i];
  }
  if (keep == 0) {
    pr.layer = UINT32_MAX;
    return false;
  }
  std::sort(cands, cands + keep, [](const Cand& a, const Cand& b) {
    if (a.hits != b.hits) return a.hits > b.hits;
    return a.best_rank < b.best_rank;
  });
  const uint32_t n_chosen = std::min(keep, kMaxPf);

  const uint32_t qcap = pr.uring->queue_capacity();
  const uint32_t target_chunk = (n_chosen * 8u <= qcap) ? (512u * 1024u) : uint32_t(align_up_page(exp_bytes_ / 4u));
  const size_t w1_bytes = w1_q_bytes_ + w1_s_bytes_;
  for (uint32_t ei = 0; ei < n_chosen; ++ei) {
    const uint32_t id = cands[ei].id;
    const uint32_t slab_slot = pr.slab_slots[ei];
    const M5DiskExpert& d = disk_[size_t(next_layer) * num_experts_ + id];
    const uint64_t off_a = d.w1_q_off & ~(uint64_t(kPage) - 1u);
    const uint16_t lead = uint16_t(d.w1_q_off - off_a);
    const uint32_t need = uint32_t(size_t(lead) + exp_bytes_);
    const uint32_t len_a = uint32_t(align_up_page(need));
    const uint32_t w1_end = std::min(len_a, uint32_t(align_up_page(size_t(lead) + w1_bytes)));
    slot_lead_[slab_slot] = lead;
    uint16_t nw1 = 0, nw2 = 0;
    for (uint32_t off = 0; off < w1_end; off += target_chunk) {
      const uint32_t len = std::min(target_chunk, w1_end - off);
      pr.reqs.push_back({off_a + off, len, slot_raw(slab_slot) + off, d.file_idx, std::min(len, need - off)});
      pr.req_entry_idx.push_back(uint8_t(ei));
      pr.req_stage.push_back(0u);
      ++nw1;
    }
    for (uint32_t off = w1_end; off < len_a; off += target_chunk) {
      const uint32_t len = std::min(target_chunk, len_a - off);
      pr.reqs.push_back({off_a + off, len, slot_raw(slab_slot) + off, d.file_idx, std::min(len, need - off)});
      pr.req_entry_idx.push_back(uint8_t(ei));
      pr.req_stage.push_back(1u);
      ++nw2;
    }
    pr.entries.push_back({id, slab_slot, nw1, nw2});
  }
  if (pr.reqs.size() > qcap) {
    pr.entries.clear();
    pr.reqs.clear();
    pr.req_entry_idx.clear();
    pr.req_stage.clear();
    pr.layer = UINT32_MAX;
    return false;
  }
  pr.uring->submit_async(pr.reqs.data(), pr.reqs.size());
  pf_submitted_ += pr.entries.size();
  return true;
}

double M5HostExpertStore::evaluate(uint32_t layer, std::span<cpu::Mxfp4Row> rows, float clamp,
                                   std::vector<float>& scratch, cpu::Pool& pool,
                                   bool has_tick, std::function_ref<void()> on_tick) {
  // Pin the whole working set before eviction. A miss at the start of a
  // chunk must never overwrite a later row's hit.
  std::fill(eval_index_.begin(), eval_index_.end(), -1);
  eval_cold_.clear();
  eval_views_.clear();
  eval_slots_.clear();
  eval_reqs_.clear();
  eval_req_cold_idx_.clear();
  eval_req_stage_.clear();
  eval_cold_view_idx_.clear();
  eval_cold_w1_left_.clear();
  eval_cold_w2_left_.clear();
  eval_fallback_.clear();
  eval_promote_.clear();
  eval_pf_ready_.clear();
  eval_pf_inflight_.clear();
  eval_pf_adopted_.clear();

  // Reap any already-completed speculative prefetch CQEs for this layer (non-blocking userspace poll).
  auto& pr = pf_rings_[layer & 1u];
  const bool pf_matches_layer = pr.uring && pr.uring->uring_active() && pr.layer == layer && !pr.entries.empty();
  if (pf_matches_layer && pr.uring->inflight() > 0) {
    uint32_t done_ids[32];
    while (pr.uring->inflight() > 0) {
      const uint32_t got = pr.uring->poll_some_async(pr.reqs.data(), pr.reqs.size(), done_ids, 32u);
      if (got == 0) break;
      for (uint32_t i = 0; i < got; ++i) {
        const uint8_t ei = pr.req_entry_idx[done_ids[i]];
        const uint8_t st = pr.req_stage[done_ids[i]];
        if (ei < pr.entries.size()) {
          if (st == 0 && pr.entries[ei].w1_left > 0) --pr.entries[ei].w1_left;
          else if (st == 1 && pr.entries[ei].w2_left > 0) --pr.entries[ei].w2_left;
        }
      }
    }
  }

  uint16_t cold_users[512]{};
  for (const auto& row : rows) {
    for (uint32_t j = 0; j < row.count; ++j) {
      const auto id = row.index[j];
      if (eval_index_[id] == -2) {
        if (id < 512u) ++cold_users[id];
        continue;
      }
      if (eval_index_[id] != -1) continue;
      auto it = cache_map_.find(key_of(layer, id));
      if (it == cache_map_.end()) {
        if (pf_matches_layer) {
          int32_t hit_ei = -1;
          for (uint32_t ei = 0; ei < pr.entries.size(); ++ei) {
            if (pr.entries[ei].exp_id == id) {
              hit_ei = int32_t(ei);
              break;
            }
          }
          if (hit_ei >= 0) {
            eval_index_[id] = -3;
            if (pr.entries[hit_ei].w1_left == 0 && pr.entries[hit_ei].w2_left == 0)
              eval_pf_ready_.emplace_back(id, uint32_t(hit_ei));
            else
              eval_pf_inflight_.emplace_back(id, uint32_t(hit_ei));
            continue;
          }
        }
        eval_index_[id] = -2;
        if (id < 512u) cold_users[id] = 1u;
        eval_cold_.push_back(id);
        continue;
      }
      const uint32_t slot = it->second->second;
      if (layout_[slot] == Layout::Raw || layout_[slot] == Layout::RawWarm) {
        // Keep this hit out of the eviction tail until any deferred transpose commits.
        probation_.splice(probation_.begin(), probation_, it->second);
        if (pin_count_[slot] == 0) eval_promote_.push_back({slot, it->second});
      } else {
        lru_.splice(lru_.begin(), lru_, it->second);
      }
      eval_index_[id] = int32_t(eval_views_.size());
      eval_views_.push_back(make_view(slot, 1));
      ++ram_hits_;
    }
  }
  // LPT scheduling: fetch multi-row (heaviest CPU work) cold experts first so their longer W2
  // overlaps with lighter 1-row cold experts' NVMe DMA, minimizing the post-CQE CPU tail.
  if (eval_cold_.size() > 1 && rows.size() > 1) {
    std::sort(eval_cold_.begin(), eval_cold_.end(), [&](uint32_t a, uint32_t b) {
      const uint16_t ua = a < 512u ? cold_users[a] : 1u;
      const uint16_t ub = b < 512u ? cold_users[b] : 1u;
      return ua > ub;
    });
  }
  // When NVMe misses are in flight, W2 transpose runs overlapped with DMA for free.
  // On zero-miss layers, defer Raw -> RawWarm promotions to drain_promotions() during
  // the idle-CPU GPU lm_head tail (giving PairedW1TransposedW2 with zero MoE stall).
  if (!eval_promote_.empty()) {
    const bool sync_promote = !eval_cold_.empty();
    size_t keep = 0;
    for (size_t pi = 0; pi < eval_promote_.size(); ++pi) {
      const auto& p = eval_promote_[pi];
      if (sync_promote) {
        eval_promote_[keep++] = p;
      } else {
        if (layout_[p.slot] == Layout::Raw) {
          layout_[p.slot] = Layout::RawWarm;
          if (bg_promote_.size() < 64) bg_promote_.emplace_back(p.it->first, p.slot);
        }
      }
    }
    eval_promote_.resize(keep);
    for (const auto& p : eval_promote_) {
      const uint32_t id = uint32_t(p.it->first);
      eval_views_[eval_index_[id]].w2_transposed = true;
    }
  }
  const uint32_t ram_ready = uint32_t(eval_views_.size());
  const size_t promoting = eval_promote_.size();

  auto alloc_victim_slot = [&](size_t pending_cold_count) -> uint32_t {
    if (!free_slots_.empty()) {
      const uint32_t s = free_slots_.back();
      free_slots_.pop_back();
      return s;
    }
    const bool evict_cold = probation_.size() > promoting &&
                            (probation_.size() + pending_cold_count >= ram_slots_ / 4 ||
                             lru_.size() == ram_ready - promoting);
    auto pop_unpinned = [&](std::list<std::pair<uint64_t, uint32_t>>& q, uint32_t& out_slot) -> bool {
      for (auto rit = q.rbegin(); rit != q.rend(); ++rit) {
        if (pin_count_[rit->second] == 0) {
          out_slot = rit->second;
          const uint32_t ev_ml = uint32_t(rit->first >> 32);
          if (ev_ml < layer_ram_count_.size() && layer_ram_count_[ev_ml] > 0) --layer_ram_count_[ev_ml];
          cache_map_.erase(rit->first);
          q.erase(std::next(rit).base());
          return true;
        }
      }
      return false;
    };
    uint32_t s = 0;
    auto& first_q = evict_cold ? probation_ : lru_;
    auto& second_q = evict_cold ? lru_ : probation_;
    if (!pop_unpinned(first_q, s) && !pop_unpinned(second_q, s)) {
      throw std::runtime_error("M5HostExpertStore: all RAM slots pinned during eviction");
    }
    return s;
  };

  // Adopt already-completed speculative prefetches in O(1) (zero memcpy, instant ready views).
  for (const auto& [id, ei] : eval_pf_ready_) {
    const uint32_t vslot = alloc_victim_slot(eval_pf_adopted_.size());
    const uint32_t slot = pr.entries[ei].slab_slot;
    pr.slab_slots[ei] = vslot;
    pr.entries[ei].exp_id = UINT32_MAX;
    layout_[slot] = Layout::Raw;
    eval_index_[id] = int32_t(eval_views_.size());
    eval_views_.push_back(make_view(slot, 1));
    eval_pf_adopted_.emplace_back(id, slot);
    ++pf_hits_;
    ++pf_ready_hits_;
  }
  const uint32_t ready = uint32_t(eval_views_.size());

  // Adopt still-in-flight speculative prefetches so we only wait for their remaining DMA tail.
  uint32_t pf_inflight_view[kPfSlotsPerRing];
  for (uint32_t i = 0; i < kPfSlotsPerRing; ++i) pf_inflight_view[i] = UINT32_MAX;
  for (const auto& [id, ei] : eval_pf_inflight_) {
    const uint32_t vslot = alloc_victim_slot(eval_pf_adopted_.size());
    const uint32_t slot = pr.entries[ei].slab_slot;
    pr.slab_slots[ei] = vslot;
    pr.entries[ei].exp_id = UINT32_MAX;
    layout_[slot] = Layout::Raw;
    const uint32_t view_idx = uint32_t(eval_views_.size());
    eval_index_[id] = int32_t(view_idx);
    eval_views_.push_back(make_view(slot, 1));
    eval_pf_adopted_.emplace_back(id, slot);
    pf_inflight_view[ei] = view_idx;
    ++pf_hits_;
  }

  for (uint32_t ci = 0; ci < eval_cold_.size(); ++ci) {
    const uint32_t id = eval_cold_[ci];
    const uint32_t slot = alloc_victim_slot(eval_pf_adopted_.size() + eval_slots_.size());
    layout_[slot] = Layout::Raw;
    const M5DiskExpert& d = disk_[size_t(layer) * num_experts_ + id];
    const uint32_t view_idx = uint32_t(eval_views_.size());
    if (uring_ && d.contiguous) {
      if (uring_->o_direct_active(d.file_idx)) {
        const uint64_t off_a = d.w1_q_off & ~(uint64_t(kPage) - 1u);
        const uint16_t lead = uint16_t(d.w1_q_off - off_a);
        const uint32_t len_a = uint32_t(align_up_page(size_t(lead) + exp_bytes_));
        slot_lead_[slot] = lead;
        // Split every cold expert at the W1/W2 page boundary into <=512 KiB chunks (W1 chunks first)
        // so CPU workers can begin computing W1 as soon as W1 DMA finishes while W2 streams from NVMe.
        const uint32_t need = uint32_t(size_t(lead) + exp_bytes_);
        const uint32_t w1_end = std::min(len_a, uint32_t(align_up_page(size_t(lead) + w1_q_bytes_ + w1_s_bytes_)));
        const uint32_t target_chunk = (uring_->uring_active() && eval_cold_.size() * 8u <= uring_->queue_capacity())
                                          ? (512u * 1024u)
                                          : (uring_->uring_active() && eval_cold_.size() * 4u <= uring_->queue_capacity()
                                                 ? uint32_t(align_up_page(len_a / 4))
                                                 : len_a);
        const uint32_t cold_slot = uint32_t(eval_cold_view_idx_.size());
        uint16_t nw1 = 0, nw2 = 0;
        if (target_chunk < len_a) {
          for (uint32_t off = 0; off < w1_end; off += target_chunk) {
            const uint32_t len = std::min(target_chunk, w1_end - off);
            eval_reqs_.push_back({off_a + off, len, slot_raw(slot) + off, d.file_idx, std::min(len, need - off)});
            eval_req_cold_idx_.push_back(cold_slot);
            eval_req_stage_.push_back(0u);
            ++nw1;
          }
          for (uint32_t off = w1_end; off < len_a; off += target_chunk) {
            const uint32_t len = std::min(target_chunk, len_a - off);
            eval_reqs_.push_back({off_a + off, len, slot_raw(slot) + off, d.file_idx, std::min(len, need - off)});
            eval_req_cold_idx_.push_back(cold_slot);
            eval_req_stage_.push_back(1u);
            ++nw2;
          }
        } else {
          eval_reqs_.push_back({off_a, len_a, slot_raw(slot), d.file_idx, need});
          eval_req_cold_idx_.push_back(cold_slot);
          eval_req_stage_.push_back(2u);
          nw1 = 1;
          nw2 = 1;
        }
        eval_cold_view_idx_.push_back(view_idx);
        eval_cold_w1_left_.push_back(nw1);
        eval_cold_w2_left_.push_back(nw2);
      } else {
        slot_lead_[slot] = 0;
        const uint32_t cold_slot = uint32_t(eval_cold_view_idx_.size());
        eval_reqs_.push_back({d.w1_q_off, uint32_t(exp_bytes_), slot_raw(slot), d.file_idx, uint32_t(exp_bytes_)});
        eval_req_cold_idx_.push_back(cold_slot);
        eval_req_stage_.push_back(2u);
        eval_cold_view_idx_.push_back(view_idx);
        eval_cold_w1_left_.push_back(1);
        eval_cold_w2_left_.push_back(1);
      }
    } else {
      slot_lead_[slot] = 0;
      eval_fallback_.push_back(ci);
    }
    eval_slots_.push_back(slot);
    eval_index_[id] = int32_t(view_idx);
    eval_views_.push_back(make_view(slot, 1));
  }
  for (auto& row : rows)
    for (uint32_t j = 0; j < row.count; ++j) row.index[j] = uint32_t(eval_index_[row.index[j]]);

  // Bound promotion scratch to at most kPromoteChunk experts (~13 MiB) even on 64-row prompts.
  constexpr size_t kPromoteChunk = 8;
  const size_t w2_bytes = w2_q_bytes_ + w2_s_bytes_;
  if (!eval_promote_.empty()) {
    const size_t need = std::min(eval_promote_.size(), kPromoteChunk) * w2_bytes;
    if (promote_tmp_.size() < need) promote_tmp_.resize(need);
  }
  std::atomic<unsigned> prom_arr{0}, prom_gen{0}, prom_done_threads{0};
  std::atomic<bool> prom_started{false}, prom_finished{false};
  auto sync_prom = [&](unsigned nthreads) {
    if (nthreads > 1) cpu::spin_barrier(prom_arr, prom_gen, nthreads);
  };
  auto promote_slice = [&](unsigned tid, unsigned nthreads) {
    const size_t w1_off = w1_q_bytes_ + w1_s_bytes_;
    const uint32_t nblocks = inter_ >> 5;
    const uint32_t bchunk = (nblocks + nthreads - 1) / nthreads;
    const uint32_t b0 = std::min(nblocks, tid * bchunk);
    const uint32_t b1 = std::min(nblocks, b0 + bchunk);
    const size_t chunk = (w2_bytes + nthreads - 1) / nthreads;
    const size_t c0 = std::min(w2_bytes, size_t(tid) * chunk);
    const size_t c1 = std::min(w2_bytes, c0 + chunk);
    for (size_t base = 0; base < eval_promote_.size(); base += kPromoteChunk) {
      const size_t cnt = std::min(kPromoteChunk, eval_promote_.size() - base);
      for (size_t pi = 0; pi < cnt; ++pi) {
        const uint8_t* src = slot_ptr(eval_promote_[base + pi].slot) + w1_off;
        uint8_t* tmp = promote_tmp_.data() + pi * w2_bytes;
        if (c1 > c0) std::memcpy(tmp + c0, src + c0, c1 - c0);
      }
      sync_prom(nthreads);
      if (tid == 0) prom_started.store(true, std::memory_order_release);
      sync_prom(nthreads);
      for (size_t pi = 0; pi < cnt; ++pi) {
        const uint8_t* tmp = promote_tmp_.data() + pi * w2_bytes;
        uint8_t* dst = slot_ptr(eval_promote_[base + pi].slot) + w1_off;
        cpu::transpose_w2_mxfp4_slice(tmp, tmp + w2_q_bytes_, dst, dst + w2_q_bytes_, latent_, inter_, b0, b1);
      }
      sync_prom(nthreads);
    }
    if (prom_done_threads.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads) {
      prom_finished.store(true, std::memory_order_release);
    }
  };

  bool submitted = false;
  const bool has_pf_wait = !eval_pf_inflight_.empty();
  pr.busy_in_eval = has_pf_wait;
  double io_t0 = 0.0;
  size_t io_bytes = 0;
  uint64_t io_flow_in = 0;
  const bool can_wait_some = uring_ && uring_->uring_active() && eval_fallback_.empty() &&
                             eval_reqs_.size() <= uring_->queue_capacity();
  uint8_t pf_w1_emitted[kPfSlotsPerRing]{};
  uint8_t pf_w2_emitted[kPfSlotsPerRing]{};
  auto emit_pf_already_ready = [&](uint32_t* out_views, uint32_t max_out, uint32_t& ready_out) {
    if (!has_pf_wait) return;
    for (uint32_t ei = 0; ei < pr.entries.size() && ready_out < max_out; ++ei) {
      if (pf_inflight_view[ei] == UINT32_MAX) continue;
      if (pr.entries[ei].w1_left == 0 && !pf_w1_emitted[ei] && ready_out < max_out) {
        pf_w1_emitted[ei] = 1;
        out_views[ready_out++] = (pf_inflight_view[ei] << 1) | 0u;
      }
      if (pr.entries[ei].w2_left == 0 && !pf_w2_emitted[ei] && ready_out < max_out) {
        pf_w2_emitted[ei] = 1;
        out_views[ready_out++] = (pf_inflight_view[ei] << 1) | 1u;
      }
    }
  };
  auto poll_pf_some = [&](uint32_t* out_views, uint32_t max_out, uint32_t& ready_out, bool blocking) {
    if (!has_pf_wait) return;
    emit_pf_already_ready(out_views, max_out, ready_out);
    if (ready_out >= max_out || !pr.uring || pr.uring->inflight() == 0) return;
    uint32_t req_ids[32];
    const uint32_t n = blocking ? pr.uring->wait_some_async(pr.reqs.data(), pr.reqs.size(), req_ids, 32u)
                                : pr.uring->poll_some_async(pr.reqs.data(), pr.reqs.size(), req_ids, 32u);
    for (uint32_t i = 0; i < n; ++i) {
      const uint8_t ei = pr.req_entry_idx[req_ids[i]];
      const uint8_t st = pr.req_stage[req_ids[i]];
      if (ei < pr.entries.size()) {
        if (st == 0 && pr.entries[ei].w1_left > 0) --pr.entries[ei].w1_left;
        else if (st == 1 && pr.entries[ei].w2_left > 0) --pr.entries[ei].w2_left;
      }
    }
    emit_pf_already_ready(out_views, max_out, ready_out);
  };
  uint32_t main_pending_views[64];
  uint32_t main_pending_head = 0, main_pending_tail = 0;
  auto emit_main_view = [&](uint32_t* out_views, uint32_t max_out, uint32_t& ready_out, uint32_t token) {
    if (ready_out < max_out) out_views[ready_out++] = token;
    else if (main_pending_tail < 64u) main_pending_views[main_pending_tail++] = token;
  };
  auto poll_main_some = [&](uint32_t* out_views, uint32_t max_out, uint32_t& ready_out, bool blocking) {
    if (!submitted || !uring_ || uring_->inflight() == 0 || ready_out >= max_out) return;
    uint32_t req_ids[32];
    const uint32_t n = blocking ? uring_->wait_some_async(eval_reqs_.data(), eval_reqs_.size(), req_ids, 32u)
                                : uring_->poll_some_async(eval_reqs_.data(), eval_reqs_.size(), req_ids, 32u);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t ridx = req_ids[i];
      const uint32_t cs = eval_req_cold_idx_[ridx];
      const uint8_t st = eval_req_stage_[ridx];
      const uint32_t v = eval_cold_view_idx_[cs];
      if (st == 0) {
        if (eval_cold_w1_left_[cs] > 0 && --eval_cold_w1_left_[cs] == 0)
          emit_main_view(out_views, max_out, ready_out, (v << 1) | 0u);
      } else if (st == 1) {
        if (eval_cold_w2_left_[cs] > 0 && --eval_cold_w2_left_[cs] == 0)
          emit_main_view(out_views, max_out, ready_out, (v << 1) | 1u);
      } else {
        if (eval_cold_w1_left_[cs] > 0 && --eval_cold_w1_left_[cs] == 0)
          emit_main_view(out_views, max_out, ready_out, (v << 1) | 0u);
        if (eval_cold_w2_left_[cs] > 0 && --eval_cold_w2_left_[cs] == 0)
          emit_main_view(out_views, max_out, ready_out, (v << 1) | 1u);
      }
    }
  };
  auto wait_some_io = [&](uint32_t* out_views, uint32_t max_out) -> uint32_t {
    uint32_t ready_out = 0;
    while (main_pending_head < main_pending_tail && ready_out < max_out) {
      out_views[ready_out++] = main_pending_views[main_pending_head++];
    }
    if (main_pending_head == main_pending_tail) main_pending_head = main_pending_tail = 0;
    while (ready_out == 0) {
      poll_pf_some(out_views, max_out, ready_out, false);
      if (ready_out > 0) break;
      poll_main_some(out_views, max_out, ready_out, false);
      if (ready_out > 0) break;
      const bool main_live = submitted && uring_ && uring_->inflight() > 0;
      bool pf_wanted_live = false;
      if (has_pf_wait && pr.uring && pr.uring->inflight() > 0) {
        for (uint32_t ei = 0; ei < pr.entries.size(); ++ei) {
          if (pf_inflight_view[ei] != UINT32_MAX && (pr.entries[ei].w1_left > 0 || pr.entries[ei].w2_left > 0)) {
            pf_wanted_live = true;
            break;
          }
        }
      }
      if (!main_live && !pf_wanted_live) break;
      if (main_live) {
        poll_main_some(out_views, max_out, ready_out, true);
      } else {
        poll_pf_some(out_views, max_out, ready_out, true);
      }
    }
    return ready_out;
  };
  auto wait_io = [&]() {
    if (has_pf_wait && pr.uring && pr.uring->inflight() > 0) {
      common::chrome_trace::ScopedSpan wsp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "io_wait",
                                           "nvme_wait_prefetch");
      pr.uring->wait_async(pr.reqs.data(), pr.reqs.size());
    }
    if (submitted) {
      submitted = false;
      {
        common::chrome_trace::ScopedSpan wsp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "io_wait",
                                             "nvme_wait_async");
        // Always call wait_async when io_uring is inactive (executes pread fallback) or when CQEs remain in flight.
        if (!uring_->uring_active() || uring_->inflight() > 0)
          uring_->wait_async(eval_reqs_.data(), eval_reqs_.size());
      }
      if (common::chrome_trace::enabled()) {
        const double io_t1 = common::chrome_trace::now_us();
        char iargs[96];
        std::snprintf(iargs, sizeof(iargs), "\"layer\":%u,\"experts\":%zu,\"bytes\":%zu", layer,
                      eval_cold_view_idx_.size(), io_bytes);
        common::chrome_trace::complete(common::chrome_trace::kPidIo, common::chrome_trace::kTidNvme, "nvme",
                                       "io_uring_o_direct_read", io_t0, std::max(0.0, io_t1 - io_t0), iargs);
        if (io_flow_in) {
          common::chrome_trace::flow_end(io_flow_in, common::chrome_trace::kPidIo, common::chrome_trace::kTidNvme,
                                         "nvme", "nvme_submit", io_t0);
        }
      }
    }
    for (uint32_t ci : eval_fallback_) {
      const M5DiskExpert& d = disk_[size_t(layer) * num_experts_ + eval_cold_[ci]];
      read_from_disk_fallback(d, slot_ptr(eval_slots_[ci]));
    }
  };

  auto commit_promotions = [&]() {
    for (const PromoteItem& p : eval_promote_) {
      layout_[p.slot] = Layout::TransposedW2;
      lru_.splice(lru_.begin(), probation_, p.it);
    }
  };

  double ms = 0.0;
  try {
    if (!eval_reqs_.empty()) {
      if (common::chrome_trace::enabled()) {
        io_t0 = common::chrome_trace::now_us();
        for (const auto& r : eval_reqs_) io_bytes += r.length;
        io_flow_in = common::chrome_trace::next_flow_id();
        common::chrome_trace::flow_start(io_flow_in, common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain,
                                         "nvme", "nvme_submit", io_t0);
      }
      uring_->submit_async(eval_reqs_.data(), eval_reqs_.size());
      submitted = true;
    }
    ms = cpu::mxfp4_rows_async_pipelined(rows, eval_views_, ready, !eval_promote_.empty(), promote_slice,
                                         can_wait_some && (eval_cold_view_idx_.size() + eval_pf_inflight_.size()) >= 1,
                                         wait_some_io, wait_io, latent_, inter_, clamp, scratch, pool, cpu::best_isa(),
                                         has_tick, on_tick);
  } catch (...) {
    pr.busy_in_eval = false;
    if (has_pf_wait && pr.uring && pr.uring->uring_active() && pr.uring->inflight() > 0) {
      pr.uring->drain_inflight(pr.reqs.data(), pr.reqs.size());
    }
    if (uring_ && uring_->uring_active() && uring_->inflight() > 0) {
      uring_->drain_inflight(eval_reqs_.data(), eval_reqs_.size());
    }
    if (!eval_promote_.empty()) {
      if (prom_finished.load(std::memory_order_acquire)) {
        commit_promotions();
      } else if (prom_started.load(std::memory_order_acquire)) {
        for (const PromoteItem& p : eval_promote_) {
          const uint32_t ev_ml = uint32_t(p.it->first >> 32);
          if (ev_ml < layer_ram_count_.size() && layer_ram_count_[ev_ml] > 0) --layer_ram_count_[ev_ml];
          cache_map_.erase(p.it->first);
          probation_.erase(p.it);
          layout_[p.slot] = Layout::Raw;
          free_slots_.push_back(p.slot);
        }
      }
    }
    for (const auto& [id, slot] : eval_pf_adopted_) {
      (void)id;
      free_slots_.push_back(slot);
    }
    free_slots_.insert(free_slots_.end(), eval_slots_.begin(), eval_slots_.end());
    throw;
  }
  pr.busy_in_eval = false;
  if (has_pf_wait || (pf_matches_layer && pr.uring->inflight() == 0)) {
    pr.entries.clear();
    pr.reqs.clear();
    pr.req_entry_idx.clear();
    pr.req_stage.clear();
    pr.layer = UINT32_MAX;
  }
  if (!eval_promote_.empty()) commit_promotions();
  for (const auto& [id, slot] : eval_pf_adopted_) {
    const auto key = key_of(layer, id);
    probation_.emplace_front(key, slot);
    cache_map_[key] = probation_.begin();
  }
  for (uint32_t i = 0; i < eval_cold_.size(); ++i) {
    const auto key = key_of(layer, eval_cold_[i]);
    probation_.emplace_front(key, eval_slots_[i]);
    cache_map_[key] = probation_.begin();
  }
  if (layer < layer_ram_count_.size()) layer_ram_count_[layer] += uint32_t(eval_pf_adopted_.size() + eval_cold_.size());
  nvme_misses_ += eval_cold_.size() + eval_pf_adopted_.size();
  return ms;
}

void M5HostExpertStore::drain_promotions(cpu::Pool& pool) {
  if (bg_promote_.empty()) return;
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "cpu_moe",
                                      "bg_promote_in_lm_head");
  constexpr size_t kMaxPerDrain = 3;
  std::vector<PromoteItem> todo;
  todo.reserve(std::min(bg_promote_.size(), kMaxPerDrain));
  size_t consumed = 0;
  for (; consumed < bg_promote_.size() && todo.size() < kMaxPerDrain; ++consumed) {
    const auto& [key, slot] = bg_promote_[consumed];
    auto it = cache_map_.find(key);
    if (it != cache_map_.end() && it->second->second == slot && layout_[slot] == Layout::RawWarm &&
        pin_count_[slot] == 0) {
      todo.push_back({slot, it->second});
    }
  }
  if (consumed >= bg_promote_.size()) bg_promote_.clear();
  else bg_promote_.erase(bg_promote_.begin(), bg_promote_.begin() + std::ptrdiff_t(consumed));
  if (todo.empty()) return;

  const bool pair = cpu::mxfp4_bf16(cpu::best_isa());
  const size_t w1_off = w1_q_bytes_ + w1_s_bytes_;
  const size_t w2_bytes = w2_q_bytes_ + w2_s_bytes_;
  constexpr size_t kChunk = 4;
  const size_t need = std::min(todo.size(), kChunk) * w2_bytes;
  if (promote_tmp_.size() < need) promote_tmp_.resize(need);

  for (size_t base = 0; base < todo.size(); base += kChunk) {
    const size_t cnt = std::min(kChunk, todo.size() - base);
    std::atomic<unsigned> arr{0}, gen{0};
    auto sync_bar = [&](unsigned nt) {
      if (nt > 1) cpu::spin_barrier(arr, gen, nt);
    };
    auto job = [&](unsigned tid, unsigned nt) {
      const size_t c_chunk = (w2_bytes + nt - 1) / nt;
      const size_t c0 = std::min(w2_bytes, size_t(tid) * c_chunk);
      const size_t c1 = std::min(w2_bytes, c0 + c_chunk);
      const uint32_t nblocks = inter_ >> 5;
      const uint32_t b_chunk = (nblocks + nt - 1) / nt;
      const uint32_t b0 = std::min(nblocks, tid * b_chunk);
      const uint32_t b1 = std::min(nblocks, b0 + b_chunk);
      const uint32_t ng4 = inter_ >> 2;
      const uint32_t g4_chunk = (ng4 + nt - 1) / nt;
      const uint32_t r0 = std::min(ng4, tid * g4_chunk) * 4u;
      const uint32_t r1 = std::min(ng4, (tid + 1) * g4_chunk) * 4u;
      for (size_t i = 0; i < cnt; ++i) {
        const uint8_t* src = slot_ptr(todo[base + i].slot) + w1_off;
        uint8_t* tmp = promote_tmp_.data() + i * w2_bytes;
        if (c1 > c0) std::memcpy(tmp + c0, src + c0, c1 - c0);
      }
      sync_bar(nt);
      for (size_t i = 0; i < cnt; ++i) {
        const uint8_t* tmp = promote_tmp_.data() + i * w2_bytes;
        uint8_t* dst = slot_ptr(todo[base + i].slot) + w1_off;
        cpu::transpose_w2_mxfp4_slice(tmp, tmp + w2_q_bytes_, dst, dst + w2_q_bytes_, latent_, inter_, b0, b1);
        if (pair && r1 > r0) {
          cpu::pair_w1_mxfp4_slice(slot_ptr(todo[base + i].slot), latent_, inter_, r0, r1);
        }
      }
    };
    const auto wfn = [](void* p, unsigned t, unsigned n) { (*static_cast<decltype(job)*>(p))(t, n); };
    pool.run(wfn, &job);
    for (size_t i = 0; i < cnt; ++i) {
      layout_[todo[base + i].slot] = pair ? Layout::PairedW1TransposedW2 : Layout::TransposedW2;
      lru_.splice(lru_.begin(), probation_, todo[base + i].it);
    }
  }
}

M5HostExpertStore::PinnedExpert M5HostExpertStore::pin_slot(uint32_t moe_layer, uint32_t exp_id) {
  auto it = cache_map_.find(key_of(moe_layer, exp_id));
  if (it == cache_map_.end()) return {};
  const uint32_t slot = it->second->second;
  if (pin_count_[slot] == 255) return {};
  ++pin_count_[slot];
  uint32_t flags = 0;
  if (layout_[slot] == Layout::PairedW1TransposedW2) flags = 3u;
  else if (layout_[slot] == Layout::TransposedW2) flags = 2u;
  return {slot_ptr(slot), slot, flags};
}

void M5HostExpertStore::unpin_slot(uint32_t slot) {
  if (slot < pin_count_.size() && pin_count_[slot] > 0) --pin_count_[slot];
}

uint8_t* M5HostExpertStore::detach_pinned_slot(uint32_t slot, uint32_t moe_layer, uint32_t exp_id) {
  if (slot >= pin_count_.size() || pin_count_[slot] == 0) return nullptr;
  const uint64_t k = key_of(moe_layer, exp_id);
  auto it = cache_map_.find(k);
  if (pin_count_[slot] != 1 || it == cache_map_.end() || it->second->second != slot) {
    --pin_count_[slot];
    return nullptr;
  }
  const auto list_it = it->second;
  cache_map_.erase(it);
  if (moe_layer < layer_ram_count_.size() && layer_ram_count_[moe_layer] > 0) --layer_ram_count_[moe_layer];
  if (layout_[slot] == Layout::Raw || layout_[slot] == Layout::RawWarm) {
    probation_.erase(list_it);
  } else {
    lru_.erase(list_it);
  }
  pin_count_[slot] = 0;
  slot_lead_[slot] = 0;
  return slot_raw(slot);
}

void M5HostExpertStore::attach_detached_slot(uint32_t slot, uint32_t moe_layer, uint32_t exp_id, bool w1_paired) {
  if (slot >= layout_.size()) return;
  const uint64_t k = key_of(moe_layer, exp_id);
  slot_lead_[slot] = 0;
  if (cache_map_.find(k) != cache_map_.end()) {
    free_slots_.push_back(slot);
    return;
  }
  layout_[slot] = w1_paired ? Layout::PairedW1TransposedW2 : Layout::TransposedW2;
  lru_.emplace_front(k, slot);
  cache_map_[k] = lru_.begin();
  if (moe_layer < layer_ram_count_.size()) ++layer_ram_count_[moe_layer];
}

void M5HostExpertStore::release_detached_slot(uint32_t slot) {
  if (slot >= layout_.size()) return;
  slot_lead_[slot] = 0;
  free_slots_.push_back(slot);
}

// --- M5EmbedReader ---

M5EmbedReader::~M5EmbedReader() {
  if (fd_ >= 0) ::close(fd_);
}

M5EmbedReader::M5EmbedReader(M5EmbedReader&& o) noexcept
    : fd_(o.fd_),
      base_off_(o.base_off_),
      vocab_(o.vocab_),
      dim_(o.dim_),
      hot_count_(o.hot_count_),
      hot_table_(std::move(o.hot_table_)),
      cache_arena_(std::move(o.cache_arena_)),
      cache_(std::move(o.cache_)) {
  o.fd_ = -1;
}

M5EmbedReader& M5EmbedReader::operator=(M5EmbedReader&& o) noexcept {
  if (this == &o) return *this;
  this->~M5EmbedReader();
  new (this) M5EmbedReader(std::move(o));
  return *this;
}

void M5EmbedReader::init(const std::string& shard_path, uint64_t base_offset, uint32_t vocab, uint32_t dim) {
  fd_ = ::open(shard_path.c_str(), O_RDONLY);
  if (fd_ < 0) throw std::runtime_error("cannot open shard for tok_embeddings: " + shard_path);
  ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
  base_off_ = base_offset;
  vocab_ = vocab;
  dim_ = dim;
  // Preload the first 4,096 token embeddings (~24 MiB) sequentially at load time so frequent
  // low-ID tokens avoid synchronous 120-140 us NVMe reads between decode bursts.
  hot_count_ = std::min<uint32_t>(vocab, 4096u);
  hot_table_.resize(size_t(hot_count_) * dim_);
  cache_arena_.reserve(4096u * size_t(dim_));
  cache_.reserve(4096u);
  if (hot_count_ > 0) {
    pread_all(fd_, hot_table_.data(), hot_table_.size() * sizeof(uint16_t), base_off_);
  }
}

void M5EmbedReader::read_row(uint32_t token_id, uint16_t* dst_bf16) {
  if (token_id >= vocab_) throw std::out_of_range("token_id out of range in M5EmbedReader");
  const size_t row_bytes = size_t(dim_) * sizeof(uint16_t);
  if (token_id < hot_count_) {
    std::memcpy(dst_bf16, hot_table_.data() + size_t(token_id) * dim_, row_bytes);
    return;
  }
  auto it = cache_.find(token_id);
  if (it != cache_.end()) {
    std::memcpy(dst_bf16, cache_arena_.data() + size_t(it->second) * dim_, row_bytes);
    return;
  }
  pread_all(fd_, dst_bf16, row_bytes, base_off_ + uint64_t(token_id) * row_bytes);
  if (cache_.size() < 4096u) {
    const uint32_t slot = uint32_t(cache_.size());
    cache_arena_.resize(size_t(slot + 1u) * dim_);
    std::memcpy(cache_arena_.data() + size_t(slot) * dim_, dst_bf16, row_bytes);
    cache_.emplace(token_id, slot);
  }
}

// --- Main loader ---

Mistral5LoadedModel load_mistral5(l0::Context& ctx, const std::string& snapshot_dir, uint32_t max_len,
                                  model::M5DenseWeights dense_weights, size_t host_ram_budget,
                                  uint32_t blocks_limit, const std::string& profile_path, model::M5Options options) {
  const auto t0 = std::chrono::steady_clock::now();
  Mistral5LoadedModel out;
  out.desc = mistral5_checkpoint_desc(snapshot_dir, blocks_limit);
  if (host_ram_budget == 0) host_ram_budget = detect_safe_host_ram_budget();

  // Optional frequency profile: [moe_layers * num_experts] uint32_t counts, ranking
  // experts per layer so the hottest land in VRAM and the next hottest in Host RAM.
  std::vector<uint32_t> profile_counts;
  if (!profile_path.empty()) {
    std::ifstream pf(profile_path, std::ios::binary);
    if (pf) {
      profile_counts.resize(out.desc.total_routed_experts());
      pf.read(reinterpret_cast<char*>(profile_counts.data()),
              std::streamsize(profile_counts.size() * sizeof(uint32_t)));
      if (!pf) profile_counts.clear();
      else std::print(stderr, "mistral5: using frequency profile {}\n", profile_path);
    }
  }

  // A recent workload can steer RAM preloads without moving any expert between CPU and GPU.
  std::vector<uint32_t> ram_counts;
  if (const char* path = std::getenv("B70_M5_RAM_PROFILE"); path && *path && out.desc.moe_layers) {
    ram_counts.resize(out.desc.total_routed_experts());
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(ram_counts.data()), std::streamsize(ram_counts.size() * sizeof(uint32_t))))
      throw std::runtime_error(std::format("cannot read Mistral 5 RAM profile {}", path));
    if (profile_counts.empty()) profile_counts.resize(ram_counts.size());   // equal scores keep GPU slots in ID order
    std::print(stderr, "mistral5: using RAM preload profile {}\n", path);
  }

  options.dynamic_vram = model::mistral5_dynamic_vram_enabled(options.dynamic_vram);
  const size_t reserve = model::mistral5_vram_reserve();
  out.plan = model::plan_mistral5(out.desc, max_len, ctx.memory_bytes(), reserve, host_ram_budget, dense_weights, options);
  if (out.plan.ram_draft + out.plan.ram_funnel_head + options.prefix_bytes > host_ram_budget)
    throw std::runtime_error("Mistral 5 prefix cache, draft experts and funnel head exceed the host RAM budget");
  if (options.funnel_head && (out.desc.dim != 3072 || out.desc.vocab != 262144))
    throw std::runtime_error("Mistral 5 --m5-funnel-head requires dim=3072 and vocab=262144");
  if (!out.plan.fits) {
    throw std::runtime_error(std::format(
        "Mistral 5 does not fit on this card (fixed {:.2f} GB > budget {:.2f} GB; try --dense-weights int4 or smaller --max-len)",
        out.plan.vram_fixed / 1e9, out.plan.vram_budget / 1e9));
  }

  std::print(stderr,
             "mistral5: {} blocks ({} GDP, {} DSA, {} MoE, {} dense), dense={}, max_len={}\n"
             "  VRAM plan: fixed {:.2f} GB + {} hot experts ({}/layer, {:.2f} GB) / {:.2f} GB budget\n"
             "  Host RAM:  {} warm experts ({}, {:.2f} GB) + {} NVMe-backed cold experts\n",
             out.desc.blocks.size(), out.desc.gdp_layers, out.desc.dsa_layers, out.desc.moe_layers,
             out.desc.dense_layers, model::m5_dense_weights_name(dense_weights), max_len,
             out.plan.vram_fixed / 1e9, out.plan.vram_experts_total, out.plan.vram_experts_per_layer,
             out.plan.vram_experts / 1e9, out.plan.vram_budget / 1e9, out.plan.ram_experts_total,
             profile_counts.empty() ? (std::to_string(out.plan.ram_experts_per_layer) + "/layer")
                                    : std::string("globally ranked"),
             out.plan.ram_experts / 1e9, out.plan.nvme_experts_total);

  const char* head_name = options.funnel_head ? "funnel-q2" : (options.int4_head ? "int4" : "int8");
  std::print(stderr, "  prompt chunk {}, backend {}, output {}, gate {}, MTP {} ({} MiB RAM, {} VRAM slots), vram_cache={}\n",
             options.chunk, options.dpas ? "l0-int8" : "l0", head_name,
             options.int8_gate ? "int8" : "bf16", options.drafts, out.plan.ram_draft >> 20,
             out.plan.vram_draft_experts, options.dynamic_vram ? "dynamic" : "static");
  l0::CmdList cl = l0::CmdList::immediate(ctx);

  const auto skip_fn = [&](const std::string& name) {
    return name.starts_with("vision_encoder.") || name.starts_with("patch_merger.") ||
           name.starts_with("pre_mm_projector") || name.starts_with("vision_language_") ||
           (!options.drafts && name.starts_with("mtp_")) || name.ends_with(".qscale_weight");
  };
  SafetensorsSet set(snapshot_dir, std::function_ref<bool(const std::string&)>(skip_fn));

  std::vector<std::string> shard_paths;
  shard_paths.reserve(set.file_names().size());
  for (const auto& fn : set.file_names()) shard_paths.push_back(snapshot_dir + fn);
  NvmeUringReader load_reader(shard_paths, 64, true);

  // Lazy embedding reader (saves 1.61 GB RAM for ~480 extra warm experts)
  {
    const TensorInfo& emb = *req_tensor(set, "tok_embeddings.weight");
    out.embed.init(set.file_path(emb), set.file_offset(emb), out.desc.vocab, out.desc.dim);
  }

  // Final wide residual readout + final norm + lm_head
  upload_as_f32_vec(ctx, cl, set, "wide_residual_readout.read_logit", out.final_read_logit);
  upload_bf16_vec(ctx, cl, set, "norm.weight", out.final_norm_w);
  {
    const TensorInfo& lm = *req_tensor(set, "output.weight");
    const size_t nb = set.bytes(lm);
    std::vector<uint16_t> lm_bf16(nb / 2);
    set.read_into(lm, lm_bf16.data(), 4);
    if (options.funnel_head) {
      out.funnel_head.K = out.desc.dim;
      out.funnel_head.N = out.desc.vocab;
      out.funnel_head.i8_weight.resize(size_t(out.desc.vocab) * out.desc.dim);
      out.funnel_head.i8_scales.resize(out.desc.vocab);
      std::vector<uint32_t> q2(funnel_q2_weight_u32(out.desc.dim, out.desc.vocab));
      std::vector<float> s2(out.desc.vocab);
      quantise_funnel_lm_head(lm_bf16.data(), out.desc.dim, out.desc.vocab,
                              out.funnel_head.i8_weight.data(), out.funnel_head.i8_scales.data(),
                              q2.data(), s2.data(), true, 0);
      l0::Mem dq = make_dev_upload(ctx, cl, q2.data(), q2.size() * sizeof(uint32_t));
      l0::Mem ds = make_dev_upload(ctx, cl, s2.data(), s2.size() * sizeof(float));
      out.funnel_head.q2_weight.swap(dq);
      out.funnel_head.q2_scales.swap(ds);
    } else {
      upload_linear(ctx, cl, lm_bf16.data(), out.desc.dim, out.desc.vocab,
                    options.int4_head ? model::M5DenseWeights::Int4 : model::M5DenseWeights::Int8, out.lm_head);
      if (out.plan.vram_draft_head > 0) {
        std::vector<uint32_t> q2(funnel_q2_weight_u32(out.desc.dim, out.desc.vocab));
        std::vector<float> s2(out.desc.vocab);
        quantise_funnel_q2_from_bf16(lm_bf16.data(), out.desc.dim, out.desc.vocab, q2.data(), s2.data(), true, 0);
        l0::Mem dq = make_dev_upload(ctx, cl, q2.data(), q2.size() * sizeof(uint32_t));
        l0::Mem ds = make_dev_upload(ctx, cl, s2.data(), s2.size() * sizeof(float));
        out.draft_head.q2_weight.swap(dq);
        out.draft_head.q2_scales.swap(ds);
      }
    }
  }
  set.drop_page_cache();

  if (options.drafts) {
    auto linear = read_bf16_concat(set, {"mtp_linear.weight"});
    upload_linear_int8(ctx, cl, linear.data(), 2 * out.desc.dim, out.desc.dim, out.mtp_linear);
    upload_bf16_vec(ctx, cl, set, "mtp_norm_e.weight", out.mtp_norm_e);
    upload_bf16_vec(ctx, cl, set, "mtp_norm_h.weight", out.mtp_norm_h);
    upload_bf16_vec(ctx, cl, set, "mtp_norm.weight", out.mtp_norm);
    out.draft_experts.init(1, out.desc.num_experts, out.desc.expert_latent, out.desc.expert_inter,
                           out.desc.mxfp4_w1_q_bytes(), out.desc.mxfp4_w1_s_bytes(), out.desc.mxfp4_w2_q_bytes(),
                           out.desc.mxfp4_w2_s_bytes(), out.desc.num_experts, {});
    out.draft.spec.mixer = model::M5MixerKind::Dsa;
    out.draft.spec.dsa_idx = out.desc.dsa_layers;
    out.draft.spec.ffn = model::M5FfnKind::Moe;
  }
  if (out.desc.moe_layers > 0) {
    out.host_experts.init(out.desc.moe_layers, out.desc.num_experts, out.desc.expert_latent, out.desc.expert_inter,
                          out.desc.mxfp4_w1_q_bytes(), out.desc.mxfp4_w1_s_bytes(), out.desc.mxfp4_w2_q_bytes(),
                          out.desc.mxfp4_w2_s_bytes(), out.plan.ram_experts_total, shard_paths);
  }

  const size_t exp_bytes = out.desc.mxfp4_expert_bytes();
  const size_t w1_q_b = out.desc.mxfp4_w1_q_bytes();
  const size_t w1_s_b = out.desc.mxfp4_w1_s_bytes();
  const size_t w2_q_b = out.desc.mxfp4_w2_q_bytes();
  const size_t w2_s_b = out.desc.mxfp4_w2_s_bytes();
  const size_t vram_slot_stride = align_up_page(exp_bytes + (kPage - 1u));

  // Soft-minimax VRAM allocation + global frequency-ranked RAM preload across all MoE layers
  // when a frequency profile is present: shifts VRAM slots from concentrated middle layers
  // (where CPU is already hidden behind GPU) to wide early layers (L0..L5) to reduce exposed
  // max(GPU, CPU) stalls without using any additional VRAM.
  std::vector<uint32_t> layer_vram_count(out.desc.moe_layers, out.plan.vram_experts_per_layer);
  if (out.desc.moe_layers > 0) {
    const uint32_t rem_v = out.plan.vram_experts_total - out.plan.vram_experts_per_layer * out.desc.moe_layers;
    for (uint32_t l = 0; l < rem_v && l < out.desc.moe_layers; ++l) ++layer_vram_count[l];
  }
  std::vector<int32_t> global_vram_slot;
  std::vector<uint8_t> global_ram_flag;
  if (!profile_counts.empty() && out.desc.moe_layers > 0) {
    const uint32_t E = out.desc.num_experts;
    const uint32_t L = out.desc.moe_layers;
    global_vram_slot.assign(size_t(L) * E, -1);
    global_ram_flag.assign(size_t(L) * E, 0);

    std::vector<std::vector<uint32_t>> orders(L, std::vector<uint32_t>(E));
    std::vector<double> layer_tot(L, 0.0);
    bool has_nonzero_profile = false;
    for (uint32_t l = 0; l < L; ++l) {
      std::iota(orders[l].begin(), orders[l].end(), 0u);
      const uint32_t* cnt = profile_counts.data() + size_t(l) * E;
      std::stable_sort(orders[l].begin(), orders[l].end(), [&](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
      double tot = 0.0;
      for (uint32_t e = 0; e < E; ++e) tot += double(cnt[e]);
      layer_tot[l] = tot;
      if (tot > 0.0) has_nonzero_profile = true;
    }

    // DSA-aware soft-minimax greedy allocation: maximizes sum_l w_l * (miss_rate_l)^3 * delta_hit_rate_l
    // with a per-layer floor of 16 experts. DSA+MoE blocks have ~3.5x shorter GPU mixer shadow than
    // GDP+MoE blocks (~35 us vs ~125 us), so weighting them higher shifts surplus VRAM from hidden-CPU
    // middle GDP layers to exposed-CPU DSA layers. Preserves exact vram_experts_total.
    if (has_nonzero_profile && out.plan.vram_experts_total > 0) {
      std::vector<uint8_t> moe_is_dsa(L, 0);
      for (const auto& blk : out.desc.blocks) {
        if (blk.ffn == model::M5FfnKind::Moe && blk.mixer == model::M5MixerKind::Dsa)
          moe_is_dsa[blk.moe_idx] = 1;
      }
      double dsa_weight = 1.5;
      if (const char* env = std::getenv("B70_M5_DSA_WEIGHT"); env && *env) {
        const double w = std::strtod(env, nullptr);
        if (w >= 0.5 && w <= 16.0) dsa_weight = w;
      }
      const uint32_t floor_k = std::min<uint32_t>(out.plan.vram_experts_per_layer, 16u);
      layer_vram_count.assign(L, floor_k);
      std::vector<double> cum_hits(L, 0.0);
      for (uint32_t l = 0; l < L; ++l) {
        const uint32_t* cnt = profile_counts.data() + size_t(l) * E;
        for (uint32_t r = 0; r < floor_k; ++r) cum_hits[l] += double(cnt[orders[l][r]]);
      }
      const uint32_t rem = out.plan.vram_experts_total - L * floor_k;
      for (uint32_t step = 0; step < rem; ++step) {
        uint32_t best_l = 0;
        double best_score = -1.0;
        for (uint32_t l = 0; l < L; ++l) {
          const uint32_t k = layer_vram_count[l];
          if (k >= E) continue;
          double score = 0.0;
          if (layer_tot[l] > 0.0) {
            const double miss = std::max(0.0, 1.0 - cum_hits[l] / layer_tot[l]);
            const double marg = double(profile_counts[size_t(l) * E + orders[l][k]]) / layer_tot[l];
            score = (moe_is_dsa[l] ? dsa_weight : 1.0) * miss * miss * miss * marg;
          }
          if (score > best_score) {
            best_score = score;
            best_l = l;
          }
        }
        const uint32_t k = layer_vram_count[best_l];
        cum_hits[best_l] += double(profile_counts[size_t(best_l) * E + orders[best_l][k]]);
        ++layer_vram_count[best_l];
      }
    }

    std::vector<uint32_t> ram_cands;
    ram_cands.reserve(size_t(L) * E - out.plan.vram_experts_total);
    for (uint32_t l = 0; l < L; ++l) {
      const uint32_t nv = layer_vram_count[l];
      for (uint32_t rank = 0; rank < E; ++rank) {
        const uint32_t gid = l * E + orders[l][rank];
        if (rank < nv) global_vram_slot[gid] = int32_t(rank);
        else ram_cands.push_back(gid);
      }
    }
    std::stable_sort(ram_cands.begin(), ram_cands.end(),
                     [&](uint32_t a, uint32_t b) { return profile_counts[a] > profile_counts[b]; });
    if (!ram_counts.empty()) {
      // Break ties with the general profile, including the slots left after the recent working set fits.
      std::stable_sort(ram_cands.begin(), ram_cands.end(),
                       [&](uint32_t a, uint32_t b) { return ram_counts[a] > ram_counts[b]; });
      // Use the same order for eviction until each preload gets its first hit.
      for (size_t i = 0; i < ram_cands.size(); ++i) ram_counts[ram_cands[i]] = uint32_t(ram_cands.size() - i);
    }
    const size_t n_take = std::min<size_t>(ram_cands.size(), out.plan.ram_experts_total);
    for (size_t i = 0; i < n_take; ++i) global_ram_flag[ram_cands[i]] = 1;
  }

  // Reusable 4096-aligned staging buffers for batched O_DIRECT VRAM expert upload (32 experts/wave = ~214 MiB).
  constexpr uint32_t kVramWave = 32;
  uint32_t max_layer_vram = 0;
  for (uint32_t c : layer_vram_count) max_layer_vram = std::max(max_layer_vram, c);
  const uint32_t wave_cap = std::min(kVramWave, max_layer_vram);
  std::unique_ptr<uint8_t, decltype(&std::free)> vram_raw(
      wave_cap ? static_cast<uint8_t*>(std::aligned_alloc(kPage, size_t(wave_cap) * vram_slot_stride)) : nullptr,
      &std::free);
  std::vector<uint8_t> vram_swiz(size_t(wave_cap) * exp_bytes);

  out.blocks.resize(out.desc.blocks.size());
  for (size_t bi = 0; bi < out.blocks.size() + (options.drafts != 0); ++bi) {
    const bool draft = bi == out.blocks.size();
    M5BlockWeights& bw = draft ? out.draft : out.blocks[bi];
    if (!draft) bw.spec = out.desc.blocks[bi];
    const auto& spec = bw.spec;
    const std::string mp = draft ? "mtp_layers.0." : "layers." + std::to_string(spec.mixer_sublayer) + ".";
    if (draft) {
      // The draft block has a single residual. Select stream zero and add updates with unit gain.
      const float read[] = {100.0f, -100.0f, -100.0f};
      const float write[] = {0.0f, 0.0f, 0.0f};
      const float retain[] = {100.0f, 100.0f, 100.0f};
      auto r = make_dev_upload(ctx, cl, read, sizeof(read));
      auto w = make_dev_upload(ctx, cl, write, sizeof(write));
      auto t = make_dev_upload(ctx, cl, retain, sizeof(retain));
      bw.attn_conn.read_logit.swap(r);
      bw.attn_conn.write_logit.swap(w);
      bw.attn_conn.ret_logit.swap(t);
    } else load_wide_conn(ctx, cl, set, mp + "attention_connection", bw.attn_conn);
    upload_bf16_vec(ctx, cl, set, mp + "attention_norm.weight", bw.attn_norm_w);

    if (spec.mixer == model::M5MixerKind::Gdp) {
      auto qkvg = read_bf16_concat(set, {mp + "attention.wq.weight", mp + "attention.wk.weight",
                                         mp + "attention.wv.weight", mp + "attention.wo_gate.weight"});
      upload_linear(ctx, cl, qkvg.data(), out.desc.dim, out.desc.gdp_qkvg_dim(), dense_weights, bw.gdp.wqkv_gate);

      auto wo = read_bf16_concat(set, {mp + "attention.wo.weight"});
      upload_linear(ctx, cl, wo.data(), out.desc.gdp_out_dim(), out.desc.dim, dense_weights, bw.gdp.wo);

      auto db = read_bf16_concat(set, {mp + "attention.w_decay.weight", mp + "attention.w_beta.weight"});
      upload_bf16_linear(ctx, cl, db.data(), out.desc.dim, out.desc.gdp_decay_beta_dim(), bw.gdp.w_decay_beta);

      auto conv = read_bf16_concat(set, {mp + "attention.q_conv1d.weight", mp + "attention.k_conv1d.weight",
                                         mp + "attention.v_conv1d.weight"});
      l0::Mem cm = make_dev_upload(ctx, cl, conv.data(), conv.size() * 2);
      bw.gdp.conv_w.swap(cm);

      upload_as_f32_vec(ctx, cl, set, mp + "attention.decay.A_log", bw.gdp.A_log);
      upload_as_f32_vec(ctx, cl, set, mp + "attention.decay.dt_bias", bw.gdp.dt_bias);
      upload_bf16_vec(ctx, cl, set, mp + "attention.o_norm.weight", bw.gdp.o_norm_w);
    } else {
      auto qkv = read_bf16_concat(set, {mp + "attention.wq.weight", mp + "attention.wk.weight",
                                        mp + "attention.wv.weight"});
      upload_linear(ctx, cl, qkv.data(), out.desc.dim, out.desc.dsa_qkv_dim(), dense_weights, bw.dsa.wqkv);

      auto wo = read_bf16_concat(set, {mp + "attention.wo.weight"});
      upload_linear(ctx, cl, wo.data(), out.desc.dsa_q_dim(), out.desc.dim, dense_weights, bw.dsa.wo);

      upload_bf16_vec(ctx, cl, set, mp + "attention.indexer.q_input_norm.weight", bw.dsa.idx_q_norm_w);
      upload_bf16_vec(ctx, cl, set, mp + "attention.indexer.q_input_norm.bias", bw.dsa.idx_q_norm_b);
      auto wqb = read_bf16_concat(set, {mp + "attention.indexer.wq_b.weight"});
      upload_bf16_linear(ctx, cl, wqb.data(), out.desc.dim, out.desc.idx_heads * out.desc.idx_dim, bw.dsa.idx_wq_b);
      auto wk = read_bf16_concat(set, {mp + "attention.indexer.wk.weight"});
      upload_bf16_linear(ctx, cl, wk.data(), out.desc.dim, out.desc.idx_dim, bw.dsa.idx_wk);
      auto wp = read_bf16_concat(set, {mp + "attention.indexer.weights_proj.weight"});
      upload_bf16_linear(ctx, cl, wp.data(), out.desc.dim, out.desc.idx_heads, bw.dsa.idx_wproj);
      upload_bf16_vec(ctx, cl, set, mp + "attention.indexer.k_norm.weight", bw.dsa.idx_k_norm_w);
      upload_bf16_vec(ctx, cl, set, mp + "attention.indexer.k_norm.bias", bw.dsa.idx_k_norm_b);
    }

    if (spec.ffn == model::M5FfnKind::Dense) {
      const std::string fp = "layers." + std::to_string(spec.ffn_sublayer) + ".";
      load_wide_conn(ctx, cl, set, fp + "ffn_connection", bw.ffn_conn);
      upload_bf16_vec(ctx, cl, set, fp + "ffn_norm.weight", bw.ffn_norm_w);
      auto w1 = read_bf16_concat(set, {fp + "ffn.ffn.w1.weight"});
      upload_linear(ctx, cl, w1.data(), out.desc.dim, out.desc.hidden_dim, dense_weights, bw.dense.w1);
      auto w2 = read_bf16_concat(set, {fp + "ffn.ffn.w2.weight"});
      upload_linear(ctx, cl, w2.data(), out.desc.hidden_dim, out.desc.dim, dense_weights, bw.dense.w2);
    } else if (spec.ffn == model::M5FfnKind::Moe) {
      if (!draft) load_wide_conn(ctx, cl, set, mp + "ffn_connection", bw.ffn_conn);
      upload_bf16_vec(ctx, cl, set, mp + "ffn_norm.weight", bw.ffn_norm_w);

      if (!draft) upload_as_f32_vec(ctx, cl, set, mp + "shortcut_moe_reader.read_logit", bw.moe.shortcut_read_logit);
      upload_bf16_vec(ctx, cl, set, mp + "shortcut_moe_pre_norm.weight", bw.moe.shortcut_norm_w);

      auto gate = read_bf16_concat(set, {mp + "gate.weight"});
      if (options.int8_gate)
        upload_linear_int8(ctx, cl, gate.data(), out.desc.dim, out.desc.num_experts, bw.moe.gate_i8);
      else upload_bf16_linear(ctx, cl, gate.data(), out.desc.dim, out.desc.num_experts, bw.moe.gate);
      upload_as_f32_vec(ctx, cl, set, mp + "router_biases", bw.moe.router_biases);

      auto dp = read_bf16_concat(set, {mp + "routed_expert_down_proj.weight"});
      upload_linear(ctx, cl, dp.data(), out.desc.dim, out.desc.expert_latent, dense_weights, bw.moe.down_proj);
      upload_bf16_vec(ctx, cl, set, mp + "routed_expert_norm.weight", bw.moe.latent_norm_w);
      auto up = read_bf16_concat(set, {mp + "routed_expert_up_proj.weight"});
      upload_linear(ctx, cl, up.data(), out.desc.expert_latent, out.desc.dim, dense_weights, bw.moe.up_proj);

      const uint32_t sh_inter = out.desc.expert_inter * out.desc.num_shared;
      auto sw1 = read_bf16_concat(set, {mp + "shared_experts.w1.weight"});
      upload_linear(ctx, cl, sw1.data(), out.desc.dim, sh_inter, dense_weights, bw.moe.shared_w1);
      auto sw2 = read_bf16_concat(set, {mp + "shared_experts.w2.weight"});
      upload_linear(ctx, cl, sw2.data(), sh_inter, out.desc.dim, dense_weights, bw.moe.shared_w2);

      // Populate Tier 1 (VRAM) + Tier 2 (Host RAM) + Tier 3 (NVMe disk offsets)
      const uint32_t n_vram = draft ? out.plan.vram_draft_experts : layer_vram_count[spec.moe_idx];
      const uint32_t n_ram = draft ? out.desc.num_experts : out.plan.ram_experts_per_layer;
      bw.moe.vram_slots = n_vram;
      bw.moe.host_vram_slot_map.assign(out.desc.num_experts, -1);
      if (n_vram > 0) {
        l0::Mem vp(ctx, l0::MemKind::Device, size_t(n_vram) * exp_bytes, 256);
        bw.moe.vram_pool.swap(vp);
      }

      // Rank experts by frequency profile if available (hottest -> VRAM, next -> global Host RAM, coldest -> NVMe).
      // Draft layer starts with empty dynamic VRAM slots (all 512 resident in draft_experts RAM) and
      // populates VRAM on demand from the active workload's hot draft experts.
      std::vector<int32_t> vram_slot_of(out.desc.num_experts, -1);
      std::vector<uint8_t> preload_ram_flag(out.desc.num_experts, 0);
      if (draft) {
        preload_ram_flag.assign(out.desc.num_experts, 1);
      } else if (!global_vram_slot.empty()) {
        const size_t base_g = size_t(spec.moe_idx) * out.desc.num_experts;
        for (uint32_t e = 0; e < out.desc.num_experts; ++e) {
          vram_slot_of[e] = global_vram_slot[base_g + e];
          preload_ram_flag[e] = global_ram_flag[base_g + e];
        }
      } else {
        std::vector<uint32_t> order(out.desc.num_experts);
        std::iota(order.begin(), order.end(), 0);
        for (uint32_t rank = 0; rank < out.desc.num_experts; ++rank) {
          const uint32_t eid = order[rank];
          if (rank < n_vram) vram_slot_of[eid] = int32_t(rank);
          else if (rank < n_vram + n_ram) preload_ram_flag[eid] = 1;
        }
      }

      struct VramLoadItem {
        uint32_t exp_id;
        uint32_t vslot;
        uint32_t file_idx;
        uint64_t w1_q_off;
        bool contiguous;
        const TensorInfo *t_w1q, *t_w1s, *t_w2q, *t_w2s;
      };
      std::vector<VramLoadItem> vram_items;
      vram_items.reserve(n_vram);
      std::vector<M5HostExpertStore::PreloadEntry> ram_entries;
      ram_entries.reserve(n_ram);
      std::vector<const TensorInfo*> ram_w1q, ram_w1s, ram_w2q, ram_w2s;
      ram_w1q.reserve(n_ram);
      ram_w1s.reserve(n_ram);
      ram_w2q.reserve(n_ram);
      ram_w2s.reserve(n_ram);

      for (uint32_t e = 0; e < out.desc.num_experts; ++e) {
        const std::string ep = mp + "experts." + std::to_string(e) + ".";
        const TensorInfo* t_w1q = req_tensor(set, ep + "w1.weight");
        const TensorInfo* t_w1s = req_tensor(set, ep + "w1.weight_scale");
        const TensorInfo* t_w2q = req_tensor(set, ep + "w2.weight");
        const TensorInfo* t_w2s = req_tensor(set, ep + "w2.weight_scale");
        const uint64_t o1q = set.file_offset(*t_w1q);
        const uint64_t o1s = set.file_offset(*t_w1s);
        const uint64_t o2q = set.file_offset(*t_w2q);
        const uint64_t o2s = set.file_offset(*t_w2s);
        const bool contig = (t_w1q->file == t_w1s->file && t_w1q->file == t_w2q->file && t_w1q->file == t_w2s->file &&
                             o1q + w1_q_b == o1s && o1s + w1_s_b == o2q && o2q + w2_q_b == o2s);

        if (!draft) out.host_experts.register_disk(spec.moe_idx, e, t_w1q->file, o1q, o1s, o2q, o2s);

        if (vram_slot_of[e] >= 0) {
          bw.moe.host_vram_slot_map[e] = vram_slot_of[e];
          vram_items.push_back({e, uint32_t(vram_slot_of[e]), t_w1q->file, o1q, contig, t_w1q, t_w1s, t_w2q, t_w2s});
        } else if (preload_ram_flag[e]) {
          ram_entries.push_back({e, t_w1q->file, o1q, o1s, o2q, o2s, contig});
          ram_w1q.push_back(t_w1q);
          ram_w1s.push_back(t_w1s);
          ram_w2q.push_back(t_w2q);
          ram_w2s.push_back(t_w2s);
        }
      }

      // Sort VRAM items by vslot so each wave uploads one contiguous DMA span into vram_pool.
      std::sort(vram_items.begin(), vram_items.end(),
                [](const VramLoadItem& a, const VramLoadItem& b) { return a.vslot < b.vslot; });
      for (size_t base = 0; base < vram_items.size(); base += wave_cap) {
        const size_t cnt = std::min<size_t>(wave_cap, vram_items.size() - base);
        std::vector<NvmeReadReq> reqs;
        reqs.reserve(cnt);
        std::vector<uint16_t> leads(cnt, 0);
        for (size_t i = 0; i < cnt; ++i) {
          const auto& it = vram_items[base + i];
          uint8_t* raw = vram_raw.get() + i * vram_slot_stride;
          if (it.contiguous && load_reader.o_direct_active(it.file_idx)) {
            const uint64_t off_a = it.w1_q_off & ~(uint64_t(kPage) - 1u);
            const uint16_t lead = uint16_t(it.w1_q_off - off_a);
            const uint32_t len_a = uint32_t(align_up_page(size_t(lead) + exp_bytes));
            leads[i] = lead;
            reqs.push_back({off_a, len_a, raw, it.file_idx, uint32_t(size_t(lead) + exp_bytes)});
          } else if (it.contiguous) {
            reqs.push_back({it.w1_q_off, uint32_t(exp_bytes), raw, it.file_idx, uint32_t(exp_bytes)});
          } else {
            set.read_bytes(*it.t_w1q, 0, w1_q_b, raw);
            set.read_bytes(*it.t_w1s, 0, w1_s_b, raw + w1_q_b);
            set.read_bytes(*it.t_w2q, 0, w2_q_b, raw + w1_q_b + w1_s_b);
            set.read_bytes(*it.t_w2s, 0, w2_s_b, raw + w1_q_b + w1_s_b + w2_q_b);
          }
        }
        if (!reqs.empty()) load_reader.read_batch(reqs.data(), reqs.size());
        common::parallel_for(cnt, 0, [&](size_t i) {
          const uint8_t* src = vram_raw.get() + i * vram_slot_stride + leads[i];
          uint8_t* dst = vram_swiz.data() + i * exp_bytes;
          cpu::swizzle_vram_mxfp4_expert(src, dst, out.desc.expert_latent, out.desc.expert_inter);
        });
        const uint32_t first_slot = vram_items[base].vslot;
        cl.copy(static_cast<uint8_t*>(bw.moe.vram_pool.ptr()) + size_t(first_slot) * exp_bytes,
                vram_swiz.data(), cnt * exp_bytes);
      }

      if (!ram_entries.empty()) {
        (draft ? out.draft_experts : out.host_experts)
            .preload_ram_batch(spec.moe_idx, ram_entries, load_reader, set, ram_w1q, ram_w1s, ram_w2q, ram_w2s);
      }

      l0::Mem sm = make_dev_upload(ctx, cl, bw.moe.host_vram_slot_map.data(), out.desc.num_experts * sizeof(int32_t));
      bw.moe.vram_slot_map.swap(sm);
    }

    set.drop_page_cache();
  }

  set.drop_page_cache();
  if (!profile_counts.empty()) out.host_experts.rank_preloads(ram_counts.empty() ? profile_counts : ram_counts);
  // Release temporary staging buffers before warming the funnel head so early host pages
  // pushed to zram during checkpoint loading are faulted back into RAM once at load time.
  vram_raw.reset();
  vram_swiz.clear();
  vram_swiz.shrink_to_fit();
#ifdef MADV_POPULATE_READ
  if (!out.funnel_head.i8_weight.empty()) {
    ::madvise(out.funnel_head.i8_weight.data(), out.funnel_head.i8_weight.size(), MADV_POPULATE_READ);
  }
#endif

  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::print(stderr, "mistral5: loaded in {:.1f} s\n", load_s);
  return out;
}

}  // namespace loader
