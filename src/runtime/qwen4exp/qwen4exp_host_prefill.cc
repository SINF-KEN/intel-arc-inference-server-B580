#include "runtime/qwen4exp/qwen4exp_host_prefill.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string_view>

#include "common/bf16.h"
#include "kernels/qwen4exp_kernels.h"

namespace runtime::qwen4exp {
namespace {
constexpr unsigned H = 2048, I = 512, E = 256, K = 8, G = 64;
constexpr unsigned max_pairs = HostPrefill::kLimit * K;
constexpr unsigned max_rows = max_pairs + E * (kPfTm - 1) + HostPrefill::kLimit;
constexpr unsigned max_items = (max_pairs + E * 63) / 64 + (HostPrefill::kLimit + 63) / 64 + 8;
constexpr uint32_t none = ~0u;
struct Item {
  uint32_t expert, row, rows, reserved;
};

// VNNI multiplies unsigned weights by signed activations. Split each group
// into the even and odd bytes of each 8-code word and subtract 8 * sum(x)
// once per group to remove the offset in the checkpoint's unsigned codes.
struct alignas(64) Group {
  int32_t x[16], bias;
  float scale;
};

#define Q4_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni")))
Q4_VNNI inline void pack(Group& a, const int8_t* x, float scale) {
  const __m512i v = _mm512_loadu_si512(x);
  const __m128i order = _mm_setr_epi8(0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15);
  _mm512_storeu_si512(a.x, _mm512_shuffle_epi8(v, _mm512_broadcast_i32x4(order)));
  a.bias = -_mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(8), v));
  a.scale = scale;
}

// One 16-column tile across B rows, in pf_moe_i8.cl's g64 order. Reuses each
// weight load and nibble unpack across B rows while keeping the exact FMA order.
template <unsigned groups, unsigned B>
Q4_VNNI inline void dot_batch(const uint32_t* w, const Group* const (&a)[B], __m512 (&acc)[B]) {
  const __m512i mask = _mm512_set1_epi8(15);
  for (unsigned b = 0; b < B; ++b) acc[b] = _mm512_setzero_ps();
  for (unsigned g = 0; g < groups; ++g, w += 136) {
    __m512i t[B];
    for (unsigned b = 0; b < B; ++b) t[b] = _mm512_set1_epi32(a[b][g].bias);
#pragma GCC unroll 8
    for (unsigned j = 0; j < 8; ++j) {
      const __m512i v = _mm512_loadu_si512(w + 16*j);
      const __m512i lo = v & mask;
      const __m512i hi = _mm512_srli_epi32(v, 4) & mask;
      for (unsigned b = 0; b < B; ++b) {
        t[b] = _mm512_dpbusd_epi32(t[b], lo, _mm512_set1_epi32(a[b][g].x[2*j]));
        t[b] = _mm512_dpbusd_epi32(t[b], hi, _mm512_set1_epi32(a[b][g].x[2*j+1]));
      }
    }
    const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 128)));
    for (unsigned b = 0; b < B; ++b)
      acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(t[b]), _mm512_mul_ps(sc, _mm512_set1_ps(a[b][g].scale)), acc[b]);
  }
}

Q4_VNNI inline __m256i bf16(__m512 x) {
  const __m512i u = _mm512_castps_si512(x);
  const __m512i odd = _mm512_srli_epi32(u, 16) & _mm512_set1_epi32(1);
  return _mm512_cvtepi32_epi16(_mm512_srli_epi32(u + odd + _mm512_set1_epi32(0x7fff), 16));
}

template <unsigned B>
Q4_VNNI void expert_batch(const uint32_t* gu, const uint32_t* dn, const Group* const (&a)[B],
                          const uint16_t* sig, uint16_t* const (&y)[B]) {
  Group b_arr[B][I/G];
  const Group* b_ptrs[B];
  for (unsigned b = 0; b < B; ++b) b_ptrs[b] = b_arr[b];
  for (unsigned g = 0; g < I/G; ++g) {
    float h[B][G];
    float largest[B] = {};
    for (unsigned p = 0; p < G; p += 16) {
      __m512 g_acc[B], u_acc[B];
      dot_batch<H/G, B>(gu, a, g_acc);
      gu += 136*(H/G);
      dot_batch<H/G, B>(gu, a, u_acc);
      gu += 136*(H/G);
      for (unsigned b = 0; b < B; ++b) {
        uint16_t gate[16], up[16];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(gate), bf16(g_acc[b]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(up), bf16(u_acc[b]));
        for (unsigned j = 0; j < 16; ++j) {
          const float v = std::bit_cast<float>(uint32_t(sig[gate[j]]) << 16) *
                          std::bit_cast<float>(uint32_t(up[j]) << 16);
          h[b][p+j] = v;
          largest[b] = std::max(largest[b], std::abs(v));
        }
      }
    }
    for (unsigned b = 0; b < B; ++b) {
      const float inv = largest[b] > 0 ? 127.0f / largest[b] : 0;
      int8_t q[G];
      for (unsigned p = 0; p < G; p += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(h[b]+p), _mm512_set1_ps(inv));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q+p), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v)));
      }
      pack(b_arr[b][g], q, largest[b] / 127.0f);
    }
  }
  for (unsigned p = 0; p < H; p += 16, dn += 136*(I/G)) {
    __m512 acc[B];
    dot_batch<I/G, B>(dn, b_ptrs, acc);
    for (unsigned b = 0; b < B; ++b)
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[b]+p), bf16(acc[b]));
  }
}

template <unsigned B>
Q4_VNNI void run_chunk(const uint32_t* gu, const uint32_t* dn, const Group (*packed)[H/G],
                       const uint32_t* toks, const uint16_t* sig, uint16_t (*y)[H]) {
  const Group* a[B];
  uint16_t* out[B];
  for (unsigned b = 0; b < B; ++b) {
    a[b] = packed[toks[b]];
    out[b] = y[b];
  }
  expert_batch<B>(gu, dn, a, sig, out);
}

Q4_VNNI void pack_tokens(Group (*packed)[H/G], const int8_t (*x)[H], const float (*scales)[H/G], unsigned tokens) {
  for (unsigned t = 0; t < tokens; ++t)
    for (unsigned g = 0; g < H/G; ++g)
      pack(packed[t][g], x[t] + G*g, scales[t][g]);
}
#undef Q4_VNNI
}  // namespace

struct HostPrefill::Data {
  uint16_t sig[65536];
  uint64_t table[2*E];
  Item items[max_items];
  uint32_t tokens[max_rows];
  int8_t x[kLimit][H];
  float scales[kLimit][H/G];
  Group packed[kLimit][H/G];
  uint16_t y[max_pairs][H];
  uint32_t cur_tokens = 0;
  unsigned gpu_pct = 10;
  bool stats = false;
  uint64_t split_wait_ns = 0, work_ns = 0, copy_ns = 0;
  unsigned stat_layers = 0, stat_experts = 0, stat_rows = 0;
};

bool HostPrefill::enabled(const model::Qwen4ExpDesc& d, CpuExperts* cpu, size_t tokens) {
  if (!cpu || !cpu->prefill_capable() || tokens == 0 || tokens > kLimit || d.hidden != H || d.moe_inter != I ||
      d.experts != E || d.top_k != K || d.forms.any_int3() || !kernels::qwen4exp::pf_moe_i8(d)) return false;
  const char* env = std::getenv("B70_Q4_PREFILL_CPU");
  if (!env || !*env) return true;
  return std::string_view(env) != "0" && std::string_view(env) != "off";
}

HostPrefill::HostPrefill(l0::Context& ctx, CpuExperts& cpu, uint64_t timeout_ns)
    : cpu_(cpu), timeout_ns_(timeout_ns),
      check_([] { const char* e = std::getenv("B70_Q4_PREFILL_CPU"); return e && std::string_view(e) == "check"; }()),
      staging_(ctx, l0::MemKind::Host, sizeof(Data)) {
  if (check_) ref_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sizeof(uint16_t) * max_pairs * H);
  jobs_.reserve(max_items);
  Data& d = *new (staging_.ptr()) Data();
  const char* st = std::getenv("B70_Q4_PREFILL_CPU_STATS");
  d.stats = st && std::string_view(st) == "1";
  if (const char* gp = std::getenv("B70_Q4_PREFILL_GPU_PCT"))
    d.gpu_pct = std::min(100u, unsigned(std::max(0, std::atoi(gp))));
  std::fprintf(stderr, "prefill: short Qwen4 host experts on AVX-512 VNNI%s\n",
               check_ ? " (compare against GPU)" : "");
}

void HostPrefill::split(prefill::Context& cx, const loader::Q4Layer& layer, const uint16_t* sig,
                        uint32_t tokens, uint32_t rows, uint32_t nitems, const void* x, const void* scales,
                        const void* row_tok, void* items) {
  if (rows > max_rows || tokens > kLimit || nitems > max_items)
    throw std::logic_error("short prefill exceeds staging bounds");
  Data& d = *staging_.as<Data>();
  d.cur_tokens = tokens;
  const auto t0 = d.stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  cx.group({}, [&] {
    if (!have_sig_) cx.copy(d.sig, sig, sizeof(d.sig));
    cx.copy(d.table, layer.expert_row, sizeof(d.table));
    cx.copy(d.items, items, nitems * sizeof(Item));
    cx.copy(d.tokens, row_tok, rows * sizeof(uint32_t));
    cx.copy(d.x, x, tokens * sizeof(d.x[0]));
    cx.copy(d.scales, scales, tokens * sizeof(d.scales[0]));
  });
  if (!cx.wait_for(timeout_ns_)) throw std::runtime_error("short prefill route copy timed out");
  if (d.stats) d.split_wait_ns += (std::chrono::steady_clock::now() - t0).count();
  have_sig_ = true;
  jobs_.clear();
  const uint64_t base = reinterpret_cast<uint64_t>(layer.mirror->ptr());
  struct Cand {
    Item it;
    unsigned n;
  };
  Cand cands[max_items];
  unsigned ncands = 0, kept = 0;
  for (unsigned i = 0; i < nitems; ++i) {
    const Item it = d.items[i];
    if (it.expert == none) break;
    if (it.expert > E || it.row >= rows || it.rows > rows - it.row)
      throw std::logic_error("invalid short prefill item");
    if (it.expert == E || d.table[it.expert] - base >= layer.mirror->size()) {
      d.items[kept++] = it;
      continue;
    }
    unsigned n = 0;
    while (n < it.rows && d.tokens[it.row+n] != none) {
      if (d.tokens[it.row+n] >= tokens) throw std::logic_error("invalid short prefill row");
      ++n;
    }
    if (!n) throw std::logic_error("invalid short prefill count");
    cands[ncands++] = {it, n};
  }
  if (ncands > 1)
    std::sort(cands, cands + ncands, [](const Cand& a, const Cand& b) { return a.n > b.n; });
  const unsigned gpu_take = check_ ? 0u : (ncands * d.gpu_pct + 50u) / 100u;
  unsigned offset = 0;
  for (unsigned i = 0; i < ncands; ++i) {
    const Item& it = cands[i].it;
    if (i < gpu_take) {
      d.items[kept++] = it;
      continue;
    }
    if (offset + cands[i].n > max_pairs) throw std::logic_error("invalid short prefill count");
    jobs_.push_back({reinterpret_cast<const uint32_t*>(d.table[it.expert]),
                     reinterpret_cast<const uint32_t*>(d.table[it.expert+E]), it.row, offset, cands[i].n});
    offset += cands[i].n;
  }
  if (!check_ && !jobs_.empty()) {
    // The GPU down projection assumes NONE entries form a contiguous tail.
    std::fill(d.items + kept, d.items + nitems, Item{none, 0, 0, 0});
    cx.copy(items, d.items, nitems * sizeof(Item));
  }
}

void HostPrefill::work(void* arg, unsigned, unsigned) {
  auto& self = *static_cast<HostPrefill*>(arg);
  Data& d = *self.staging_.as<Data>();
  for (;;) {
    const unsigned i = self.next_.fetch_add(1, std::memory_order_relaxed);
    if (i >= self.jobs_.size()) break;
    const Job& j = self.jobs_[i];
    unsigned r = 0;
    while (r < j.count) {
      const unsigned batch = std::min(j.count - r, 8u);
      const uint32_t* toks = d.tokens + j.row + r;
      uint16_t (*y)[H] = d.y + j.offset + r;
      switch (batch) {
        case 8: run_chunk<8>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        case 7: run_chunk<7>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        case 6: run_chunk<6>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        case 5: run_chunk<5>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        case 4: run_chunk<4>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        case 3: run_chunk<3>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        case 2: run_chunk<2>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
        default: run_chunk<1>(j.gu, j.dn, d.packed, toks, d.sig, y); break;
      }
      r += batch;
    }
  }
}

void HostPrefill::finish(prefill::Context& cx, uint16_t* out) {
  if (jobs_.empty()) return;
  Data& d = *staging_.as<Data>();
  const auto t0 = d.stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  pack_tokens(d.packed, d.x, d.scales, d.cur_tokens);
  next_.store(0, std::memory_order_relaxed);
  cpu_.run_prefill(work, this);
  const auto t1 = d.stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  unsigned rows = 0;
  auto* ref = ref_ ? reinterpret_cast<uint16_t (*)[H]>(ref_->ptr()) : nullptr;
  cx.group({}, [&] {
    for (const Job& j : jobs_) {
      const size_t bytes = j.count * sizeof(d.y[0]);
      if (check_) cx.copy(ref[j.offset], out + j.row*H, bytes);
      else cx.copy(out + j.row*H, d.y[j.offset], bytes);
      rows += j.count;
    }
  });
  if (d.stats) {
    const auto t2 = std::chrono::steady_clock::now();
    d.work_ns += (t1 - t0).count();
    d.copy_ns += (t2 - t1).count();
    d.stat_experts += unsigned(jobs_.size());
    d.stat_rows += rows;
    if (++d.stat_layers == 40) {
      std::fprintf(stderr, "prefill host stats (40 layers): split_wait %.2f ms, cpu_work %.2f ms, copy_submit %.2f ms (%u experts, %u rows)\n",
                   d.split_wait_ns * 1e-6, d.work_ns * 1e-6, d.copy_ns * 1e-6, d.stat_experts, d.stat_rows);
      d.split_wait_ns = d.work_ns = d.copy_ns = 0;
      d.stat_layers = d.stat_experts = d.stat_rows = 0;
    }
  }
  // A subsequent split waits for the preceding copies before reusing y.
  if (check_) {
    if (!cx.wait_for(timeout_ns_)) throw std::runtime_error("short prefill comparison timed out");
    unsigned bad = 0;
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned i = 0; i < H; ++i) bad += d.y[r][i] != ref[r][i];
    std::fprintf(stderr, "prefill comparison: %u of %u differ (%zu experts)\n", bad, rows * H, jobs_.size());
  }
}

}  // namespace runtime::qwen4exp
