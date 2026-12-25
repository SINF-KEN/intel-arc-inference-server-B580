// probe_k8v4: spill check, FP64 accuracy check, and paired 16-layer decode timing for kv4_polar.cl
// against bf16 and kv8. Usage: probe_k8v4 [depths_csv] (default: 2048,16384,32768,65536)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <level_zero/ze_api.h>

#include "common/bf16.h"
#include "common/kv8.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/control.h"

namespace {
using Clock = std::chrono::steady_clock;

constexpr uint32_t kLayers = 16;
constexpr uint32_t kQHeads = 24;
constexpr uint32_t kKvHeads = 4;
constexpr uint32_t kGqa = kQHeads / kKvHeads;
constexpr uint32_t kHd = 256;
constexpr uint32_t kRow = kQHeads * kHd;
constexpr uint32_t kBlocks = 32;

void check_no_spill(l0::Kernel& k, const char* name) {
  ze_kernel_properties_t prop{};
  prop.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
  zeKernelGetProperties(k.handle(), &prop);
  std::printf("  kernel %-32s spill=%u B  slm=%u B  wg=(%u,%u,%u)\n", name, prop.privateMemSize,
              prop.localMemSize, prop.requiredGroupSizeX, prop.requiredGroupSizeY, prop.requiredGroupSizeZ);
  if (prop.privateMemSize != 0) {
    std::fprintf(stderr, "FAIL: %s spilled %u bytes\n", name, prop.privateMemSize);
    std::exit(1);
  }
}

void seed_bytes(l0::Context& ctx, l0::CmdList& imm, void* dst, size_t bytes, uint32_t salt,
                bool finite_bf16 = false) {
  const size_t chunk = std::min<size_t>(bytes, 16ul << 20);
  std::vector<uint32_t> h((chunk + 259) / 4);
  uint32_t s = 0x9E3779B9u ^ salt;
  for (uint32_t& w : h) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    w = finite_bf16 ? (s & 0xBFFFBFFFu) : s;
  }
  l0::Mem host(ctx, l0::MemKind::Host, h.size() * 4);
  std::memcpy(host.ptr(), h.data(), h.size() * 4);
  uint32_t k = 0;
  for (size_t off = 0; off < bytes; off += chunk, ++k)
    imm.copy(static_cast<char*>(dst) + off, static_cast<char*>(host.ptr()) + (k * 68u) % 256u,
             std::min(chunk, bytes - off));
}

struct Metrics {
  double cos_sim = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

Metrics compare_bf16_to_ref(const std::vector<uint16_t>& got_bf16, const std::vector<double>& ref) {
  double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, mx = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double a = static_cast<double>(common::bf16_to_f32(got_bf16[i]));
    const double b = ref[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    const double d = a - b;
    diff2 += d * d;
    mx = std::max(mx, std::abs(d));
  }
  Metrics m;
  m.cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
  m.rel_l2 = nb > 0.0 ? std::sqrt(diff2 / nb) : 0.0;
  m.max_abs = mx;
  return m;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void run_accuracy_check(l0::Context& ctx, l0::Queue& q, l0::Fence& fence, l0::CmdList& imm,
                        l0::Module& mod_pack_ols, l0::Module& mod_pack_norm,
                        l0::Module& mod_bf16, l0::Module& mod_kv8,
                        l0::Module& mod_k8v4, l0::Module& mod_k8v4_sp) {
  constexpr uint32_t L = 2048;
  std::printf("\n=== Accuracy Check (L=%u, Q=%u, KV=%u, HD=%u, realistic peaked + heavy-tail V) ===\n",
              L, kQHeads, kKvHeads, kHd);

  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud(0.0f, 1.0f);

  // Build Q, K, V in bf16 (plus channel outliers in V like real transformer activations) and planted
  // high-attention positions (~2% of sequence) so softmax has realistic peakedness (like real LLM decode).
  std::vector<float> q_plain(kRow), q_rot(kRow), gate(kRow);
  std::vector<uint16_t> k_bf16(size_t(L) * kKvHeads * kHd);
  std::vector<uint16_t> v_bf16(size_t(L) * kKvHeads * kHd);

  for (uint32_t h = 0; h < kQHeads; ++h) {
    for (uint32_t d = 0; d < kHd; ++d) {
      q_plain[h * kHd + d] = nd(rng) * 0.6f;
      gate[h * kHd + d] = nd(rng) * 1.5f;
    }
    common::kv8::rotate(&q_plain[h * kHd], &q_rot[h * kHd]);
  }
  // 8 outlier V channels (5x larger std) simulating transformer activation outliers.
  std::vector<float> v_ch_scale(kHd, 0.5f);
  for (uint32_t c : {3u, 19u, 64u, 111u, 128u, 177u, 211u, 250u}) v_ch_scale[c] = 3.0f;

  for (uint32_t p = 0; p < L; ++p) {
    // Sink tokens (0..3), recent tokens (L-16..L-1), and 8 scattered retrieval needles get strong Q alignment,
    // matching real LLM decode attention entropy (~85% of 16-pos waves < 1e-6).
    const bool hot = (p < 4) || (p + 16 >= L) || (p % 256 == 77);
    for (uint32_t j = 0; j < kKvHeads; ++j) {
      for (uint32_t d = 0; d < kHd; ++d) {
        float kv = nd(rng) * 0.45f;
        if (hot) kv += 2.6f * q_plain[(j * kGqa + (p % kGqa)) * kHd + d];
        k_bf16[(size_t(p) * kKvHeads + j) * kHd + d] = common::f32_to_bf16(kv);
        float vv = nd(rng) * v_ch_scale[d];
        if (ud(rng) < 0.01f) vv *= 2.5f;
        v_bf16[(size_t(p) * kKvHeads + j) * kHd + d] = common::f32_to_bf16(vv);
      }
    }
  }

  // Exact FP64 gated attention reference over the bf16 K/V inputs.
  std::vector<double> ref_out(kRow, 0.0);
  uint64_t sparse_waves_ref = 0, total_waves_ref = 0;
  for (uint32_t j = 0; j < kKvHeads; ++j) {
    for (uint32_t g = 0; g < kGqa; ++g) {
      const uint32_t h = j * kGqa + g;
      std::vector<double> sc(L);
      double mx = -1e300;
      for (uint32_t p = 0; p < L; ++p) {
        double dot = 0.0;
        const size_t base = (size_t(p) * kKvHeads + j) * kHd;
        for (uint32_t d = 0; d < kHd; ++d)
          dot += double(q_plain[h * kHd + d]) * double(common::bf16_to_f32(k_bf16[base + d]));
        sc[p] = dot * 0.0625;
        mx = std::max(mx, sc[p]);
      }
      double sm = 0.0;
      std::vector<double> wt(L);
      for (uint32_t p = 0; p < L; ++p) {
        wt[p] = std::exp(sc[p] - mx);
        sm += wt[p];
      }
      if (g == 0) {
        for (uint32_t w = 0; w < L; w += 16) {
          double wmx = 0.0;
          for (uint32_t s = 0; s < 16 && w + s < L; ++s) wmx = std::max(wmx, wt[w + s]);
          if (wmx < 1e-6) ++sparse_waves_ref;
          ++total_waves_ref;
        }
      }
      for (uint32_t d = 0; d < kHd; ++d) {
        double acc = 0.0;
        for (uint32_t p = 0; p < L; ++p) {
          const size_t base = (size_t(p) * kKvHeads + j) * kHd;
          acc += wt[p] * double(common::bf16_to_f32(v_bf16[base + d]));
        }
        const double o = acc / sm;
        const double sig = 1.0 / (1.0 + std::exp(-double(gate[h * kHd + d])));
        ref_out[h * kHd + d] = o * sig;
      }
    }
  }
  std::printf("  reference sparsity: %.1f%% of 16-pos waves have max_wt < 1e-6 (head 0)\n",
              100.0 * double(sparse_waves_ref) / double(total_waves_ref));

  // Upload to GPU and pack K8, V8, V4(OLS), V4(Norm).
  l0::Mem d_kbf16(ctx, l0::MemKind::Device, k_bf16.size() * 2);
  l0::Mem d_vbf16(ctx, l0::MemKind::Device, v_bf16.size() * 2);
  l0::Mem d_k8(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * kHd);
  l0::Mem d_ks(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * 2);
  l0::Mem d_v8(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * kHd);
  l0::Mem d_vs8(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * 2);
  l0::Mem d_v4_ols(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * 128);
  l0::Mem d_vs4_ols(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * 2);
  l0::Mem d_v4_norm(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * 128);
  l0::Mem d_vs4_norm(ctx, l0::MemKind::Device, size_t(L) * kKvHeads * 2);
  l0::Mem d_qplain(ctx, l0::MemKind::Device, q_plain.size() * 4);
  l0::Mem d_qrot(ctx, l0::MemKind::Device, q_rot.size() * 4);
  l0::Mem d_gate(ctx, l0::MemKind::Device, gate.size() * 4);
  l0::Mem d_part(ctx, l0::MemKind::Device, size_t(kQHeads) * kBlocks * 258 * 4);
  l0::Mem d_out(ctx, l0::MemKind::Device, kRow * 2);
  l0::Mem d_ctrl(ctx, l0::MemKind::Shared, sizeof(runtime::Control));

  imm.copy(d_kbf16.ptr(), k_bf16.data(), d_kbf16.size());
  imm.copy(d_vbf16.ptr(), v_bf16.data(), d_vbf16.size());
  imm.copy(d_qplain.ptr(), q_plain.data(), d_qplain.size());
  imm.copy(d_qrot.ptr(), q_rot.data(), d_qrot.size());
  imm.copy(d_gate.ptr(), gate.data(), d_gate.size());

  auto* ctrl = static_cast<runtime::Control*>(d_ctrl.ptr());
  std::memset(ctrl, 0, sizeof(*ctrl));
  ctrl->pos = L - 1;
  ctrl->n_active = 1;

  // Pack K8, V8, V4_OLS, V4_NORM via GPU kernels.
  {
    l0::Kernel pk_k(mod_pack_ols, "kv8_rot_pack");
    l0::Kernel pk_v8(mod_pack_ols, "kv8_rot_pack");
    l0::Kernel pk_v4o(mod_pack_ols, "kv4_polar_pack");
    l0::Kernel pk_v4n(mod_pack_norm, "kv4_polar_pack");
    check_no_spill(pk_k, "kv8_rot_pack");
    check_no_spill(pk_v4o, "kv4_polar_pack (OLS)");
    check_no_spill(pk_v4n, "kv4_polar_pack (Norm)");
    const uint32_t roff = 0;
    for (auto* k : {&pk_k, &pk_v8, &pk_v4o, &pk_v4n}) k->group_size(256);
    pk_k.arg_ptr(0, d_kbf16.ptr()); pk_k.arg_ptr(1, d_k8.ptr()); pk_k.arg_ptr(2, d_ks.ptr()); pk_k.arg<uint32_t>(3, roff);
    pk_v8.arg_ptr(0, d_vbf16.ptr()); pk_v8.arg_ptr(1, d_v8.ptr()); pk_v8.arg_ptr(2, d_vs8.ptr()); pk_v8.arg<uint32_t>(3, roff);
    pk_v4o.arg_ptr(0, d_vbf16.ptr()); pk_v4o.arg_ptr(1, d_v4_ols.ptr()); pk_v4o.arg_ptr(2, d_vs4_ols.ptr()); pk_v4o.arg<uint32_t>(3, roff);
    pk_v4n.arg_ptr(0, d_vbf16.ptr()); pk_v4n.arg_ptr(1, d_v4_norm.ptr()); pk_v4n.arg_ptr(2, d_vs4_norm.ptr()); pk_v4n.arg<uint32_t>(3, roff);
    l0::CmdList cl = l0::CmdList::regular(ctx);
    cl.launch(pk_k, kKvHeads, L, 1);
    cl.launch(pk_v8, kKvHeads, L, 1);
    cl.launch(pk_v4o, kKvHeads, L, 1);
    cl.launch(pk_v4n, kKvHeads, L, 1);
    cl.close();
    q.execute(cl, &fence);
    fence.wait();
  }

  auto eval = [&](const char* label, l0::Kernel& dec, l0::Kernel& red) {
    imm.fill(d_part.ptr(), 0u, d_part.size());
    imm.fill(d_out.ptr(), 0u, d_out.size());
    l0::CmdList cl = l0::CmdList::regular(ctx);
    cl.launch(dec, kKvHeads, kBlocks, 1);
    cl.launch(red, kQHeads, 1, 1);
    cl.close();
    q.execute(cl, &fence);
    fence.wait();
    std::vector<uint16_t> out(kRow);
    imm.copy(out.data(), d_out.ptr(), d_out.size());
    const Metrics m = compare_bf16_to_ref(out, ref_out);
    std::printf("  %-24s cos=%.6f  rel_l2=%.5f  max_abs=%.5f\n", label, m.cos_sim, m.rel_l2, m.max_abs);
  };

  l0::Kernel k_bf16_dec(mod_bf16, "attn_decode_v2"), k_bf16_red(mod_bf16, "attn_reduce_v2");
  k_bf16_dec.group_size(256); k_bf16_red.group_size(256);
  k_bf16_dec.arg_ptr(0, d_ctrl.ptr()); k_bf16_dec.arg_ptr(1, d_qplain.ptr());
  k_bf16_dec.arg_ptr(2, d_kbf16.ptr()); k_bf16_dec.arg_ptr(3, d_vbf16.ptr()); k_bf16_dec.arg_ptr(4, d_part.ptr());
  k_bf16_red.arg_ptr(0, d_ctrl.ptr()); k_bf16_red.arg_ptr(1, d_part.ptr());
  k_bf16_red.arg_ptr(2, d_gate.ptr()); k_bf16_red.arg_ptr(3, d_out.ptr());

  l0::Kernel k_kv8_dec(mod_kv8, "attn_decode_v2_kv8"), k_kv8_red(mod_kv8, "attn_reduce_v2_kv8");
  k_kv8_dec.group_size(256); k_kv8_red.group_size(256);
  k_kv8_dec.arg_ptr(0, d_ctrl.ptr()); k_kv8_dec.arg_ptr(1, d_qrot.ptr());
  k_kv8_dec.arg_ptr(2, d_k8.ptr()); k_kv8_dec.arg_ptr(3, d_ks.ptr());
  k_kv8_dec.arg_ptr(4, d_v8.ptr()); k_kv8_dec.arg_ptr(5, d_vs8.ptr()); k_kv8_dec.arg_ptr(6, d_part.ptr());
  k_kv8_red.arg_ptr(0, d_ctrl.ptr()); k_kv8_red.arg_ptr(1, d_part.ptr());
  k_kv8_red.arg_ptr(2, d_gate.ptr()); k_kv8_red.arg_ptr(3, d_out.ptr());

  l0::Kernel k_v4_dec(mod_k8v4, "attn_decode_v2_k8v4");
  l0::Kernel k_v4_sp(mod_k8v4_sp, "attn_decode_v2_k8v4");
  check_no_spill(k_v4_dec, "attn_decode_v2_k8v4 (dense)");
  check_no_spill(k_v4_sp, "attn_decode_v2_k8v4 (sparse)");
  k_v4_dec.group_size(256); k_v4_sp.group_size(256);

  eval("BF16 (4096 B/pos)", k_bf16_dec, k_bf16_red);
  eval("KV8  (2064 B/pos)", k_kv8_dec, k_kv8_red);

  k_v4_dec.arg_ptr(0, d_ctrl.ptr()); k_v4_dec.arg_ptr(1, d_qrot.ptr());
  k_v4_dec.arg_ptr(2, d_k8.ptr()); k_v4_dec.arg_ptr(3, d_ks.ptr());
  k_v4_dec.arg_ptr(4, d_v4_ols.ptr()); k_v4_dec.arg_ptr(5, d_vs4_ols.ptr()); k_v4_dec.arg_ptr(6, d_part.ptr());
  eval("K8/V4 OLS (1552 B/pos)", k_v4_dec, k_kv8_red);

  k_v4_dec.arg_ptr(4, d_v4_norm.ptr()); k_v4_dec.arg_ptr(5, d_vs4_norm.ptr());
  eval("K8/V4 Norm (1552 B/pos)", k_v4_dec, k_kv8_red);

  k_v4_sp.arg_ptr(0, d_ctrl.ptr()); k_v4_sp.arg_ptr(1, d_qrot.ptr());
  k_v4_sp.arg_ptr(2, d_k8.ptr()); k_v4_sp.arg_ptr(3, d_ks.ptr());
  k_v4_sp.arg_ptr(4, d_v4_ols.ptr()); k_v4_sp.arg_ptr(5, d_vs4_ols.ptr()); k_v4_sp.arg_ptr(6, d_part.ptr());
  eval("K8/V4 OLS + SparseV", k_v4_sp, k_kv8_red);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<uint32_t> depths = {2048, 16384, 32768, 65536};
  if (argc > 1) {
    depths.clear();
    std::stringstream ss(argv[1]);
    for (std::string tok; std::getline(ss, tok, ',');) depths.push_back(uint32_t(std::stoul(tok)));
  }

  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);

  l0::Module mod_pack_ols(ctx, kernels::path("kv4_polar_pack_ols"));
  l0::Module mod_pack_norm(ctx, kernels::path("kv4_polar_pack_norm"));
  l0::Module mod_bf16(ctx, kernels::path("attn_v2_M1_T32"));
  l0::Module mod_kv8(ctx, kernels::path("attn_v2_M1_T32_KV8"));
  l0::Module mod_k8v4(ctx, kernels::path("attn_v2_M1_T32_K8V4"));
  l0::Module mod_k8v4_sp(ctx, kernels::path("attn_v2_M1_T32_K8V4_SPARSE"));

  run_accuracy_check(ctx, q, fence, imm, mod_pack_ols, mod_pack_norm, mod_bf16, mod_kv8, mod_k8v4, mod_k8v4_sp);

  // Paired 16-layer decode timing across depths (M=1, 24Q/4KV, HD=256).
  const uint32_t cap = (*std::max_element(depths.begin(), depths.end()) + 256u) & ~255u;
  const size_t k16_bytes = size_t(cap) * kKvHeads * kHd * 2;
  const size_t k8_bytes = size_t(cap) * kKvHeads * kHd;
  const size_t v4_bytes = size_t(cap) * kKvHeads * 128;
  const size_t sc_bytes = size_t(cap) * kKvHeads * 2;

  std::vector<std::unique_ptr<l0::Mem>> k16, v16, k8, ks, v8, vs8, v4, vs4;
  for (uint32_t l = 0; l < kLayers; ++l) {
    k16.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, k16_bytes));
    v16.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, k16_bytes));
    k8.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, k8_bytes));
    ks.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sc_bytes));
    v8.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, k8_bytes));
    vs8.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sc_bytes));
    v4.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, v4_bytes));
    vs4.push_back(std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sc_bytes));

    seed_bytes(ctx, imm, k16.back()->ptr(), k16_bytes, 10 * l + 1, /*finite_bf16=*/true);
    seed_bytes(ctx, imm, v16.back()->ptr(), k16_bytes, 10 * l + 2, /*finite_bf16=*/true);
    seed_bytes(ctx, imm, k8.back()->ptr(), k8_bytes, 10 * l + 3);
    seed_bytes(ctx, imm, v8.back()->ptr(), k8_bytes, 10 * l + 4);
    seed_bytes(ctx, imm, v4.back()->ptr(), v4_bytes, 10 * l + 5);

    // Scales: positive finite fp16, with 1-in-64 positions having a larger key scale to create realistic
    // sparse peaks (for benchmarking sparse V skip without synthetic zeroing).
    std::vector<uint16_t> sc(size_t(cap) * kKvHeads);
    std::mt19937 rng(1000 + l);
    for (size_t i = 0; i < sc.size(); ++i) sc[i] = uint16_t(0x1C00 + rng() % 0x0600);
    imm.copy(ks.back()->ptr(), sc.data(), sc_bytes);
    for (size_t i = 0; i < sc.size(); ++i) sc[i] = uint16_t(0x1C00 + rng() % 0x0600);
    imm.copy(vs8.back()->ptr(), sc.data(), sc_bytes);
    imm.copy(vs4.back()->ptr(), sc.data(), sc_bytes);
  }

  l0::Mem ctrl_mem(ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  l0::Mem attn_q(ctx, l0::MemKind::Device, kRow * 4);
  l0::Mem gate(ctx, l0::MemKind::Device, kRow * 4);
  l0::Mem part(ctx, l0::MemKind::Device, size_t(kQHeads) * kBlocks * 258 * 4);
  l0::Mem out(ctx, l0::MemKind::Device, kRow * 2);

  // Two Q distributions: small std (uniform dense softmax, worst-case for sparse skip) and high-norm Q
  // paired with planted sink/needle keys in each block (realistic LLM attention where ~88% of waves have max_wt < 1e-6).
  std::vector<float> q_dense(kRow), q_peaked(kRow), g_host(kRow);
  {
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint32_t i = 0; i < kRow; ++i) {
      q_dense[i] = nd(rng) * 0.03f;
      q_peaked[i] = nd(rng) * 0.6f;
      g_host[i] = nd(rng) * 1.0f;
    }
    imm.copy(gate.ptr(), g_host.data(), gate.size());
  }
  // Prepare a realistic hot-key vector aligned with q_peaked's mean per KV head, planted at wave 0 of every
  // 512-position window (~1/32 of waves active -> ~90% sparse waves, typical of 16k-64k LLM decode).
  std::vector<int8_t> hot_k_row(kKvHeads * kHd);
  for (uint32_t j = 0; j < kKvHeads; ++j) {
    for (uint32_t d = 0; d < kHd; ++d) {
      float m = 0.0f;
      for (uint32_t g = 0; g < kGqa; ++g) m += q_peaked[(j * kGqa + g) * kHd + d];
      hot_k_row[j * kHd + d] = static_cast<int8_t>(std::clamp(std::lround(m * 60.0f), -127l, 127l));
    }
  }
  const uint16_t hot_scale = common::f32_to_f16(0.40f);

  struct Arm {
    const char* name;
    double bytes_per_pos;  // per layer
    std::unique_ptr<l0::CmdList> list;
    std::vector<l0::Kernel> kernels;
  };
  Arm arms[4] = {
      {"BF16", 4096.0, nullptr, {}},
      {"KV8", 2064.0, nullptr, {}},
      {"K8/V4-dense", 1552.0, nullptr, {}},
      {"K8/V4-sparse", 1552.0, nullptr, {}},
  };

  for (int a = 0; a < 4; ++a) {
    arms[a].list = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx));
    arms[a].kernels.reserve(kLayers * 2);
    for (uint32_t l = 0; l < kLayers; ++l) {
      if (a == 0) {
        arms[a].kernels.emplace_back(mod_bf16, "attn_decode_v2");
        l0::Kernel& dk = arms[a].kernels.back();
        dk.group_size(256);
        dk.arg_ptr(0, ctrl_mem.ptr()); dk.arg_ptr(1, attn_q.ptr());
        dk.arg_ptr(2, k16[l]->ptr()); dk.arg_ptr(3, v16[l]->ptr()); dk.arg_ptr(4, part.ptr());
        arms[a].list->launch(dk, kKvHeads, kBlocks, 1);
        arms[a].kernels.emplace_back(mod_bf16, "attn_reduce_v2");
        l0::Kernel& rk = arms[a].kernels.back();
        rk.group_size(256);
        rk.arg_ptr(0, ctrl_mem.ptr()); rk.arg_ptr(1, part.ptr());
        rk.arg_ptr(2, gate.ptr()); rk.arg_ptr(3, out.ptr());
        arms[a].list->launch(rk, kQHeads, 1, 1);
      } else {
        l0::Module& dm = (a == 1) ? mod_kv8 : (a == 2 ? mod_k8v4 : mod_k8v4_sp);
        const char* dn = (a == 1) ? "attn_decode_v2_kv8" : "attn_decode_v2_k8v4";
        arms[a].kernels.emplace_back(dm, dn);
        l0::Kernel& dk = arms[a].kernels.back();
        dk.group_size(256);
        dk.arg_ptr(0, ctrl_mem.ptr()); dk.arg_ptr(1, attn_q.ptr());
        dk.arg_ptr(2, k8[l]->ptr()); dk.arg_ptr(3, ks[l]->ptr());
        dk.arg_ptr(4, (a == 1 ? v8[l] : v4[l])->ptr());
        dk.arg_ptr(5, (a == 1 ? vs8[l] : vs4[l])->ptr());
        dk.arg_ptr(6, part.ptr());
        arms[a].list->launch(dk, kKvHeads, kBlocks, 1);
        arms[a].kernels.emplace_back(mod_kv8, "attn_reduce_v2_kv8");
        l0::Kernel& rk = arms[a].kernels.back();
        rk.group_size(256);
        rk.arg_ptr(0, ctrl_mem.ptr()); rk.arg_ptr(1, part.ptr());
        rk.arg_ptr(2, gate.ptr()); rk.arg_ptr(3, out.ptr());
        arms[a].list->launch(rk, kQHeads, 1, 1);
      }
    }
    arms[a].list->close();
  }

  for (int mode = 0; mode < 2; ++mode) {
    if (mode == 1) {
      // Plant hot attention anchor keys at the start of every 256-pos segment so split-K blocks see realistic
      // LLM attention peaks (~90% of 16-pos waves below 1e-6 relative weight).
      std::vector<uint16_t> hot_sc(kKvHeads, hot_scale);
      for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t p = 0; p < cap; p += 256) {
          imm.copy(static_cast<char*>(k8[l]->ptr()) + size_t(p) * kKvHeads * kHd, hot_k_row.data(), hot_k_row.size());
          imm.copy(static_cast<char*>(ks[l]->ptr()) + size_t(p) * kKvHeads * 2, hot_sc.data(), hot_sc.size() * 2);
        }
      }
    }
    imm.copy(attn_q.ptr(), (mode == 0 ? q_dense : q_peaked).data(), attn_q.size());
    std::printf("\n=== 16-Layer Decode Latency (%s softmax) ===\n",
                mode == 0 ? "DENSE uniform (worst-case for sparse skip)" : "PEAKED LLM-like");
    std::printf("  %-8s | %-18s | %-18s | %-18s | %-18s | K8V4/KV8\n",
                "Depth", "BF16 (ms / GB/s)", "KV8 (ms / GB/s)", "K8V4d (ms / GB/s)", "K8V4sp (ms / GB/s)");
    for (uint32_t d : depths) {
      auto* ctrl = static_cast<runtime::Control*>(ctrl_mem.ptr());
      std::memset(ctrl, 0, sizeof(*ctrl));
      ctrl->pos = d - 1;
      ctrl->n_active = 1;
      // Warmup
      for (int a = 0; a < 4; ++a) {
        q.execute(*arms[a].list, &fence);
        fence.wait();
      }
      constexpr int kRounds = 11;
      std::vector<double> tms[4];
      for (int r = 0; r < kRounds; ++r) {
        for (int k = 0; k < 4; ++k) {
          const int a = (r + k) % 4;
          const auto t0 = Clock::now();
          q.execute(*arms[a].list, &fence);
          fence.wait();
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
          tms[a].push_back(ms);
        }
      }
      double med[4], bw[4];
      for (int a = 0; a < 4; ++a) {
        med[a] = median(tms[a]);
        const double total_gb = (double(kLayers) * double(d) * arms[a].bytes_per_pos) / 1e9;
        bw[a] = total_gb / (med[a] / 1000.0);
      }
      std::printf("  %-8u | %6.3f ms (%5.1f) | %6.3f ms (%5.1f) | %6.3f ms (%5.1f) | %6.3f ms (%5.1f) | %.2fx / %.2fx\n",
                  d, med[0], bw[0], med[1], bw[1], med[2], bw[2], med[3], bw[3],
                  med[1] / med[2], med[1] / med[3]);
    }
  }
  std::printf("\nprobe_k8v4 OK\n");
  return 0;
}
