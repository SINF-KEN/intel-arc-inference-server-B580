#include "runtime/prefill/bf16_mtp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <print>
#include <stdexcept>
#include <string>

#include "common/bf16.h"
#include "kernels/prefill/pf_kernels.h"
#include "loader/mtp_layout.h"
#include "loader/small_layout.h"
#include "model/qwen35.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/step.h"

namespace runtime::prefill {

namespace {

constexpr size_t kMtpTensorCount = 15;

void bake_one_plus_w(const loader::SafetensorsSet& set, const std::string& name, uint32_t count, float* dst) {
  const auto it = set.tensors().find(name);
  if (it == set.tensors().end()) throw std::runtime_error("Bf16Mtp: missing tensor " + name);
  const auto& t = it->second;
  if (t.dtype != "BF16" || t.shape.size() != 1 || t.shape[0] != count || set.bytes(t) != size_t(count) * 2)
    throw std::runtime_error("Bf16Mtp: unexpected shape/dtype for " + name);
  std::vector<uint16_t> raw(count);
  set.read_bytes(t, 0, size_t(count) * 2, raw.data());
  for (uint32_t i = 0; i < count; ++i) dst[i] = 1.0f + common::bf16_to_f32(raw[i]);
}

void pack_mtp_weight(const loader::SafetensorsSet& set, CpuPool& pool, const std::string& name,
                     uint32_t N, uint32_t K, std::vector<uint16_t>& scratch, std::vector<uint8_t>& out) {
  const auto it = set.tensors().find(name);
  if (it == set.tensors().end()) throw std::runtime_error("Bf16Mtp: missing tensor " + name);
  const auto& t = it->second;
  if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[0] != N || t.shape[1] != K ||
      set.bytes(t) != size_t(N) * K * 2)
    throw std::runtime_error("Bf16Mtp: unexpected shape/dtype for " + name);
  scratch.resize(size_t(N) * K);
  set.read_into(t, scratch.data(), 4);
  pack_bf16_3bit(pool, scratch.data(), N, K, out);
}

}  // namespace

bool Bf16Mtp::available(const loader::SafetensorsSet& set) {
  size_t n = 0;
  for (const auto& [name, info] : set.tensors()) {
    (void)info;
    if (name.starts_with("mtp.")) ++n;
  }
  return n == kMtpTensorCount;
}

Bf16Mtp::Bf16Mtp(l0::Context& ctx, const loader::SafetensorsSet& set, const model::ModelDesc& d,
                 uint32_t max_len, CpuPool& pool)
    : set_(set),
      desc_(d),
      max_len_(max_len),
      kv_row_bytes_(size_t(d.fa_kv_heads) * model::Qwen35::kFaHeadDim * 2),
      norms_(ctx, l0::MemKind::Device, loader::mtp_norms_bytes(d)),
      fa_norms_(ctx, l0::MemKind::Device, loader::kFaBlockBytes),
      kv_k_(ctx, l0::MemKind::Device, size_t(max_len) * kv_row_bytes_),
      kv_v_(ctx, l0::MemKind::Device, size_t(max_len) * kv_row_bytes_),
      hctl_(ctx, l0::MemKind::Host, sizeof(Control)),
      prev_hid_(ctx, l0::MemKind::Device, size_t(d.hidden) * 2),
      dh_(ctx, l0::MemKind::Device, size_t(d.hidden) * 2) {
  const uint32_t H = d.hidden, I = d.mtp_intermediate, KV = d.fa_kv_n(), Q = d.fa_q_proj_n(), V = d.fa_value_dim();
  const std::string L = "mtp.layers.0.";

  // Upload 5 RMSNorms + q_norm / k_norm.
  std::vector<uint8_t> norms_host(loader::mtp_norms_bytes(d), 0);
  const std::pair<const char*, loader::MtpNorm> nrm[] = {
      {"mtp.pre_fc_norm_embedding.weight", loader::kMtpNormPreE},
      {"mtp.pre_fc_norm_hidden.weight", loader::kMtpNormPreH},
      {"mtp.layers.0.input_layernorm.weight", loader::kMtpNormInput},
      {"mtp.layers.0.post_attention_layernorm.weight", loader::kMtpNormPost},
      {"mtp.norm.weight", loader::kMtpNormFinal}};
  for (const auto& [name, idx] : nrm)
    bake_one_plus_w(set, name, H, reinterpret_cast<float*>(norms_host.data() + loader::mtp_norm_off(d, idx)));

  std::vector<uint8_t> fa_host(loader::kFaBlockBytes, 0);
  bake_one_plus_w(set, L + "self_attn.q_norm.weight", model::Qwen35::kFaHeadDim,
                  reinterpret_cast<float*>(fa_host.data() + loader::kFaOffQNorm));
  bake_one_plus_w(set, L + "self_attn.k_norm.weight", model::Qwen35::kFaHeadDim,
                  reinterpret_cast<float*>(fa_host.data() + loader::kFaOffKNorm));

  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(norms_.ptr(), norms_host.data(), norms_host.size());
  imm.copy(fa_norms_.ptr(), fa_host.data(), fa_host.size());
  reset(imm);

  // Pack the 8 BF16 MTP projections losslessly in RAM (~595 MB total).
  std::vector<uint16_t> raw_tmp;
  auto load_w = [&](PackedWeight& dst, const std::string& name, uint32_t N, uint32_t K) {
    dst.N = N;
    dst.K = K;
    pack_mtp_weight(set, pool, name, N, K, raw_tmp, dst.blob);
  };
  load_w(fc_, "mtp.fc.weight", H, 2 * H);
  load_w(q_proj_, L + "self_attn.q_proj.weight", Q, H);
  load_w(k_proj_, L + "self_attn.k_proj.weight", KV, H);
  load_w(v_proj_, L + "self_attn.v_proj.weight", KV, H);
  load_w(o_proj_, L + "self_attn.o_proj.weight", H, V);
  load_w(gate_proj_, L + "mlp.gate_proj.weight", I, H);
  load_w(up_proj_, L + "mlp.up_proj.weight", I, H);
  load_w(down_proj_, L + "mlp.down_proj.weight", H, I);

  const size_t total_comp = fc_.blob.size() + q_proj_.blob.size() + k_proj_.blob.size() + v_proj_.blob.size() +
                            o_proj_.blob.size() + gate_proj_.blob.size() + up_proj_.blob.size() + down_proj_.blob.size();
  set.drop_page_cache();
  std::print(stderr, "BF16 MTP head (packed3 lossless): {:.3f} GB in RAM, {:.3f} GB KV in VRAM\n",
             total_comp / 1e9, (kv_k_.size() + kv_v_.size()) / 1e9);
}

void Bf16Mtp::reset(l0::CmdList& imm) {
  std::memset(hctl_.ptr(), 0, sizeof(Control));
  imm.fill(prev_hid_.ptr(), 0, prev_hid_.size());
  imm.fill(dh_.ptr(), 0, dh_.size());
}

void Bf16Mtp::set_prev_hid(Context& cx, const uint16_t* hid_row_dev) {
  cx.copy(prev_hid_.ptr(), hid_row_dev, prev_hid_.size());
}

void Bf16Mtp::run_linear(Context& cx, KernelCache& kc, Bf16Stream& stream, const PackedWeight& w,
                         const uint16_t* x_dev, uint32_t rows, float* out_dev, uint32_t pitch, uint32_t col_off) {
  if (rows <= 16 && stream.cpu_pool() && stream.host_x() && stream.host_out() && cpu_has_avx512_bf16()) {
    cx.copy(stream.host_x()->ptr(), x_dev, size_t(rows) * w.K * 2);
    cx.wait();
    auto* hout = stream.host_out()->as<float>();
    gemm_packed3_cpu(*stream.cpu_pool(), w.blob.data(), stream.host_x()->as<uint16_t>(), rows,
                     hout + col_off, pitch);
    if (rows == 1 || pitch == w.N)
      cx.copy(out_dev + col_off, hout + col_off, size_t(rows) * w.N * 4);
    else
      cx.copy_2d(out_dev + col_off, size_t(pitch) * 4, hout + col_off, size_t(pitch) * 4, size_t(w.N) * 4, rows);
    return;
  }
  // GPU path (for prefill fill_kv when rows > 8, or non-AVX-512 hosts): unpack blob into dev_raw and run DPAS GEMM.
  l0::Mem* comp = stream.dev_comp0();
  if (!comp) throw std::logic_error("Bf16Mtp: GPU path requires overlap stream buffers");
  if (w.blob.size() <= comp->size()) {
    cx.copy(comp->ptr(), w.blob.data(), w.blob.size());
    cx.launch(kc("pf_unpack_bf16_3bit", "pf_unpack_bf16_3bit"), (w.N + 3u) / 4u, 1, 1,
              {PtrArg(comp->ptr()), PtrArg(stream.dev_raw().ptr()), arg_val(w.N), arg_val(w.K)});
  } else {
    // Incompressible weight exceeds the compressed staging slot: unpack on host into dev_raw directly.
    const size_t raw_bytes = size_t(w.N) * w.K * 2;
    if (raw_bytes > stream.dev_raw().size())
      throw std::runtime_error("Bf16Mtp: raw weight exceeds dev_raw scratch");
    std::vector<uint16_t> raw(size_t(w.N) * w.K);
    unpack_bf16_3bit_cpu(w.blob.data(), raw.data());
    cx.copy(stream.dev_raw().ptr(), raw.data(), raw_bytes);
    cx.wait();
  }
  gemm_bf16_rows(cx, kc, rows, w.K, w.N, x_dev, stream.dev_raw().as<uint16_t>(), out_dev + col_off, pitch);
}

void Bf16Mtp::run_front_norm(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m,
                             std::span<const uint32_t> ids, const uint16_t* hid_dev, uint32_t rows) {
  const uint32_t H = desc_.hidden, G = PrefillScratch::kNormGroups;
  const auto& emb = set_.tensors().at("model.language_model.embed_tokens.weight");
  const size_t stride = size_t(H) * 2;
  for (uint32_t i = 0; i < rows; ++i) {
    const uint32_t id = ids[i];
    if (id >= model::Qwen35::kVocab) throw std::out_of_range("Bf16Mtp: token outside embedding table");
    std::memcpy(m.embed.as<uint8_t>() + size_t(i) * stride, set_.data(emb) + size_t(id) * stride, stride);
  }
  cx.copy(s.resid.ptr(), m.embed.ptr(), size_t(rows) * stride);
  const std::string rn0 = kernels::pf_res_norm_variant(H, 0u, G);
  // 1. pre_fc_norm_embedding(embed) -> s.x[r][0..H)
  cx.launch(kc(rn0, "pf_res_norm"), 1, rows, 1,
            {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()),
             PtrArg(norms_.as<uint8_t>() + loader::mtp_norm_off(desc_, loader::kMtpNormPreE)),
             PtrArg(s.mixer_out.ptr()), arg_val(rows)});
  if (rows == 1)
    cx.copy(s.x.ptr(), s.mixer_out.ptr(), stride);
  else
    cx.copy_2d(s.x.ptr(), 2 * stride, s.mixer_out.ptr(), stride, stride, rows);
  // 2. pre_fc_norm_hidden(hid) -> s.x[r][H..2H)
  cx.launch(kc(rn0, "pf_res_norm"), 1, rows, 1,
            {PtrArg(s.partials.ptr()), PtrArg(hid_dev),
             PtrArg(norms_.as<uint8_t>() + loader::mtp_norm_off(desc_, loader::kMtpNormPreH)),
             PtrArg(s.mixer_out.ptr()), arg_val(rows)});
  if (rows == 1)
    cx.copy(s.x.as<uint8_t>() + stride, s.mixer_out.ptr(), stride);
  else
    cx.copy_2d(s.x.as<uint8_t>() + stride, 2 * stride, s.mixer_out.ptr(), stride, stride, rows);
}

void Bf16Mtp::fill_kv(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m,
                      Bf16Stream& stream, std::span<const uint32_t> ids, uint32_t pos, const uint16_t* hid_dev) {
  const uint32_t C = uint32_t(ids.size());
  const uint32_t rows = mtp_kv_rows(pos, C);
  const uint32_t H = desc_.hidden, G = PrefillScratch::kNormGroups;
  if (rows > 0) {
    const uint32_t r0 = C - rows;
    run_front_norm(cx, kc, s, m, ids.subspan(r0, rows), hid_dev + size_t(r0) * H, rows);
    run_linear(cx, kc, stream, fc_, s.x.as<uint16_t>(), rows, s.partials.as<float>(), H, 0);
    cx.launch(kc(kernels::pf_res_norm_zero_variant(H, G), "pf_res_norm"), 1, rows, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()),
               PtrArg(norms_.as<uint8_t>() + loader::mtp_norm_off(desc_, loader::kMtpNormInput)),
               PtrArg(s.x.ptr()), arg_val(rows)});
    const uint32_t qkv_n = desc_.fa_qkv_n();
    const uint32_t q_n = desc_.fa_q_proj_n();
    const uint32_t kv_n = desc_.fa_kv_n();
    if (rows <= 16 && stream.cpu_pool() && stream.host_x() && stream.host_out() && cpu_has_avx512_bf16()) {
      cx.copy(stream.host_x()->ptr(), s.x.ptr(), size_t(rows) * H * 2);
      cx.wait();
      auto* hout = stream.host_out()->as<float>();
      const Packed3Slice kv_slices[2] = {{k_proj_.blob.data(), q_n}, {v_proj_.blob.data(), q_n + kv_n}};
      gemm_packed3_batch_cpu(*stream.cpu_pool(), kv_slices, 2, stream.host_x()->as<uint16_t>(), rows, hout, qkv_n);
      if (rows == 1)
        cx.copy(s.partials.as<float>() + q_n, hout + q_n, size_t(2 * kv_n) * 4);
      else
        cx.copy_2d(s.partials.as<float>() + q_n, size_t(qkv_n) * 4, hout + q_n, size_t(qkv_n) * 4,
                   size_t(2 * kv_n) * 4, rows);
    } else {
      run_linear(cx, kc, stream, k_proj_, s.x.as<uint16_t>(), rows, s.partials.as<float>(), qkv_n, q_n);
      run_linear(cx, kc, stream, v_proj_, s.x.as<uint16_t>(), rows, s.partials.as<float>(), qkv_n, q_n + kv_n);
    }
    auto* hc = hctl_.as<Control>();
    hc->pos = pos == 0 ? 0u : pos - 1u;
    hc->n_active = rows;
    attn_prep_chunk(cx, kc, s, rows, hctl_.ptr(), s.partials.as<float>(), fa_norms_.as<float>(),
                    m.rope.as<float>(), kv_k_.as<uint16_t>(), kv_v_.as<uint16_t>(), nullptr, /*kv_only=*/true);
  }
  set_prev_hid(cx, hid_dev + size_t(C) * H);
  cx.wait();
}

void Bf16Mtp::draft(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m,
                    Bf16Stream& stream, uint32_t pending_id, uint32_t pos, uint32_t k,
                    std::vector<uint32_t>& out_ids) {
  out_ids.clear();
  if (k == 0 || pos == 0) return;
  const uint32_t H = desc_.hidden, G = PrefillScratch::kNormGroups;
  const uint32_t qkv_n = desc_.fa_qkv_n(), q_n = desc_.fa_q_proj_n(), kv_n = desc_.fa_kv_n();
  const uint32_t I = desc_.mtp_intermediate;
  const std::string rn1 = kernels::pf_res_norm_variant(H, 1u, G);

  cx.copy(dh_.ptr(), prev_hid_.ptr(), prev_hid_.size());
  uint32_t cur_id = pending_id;
  const uint32_t mtp_base = pos - 1;
  auto* hc = hctl_.as<Control>();

  for (uint32_t step = 0; step < k; ++step) {
    const uint32_t p = mtp_base + step;
    if (p + 1 >= max_len_) break;
    run_front_norm(cx, kc, s, m, {&cur_id, 1}, dh_.as<uint16_t>(), 1);
    run_linear(cx, kc, stream, fc_, s.x.as<uint16_t>(), 1, s.partials.as<float>(), H, 0);
    cx.launch(kc(kernels::pf_res_norm_zero_variant(H, G), "pf_res_norm"), 1, 1, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()),
               PtrArg(norms_.as<uint8_t>() + loader::mtp_norm_off(desc_, loader::kMtpNormInput)),
               PtrArg(s.x.ptr()), arg_val(1u)});

    // Attention: q_proj, k_proj, v_proj -> attn_prep -> attn_chunk -> attn_gate -> o_proj
    if (stream.cpu_pool() && stream.host_x() && stream.host_out() && cpu_has_avx512_bf16()) {
      cx.copy(stream.host_x()->ptr(), s.x.ptr(), size_t(H) * 2);
      cx.wait();
      const auto* hx = stream.host_x()->as<uint16_t>();
      auto* hout = stream.host_out()->as<float>();
      const Packed3Slice qkv_slices[3] = {
          {q_proj_.blob.data(), 0}, {k_proj_.blob.data(), q_n}, {v_proj_.blob.data(), q_n + kv_n}};
      gemm_packed3_batch_cpu(*stream.cpu_pool(), qkv_slices, 3, hx, 1, hout, qkv_n);
      cx.copy(s.partials.ptr(), hout, size_t(qkv_n) * 4);
    } else {
      run_linear(cx, kc, stream, q_proj_, s.x.as<uint16_t>(), 1, s.partials.as<float>(), qkv_n, 0);
      run_linear(cx, kc, stream, k_proj_, s.x.as<uint16_t>(), 1, s.partials.as<float>(), qkv_n, q_n);
      run_linear(cx, kc, stream, v_proj_, s.x.as<uint16_t>(), 1, s.partials.as<float>(), qkv_n, q_n + kv_n);
    }

    hc->pos = p;
    hc->n_active = 1;
    attn_prep_chunk(cx, kc, s, 1, hctl_.ptr(), s.partials.as<float>(), fa_norms_.as<float>(),
                    m.rope.as<float>(), kv_k_.as<uint16_t>(), kv_v_.as<uint16_t>(), nullptr, false);
    attn_chunk(cx, kc, s, p, 1, s.pf_q.as<uint16_t>(), kv_k_.as<uint16_t>(), kv_v_.as<uint16_t>(),
               PrefillBackend::L0, nullptr);
    attn_gate_chunk(cx, kc, s, 1, attn_rows(1, PrefillBackend::L0), s.partials.as<float>(),
                    s.mixer_out.as<uint16_t>(), nullptr, nullptr, nullptr);

    run_linear(cx, kc, stream, o_proj_, s.mixer_out.as<uint16_t>(), 1, s.partials.as<float>(), H, 0);

    // MLP: post_norm -> gate_proj, up_proj -> pf_silu_mul_separate -> down_proj -> mtp.norm -> dh_
    cx.launch(kc(rn1, "pf_res_norm"), 1, 1, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()),
               PtrArg(norms_.as<uint8_t>() + loader::mtp_norm_off(desc_, loader::kMtpNormPost)),
               PtrArg(s.mixer_out.ptr()), arg_val(1u)});

    if (stream.cpu_pool() && stream.host_x() && stream.host_out() && cpu_has_avx512_bf16()) {
      cx.copy(stream.host_x()->ptr(), s.mixer_out.ptr(), size_t(H) * 2);
      cx.wait();
      auto* hx = stream.host_x()->as<uint16_t>();
      auto* hout = stream.host_out()->as<float>();
      const Packed3Slice mlp_slices[2] = {{gate_proj_.blob.data(), 0}, {up_proj_.blob.data(), I}};
      gemm_packed3_batch_cpu(*stream.cpu_pool(), mlp_slices, 2, hx, 1, hout, 2 * I);
      // Fuse SiLU(gate) * up -> bf16 directly on CPU and run down_proj immediately, skipping
      // two PCIe copies, one GPU kernel launch, and one GPU sync on every MTP draft step!
      for (uint32_t i = 0; i < I; ++i) {
        const float g = hout[i];
        const float v = (g / (1.0f + std::exp(-g))) * hout[I + i];
        hx[i] = common::f32_to_bf16(v);
      }
      gemm_packed3_cpu(*stream.cpu_pool(), down_proj_.blob.data(), hx, 1, hout, H);
      cx.copy(s.partials.ptr(), hout, size_t(H) * 4);
    } else {
      run_linear(cx, kc, stream, gate_proj_, s.mixer_out.as<uint16_t>(), 1, s.partials.as<float>(), 2 * I, 0);
      run_linear(cx, kc, stream, up_proj_, s.mixer_out.as<uint16_t>(), 1, s.partials.as<float>(), 2 * I, I);
      cx.launch(kc("pf_silu_mul_separate", "pf_silu_mul"), (I + 4095) / 4096, 1, 1,
                {PtrArg(s.partials.ptr()), PtrArg(s.x.ptr()), arg_val(1u)});
      run_linear(cx, kc, stream, down_proj_, s.x.as<uint16_t>(), 1, s.partials.as<float>(), H, 0);
    }

    cx.launch(kc(rn1, "pf_res_norm"), 1, 1, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()),
               PtrArg(norms_.as<uint8_t>() + loader::mtp_norm_off(desc_, loader::kMtpNormFinal)),
               PtrArg(dh_.ptr()), arg_val(1u)});

    // Project dh_ through lm_head on GPU and take greedy argmax.
    hc->pos = p;
    hc->n_active = 1;
    step_head(cx, kc, s, m, hctl_.ptr(), 0, dh_.ptr(), stream.lm_head_packed());
    cx.wait();
    cur_id = hc->cur_token[0];
    out_ids.push_back(cur_id);
  }
}

void Bf16Mtp::save_state(l0::CmdList& imm, void* dst) {
  imm.copy(dst, prev_hid_.ptr(), prev_hid_.size());
}

void Bf16Mtp::load_state(l0::CmdList& imm, const void* src) {
  imm.copy(prev_hid_.ptr(), src, prev_hid_.size());
}

void Bf16Mtp::save_kv(Context& cx, uint32_t begin, uint32_t end, void* dst) {
  const uint32_t mb = begin == 0 ? 0u : begin - 1u;
  const uint32_t me = end == 0 ? 0u : end - 1u;
  const size_t stride = size_t(end - begin) * kv_row_bytes_;
  const size_t bytes = size_t(me - mb) * kv_row_bytes_;
  auto* out = static_cast<uint8_t*>(dst);
  if (bytes > 0) {
    cx.copy(out, kv_k_.as<uint8_t>() + size_t(mb) * kv_row_bytes_, bytes);
    cx.copy(out + stride, kv_v_.as<uint8_t>() + size_t(mb) * kv_row_bytes_, bytes);
  }
}

void Bf16Mtp::load_kv(Context& cx, uint32_t begin, uint32_t end, const void* src) {
  const uint32_t mb = begin == 0 ? 0u : begin - 1u;
  const uint32_t me = end == 0 ? 0u : end - 1u;
  const size_t stride = size_t(end - begin) * kv_row_bytes_;
  const size_t bytes = size_t(me - mb) * kv_row_bytes_;
  const auto* in = static_cast<const uint8_t*>(src);
  if (bytes > 0) {
    cx.copy(kv_k_.as<uint8_t>() + size_t(mb) * kv_row_bytes_, in, bytes);
    cx.copy(kv_v_.as<uint8_t>() + size_t(mb) * kv_row_bytes_, in + stride, bytes);
  }
}

}  // namespace runtime::prefill
