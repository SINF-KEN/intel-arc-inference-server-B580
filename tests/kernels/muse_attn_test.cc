// Muse Glimmer 1.5's decode attention (muse/muse_attn.cl at 32 / 2 heads) against a double softmax on the host: a
// sliding layer at positions where the 2048-key window (the query included) wraps the 8192-row ring and where it has not
// filled yet, and a global layer over every key. Bound: one bf16 ulp of each output, at least 2^-8's (the card's sums
// are fp32 in its own order, the host's double: an output that cancels to ~1e-6 differs by more than its own ulp).
// Then a global layer's rows in lists of 2, 4, 8 and 16 against the one-row binary, bit for bit.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/fq4.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

namespace {

constexpr uint32_t QH = 32, KVH = 2, HD = 128, RING = 8192, WINDOW = 2048;

struct Case {
  bool sliding;
  uint32_t pos;
};

// Pack bf16 K and V rows into the global layer's 320 B/pos 4-bit layout (and overwrite kc/vc with the exact 4-bit
// round-tripped bf16 values for the fp64 softmax reference).
struct PackedKv {
  std::vector<uint32_t> k;
  std::vector<uint32_t> v;
  std::vector<uint32_t> so;
};
PackedKv pack_global_kv(uint32_t rows, std::vector<uint16_t>& kc, std::vector<uint16_t>& vc) {
  PackedKv p;
  p.k.assign(size_t(rows) * KVH * 16, 0);
  p.v.assign(size_t(rows) * KVH * 16, 0);
  p.so.assign(size_t(rows) * KVH * 8, 0);
  auto quant_grp = [](const float* x, uint32_t* q, uint32_t& so_out, float* dq) {
    float lo = x[0], hi = x[0];
    for (uint32_t i = 1; i < 32; ++i) {
      lo = std::min(lo, x[i]);
      hi = std::max(hi, x[i]);
    }
    float span = hi - lo;
    if (!(span > 0.0f)) span = std::fabs(hi);
    const uint16_t s16 = common::f32_to_f16_rne(std::max(span * float(1.0 / 15.0), 0x1p-24f));
    const float s = common::f16_to_f32(s16);
    const uint16_t o16 = common::f32_to_f16_rne(lo / s);
    const float o = common::f16_to_f32(o16);
    so_out = uint32_t(s16) | (uint32_t(o16) << 16);
    for (uint32_t i = 0; i < 32; ++i) {
      const uint32_t c = uint32_t(std::clamp(std::nearbyint(x[i] / s - o), 0.0f, 15.0f));
      q[i] = c;
      dq[i] = common::bf16_to_f32(common::f32_to_bf16((float(c) + o) * s));
    }
  };
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t j = 0; j < KVH; ++j) {
      uint16_t* kr = kc.data() + (size_t(r) * KVH + j) * HD;
      uint16_t* vr = vc.data() + (size_t(r) * KVH + j) * HD;
      uint32_t* pk = p.k.data() + (size_t(r) * KVH + j) * 16;
      uint32_t* pv = p.v.data() + (size_t(r) * KVH + j) * 16;
      uint32_t* ps = p.so.data() + (size_t(r) * KVH + j) * 8;
      // K: 4 groups, each dims 16*g..+15 and 64+16*g..+15
      uint32_t kq[HD];
      for (uint32_t g = 0; g < 4; ++g) {
        float x[32], dq[32];
        uint32_t q[32];
        for (uint32_t i = 0; i < 16; ++i) {
          x[i] = common::bf16_to_f32(kr[16 * g + i]);
          x[16 + i] = common::bf16_to_f32(kr[64 + 16 * g + i]);
        }
        quant_grp(x, q, ps[g], dq);
        for (uint32_t i = 0; i < 16; ++i) {
          kq[16 * g + i] = q[i];
          kq[64 + 16 * g + i] = q[16 + i];
          kr[16 * g + i] = common::f32_to_bf16(dq[i]);
          kr[64 + 16 * g + i] = common::f32_to_bf16(dq[16 + i]);
        }
      }
      for (uint32_t u = 0; u < 16; ++u) {
        uint32_t w = 0;
        for (uint32_t i = 0; i < 8; ++i) w |= kq[8 * u + i] << (4 * i);
        pk[u] = w;
      }
      // V: 4 groups of 32 consecutive dims, packed linearly 8 nibbles per uint
      uint32_t vq[HD];
      for (uint32_t g = 0; g < 4; ++g) {
        float x[32], dq[32];
        uint32_t q[32];
        for (uint32_t i = 0; i < 32; ++i) x[i] = common::bf16_to_f32(vr[32 * g + i]);
        quant_grp(x, q, ps[4 + g], dq);
        for (uint32_t i = 0; i < 32; ++i) {
          vq[32 * g + i] = q[i];
          vr[32 * g + i] = common::f32_to_bf16(dq[i]);
        }
      }
      for (uint32_t u = 0; u < 16; ++u) {
        uint32_t w = 0;
        for (uint32_t i = 0; i < 8; ++i) w |= vq[8 * u + i] << (4 * i);
        pv[u] = w;
      }
    }
  }
  return p;
}

}  // namespace

int main() {
  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence fence(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::mt19937 rng(15);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  size_t bad = 0;
  for (const Case c : {Case{true, 9000}, Case{true, 700}, Case{false, 3000}}) {
    const uint32_t tgt = c.sliding ? 34 : 128;
    const std::string sfx = c.sliding ? "T34_Q32KV2_W2048_R8192" : "T128_Q32KV2_F";
    const uint32_t rows = c.sliding ? RING : c.pos + 1, lo = c.sliding && c.pos + 1 > WINDOW ? c.pos + 1 - WINDOW : 0;
    // q: bf16 (head norm x 3.87 makes them O(4)); K, V: bf16 of unit scale
    std::vector<uint16_t> qv(QH * HD);
    for (auto& x : qv) x = common::f32_to_bf16(4.0f * nd(rng));
    std::vector<uint16_t> kc(size_t(rows) * KVH * HD), vc(kc.size());
    for (auto& x : kc) x = common::f32_to_bf16(nd(rng));
    for (auto& x : vc) x = common::f32_to_bf16(nd(rng));
    if (!c.sliding) {
      // Force row 0 to all-zeros to exercise the 2^-24 f16 subnormal scale floor.
      std::fill(kc.begin(), kc.begin() + KVH * HD, uint16_t(0));
      std::fill(vc.begin(), vc.begin() + KVH * HD, uint16_t(0));
    }
    PackedKv pk;
    if (!c.sliding) pk = pack_global_kv(rows, kc, vc);
    auto row_of = [&](uint32_t p) { return c.sliding ? p & (RING - 1) : p; };

    std::vector<uint32_t> ctrl(32, 0);
    ctrl[0] = c.pos;
    ctrl[1] = 1;
    l0::Mem d_ctrl(ctx, l0::MemKind::Device, ctrl.size() * 4), d_q(ctx, l0::MemKind::Device, qv.size() * 2),
        d_k(ctx, l0::MemKind::Device, c.sliding ? kc.size() * 2 : pk.k.size() * 4),
        d_v(ctx, l0::MemKind::Device, c.sliding ? vc.size() * 2 : pk.v.size() * 4),
        d_so(ctx, l0::MemKind::Device, c.sliding ? 4 : pk.so.size() * 4),
        d_acc(ctx, l0::MemKind::Device, size_t(QH) * tgt * HD * 4),
        d_ms(ctx, l0::MemKind::Device, size_t(QH) * tgt * 8), d_out(ctx, l0::MemKind::Device, QH * HD * 2);
    imm.copy(d_ctrl.ptr(), ctrl.data(), ctrl.size() * 4);
    imm.copy(d_q.ptr(), qv.data(), qv.size() * 2);
    if (c.sliding) {
      imm.copy(d_k.ptr(), kc.data(), kc.size() * 2);
      imm.copy(d_v.ptr(), vc.data(), vc.size() * 2);
    } else {
      imm.copy(d_k.ptr(), pk.k.data(), pk.k.size() * 4);
      imm.copy(d_v.ptr(), pk.v.data(), pk.v.size() * 4);
      imm.copy(d_so.ptr(), pk.so.data(), pk.so.size() * 4);
    }
    l0::Module mod(ctx, kernels::path("muse_attn_M1_" + sfx));
    l0::Kernel dec = mod.kernel("muse_attn_decode"), red = mod.kernel("muse_attn_reduce");
    dec.group_size(32);
    red.group_size(HD);
    dec.arg_ptr(0, d_ctrl.ptr());
    dec.arg_ptr(1, d_q.ptr());
    dec.arg_ptr(2, d_k.ptr());
    dec.arg_ptr(3, d_v.ptr());
    if (c.sliding) {
      dec.arg_ptr(4, d_acc.ptr());
      dec.arg_ptr(5, d_ms.ptr());
    } else {
      dec.arg_ptr(4, d_so.ptr());
      dec.arg_ptr(5, d_acc.ptr());
      dec.arg_ptr(6, d_ms.ptr());
    }
    red.arg_ptr(0, d_ctrl.ptr());
    red.arg_ptr(1, d_acc.ptr());
    red.arg_ptr(2, d_ms.ptr());
    red.arg_ptr(3, d_out.ptr());
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(dec, KVH, tgt);
    list.launch(red, QH, 1);
    list.close();
    q.execute(list, &fence);
    fence.wait();
    std::vector<uint16_t> got(QH * HD);
    imm.copy(got.data(), d_out.ptr(), got.size() * 2);

    size_t n_bad = 0;
    for (uint32_t h = 0; h < QH; ++h) {
      const uint32_t j = h / (QH / KVH);
      std::vector<double> s;
      double mx = -1e300;
      for (uint32_t p = lo; p <= c.pos; ++p) {
        double a = 0;
        for (uint32_t d = 0; d < HD; ++d)
          a += double(common::bf16_to_f32(qv[h * HD + d])) *
               common::bf16_to_f32(kc[(size_t(row_of(p)) * KVH + j) * HD + d]);
        s.push_back(a / std::sqrt(128.0));
        mx = std::max(mx, s.back());
      }
      double z = 0;
      for (auto& x : s) z += (x = std::exp(x - mx));
      for (uint32_t d = 0; d < HD; ++d) {
        double o = 0;
        for (uint32_t p = lo; p <= c.pos; ++p)
          o += s[p - lo] * common::bf16_to_f32(vc[(size_t(row_of(p)) * KVH + j) * HD + d]);
        o /= z;
        const float g = common::bf16_to_f32(got[h * HD + d]);
        const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(o), 0x1p-8)) - 7);
        if (std::fabs(g - o) > ulp && n_bad++ < 5)
          std::fprintf(stderr, "pos %u head %u dim %u: card %.6g, host %.6g\n", c.pos, h, d, g, o);
      }
    }
    std::printf("%s pos %u (keys %u..%u): %zu of %u outside one bf16 ulp\n", c.sliding ? "sliding" : "global", c.pos,
                lo, c.pos, n_bad, QH * HD);
    bad += n_bad;

    // Also test fused muse_attn_reduce_gate + muse_quant_row against host gate + act_int8 on `got` (exact bf16 o).
    {
      std::vector<uint16_t> gv(QH * HD), want_q(QH * HD);
      for (auto& x : gv) x = common::f32_to_bf16(2.0f * nd(rng));
      std::vector<uint16_t> y_bf16(QH * HD);
      for (uint32_t i = 0; i < QH * HD; ++i) {
        const float gf = common::bf16_to_f32(gv[i]);
        const float sig = common::bf16_to_f32(common::f32_to_bf16(1.0f / (1.0f + std::exp(-gf))));
        y_bf16[i] = common::f32_to_bf16(sig * common::bf16_to_f32(got[i]));
      }
      std::vector<int8_t> codes(QH * HD);
      const uint16_t sq = common::act_int8(y_bf16.data(), QH * HD, codes.data());
      for (uint32_t i = 0; i < QH * HD; ++i) want_q[i] = common::act_int8_value(y_bf16[i], codes[i], sq);

      l0::Mem d_g(ctx, l0::MemKind::Device, gv.size() * 2), d_am(ctx, l0::MemKind::Device, QH * 4),
          d_xq(ctx, l0::MemKind::Device, QH * HD * 2);
      imm.copy(d_g.ptr(), gv.data(), gv.size() * 2);
      l0::Module pmod(ctx, kernels::path("muse_prep_M1_W2048_R8192"));
      l0::Kernel rg = mod.kernel("muse_attn_reduce_gate"), qr = pmod.kernel("muse_quant_row");
      rg.group_size(HD);
      rg.arg_ptr(0, d_ctrl.ptr());
      rg.arg_ptr(1, d_acc.ptr());
      rg.arg_ptr(2, d_ms.ptr());
      rg.arg_ptr(3, d_g.ptr());
      rg.arg_ptr(4, d_out.ptr());
      rg.arg_ptr(5, d_am.ptr());
      qr.group_size(256);
      qr.arg_ptr(0, d_out.ptr());
      qr.arg_ptr(1, d_am.ptr());
      qr.arg(2, QH);
      qr.arg(3, QH * HD);
      qr.arg_ptr(4, d_xq.ptr());
      l0::CmdList gl = l0::CmdList::regular(ctx);
      gl.launch(rg, QH, 1);
      gl.launch(qr, QH * HD / 256, 1);
      gl.close();
      q.execute(gl, &fence);
      fence.wait();
      std::vector<uint16_t> got_q(QH * HD);
      imm.copy(got_q.data(), d_xq.ptr(), got_q.size() * 2);
      float amax = 0;
      for (uint16_t w : want_q) amax = std::max(amax, std::fabs(common::bf16_to_f32(w)));
      const float step = amax / 127.0f * 1.01f;
      size_t gdiff = 0, gfar = 0;
      for (uint32_t i = 0; i < QH * HD; ++i) {
        const float d = std::fabs(common::bf16_to_f32(got_q[i]) - common::bf16_to_f32(want_q[i]));
        gdiff += d != 0;
        gfar += d > step;
      }
      std::printf("  reduce_gate+quant %s pos %u: %zu one step apart, %zu further\n", c.sliding ? "sliding" : "global",
                  c.pos, gdiff, gfar);
      if (gfar || gdiff > (QH * HD) / 100) ++bad;

      // Also verify the runtime's fused sliding (muse_attn_reduce_gate_q) and global (muse_attn_reduce_gate_h2 +
      // muse_quant_row) paths match exact sigmoid_f within the same bound.
      l0::Mem d_xq2(ctx, l0::MemKind::Device, QH * HD * 2), d_am2(ctx, l0::MemKind::Device, 2 * QH * 4);
      l0::CmdList gl2 = l0::CmdList::regular(ctx);
      if (c.sliding) {
        l0::Kernel rgq = mod.kernel("muse_attn_reduce_gate_q");
        rgq.group_size(QH * 32u);
        rgq.arg_ptr(0, d_ctrl.ptr());
        rgq.arg_ptr(1, d_acc.ptr());
        rgq.arg_ptr(2, d_ms.ptr());
        rgq.arg_ptr(3, d_g.ptr());
        rgq.arg_ptr(4, d_xq2.ptr());
        gl2.launch(rgq, 1, 1);
      } else {
        l0::Kernel rgh2 = mod.kernel("muse_attn_reduce_gate_h2");
        rgh2.group_size(64);
        rgh2.arg_ptr(0, d_ctrl.ptr());
        rgh2.arg_ptr(1, d_acc.ptr());
        rgh2.arg_ptr(2, d_ms.ptr());
        rgh2.arg_ptr(3, d_g.ptr());
        rgh2.arg_ptr(4, d_out.ptr());
        rgh2.arg_ptr(5, d_am2.ptr());
        l0::Kernel qr2 = pmod.kernel("muse_quant_row");
        qr2.group_size(256);
        qr2.arg_ptr(0, d_out.ptr());
        qr2.arg_ptr(1, d_am2.ptr());
        qr2.arg(2, 2u * QH);
        qr2.arg(3, QH * HD);
        qr2.arg_ptr(4, d_xq2.ptr());
        gl2.launch(rgh2, 2u * QH, 1);
        gl2.launch(qr2, QH * HD / 256, 1);
      }
      gl2.close();
      q.execute(gl2, &fence);
      fence.wait();
      std::vector<uint16_t> got_q2(QH * HD);
      imm.copy(got_q2.data(), d_xq2.ptr(), got_q2.size() * 2);
      size_t gdiff2 = 0, gfar2 = 0;
      for (uint32_t i = 0; i < QH * HD; ++i) {
        const float d = std::fabs(common::bf16_to_f32(got_q2[i]) - common::bf16_to_f32(want_q[i]));
        gdiff2 += d != 0;
        gfar2 += d > step;
      }
      std::printf("  %s %s pos %u: %zu one step apart, %zu further\n",
                  c.sliding ? "reduce_gate_q" : "reduce_gate_h2+quant", c.sliding ? "sliding" : "global", c.pos, gdiff2,
                  gfar2);
      if (gfar2 || gdiff2 > (QH * HD) / 100) ++bad;
    }
  }

  // Prompt-pass flash attention (muse/muse_pf_attn.cl): odd C=17 covering pos 0, window edge, ring wrap, and global.
  for (const Case c : {Case{true, 0}, Case{true, 2040}, Case{true, 8180}, Case{false, 1000}}) {
    const uint32_t C = 17;
    const uint32_t rows = c.sliding ? RING : c.pos + C;
    const std::string bin = c.sliding ? "muse_pf_attn_Q32KV2_W2048_R8192" : "muse_pf_attn_Q32KV2_F";
    std::vector<uint16_t> qv(size_t(C) * QH * HD);
    for (auto& x : qv) x = common::f32_to_bf16(4.0f * nd(rng));
    std::vector<uint16_t> kc(size_t(rows) * KVH * HD), vc(kc.size());
    for (auto& x : kc) x = common::f32_to_bf16(nd(rng));
    for (auto& x : vc) x = common::f32_to_bf16(nd(rng));
    auto row_of = [&](uint32_t p) { return c.sliding ? p & (RING - 1) : p; };

    l0::Mem d_q(ctx, l0::MemKind::Device, qv.size() * 2), d_k(ctx, l0::MemKind::Device, kc.size() * 2),
        d_v(ctx, l0::MemKind::Device, vc.size() * 2), d_out(ctx, l0::MemKind::Device, size_t(C) * QH * HD * 2);
    imm.copy(d_q.ptr(), qv.data(), qv.size() * 2);
    imm.copy(d_k.ptr(), kc.data(), kc.size() * 2);
    imm.copy(d_v.ptr(), vc.data(), vc.size() * 2);
    l0::Module mod(ctx, kernels::path(bin));
    l0::Kernel fa = mod.kernel("muse_pf_flash_attn");
    fa.group_size(64);
    fa.arg_ptr(0, d_q.ptr());
    fa.arg_ptr(1, d_k.ptr());
    fa.arg_ptr(2, d_v.ptr());
    fa.arg_ptr(3, d_out.ptr());
    fa.arg(4, c.pos);
    fa.arg(5, C);
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(fa, (C + 1) / 2, KVH, 1);
    list.close();
    q.execute(list, &fence);
    fence.wait();
    std::vector<uint16_t> got(size_t(C) * QH * HD);
    imm.copy(got.data(), d_out.ptr(), got.size() * 2);

    size_t n_bad = 0;
    for (uint32_t r = 0; r < C; ++r) {
      const uint32_t pos_r = c.pos + r;
      const uint32_t lo = c.sliding && pos_r + 1 > WINDOW ? pos_r + 1 - WINDOW : 0;
      for (uint32_t h = 0; h < QH; ++h) {
        const uint32_t j = h / (QH / KVH);
        std::vector<double> s;
        double mx = -1e300;
        for (uint32_t p = lo; p <= pos_r; ++p) {
          double a = 0;
          for (uint32_t d = 0; d < HD; ++d)
            a += double(common::bf16_to_f32(qv[(size_t(r) * QH + h) * HD + d])) *
                 common::bf16_to_f32(kc[(size_t(row_of(p)) * KVH + j) * HD + d]);
          s.push_back(a / std::sqrt(128.0));
          mx = std::max(mx, s.back());
        }
        double z = 0;
        for (auto& x : s) z += (x = std::exp(x - mx));
        for (uint32_t d = 0; d < HD; ++d) {
          double o = 0;
          for (uint32_t p = lo; p <= pos_r; ++p)
            o += s[p - lo] * common::bf16_to_f32(vc[(size_t(row_of(p)) * KVH + j) * HD + d]);
          o /= z;
          const float g = common::bf16_to_f32(got[(size_t(r) * QH + h) * HD + d]);
          const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(o), 0x1p-8)) - 7);
          if (std::fabs(g - o) > ulp && n_bad++ < 5)
            std::fprintf(stderr, "pf %s pos %u row %u head %u dim %u: card %.6g, host %.6g\n",
                         c.sliding ? "sliding" : "global", c.pos, r, h, d, g, o);
        }
      }
    }
    std::printf("pf %s pos %u C %u: %zu of %u outside one bf16 ulp\n", c.sliding ? "sliding" : "global", c.pos, C,
                n_bad, C * QH * HD);
    bad += n_bad;

    if (!c.sliding) {
      // Split-K global flash attention + merge against the same exact fp64 reference.
      const uint32_t nsp = 4, span = ((c.pos + C + nsp - 1) / nsp + 63u) / 64u * 64u;
      const uint32_t actual_nsp = (c.pos + C + span - 1) / span;
      l0::Mem d_op(ctx, l0::MemKind::Device, size_t(actual_nsp) * C * QH * HD * 4);
      l0::Mem d_ml(ctx, l0::MemKind::Device, size_t(2) * actual_nsp * C * QH * 4);
      l0::Module smod(ctx, kernels::path("muse_pf_attn_Q32KV2_F_SPLIT"));
      l0::Kernel sfa = smod.kernel("muse_pf_flash_attn"), smg = smod.kernel("muse_pf_attn_merge");
      sfa.group_size(64);
      sfa.arg_ptr(0, d_q.ptr());
      sfa.arg_ptr(1, d_k.ptr());
      sfa.arg_ptr(2, d_v.ptr());
      sfa.arg_ptr(3, d_op.ptr());
      sfa.arg_ptr(4, d_ml.ptr());
      sfa.arg(5, c.pos);
      sfa.arg(6, C);
      sfa.arg(7, span);
      smg.group_size(HD);
      smg.arg_ptr(0, d_op.ptr());
      smg.arg_ptr(1, d_ml.ptr());
      smg.arg_ptr(2, d_out.ptr());
      smg.arg(3, c.pos);
      smg.arg(4, C);
      smg.arg(5, actual_nsp);
      smg.arg(6, span);
      l0::CmdList slist = l0::CmdList::regular(ctx);
      slist.launch(sfa, (C + 1) / 2, KVH, actual_nsp);
      slist.launch(smg, QH, C, 1);
      slist.close();
      q.execute(slist, &fence);
      fence.wait();
      std::vector<uint16_t> sgot(size_t(C) * QH * HD);
      imm.copy(sgot.data(), d_out.ptr(), sgot.size() * 2);
      size_t s_bad = 0;
      for (uint32_t r = 0; r < C; ++r) {
        const uint32_t pos_r = c.pos + r;
        for (uint32_t h = 0; h < QH; ++h) {
          const uint32_t j = h / (QH / KVH);
          std::vector<double> s;
          double mx = -1e300;
          for (uint32_t p = 0; p <= pos_r; ++p) {
            double a = 0;
            for (uint32_t d = 0; d < HD; ++d)
              a += double(common::bf16_to_f32(qv[(size_t(r) * QH + h) * HD + d])) *
                   common::bf16_to_f32(kc[(size_t(p) * KVH + j) * HD + d]);
            s.push_back(a / std::sqrt(128.0));
            mx = std::max(mx, s.back());
          }
          double z = 0;
          for (auto& x : s) z += (x = std::exp(x - mx));
          for (uint32_t d = 0; d < HD; ++d) {
            double o = 0;
            for (uint32_t p = 0; p <= pos_r; ++p) o += s[p] * common::bf16_to_f32(vc[(size_t(p) * KVH + j) * HD + d]);
            o /= z;
            const float g = common::bf16_to_f32(sgot[(size_t(r) * QH + h) * HD + d]);
            const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(o), 0x1p-8)) - 7);
            if (std::fabs(g - o) > ulp && s_bad++ < 5)
              std::fprintf(stderr, "pf split global pos %u row %u head %u dim %u: card %.6g, host %.6g\n", c.pos, r, h,
                           d, g, o);
          }
        }
      }
      std::printf("pf split global pos %u C %u (nsp %u): %zu of %u outside one bf16 ulp\n", c.pos, C, actual_nsp, s_bad,
                  C * QH * HD);
      bad += s_bad;
    }
  }

  // A global layer's rows at 2, 4, 8 and 16 rows against the one-row binary, every output bit: one card (32 / 2 heads,
  // 128 key blocks of at least 128 keys) and a card of two (16 / 1 heads, the same blocks), at depths on both sides of
  // where a row's block grows past 128 keys (16,384), rows in a run of positions and rows of several
  // requests (each row its own position); both entries, a row a work-group and the list a work-group.
  struct RowCase {
    uint32_t tgt, qh, kvh;
    const char* tag;
  };
  for (const RowCase& rc : {RowCase{128u, 32u, 2u, "Q32KV2"}, RowCase{128u, 16u, 1u, "Q16KV1"}}) {
    // 132,096: blocks of 1,056 keys, longer than the 64 or 128 keys the list a work-group
    // unpacks at a time, so its loop refills and carries the softmax state over.
    for (const uint32_t POS : {600u, 2100u, 8184u, 9000u, 16376u, 40000u, 132096u}) {
      const uint32_t tgt = rc.tgt, qh = rc.qh, kvh = rc.kvh, kMaxRows = 16;
      const uint32_t kv_rows = POS + kMaxRows;
      std::uniform_real_distribution<float> u(-1.f, 1.f), usc(0.04f, 0.14f), uoff(-9.0f, -6.0f);
      std::vector<uint16_t> q16(size_t(kMaxRows) * qh * HD);
      for (auto& x : q16) x = common::f32_to_bf16(u(rng));
      std::vector<uint32_t> kq(size_t(kv_rows) * kvh * 16), vq(kq.size()), kv_so(size_t(kv_rows) * kvh * 8);
      for (auto& x : kq) x = uint32_t(rng());
      for (auto& x : vq) x = uint32_t(rng());
      for (auto& x : kv_so) x = uint32_t(common::f32_to_f16(usc(rng))) | (uint32_t(common::f32_to_f16(uoff(rng))) << 16);
      l0::Mem d_ctrl(ctx, l0::MemKind::Device, 832), d_q(ctx, l0::MemKind::Device, q16.size() * 2),
          d_k(ctx, l0::MemKind::Device, kq.size() * 4), d_v(ctx, l0::MemKind::Device, vq.size() * 4),
          d_so(ctx, l0::MemKind::Device, kv_so.size() * 4),
          d_acc(ctx, l0::MemKind::Device, size_t(qh) * tgt * kMaxRows * HD * 4),
          d_ms(ctx, l0::MemKind::Device, size_t(qh) * tgt * kMaxRows * 8),
          d_out(ctx, l0::MemKind::Device, q16.size() * 2);
      imm.copy(d_k.ptr(), kq.data(), kq.size() * 4);
      imm.copy(d_v.ptr(), vq.data(), vq.size() * 4);
      imm.copy(d_so.ptr(), kv_so.data(), kv_so.size() * 4);
      // `rows` rows of q (row i the test's row qrow[i]) through the M-row binary: their positions pos0 + i, or
      // `row_pos` as several requests' rows carry them. `shared`: muse_attn_decode_shared, the list a work-group.
      auto run = [&](uint32_t M, uint32_t rows, const std::vector<uint32_t>& qrow, uint32_t pos0,
                     const std::vector<uint32_t>* row_pos, bool shared = false) {
        std::vector<uint16_t> qm(size_t(M) * qh * HD, 0);
        for (uint32_t i = 0; i < rows; ++i)
          std::copy_n(q16.begin() + size_t(qrow[i]) * qh * HD, size_t(qh) * HD, qm.begin() + size_t(i) * qh * HD);
        imm.copy(d_q.ptr(), qm.data(), qm.size() * 2);
        std::vector<uint32_t> ctrl(208, 0u);
        ctrl[0] = pos0;
        ctrl[1] = rows;
        if (row_pos) {
          for (uint32_t i = 0; i < rows; ++i) ctrl[64 + i] = (*row_pos)[i];
          ctrl[96] = kv_rows;
        }
        imm.copy(d_ctrl.ptr(), ctrl.data(), ctrl.size() * 4);
        l0::Module mod(ctx, kernels::path("muse_attn_M" + std::to_string(M) + "_T" + std::to_string(tgt) + "_" +
                                          rc.tag + "_F"));
        l0::Kernel dec(mod, shared ? "muse_attn_decode_shared" : "muse_attn_decode"), red(mod, "muse_attn_reduce");
        dec.group_size(shared ? 32u * M : 32u);
        dec.arg_ptr(0, d_ctrl.ptr());
        dec.arg_ptr(1, d_q.ptr());
        dec.arg_ptr(2, d_k.ptr());
        dec.arg_ptr(3, d_v.ptr());
        dec.arg_ptr(4, d_so.ptr());
        dec.arg_ptr(5, d_acc.ptr());
        dec.arg_ptr(6, d_ms.ptr());
        red.group_size(HD);
        red.arg_ptr(0, d_ctrl.ptr());
        red.arg_ptr(1, d_acc.ptr());
        red.arg_ptr(2, d_ms.ptr());
        red.arg_ptr(3, d_out.ptr());
        l0::CmdList L = l0::CmdList::regular(ctx);
        L.launch(dec, kvh, tgt, shared ? 1u : M);
        L.launch(red, qh, M, 1);
        L.close();
        q.execute(L, &fence);
        fence.wait();
        std::vector<uint16_t> out(size_t(rows) * qh * HD);
        imm.copy(out.data(), d_out.ptr(), out.size() * 2);
        return out;
      };
      // the one-row binary: row r at position POS + r
      std::vector<std::vector<uint16_t>> one(kMaxRows);
      for (uint32_t r = 0; r < kMaxRows; ++r) one[r] = run(1, 1, {r}, POS + r, nullptr);
      size_t rows_bad = 0, shared_lists = 0;
      const auto blk = [&](uint32_t len) { return std::max(128u, ((len + tgt - 1u) / tgt + 31u) & ~31u); };
      for (const uint32_t M : {2u, 4u, 8u, 16u}) {
        std::vector<uint32_t> ident(M), rev(M), rev_pos(M);
        for (uint32_t i = 0; i < M; ++i) {
          ident[i] = i;
          rev[i] = kMaxRows - 1 - i * (kMaxRows / M);
          rev_pos[i] = POS + rev[i];
        }
        const std::vector<uint16_t> run_rows = run(M, M, ident, POS, nullptr);
        const std::vector<uint16_t> req_rows = run(M, M, rev, 0, &rev_pos);
        for (uint32_t i = 0; i < M; ++i) {
          const size_t n = size_t(qh) * HD;
          if (std::memcmp(run_rows.data() + i * n, one[ident[i]].data(), n * 2) != 0) ++rows_bad;
          if (std::memcmp(req_rows.data() + i * n, one[rev[i]].data(), n * 2) != 0) ++rows_bad;
        }
        // muse_attn_decode_shared on the lists the engine gives it - 4 or more rows of one request whose block
        // lengths are equal: a full list, one with its last row empty, and one whose rows carry their positions.
        if (M < 4u || blk(POS + 1u) != blk(POS + M)) continue;
        ++shared_lists;
        std::vector<uint32_t> ident_pos(M);
        for (uint32_t i = 0; i < M; ++i) ident_pos[i] = POS + i;
        const std::vector<uint16_t> sh_full = run(M, M, ident, POS, nullptr, true);
        const std::vector<uint16_t> sh_part = run(M, M - 1u, ident, POS, nullptr, true);
        const std::vector<uint16_t> sh_pos = run(M, M, ident, 0, &ident_pos, true);
        for (uint32_t i = 0; i < M; ++i) {
          const size_t n = size_t(qh) * HD;
          if (std::memcmp(sh_full.data() + i * n, one[i].data(), n * 2) != 0) ++rows_bad;
          if (i + 1u < M && std::memcmp(sh_part.data() + i * n, one[i].data(), n * 2) != 0) ++rows_bad;
          if (std::memcmp(sh_pos.data() + i * n, one[i].data(), n * 2) != 0) ++rows_bad;
        }
      }
      std::printf("global rows %s pos %u: %zu rows of 2, 4, 8, 16-row lists differ from the one-row binary (%zu list "
                  "sizes also in the shared form)\n",
                  rc.tag, POS, rows_bad, shared_lists);
      bad += rows_bad;
    }
  }

  CHECK_EQ(bad, size_t(0));
  std::puts("muse_attn_test OK");
  return 0;
}
