// muse_prep.cl on the card against its chains on the host (the qat recipe of tools/oracle/muse_ref.py), one row at
// the real widths. The host repeats each kernel's sums in its order (a work-item's elements ascending, then the
// work-group's pairwise tree), so every kernel without a transcendental is held bit for bit: the embedding, the norm
// and its int8 activation, q|k|v|g's head norms, query scale, RoPE and - on a global layer - common/fq4.h's 4-bit K/V
// round trip, the post norm and residual add. The gate and SwiGLU (exp) and the head (tanh) are held to the host's
// within one int8 step / 1e-6 relative.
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

constexpr uint32_t H = 6656, I = 19968, QH = 32, KVH = 2, HD = 128, QN = QH * HD, KVN = KVH * HD,
                   QKVG = 2 * QN + 2 * KVN, V = 202048, WG = 512, RING = 8192;
constexpr float RMS_EPS = 1e-5f, POST_EPS = 1e-8f;

using common::bf16_to_f32;
using common::f32_to_bf16;
float rf(float f) { return bf16_to_f32(f32_to_bf16(f)); }
float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// The kernels' sum of v[0..n): work-item l adds v[l], v[l + wg], ... ascending, then the pairwise tree.
float wg_sum(const std::vector<float>& v, uint32_t wg) {
  std::vector<float> t(wg, 0.0f);
  for (uint32_t l = 0; l < wg; ++l)
    for (size_t k = l; k < v.size(); k += wg) t[l] += v[k];
  for (uint32_t s = wg / 2; s > 0; s >>= 1)
    for (uint32_t l = 0; l < s; ++l) t[l] += t[l + s];
  return t[0];
}
float rstd_of(const std::vector<float>& x, uint32_t wg, float eps) {
  std::vector<float> sq(x.size());
  for (size_t i = 0; i < x.size(); ++i) sq[i] = x[i] * x[i];
  return 1.0f / std::sqrt(wg_sum(sq, wg) / float(x.size()) + eps);
}
// muse_post_a / muse_post_h's sum order: per 256-wide work-group, 16-lane pairwise tree then 16-subgroup pairwise tree,
// then the G work-group sums added ascending.
float rstd_wg256(const std::vector<float>& x, float eps) {
  const uint32_t G = uint32_t(x.size()) / 256;
  float tot = 0.0f;
  for (uint32_t g = 0; g < G; ++g) {
    float s[16];
    for (uint32_t sg = 0; sg < 16; ++sg) {
      float v[16];
      for (uint32_t l = 0; l < 16; ++l) {
        const float val = x[size_t(g) * 256 + sg * 16 + l];
        v[l] = val * val;
      }
      for (uint32_t d = 8; d > 0; d >>= 1)
        for (uint32_t l = 0; l < d; ++l) v[l] += v[l + d];
      s[sg] = v[0];
    }
    for (uint32_t d = 8; d > 0; d >>= 1)
      for (uint32_t l = 0; l < d; ++l) s[l] += s[l + d];
    tot += s[0];
  }
  return 1.0f / std::sqrt(tot / float(x.size()) + eps);
}
// common::act_int8 on fp32 values that are bf16 already: rne(c * s).
std::vector<uint16_t> quant(const std::vector<float>& y) {
  std::vector<uint16_t> b(y.size()), out(y.size());
  for (size_t i = 0; i < y.size(); ++i) b[i] = f32_to_bf16(y[i]);
  std::vector<int8_t> c(y.size());
  const uint16_t s = common::act_int8(b.data(), uint32_t(b.size()), c.data());
  for (size_t i = 0; i < y.size(); ++i) out[i] = common::act_int8_value(b[i], c[i], s);
  return out;
}
float lin_out(const std::vector<float>& part, uint32_t ns, uint32_t N, uint32_t n) {
  float a = 0.0f;
  for (uint32_t s = 0; s < ns; ++s) a += part[size_t(s) * N + n];
  return rf(a);
}

std::mt19937 rng(15);
std::vector<float> normal(size_t n, float sd) {
  std::normal_distribution<float> nd(0.0f, sd);
  std::vector<float> v(n);
  for (auto& x : v) x = nd(rng);
  return v;
}
std::vector<uint16_t> bf(const std::vector<float>& v) {
  std::vector<uint16_t> b(v.size());
  for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16(v[i]);
  return b;
}
std::vector<float> gains(size_t n) {   // bf16(1 + w) for small w
  std::vector<float> g = normal(n, 0.1f);
  for (auto& x : g) x = rf(rf(x) + 1.0f);
  return g;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::vector<l0::Mem> mems;
  template <class T>
  void* up(const std::vector<T>& v) {
    mems.emplace_back(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 4));
    if (!v.empty()) imm.copy(mems.back().ptr(), v.data(), v.size() * sizeof(T));
    return mems.back().ptr();
  }
  void* zeros(size_t bytes) {
    std::vector<uint8_t> z(bytes, 0);
    return up(z);
  }
  template <class T>
  std::vector<T> down(const void* p, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), p, n * sizeof(T));
    return v;
  }
  void run(l0::Kernel& k, uint32_t gx, uint32_t gy) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(k, gx, gy);
    list.close();
    q.execute(list, &f);
    f.wait();
  }
};

size_t bad = 0;
void same16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want, const char* what) {
  size_t n = 0;
  for (size_t i = 0; i < want.size(); ++i)
    if (got[i] != want[i] && n++ < 5)
      std::fprintf(stderr, "%s[%zu]: card 0x%04X, host 0x%04X\n", what, i, got[i], want[i]);
  if (n) std::fprintf(stderr, "%s: %zu of %zu differ\n", what, n, want.size());
  bad += n;
}
// The gate / SwiGLU outputs: the card's exp may move a value one bf16 ulp, so a code one step: within the larger
// step, and the same steps nearly everywhere.
void near_q(const std::vector<uint16_t>& got, const std::vector<uint16_t>& want, const char* what) {
  float amax = 0;
  for (uint16_t w : want) amax = std::max(amax, std::fabs(bf16_to_f32(w)));
  const float step = amax / 127.0f * 1.01f;
  size_t diff = 0, far = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const float d = std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(want[i]));
    diff += d != 0;
    far += d > step;
  }
  std::printf("%s: %zu of %zu one step apart, %zu further\n", what, diff, want.size(), far);
  if (far || diff > want.size() / 100) ++bad;
}

}  // namespace

int main() {
  Dev dev;
  const uint32_t ctrl_pos = 3000, ns = 2;
  std::vector<uint32_t> ctrl(128, 0);   // through the per-row position, slot and stride words (64..96), all 0
  ctrl[0] = ctrl_pos;   // CTRL_POS
  ctrl[1] = 1;          // CTRL_NACT
  void* d_ctrl = dev.up(ctrl);

  for (int sliding = 1; sliding >= 0; --sliding) {
    const std::string bin = sliding ? "muse_prep_M1_W2048_R8192" : "muse_prep_M1_W0";
    l0::Module mod(dev.ctx, kernels::path(bin));

    if (sliding) {
      // --- the embedding: an int4 row through the weightless norm
      const uint32_t rows = 4, id = 2;
      std::vector<uint8_t> codes(size_t(rows) * H / 2);
      for (auto& c : codes) c = uint8_t(rng());
      std::vector<uint16_t> sc(size_t(rows) * H / 256), of(sc.size());
      std::uniform_real_distribution<float> us(1e-3f, 2e-2f), uo(-15.0f, 0.0f);
      for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = common::f32_to_f16_rne(us(rng));
        of[i] = common::f32_to_f16_rne(uo(rng));
      }
      const common::Fq4Packed emb{H, rows, codes.data(), sc.data(), of.data()};
      std::vector<float> e(H);
      for (uint32_t k = 0; k < H; ++k) e[k] = bf16_to_f32(emb.bf16_at(id, k));
      const float r = rstd_of(e, WG, RMS_EPS);
      std::vector<uint16_t> want(H);
      for (uint32_t k = 0; k < H; ++k) want[k] = f32_to_bf16(e[k] * r);
      void* d_h = dev.zeros(H * 2);
      l0::Kernel k = mod.kernel("muse_embed");
      k.group_size(WG);
      k.arg_ptr(0, dev.up(std::vector<uint32_t>{id}));
      k.arg_ptr(1, dev.up(codes));
      k.arg_ptr(2, dev.up(sc));
      k.arg_ptr(3, dev.up(of));
      k.arg_ptr(4, d_h);
      dev.run(k, 1, 1);
      same16(dev.down<uint16_t>(d_h, H), want, "embed");
    }

    // --- the input norm and its int8 activation
    {
      const std::vector<uint16_t> h = bf(normal(H, 1.0f));
      const std::vector<float> g = gains(H);
      std::vector<float> x(H);
      for (uint32_t k = 0; k < H; ++k) x[k] = bf16_to_f32(h[k]);
      const float r = rstd_of(x, WG, RMS_EPS);
      for (uint32_t k = 0; k < H; ++k) x[k] = rf(x[k] * r * g[k]);
      void* d_xq = dev.zeros(H * 2);
      l0::Kernel k = mod.kernel("muse_norm_q");
      k.group_size(WG);
      k.arg_ptr(0, dev.up(h));
      k.arg_ptr(1, dev.up(g));
      k.arg_ptr(2, d_xq);
      dev.run(k, 1, 1);
      same16(dev.down<uint16_t>(d_xq, H), quant(x), "norm_q");
    }

    // --- q|k|v|g
    {
      const std::vector<float> part = normal(size_t(ns) * QKVG, 2.0f);
      std::vector<float> rope(size_t(ctrl_pos + 1) * HD);
      for (uint32_t i = 0; i < HD / 2; ++i) {
        const float a = float(ctrl_pos) * std::pow(5e5f, -float(2 * i) / 128.0f);
        rope[size_t(ctrl_pos) * HD + i] = std::cos(a);
        rope[size_t(ctrl_pos) * HD + HD / 2 + i] = std::sin(a);
      }
      const size_t kv_rows = sliding ? RING : ctrl_pos + 1, row = sliding ? ctrl_pos & (RING - 1) : ctrl_pos;
      std::vector<float> wq(QN);
      std::vector<uint16_t> wk(KVN), wv(KVN), wg(QN);
      for (uint32_t w = 0; w < QH + 2 * KVH; ++w) {
        const bool is_q = w < QH, is_k = !is_q && w < QH + KVH;
        const uint32_t col = is_q ? w * HD : is_k ? QN + (w - QH) * HD : QN + KVN + (w - QH - KVH) * HD;
        std::vector<float> x(HD);
        for (uint32_t d = 0; d < HD; ++d) x[d] = lin_out(part, ns, QKVG, col + d);
        if (is_q || is_k) {
          const float r = rstd_of(x, HD, RMS_EPS);   // a 128-wide tree, one element a work-item
          for (auto& v : x) v = rf(v * r);
          if (is_q)
            for (auto& v : x) v = rf(v * 3.87f);
          if (sliding) {
            std::vector<float> y(HD);
            for (uint32_t d = 0; d < HD; ++d) {
              const uint32_t i = d % 64;
              const float c = rope[size_t(ctrl_pos) * HD + i], s = rope[size_t(ctrl_pos) * HD + 64 + i];
              y[d] = d < 64 ? rf(x[i] * c - x[i + 64] * s) : rf(x[i] * s + x[i + 64] * c);
            }
            x = y;
          }
        }
        std::vector<uint16_t> xb = bf(x), out(HD);
        if (!sliding && !is_q) {
          if (is_k)
            common::kv_fq4_qdq_k(xb.data(), HD, out.data());
          else
            common::kv_fq4_qdq_v(xb.data(), HD, out.data());
          xb = out;
        }
        for (uint32_t d = 0; d < HD; ++d) {
          if (is_q)
            wq[w * HD + d] = x[d];
          else if (is_k)
            wk[(w - QH) * HD + d] = xb[d];
          else
            wv[(w - QH - KVH) * HD + d] = xb[d];
        }
      }
      for (uint32_t n = 0; n < QN; ++n) wg[n] = f32_to_bf16(lin_out(part, ns, QKVG, QN + 2 * KVN + n));
      void* d_q = dev.zeros(QN * 2);
      void* d_k = dev.zeros(sliding ? kv_rows * KVN * 2 : kv_rows * KVH * 16 * 4);
      void* d_v = dev.zeros(sliding ? kv_rows * KVN * 2 : kv_rows * KVH * 16 * 4);
      void* d_so = sliding ? nullptr : dev.zeros(kv_rows * KVH * 8 * 4);
      void* d_g = dev.zeros(QN * 2);
      l0::Kernel k = mod.kernel("muse_attn_prep");
      k.group_size(HD);
      k.arg_ptr(0, d_ctrl);
      k.arg_ptr(1, dev.up(part));
      k.arg(2, ns);
      k.arg_ptr(3, sliding ? dev.up(rope) : d_so);
      k.arg_ptr(4, d_q);
      k.arg_ptr(5, d_k);
      k.arg_ptr(6, d_v);
      k.arg_ptr(7, d_g);
      dev.run(k, QH + 2 * KVH + QH, 1);
      const std::vector<uint16_t> gqb = dev.down<uint16_t>(d_q, QN);
      std::vector<uint16_t> wqb(QN);
      for (uint32_t i = 0; i < QN; ++i) wqb[i] = f32_to_bf16(wq[i]);
      same16(gqb, wqb, sliding ? "q (sliding)" : "q (global)");
      if (sliding) {
        const std::vector<uint16_t> gk = dev.down<uint16_t>(d_k, kv_rows * KVN);
        const std::vector<uint16_t> gv = dev.down<uint16_t>(d_v, kv_rows * KVN);
        auto at_row = [&](const std::vector<uint16_t>& c) {
          return std::vector<uint16_t>(c.begin() + row * KVN, c.begin() + (row + 1) * KVN);
        };
        same16(at_row(gk), wk, "k (ring)");
        same16(at_row(gv), wv, "v (ring)");
      } else {
        const std::vector<uint32_t> pk = dev.down<uint32_t>(d_k, kv_rows * KVH * 16);
        const std::vector<uint32_t> pv = dev.down<uint32_t>(d_v, kv_rows * KVH * 16);
        const std::vector<uint32_t> pso = dev.down<uint32_t>(d_so, kv_rows * KVH * 8);
        std::vector<uint16_t> uk(KVN), uv(KVN);
        for (uint32_t j = 0; j < KVH; ++j) {
          const uint32_t* krow = pk.data() + (row * KVH + j) * 16;
          const uint32_t* vrow = pv.data() + (row * KVH + j) * 16;
          const uint32_t* srow = pso.data() + (row * KVH + j) * 8;
          for (uint32_t d = 0; d < HD; ++d) {
            const uint32_t kg = (d % 64) / 16;
            const float ks = common::f16_to_f32(uint16_t(srow[kg] & 0xFFFFu));
            const float ko = common::f16_to_f32(uint16_t(srow[kg] >> 16));
            const uint32_t kq = (krow[d / 8] >> ((d % 8) * 4)) & 0xFu;
            uk[j * HD + d] = f32_to_bf16((float(kq) + ko) * ks);
            const uint32_t vg = d / 32;
            const float vs = common::f16_to_f32(uint16_t(srow[4 + vg] & 0xFFFFu));
            const float vo = common::f16_to_f32(uint16_t(srow[4 + vg] >> 16));
            const uint32_t vq = (vrow[d / 8] >> ((d % 8) * 4)) & 0xFu;
            uv[j * HD + d] = f32_to_bf16((float(vq) + vo) * vs);
          }
        }
        same16(uk, wk, "k (packed 4-bit)");
        same16(uv, wv, "v (packed 4-bit)");
        // Also verify muse_kv_widen reproduces the exact same bf16 row on the card.
        void* d_wk = dev.zeros(kv_rows * KVN * 2);
        void* d_wv = dev.zeros(kv_rows * KVN * 2);
        l0::Kernel wd = mod.kernel("muse_kv_widen");
        wd.group_size(256);
        wd.arg_ptr(0, d_k);
        wd.arg_ptr(1, d_v);
        wd.arg_ptr(2, d_so);
        wd.arg_ptr(3, d_wk);
        wd.arg_ptr(4, d_wv);
        wd.arg(5, uint32_t(kv_rows));
        dev.run(wd, (uint32_t(kv_rows) + 15) / 16, KVH);
        const std::vector<uint16_t> gwk = dev.down<uint16_t>(d_wk, kv_rows * KVN);
        const std::vector<uint16_t> gwv = dev.down<uint16_t>(d_wv, kv_rows * KVN);
        same16(std::vector<uint16_t>(gwk.begin() + row * KVN, gwk.begin() + (row + 1) * KVN), wk, "k (widen)");
        same16(std::vector<uint16_t>(gwv.begin() + row * KVN, gwv.begin() + (row + 1) * KVN), wv, "v (widen)");
      }
      same16(dev.down<uint16_t>(d_g, QN), wg, "gate");
    }
    if (!sliding) continue;

    // --- o x sigmoid(g)
    {
      const std::vector<uint16_t> o = bf(normal(QN, 0.5f)), g = bf(normal(QN, 2.0f));
      std::vector<float> y(QN);
      for (uint32_t i = 0; i < QN; ++i) y[i] = rf(rf(sigm(bf16_to_f32(g[i]))) * bf16_to_f32(o[i]));
      void* d_xq = dev.zeros(QN * 2);
      void* d_o = dev.up(o);
      void* d_g = dev.up(g);
      l0::Kernel k = mod.kernel("muse_gate_q");
      k.group_size(WG);
      k.arg_ptr(0, d_o);
      k.arg_ptr(1, d_g);
      k.arg_ptr(2, d_xq);
      dev.run(k, 1, 1);
      const std::vector<uint16_t> got_g = dev.down<uint16_t>(d_xq, QN);
      near_q(got_g, quant(y), "gate_q");
      void* d_sig = dev.zeros(65536 * 2);
      void* d_xq_t = dev.zeros(QN * 2);
      l0::Kernel ks = mod.kernel("muse_sig_table");
      ks.group_size(256);
      ks.arg_ptr(0, d_sig);
      dev.run(ks, 256, 1);
      l0::Kernel kt = mod.kernel("muse_gate_q_tab");
      kt.group_size(WG);
      kt.arg_ptr(0, d_o);
      kt.arg_ptr(1, d_g);
      kt.arg_ptr(2, d_sig);
      kt.arg_ptr(3, d_xq_t);
      dev.run(kt, 1, 1);
      same16(dev.down<uint16_t>(d_xq_t, QN), got_g, "gate_q_tab (against gate_q)");
    }

    // --- the post norm, the residual add, the next norm
    {
      const std::vector<float> part = normal(size_t(ns) * H, 3.0f), post = gains(H), next = gains(H);
      const std::vector<uint16_t> h = bf(normal(H, 4.0f));
      std::vector<float> a(H), hn(H);
      for (uint32_t k = 0; k < H; ++k) a[k] = lin_out(part, ns, H, k);
      const float ra = rstd_of(a, WG, POST_EPS);
      std::vector<uint16_t> wh(H);
      for (uint32_t k = 0; k < H; ++k) {
        hn[k] = rf(bf16_to_f32(h[k]) + rf(a[k] * ra * post[k]));
        wh[k] = f32_to_bf16(hn[k]);
      }
      const float rh = rstd_of(hn, WG, RMS_EPS);
      std::vector<float> z(H);
      for (uint32_t k = 0; k < H; ++k) z[k] = rf(hn[k] * rh * next[k]);
      void* d_h = dev.up(h);
      void* d_xq = dev.zeros(H * 2);
      l0::Kernel k = mod.kernel("muse_post_add_q");
      k.group_size(WG);
      k.arg_ptr(0, dev.up(part));
      k.arg(1, ns);
      k.arg_ptr(2, dev.up(post));
      k.arg_ptr(3, d_h);
      k.arg_ptr(4, dev.up(next));
      k.arg_ptr(5, d_xq);
      dev.run(k, 1, 1);
      same16(dev.down<uint16_t>(d_h, H), wh, "post_add h");
      same16(dev.down<uint16_t>(d_xq, H), quant(z), "post_add xq");
      // decode's 3-phase multi-WG form: bit for bit against the host in its wg256 sum order
      const float ra2 = rstd_wg256(a, POST_EPS);
      std::vector<float> hn2(H), z2(H);
      std::vector<uint16_t> wh2(H);
      for (uint32_t k = 0; k < H; ++k) {
        hn2[k] = rf(bf16_to_f32(h[k]) + rf(a[k] * ra2 * post[k]));
        wh2[k] = f32_to_bf16(hn2[k]);
      }
      const float rh2 = rstd_wg256(hn2, RMS_EPS);
      for (uint32_t k = 0; k < H; ++k) z2[k] = rf(hn2[k] * rh2 * next[k]);
      const uint32_t PG = H / 256;
      void* d_h2 = dev.up(h);
      void* d_pa = dev.zeros(H * 2);
      void* d_ssa = dev.zeros(PG * 4);
      void* d_ssh = dev.zeros(PG * 4);
      void* d_mh = dev.zeros(PG * 4);
      void* d_mn = dev.zeros(PG * 4);
      void* d_xq2 = dev.zeros(H * 2);
      void* d_part2 = dev.up(part);
      void* d_post2 = dev.up(post);
      void* d_next2 = dev.up(next);
      l0::Kernel ka = mod.kernel("muse_post_a");
      ka.group_size(256);
      ka.arg_ptr(0, d_part2);
      ka.arg(1, ns);
      ka.arg_ptr(2, d_pa);
      ka.arg_ptr(3, d_ssa);
      dev.run(ka, PG, 1);
      l0::Kernel kh = mod.kernel("muse_post_h");
      kh.group_size(256);
      kh.arg_ptr(0, d_pa);
      kh.arg_ptr(1, d_ssa);
      kh.arg(2, PG);
      kh.arg_ptr(3, d_post2);
      kh.arg_ptr(4, d_h2);
      kh.arg_ptr(5, d_next2);
      kh.arg_ptr(6, d_ssh);
      kh.arg_ptr(7, d_mh);
      kh.arg_ptr(8, d_mn);
      dev.run(kh, PG, 1);
      l0::Kernel kn = mod.kernel("muse_post_norm_q");
      kn.group_size(256);
      kn.arg_ptr(0, d_h2);
      kn.arg_ptr(1, d_next2);
      kn.arg_ptr(2, d_ssh);
      kn.arg_ptr(3, d_mh);
      kn.arg_ptr(4, d_mn);
      kn.arg(5, PG);
      kn.arg_ptr(6, d_xq2);
      dev.run(kn, PG, 1);
      same16(dev.down<uint16_t>(d_h2, H), wh2, "post_a+h+norm_q h");
      same16(dev.down<uint16_t>(d_xq2, H), quant(z2), "post_a+h+norm_q xq");
    }

    // --- SwiGLU
    {
      const std::vector<float> part = normal(size_t(ns) * 2 * I, 1.5f);
      std::vector<float> y(I);
      for (uint32_t i = 0; i < I; ++i) {
        const float g = lin_out(part, ns, 2 * I, i), u = lin_out(part, ns, 2 * I, I + i);
        y[i] = rf(g * sigm(g) * u);
      }
      void* d_xq = dev.zeros(I * 2);
      void* d_part = dev.up(part);
      l0::Kernel k = mod.kernel("muse_swiglu_q");
      k.group_size(WG);
      k.arg_ptr(0, d_part);
      k.arg(1, ns);
      k.arg_ptr(2, d_xq);
      dev.run(k, 1, 1);
      near_q(dev.down<uint16_t>(d_xq, I), quant(y), "swiglu_q");
      // decode's two-kernel form: the same values
      void* d_h = dev.zeros(I * 2);
      void* d_am = dev.zeros((I / 256) * 4);
      void* d_xq2 = dev.zeros(I * 2);
      l0::Kernel kh = mod.kernel("muse_swiglu_h");
      kh.group_size(256);
      kh.arg_ptr(0, d_part);
      kh.arg(1, ns);
      kh.arg_ptr(2, d_h);
      kh.arg_ptr(3, d_am);
      dev.run(kh, I / 256, 1);
      l0::Kernel kq = mod.kernel("muse_quant_row");
      kq.group_size(256);
      kq.arg_ptr(0, d_h);
      kq.arg_ptr(1, d_am);
      kq.arg(2, I / 256);
      kq.arg(3, I);
      kq.arg_ptr(4, d_xq2);
      dev.run(kq, I / 256, 1);
      same16(dev.down<uint16_t>(d_xq2, I), dev.down<uint16_t>(d_xq, I), "swiglu_h + quant_row (against swiglu_q)");
      // LUT form at ns = 1: bit for bit against swiglu_q
      const std::vector<float> p1 = normal(size_t(2) * I, 1.5f);
      void* d_p1 = dev.up(p1);
      void* d_x1 = dev.zeros(I * 2);
      void* d_x1t = dev.zeros(I * 2);
      void* d_st = dev.zeros(65536 * 4);
      k.arg_ptr(0, d_p1);
      k.arg(1, uint32_t(1));
      k.arg_ptr(2, d_x1);
      dev.run(k, 1, 1);
      l0::Kernel kst = mod.kernel("muse_silu_table");
      kst.group_size(256);
      kst.arg_ptr(0, d_st);
      dev.run(kst, 256, 1);
      l0::Kernel ksw = mod.kernel("muse_swiglu_q_tab");
      ksw.group_size(WG);
      ksw.arg_ptr(0, d_p1);
      ksw.arg_ptr(1, d_st);
      ksw.arg_ptr(2, d_x1t);
      dev.run(ksw, 1, 1);
      same16(dev.down<uint16_t>(d_x1t, I), dev.down<uint16_t>(d_x1, I), "swiglu_q_tab (against swiglu_q)");
      // Single-WG decode SwiGLU at ns = 1: bit for bit against swiglu_q
      void* d_x1sg = dev.zeros(I * 2);
      l0::Kernel ksg = mod.kernel("muse_swiglu_q_sg");
      ksg.group_size(1024);
      ksg.arg_ptr(0, d_p1);
      ksg.arg_ptr(1, d_x1sg);
      dev.run(ksg, 1, 1);
      same16(dev.down<uint16_t>(d_x1sg, I), dev.down<uint16_t>(d_x1, I), "swiglu_q_sg (against swiglu_q)");
    }

    // --- the soft-capped head
    {
      const std::vector<float> part = normal(size_t(ns) * V, 40.0f);
      void* d_l = dev.zeros(size_t(V) * 4);
      l0::Kernel k = mod.kernel("muse_head");
      k.group_size(256);
      k.arg_ptr(0, dev.up(part));
      k.arg(1, ns);
      k.arg_ptr(2, d_l);
      dev.run(k, (V + 255) / 256, 1);
      const std::vector<float> got = dev.down<float>(d_l, V);
      double worst = 0;
      for (uint32_t n = 0; n < V; ++n) {
        const float want = std::tanh(lin_out(part, ns, V, n) * 0.19611613513818404f / 20.0f) * 20.0f;
        worst = std::max(worst, std::fabs(double(got[n]) - want) / std::max(1e-3, std::fabs(double(want))));
      }
      std::printf("head: worst relative difference %.2e\n", worst);
      if (worst > 1e-6) ++bad;
    }

    // --- direct on-the-fly FQ4 prefill GEMM: bit-for-bit against muse_dequant + pf_gemm_T0_B16
    {
      const uint32_t M = 256, K = 512, N = 512;
      const std::vector<uint16_t> a = bf(normal(size_t(M) * K, 1.0f));
      std::vector<uint32_t> codes(size_t(K / 8) * N);
      for (auto& c : codes) c = rng();
      std::vector<uint16_t> sc(size_t(K / 256) * N), of(sc.size());
      std::uniform_real_distribution<float> us(1e-3f, 2e-2f), uo(-15.0f, 0.0f);
      for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = common::f32_to_f16_rne(us(rng));
        of[i] = common::f32_to_f16_rne(uo(rng));
      }
      void* d_a = dev.up(a);
      void* d_c = dev.up(codes);
      void* d_s = dev.up(sc);
      void* d_o = dev.up(of);
      void* d_w = dev.zeros(size_t(K) * N * 2);
      void* d_ref = dev.zeros(size_t(M) * N * 2);
      void* d_got = dev.zeros(size_t(M) * N * 2);
      l0::Kernel kd = mod.kernel("muse_dequant");
      kd.group_size(256);
      kd.arg_ptr(0, d_c);
      kd.arg_ptr(1, d_s);
      kd.arg_ptr(2, d_o);
      kd.arg_ptr(3, d_w);
      kd.arg(4, K);
      kd.arg(5, N);
      dev.run(kd, N / 256, K / 8);
      l0::Module gmod(dev.ctx, kernels::path("pf_gemm_T0_B16"));
      l0::Kernel gr = gmod.kernel("pf_gemm");
      gr.group_size(512);
      gr.arg_ptr(0, d_a);
      gr.arg_ptr(1, d_w);
      gr.arg_ptr(2, d_ref);
      gr.arg(3, M);
      gr.arg(4, K);
      gr.arg(5, N);
      gr.arg(6, K);
      gr.arg(7, N);
      gr.arg(8, N);
      gr.arg(9, uint64_t(0));
      gr.arg(10, uint64_t(0));
      gr.arg(11, uint64_t(0));
      dev.run(gr, M / 256, N / 256);
      l0::Module qmod(dev.ctx, kernels::path("muse_pf_gemm_fq4_A8_B1_S4"));
      l0::Kernel gq = qmod.kernel("muse_pf_gemm_fq4");
      gq.group_size(64);
      gq.arg_ptr(0, d_a);
      gq.arg_ptr(1, d_c);
      gq.arg_ptr(2, d_s);
      gq.arg_ptr(3, d_o);
      gq.arg_ptr(4, d_got);
      gq.arg(5, M);
      gq.arg(6, K);
      gq.arg(7, N);
      gq.arg(8, K);
      gq.arg(9, N);
      dev.run(gq, M / 64, N / 64);
      same16(dev.down<uint16_t>(d_got, size_t(M) * N), dev.down<uint16_t>(d_ref, size_t(M) * N),
             "pf_gemm_fq4 (against dequant + pf_gemm_T0_B16)");
    }

    // --- fused OUT_I8=1 prep (muse_prep_M4096_I8) + native group-256 W4A8 GEMM (muse_pf_gemm_w4a8_RG8)
    {
      l0::Module i8mod(dev.ctx, kernels::path("muse_prep_M4096_I8"));
      const uint32_t C = 5, Mp = 256;
      const std::vector<uint16_t> h = bf(normal(size_t(C) * H, 1.0f));
      std::vector<float> gn = normal(H, 1.0f);
      for (auto& v : gn) v = rf(v);
      void* d_xq = dev.zeros(size_t(Mp) * H);
      void* d_xs = dev.zeros(size_t(Mp) * 4);
      void* d_xsum = dev.zeros(size_t(H / 256) * Mp * 4);
      l0::Kernel kn = i8mod.kernel("muse_norm_q");
      kn.group_size(512);
      kn.arg_ptr(0, dev.up(h));
      kn.arg_ptr(1, dev.up(gn));
      kn.arg_ptr(2, d_xq);
      kn.arg_ptr(3, d_xs);
      kn.arg_ptr(4, d_xsum);
      kn.arg(5, Mp);
      dev.run(kn, 1, C);
      const std::vector<int8_t> gq = dev.down<int8_t>(d_xq, size_t(Mp) * H);
      const std::vector<float> gs = dev.down<float>(d_xs, Mp);
      const std::vector<float> gsum = dev.down<float>(d_xsum, size_t(H / 256) * Mp);
      size_t diff_q = 0, diff_s = 0, diff_sum = 0;
      for (uint32_t m = 0; m < C; ++m) {
        std::vector<float> row(H);
        for (uint32_t k = 0; k < H; ++k) row[k] = bf16_to_f32(h[size_t(m) * H + k]);
        const float r = rstd_of(row, 512, RMS_EPS);
        float am = 0.0f;
        for (uint32_t k = 0; k < H; ++k) {
          row[k] = rf(row[k] * r * gn[k]);
          am = std::max(am, std::fabs(row[k]));
        }
        const float sq = common::f16_to_f32(common::f32_to_f16_rne(std::max(am * (1.0f / 127.0f), 0x1p-24f)));
        if (gs[m] != sq) ++diff_s;
        for (uint32_t g = 0; g < H / 256; ++g) {
          int sum = 0;
          for (uint32_t j = 0; j < 256; ++j) {
            const uint32_t k = g * 256 + j;
            const int c = int(std::clamp(std::nearbyint(row[k] / sq), -127.0f, 127.0f));
            if (int(gq[size_t(m) * H + k]) != c) ++diff_q;
            sum += c;
          }
          if (gsum[size_t(g) * Mp + m] != float(sum)) ++diff_sum;
        }
      }
      std::printf("muse_norm_q (OUT_I8): diff_q=%zu diff_s=%zu diff_sum=%zu\n", diff_q, diff_s, diff_sum);
      bad += diff_q + diff_s + diff_sum;

      // Exact bit-for-bit LUT checks for OUT_I8=1 muse_gate_q_tab and muse_swiglu_q_tab.
      {
        void* d_sig = dev.zeros(65536 * 2);
        void* d_silu = dev.zeros(65536 * 4);
        l0::Kernel ksig = mod.kernel("muse_sig_table"), ksilu = mod.kernel("muse_silu_table");
        ksig.group_size(256);
        ksig.arg_ptr(0, d_sig);
        dev.run(ksig, 256, 1);
        ksilu.group_size(256);
        ksilu.arg_ptr(0, d_silu);
        dev.run(ksilu, 256, 1);
        const std::vector<uint16_t> hsig = dev.down<uint16_t>(d_sig, 65536);
        const std::vector<float> hsilu = dev.down<float>(d_silu, 65536);

        // gate_q_tab (OUT_I8)
        const std::vector<uint16_t> o_in = bf(normal(size_t(C) * QN, 0.5f));
        const std::vector<uint16_t> g_in = bf(normal(size_t(C) * QN, 2.0f));
        void* d_gq = dev.zeros(size_t(Mp) * QN);
        void* d_gs = dev.zeros(size_t(Mp) * 4);
        void* d_gsum = dev.zeros(size_t(QN / 256) * Mp * 4);
        l0::Kernel kg = i8mod.kernel("muse_gate_q_tab");
        kg.group_size(512);
        kg.arg_ptr(0, dev.up(o_in));
        kg.arg_ptr(1, dev.up(g_in));
        kg.arg_ptr(2, d_sig);
        kg.arg_ptr(3, d_gq);
        kg.arg_ptr(4, d_gs);
        kg.arg_ptr(5, d_gsum);
        kg.arg(6, Mp);
        dev.run(kg, 1, C);
        const std::vector<int8_t> got_gq = dev.down<int8_t>(d_gq, size_t(Mp) * QN);
        const std::vector<float> got_gs = dev.down<float>(d_gs, Mp);
        const std::vector<float> got_gsum = dev.down<float>(d_gsum, size_t(QN / 256) * Mp);
        size_t gdq = 0, gds = 0, gdsum = 0;
        for (uint32_t m = 0; m < C; ++m) {
          std::vector<uint16_t> y16(QN);
          for (uint32_t k = 0; k < QN; ++k)
            y16[k] = f32_to_bf16(bf16_to_f32(hsig[g_in[size_t(m) * QN + k]]) * bf16_to_f32(o_in[size_t(m) * QN + k]));
          std::vector<int8_t> wc(QN);
          const float sq = common::f16_to_f32(common::act_int8(y16.data(), QN, wc.data()));
          if (got_gs[m] != sq) ++gds;
          for (uint32_t g = 0; g < QN / 256; ++g) {
            int s = 0;
            for (uint32_t j = 0; j < 256; ++j) {
              const uint32_t k = g * 256 + j;
              if (got_gq[size_t(m) * QN + k] != wc[k]) ++gdq;
              s += int(wc[k]);
            }
            if (got_gsum[size_t(g) * Mp + m] != float(s)) ++gdsum;
          }
        }
        std::printf("muse_gate_q_tab (OUT_I8): diff_q=%zu diff_s=%zu diff_sum=%zu\n", gdq, gds, gdsum);
        bad += gdq + gds + gdsum;

        // swiglu_q_tab (OUT_I8)
        const std::vector<uint16_t> p_in = bf(normal(size_t(C) * 2 * I, 1.5f));
        void* d_sq = dev.zeros(size_t(Mp) * I);
        void* d_ss = dev.zeros(size_t(Mp) * 4);
        void* d_ssum = dev.zeros(size_t(I / 256) * Mp * 4);
        l0::Kernel ksw = i8mod.kernel("muse_swiglu_q_tab");
        ksw.group_size(512);
        ksw.arg_ptr(0, dev.up(p_in));
        ksw.arg_ptr(1, d_silu);
        ksw.arg_ptr(2, d_sq);
        ksw.arg_ptr(3, d_ss);
        ksw.arg_ptr(4, d_ssum);
        ksw.arg(5, Mp);
        dev.run(ksw, 1, C);
        const std::vector<int8_t> got_sq = dev.down<int8_t>(d_sq, size_t(Mp) * I);
        const std::vector<float> got_ss = dev.down<float>(d_ss, Mp);
        const std::vector<float> got_ssum = dev.down<float>(d_ssum, size_t(I / 256) * Mp);
        size_t sdq = 0, sds = 0, sdsum = 0;
        for (uint32_t m = 0; m < C; ++m) {
          std::vector<uint16_t> y16(I);
          for (uint32_t k = 0; k < I; ++k) {
            const uint16_t gv = p_in[size_t(m) * 2 * I + k];
            const uint16_t uv = p_in[size_t(m) * 2 * I + I + k];
            y16[k] = f32_to_bf16(hsilu[gv] * bf16_to_f32(uv));
          }
          std::vector<int8_t> wc(I);
          const float sq = common::f16_to_f32(common::act_int8(y16.data(), I, wc.data()));
          if (got_ss[m] != sq) ++sds;
          for (uint32_t g = 0; g < I / 256; ++g) {
            int s = 0;
            for (uint32_t j = 0; j < 256; ++j) {
              const uint32_t k = g * 256 + j;
              if (got_sq[size_t(m) * I + k] != wc[k]) ++sdq;
              s += int(wc[k]);
            }
            if (got_ssum[size_t(g) * Mp + m] != float(s)) ++sdsum;
          }
        }
        std::printf("muse_swiglu_q_tab (OUT_I8): diff_q=%zu diff_s=%zu diff_sum=%zu\n", sdq, sds, sdsum);
        bad += sdq + sds + sdsum;
      }

      // Exact group-256 W4A8 GEMM check over M=256, K=512 (2 groups), N=512 (4 N-tiles).
      const uint32_t M = 256, K = 512, N = 512, G = K / 256;
      std::uniform_int_distribution<int> ui8(-127, 127);
      std::vector<int8_t> xq(size_t(M) * K);
      for (auto& v : xq) v = int8_t(ui8(rng));
      std::uniform_real_distribution<float> uxs(1e-3f, 5e-2f), us(1e-3f, 2e-2f), uo(-15.0f, 0.0f);
      std::vector<float> xs(M), xsum(size_t(G) * M, 0.0f);
      for (uint32_t m = 0; m < M; ++m) {
        xs[m] = common::f16_to_f32(common::f32_to_f16_rne(uxs(rng)));
        for (uint32_t g = 0; g < G; ++g) {
          int s = 0;
          for (uint32_t j = 0; j < 256; ++j) s += int(xq[size_t(m) * K + g * 256 + j]);
          xsum[size_t(g) * M + m] = float(s);
        }
      }
      std::vector<uint32_t> codes(size_t(K / 8) * N);
      for (auto& c : codes) c = rng();
      std::vector<uint16_t> sc(size_t(G) * N), of(sc.size());
      for (size_t i = 0; i < sc.size(); ++i) {
        sc[i] = common::f32_to_f16_rne(us(rng));
        of[i] = common::f32_to_f16_rne(uo(rng));
      }
      void* d_out = dev.zeros(size_t(M) * N * 2);
      l0::Module wmod(dev.ctx, kernels::path("muse_pf_gemm_w4a8_RG8"));
      l0::Kernel gw = wmod.kernel("muse_pf_gemm_w4a8");
      gw.group_size(512);
      gw.arg_ptr(0, dev.up(xq));
      gw.arg_ptr(1, dev.up(xs));
      gw.arg_ptr(2, dev.up(xsum));
      gw.arg_ptr(3, dev.up(codes));
      gw.arg_ptr(4, dev.up(sc));
      gw.arg_ptr(5, dev.up(of));
      gw.arg_ptr(6, d_out);
      gw.arg(7, M);
      gw.arg(8, K);
      gw.arg(9, N);
      gw.arg(10, N);
      dev.run(gw, M / 128, N / 256);
      const std::vector<uint16_t> got = dev.down<uint16_t>(d_out, size_t(M) * N);
      size_t off1 = 0, off_any = 0;
      for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
          float acc = 0.0f;
          for (uint32_t g = 0; g < G; ++g) {
            int dot = 0;
            for (uint32_t j = 0; j < 256; ++j) {
              const uint32_t k = g * 256 + j;
              const int q = int(((codes[size_t(k / 8) * N + n] >> ((k % 8) * 4)) & 0xFu) ^ 8u) - 8;
              dot += int(xq[size_t(m) * K + k]) * q;
            }
            const float s = common::f16_to_f32(sc[size_t(g) * N + n]);
            const float o = common::f16_to_f32(of[size_t(g) * N + n]) + 8.0f;
            acc = std::fma(xsum[size_t(g) * M + m], o * s, acc);
            acc = std::fma(float(dot), s, acc);
          }
          const uint16_t want = f32_to_bf16(acc * xs[m]);
          const uint16_t gval = got[size_t(m) * N + n];
          if (gval != want) {
            ++off_any;
            const int d = std::abs(int(gval) - int(want));
            if (d > 1) ++off1;
          }
        }
      }
      std::printf("pf_gemm_w4a8: %zu / %zu differ (%zu > 1 bf16 ulp)\n", off_any, size_t(M) * N, off1);
      bad += off1;
    }
  }
  CHECK_EQ(bad, size_t(0));
  std::puts("muse_prep_test OK");
  return 0;
}
