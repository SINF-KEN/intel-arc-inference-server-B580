// The prompt pass's K / V writers deep in the cache: each named build of pf_attn_prep.cl (bf16 cache) or kv8.cl PF = 1
// (int8 cache) - its one-sub-group-a-(head, row) form (PREP_SG, every engine binary) - against its work-group form (the
// same command line plus PREP_SG=0, the `_SG0` twin tests/CMakeLists.txt builds), every output word, and both against a
// host reference of the chain (the linear's bf16, the norm's 256-lane tree, RoPE read from the table at pos + m, the
// rotation and quantiser of src/common/kv8.h): attn_q (and its int8 scales), the K / V rows and their scales, on random qkv partials at the heads given on the command line. The chunks start at
// 65,280 (straddling 65,536), 65,536, 70,000 and 131,000 (to 131,072), wide and narrow; rows outside [pos, pos + C) keep
// their canary, and a paged build's untouched pages too (its logical pages mapped backwards into a small pool). An
// M-RoPE build (_MR, kernels/mrope.h) takes the rows' (t, h, w) as its last argument: three different positions a
// row, each frequency's cos / sin read from its axis' row in the reference.
//
// usage: pf_attn_prep_sg_test <q-heads> <kv-heads> <variant>...
//   a variant's name says its form: pf_attn_prep_kv8* the int8 cache (_I8S int8 q), else
//   pf_attn_prep_q16* (bf16 q) or pf_attn_prep (fp32 q and gate); _KVO the kv heads alone; _PG<page> paged; _MR the
//   M-RoPE rows.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/kv8.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "pf_harness.h"

namespace {
using pf_harness::Dev;
using pf_harness::download;
using pf_harness::random_f32;
using pf_harness::upload;
namespace kv8 = common::kv8;

constexpr uint32_t kHD = 256, kCtrlWords = 32, kRotHalf = 32, kQNormOff = 0, kKNormOff = 256;
constexpr uint32_t kWgOld = 256;   // WG_PREP / KV8_WG: the work-group form's one head
// the M-RoPE builds' MROPE_BLK and section ends (src/kernels/CMakeLists.txt's MROPE_ROWS_DEFINES)
constexpr uint32_t kMropeBlk = 4, kMropeHEnd = 33, kMropeWEnd = 30;
constexpr uint8_t kCanary = 0xA5;
uint32_t kQ = 24, kKv = 4;

float f32(uint16_t b) { return common::bf16_to_f32(b); }
uint16_t rne(float f) { return common::f32_to_bf16(f); }

struct Form {
  std::string name;
  bool int8 = false, i8s = false, kvo = false, paged = false, q_fp32 = false, mr = false;
  explicit Form(const std::string& v) : name(v) {
    const auto has = [&](const char* s) { return v.find(s) != std::string::npos; };
    int8 = has("pf_attn_prep_kv8");
    i8s = has("_I8S");
    kvo = has("_KVO");
    paged = has("_PG");
    q_fp32 = !int8 && !has("_q16");
    mr = has("_MR");
  }
};

// the axis (0 t, 1 h, 2 w) frequency i reads (kernels/mrope.h)
uint32_t mrope_axis(uint32_t i) { return i % 3 == 1 && i < kMropeHEnd ? 1 : i % 3 == 2 && i < kMropeWEnd ? 2 : 0; }

// The chunk's inputs and the cache's geometry. Unpaged: cache rows [0, pos + C) by position; paged: the logical pages
// [pos / page, (pos + C - 1) / page] at physical 1, 2, .. in reverse order, physical page 0 and every other table
// entry the canary page.
struct Case {
  uint32_t pos, C, qkv_n, cache_rows;
  std::vector<float> part, small, rope;
  std::vector<uint32_t> pages;
  // the M-RoPE rows: (t, h, w) of the tokens pos - pos % kMropeBlk .. pos + C - 1, t the position, h and w below it
  std::vector<uint32_t> pos3;
  // the RoPE table row frequency i of row m reads
  uint32_t rope_row(uint32_t m, uint32_t i, bool mr) const {
    return mr ? pos3[size_t(pos % kMropeBlk + m) * 3 + mrope_axis(i)] : pos + m;
  }
  uint32_t row(uint32_t p) const {   // the cache row of position p
    if (pages.empty()) return p;
    return pages[p / kernels::kKvPage] * kernels::kKvPage + p % kernels::kKvPage;
  }
};

// The RoPE table the loader builds, cos at [p][0][i], sin at [p][1][i], angles in double: every row differs, so a row
// read at the wrong position shows.
std::vector<float> rope_table(uint32_t rows) {
  std::vector<float> t(size_t(rows) * 2 * kRotHalf);
  for (uint32_t p = 0; p < rows; ++p)
    for (uint32_t i = 0; i < kRotHalf; ++i) {
      const double th = double(p) / std::pow(10000000.0, double(2 * i) / 64.0);
      t[(size_t(p) * 2 + 0) * kRotHalf + i] = float(std::cos(th));
      t[(size_t(p) * 2 + 1) * kRotHalf + i] = float(std::sin(th));
    }
  return t;
}

Case make_case(uint32_t pos, uint32_t C, bool paged, const std::vector<float>& rope) {
  Case c;
  c.pos = pos;
  c.C = C;
  c.qkv_n = 2 * kQ * kHD + 2 * kKv * kHD;
  c.part = random_f32(size_t(C) * c.qkv_n, 31 + pos + C, 0.f, 1.f);
  c.small = random_f32(kKNormOff + kHD, 37, 1.0f, 0.03f);
  c.rope = rope;
  for (uint32_t p = pos - pos % kMropeBlk; p < pos + C; ++p)
    c.pos3.insert(c.pos3.end(), {p, p - 1 - p % 5, p - 3 - p % 2});
  if (paged) {
    const uint32_t P = kernels::kKvPage, first = pos / P, last = (pos + C - 1) / P;
    c.pages.assign(last + 1, 0u);
    for (uint32_t lp = first; lp <= last; ++lp) c.pages[lp] = 1 + (last - lp);
    c.cache_rows = (last - first + 2) * P;
  } else {
    c.cache_rows = pos + C;
  }
  return c;
}

// Every buffer a writer touches, read back as bytes.
struct Out {
  std::vector<uint8_t> q, qs, gate, k, v, ks, vs;
  bool operator==(const Out& o) const {
    return q == o.q && qs == o.qs && gate == o.gate && k == o.k && v == o.v && ks == o.ks && vs == o.vs;
  }
};

std::vector<uint8_t> canary(size_t n) { return std::vector<uint8_t>(n, kCanary); }

Out run(Dev& d, const Form& f, bool sg, const Case& c) {
  const size_t kv_rows = size_t(c.cache_rows) * kKv;
  const size_t elt = f.int8 ? 1 : 2;
  Out o;
  o.q = canary(size_t(c.C) * kQ * kHD * 4);
  o.qs = canary(f.i8s ? size_t(c.C) * kQ * 4 : 0);
  o.gate = canary(f.q_fp32 ? size_t(c.C) * kQ * kHD * 4 : 0);
  o.k = canary(kv_rows * kHD * elt);
  o.v = canary(kv_rows * kHD * elt);
  o.ks = canary(f.int8 ? kv_rows * 2 : 0);
  o.vs = canary(f.int8 ? kv_rows * 2 : 0);

  l0::Mem ctrl(d.ctx, l0::MemKind::Shared, kCtrlWords * sizeof(uint32_t));
  uint32_t* w = ctrl.as<uint32_t>();
  for (uint32_t i = 0; i < kCtrlWords; ++i) w[i] = 0;
  w[kernels::ctrl_index::kPos] = c.pos;
  w[kernels::ctrl_index::kNActive] = c.C;
  l0::Mem pb = upload(d.ctx, d.imm, c.part), sb = upload(d.ctx, d.imm, c.small), rb = upload(d.ctx, d.imm, c.rope);
  std::vector<l0::Mem> bufs;
  bufs.reserve(9);
  const auto dev = [&](const std::vector<uint8_t>& v) -> const void* {
    if (v.empty()) return nullptr;
    bufs.push_back(upload(d.ctx, d.imm, v));
    return bufs.back().ptr();
  };
  const void* qb = dev(o.q);
  const void* gb = dev(o.gate);
  const void* kb = dev(o.k);
  const void* vb = dev(o.v);
  const void* ksb = dev(o.ks);
  const void* vsb = dev(o.vs);
  const void* qsb = dev(o.qs);
  std::unique_ptr<l0::Mem> pgb, rpb;
  if (f.paged) pgb = std::make_unique<l0::Mem>(upload(d.ctx, d.imm, c.pages));
  if (f.mr) rpb = std::make_unique<l0::Mem>(upload(d.ctx, d.imm, c.pos3));

  l0::Module m(d.ctx, kernels::path(sg ? f.name : f.name + "_SG0"));
  l0::Kernel k = m.kernel(f.int8 ? "attn_prep_kv8" : "pf_attn_prep");
  k.group_size(sg ? kernels::kPfPrepWg : kWgOld);
  uint32_t a = 0;
  const void* const head[] = {ctrl.ptr(), pb.ptr(), sb.ptr(), rb.ptr(), qb, gb, kb, vb};
  for (const void* p : head)
    k.arg_ptr(a++, p);
  if (f.int8) {
    k.arg_ptr(a++, ksb);
    k.arg_ptr(a++, vsb);
    if (f.i8s) k.arg_ptr(a++, qsb);
  }
  if (f.paged) k.arg_ptr(a++, pgb->ptr());
  if (f.mr) k.arg_ptr(a++, rpb->ptr());
  d.run(k, f.kvo ? kKv : kQ + kKv, c.C);

  size_t i = 0;
  for (std::vector<uint8_t>* v : {&o.q, &o.gate, &o.k, &o.v, &o.ks, &o.vs, &o.qs})
    if (!v->empty()) download(d.imm, *v, bufs[i++]);
  return o;
}

// The host chain for every head of every row, into `o` (the canary everywhere it writes nothing).
Out reference(const Form& f, const Case& c, const Out& shape) {
  Out o;
  o.q = canary(shape.q.size());
  o.qs = canary(shape.qs.size());
  o.gate = canary(shape.gate.size());
  o.k = canary(shape.k.size());
  o.v = canary(shape.v.size());
  o.ks = canary(shape.ks.size());
  o.vs = canary(shape.vs.size());
  const uint32_t K_OFF = 2 * kQ * kHD, V_OFF = K_OFF + kKv * kHD;
  float x[kHD], red[kHD], nrm[kHD], out[kHD], y[kHD];
  for (uint32_t m = 0; m < c.C; ++m) {
    const float* row = c.part.data() + size_t(m) * c.qkv_n;
    const auto cs = [&](uint32_t i) { return c.rope.data() + size_t(c.rope_row(m, i, f.mr)) * 2 * kRotHalf; };
    for (uint32_t wg = f.kvo ? kQ : 0; wg < kQ + kKv; ++wg) {
      const bool is_q = wg < kQ;
      const uint32_t h = is_q ? wg : wg - kQ;
      const size_t base = is_q ? size_t(h) * 2 * kHD : size_t(K_OFF) + size_t(h) * kHD;
      const float* nw = c.small.data() + (is_q ? kQNormOff : kKNormOff);
      for (uint32_t i = 0; i < kHD; ++i) {
        x[i] = f32(rne(row[base + i]));
        red[i] = x[i] * x[i];
      }
      for (uint32_t s = kHD / 2; s > 0; s >>= 1)
        for (uint32_t i = 0; i < s; ++i) red[i] += red[i + s];
      const float rstd = 1.0f / std::sqrt(red[0] / float(kHD) + 1e-6f);
      for (uint32_t i = 0; i < kHD; ++i) nrm[i] = f32(rne(x[i] * rstd * nw[i]));
      for (uint32_t i = 0; i < kHD; ++i) {
        if (i < kRotHalf) {
          const float t = nrm[i + kRotHalf] * cs(i)[kRotHalf + i];
          out[i] = std::fma(nrm[i], cs(i)[i], -t);
        } else if (i < 2 * kRotHalf) {
          const uint32_t ii = i - kRotHalf;
          const float t = nrm[ii] * cs(ii)[kRotHalf + ii];
          out[i] = std::fma(nrm[i], cs(ii)[ii], t);
        } else {
          out[i] = nrm[i];
        }
      }
      if (is_q) {
        const size_t qi = (size_t(m) * kQ + h) * kHD;
        if (f.q_fp32) {
          std::memcpy(&o.q[qi * 4], out, sizeof out);
          for (uint32_t i = 0; i < kHD; ++i) {
            const float g = f32(rne(row[base + kHD + i]));
            std::memcpy(&o.gate[(qi + i) * 4], &g, 4);
          }
        } else if (!f.int8) {
          for (uint32_t i = 0; i < kHD; ++i) {
            const uint16_t b = rne(out[i]);
            std::memcpy(&o.q[(qi + i) * 2], &b, 2);
          }
        } else {
          kv8::rotate(out, y);
          if (f.i8s) {
            for (uint32_t i = 0; i < kHD; ++i) y[i] = f32(rne(y[i]));
            const float s = kv8::quantise_q(y, reinterpret_cast<int8_t*>(&o.q[qi]));
            std::memcpy(&o.qs[(size_t(m) * kQ + h) * 4], &s, 4);
          } else {
            for (uint32_t i = 0; i < kHD; ++i) {
              const uint16_t b = rne(y[i]);
              std::memcpy(&o.q[(qi + i) * 2], &b, 2);
            }
          }
        }
        continue;
      }
      const size_t r = size_t(c.row(c.pos + m)) * kKv + h;
      float vf[kHD];
      for (uint32_t i = 0; i < kHD; ++i) {
        out[i] = f32(rne(out[i]));
        vf[i] = f32(rne(row[V_OFF + size_t(h) * kHD + i]));
      }
      if (!f.int8) {
        for (uint32_t i = 0; i < kHD; ++i) {
          const uint16_t kb = rne(out[i]), vb = rne(vf[i]);
          std::memcpy(&o.k[(r * kHD + i) * 2], &kb, 2);
          std::memcpy(&o.v[(r * kHD + i) * 2], &vb, 2);
        }
        continue;
      }
      const uint16_t ks = kv8::encode(out, reinterpret_cast<int8_t*>(&o.k[r * kHD]));
      const uint16_t vs = kv8::encode(vf, reinterpret_cast<int8_t*>(&o.v[r * kHD]));
      std::memcpy(&o.ks[r * 2], &ks, 2);
      std::memcpy(&o.vs[r * 2], &vs, 2);
    }
  }
  return o;
}

// The first differing byte of each buffer, for the failure line.
std::string first_diff(const Out& a, const Out& b) {
  const char* names[] = {"attn_q", "q_scale", "attn_gate", "kv_k", "kv_v", "k_scale", "v_scale"};
  const std::vector<uint8_t>* x[] = {&a.q, &a.qs, &a.gate, &a.k, &a.v, &a.ks, &a.vs};
  const std::vector<uint8_t>* y[] = {&b.q, &b.qs, &b.gate, &b.k, &b.v, &b.ks, &b.vs};
  std::string s;
  for (int i = 0; i < 9; ++i) {
    size_t n = 0, at = 0;
    for (size_t j = 0; j < x[i]->size(); ++j)
      if ((*x[i])[j] != (*y[i])[j] && n++ == 0) at = j;
    if (n) s += std::string(" ") + names[i] + ": " + std::to_string(n) + " bytes, first at byte " + std::to_string(at);
  }
  return s;
}

bool check(Dev& d, const Form& f, uint32_t pos, uint32_t C, const std::vector<float>& rope) {
  const Case c = make_case(pos, C, f.paged, rope);
  const Out sg = run(d, f, true, c), old = run(d, f, false, c), ref = reference(f, c, sg);
  const bool same = sg == old, exact = sg == ref;
  std::string why;
  if (!same) why += " | PREP_SG vs PREP_SG=0:" + first_diff(sg, old);
  if (!exact) why += " | PREP_SG vs the host chain:" + first_diff(sg, ref);
  std::printf("%s pos %u C %u (%u..%u): PREP_SG vs PREP_SG=0 %s, vs the host chain %s%s\n", f.name.c_str(), pos, C, pos,
              pos + C - 1, same ? "bitwise" : "DIFFER", exact ? "bitwise" : "DIFFER", why.c_str());
  return same && exact;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: pf_attn_prep_sg_test <q-heads> <kv-heads> <variant>...\n");
    return 2;
  }
  kQ = uint32_t(std::atoi(argv[1]));
  kKv = uint32_t(std::atoi(argv[2]));
  Dev d;
  const std::vector<float> rope = rope_table(131072);
  int bad = 0;
  for (int i = 3; i < argc; ++i) {
    const Form f(argv[i]);
    for (const auto& [pos, C] : {std::pair{65280u, 512u}, std::pair{65536u, 64u}, std::pair{70000u, 37u},
                                 std::pair{131000u, 72u}, std::pair{65500u, 2048u}})
      bad += check(d, f, pos, C, rope) ? 0 : 1;
  }
  std::printf("pf_attn_prep_sg_test Q%uKV%u %s\n", kQ, kKv, bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}
