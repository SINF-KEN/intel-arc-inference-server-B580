#include "loader/loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <print>
#include <ranges>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/enum_reflect.h"
#include "common/json.h"
#include "common/parallel_for.h"
#include "common/repack.h"
#include "l0/cmdlist.h"
#include "loader/ab.h"
#include "loader/load_hash.h"
#include "loader/mtp_layout.h"
#include "loader/safetensors.h"
#include "loader/small_layout.h"
#include "loader/trained_context.h"
#include "loader/uploader.h"

namespace loader {

l0::Mem upload(l0::Context& ctx, l0::CmdList& imm, const void* src, size_t bytes) {
  l0::Mem mem(ctx, l0::MemKind::Device, bytes);
  imm.copy(mem.ptr(), src, bytes);
  return mem;
}
std::unique_ptr<l0::Mem> upload_u(l0::Context& ctx, l0::CmdList& imm, const void* src, size_t bytes) {
  return std::make_unique<l0::Mem>(upload(ctx, imm, src, bytes));
}

std::unique_ptr<DeviceWeight> upload_lm_head(l0::Context& ctx, l0::CmdList& imm, const uint16_t* w, uint32_t hidden,
                                             uint32_t vocab, bool int8, double& quant_seconds, size_t& bytes) {
  const model::GemvShape sh{hidden, vocab, 1, 0};
  if (int8) {
    const auto q0 = std::chrono::steady_clock::now();
    std::vector<int8_t> q(size_t(vocab) * hidden);
    std::vector<float> s(vocab);
    quantise_int8_tiled(w, hidden, vocab, q.data(), s.data());
    quant_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
    bytes += q.size() + s.size() * 4;
    return std::make_unique<DeviceWeight>(DeviceWeight{
        upload(ctx, imm, q.data(), q.size()), upload_u(ctx, imm, s.data(), s.size() * 4), sh, model::WeightKind::Int8});
  }
  std::vector<uint16_t> t(size_t(vocab) * hidden);
  common::repack_bf16_tiled(w, hidden, vocab, t.data());
  bytes += t.size() * 2;
  return std::make_unique<DeviceWeight>(
      DeviceWeight{upload(ctx, imm, t.data(), t.size() * 2), nullptr, sh, model::WeightKind::Bf16});
}

namespace {

using model::Qwen35;

// The per-layer small-tensor block offsets live in loader/small_layout.h - the
// one place they are defined, shared with model::LayerDesc::small_tensors (the
// table this file walks) and with kernels. Nothing here re-derives an
// offset or names a tensor: `load_small` executes the table, and both throw if
// the table and the header disagree.

// `W` - the read-per-token bytes with a bf16 lm_head - is the model
// descriptor's `doc_w`: Qwen3.8's is docs/03-models.md's byte
// accounting (measured 2026-08-24): 12.163 qweight + 0.760 scales + 0.052 bf16
// smalls + 2.543 lm_head = 15.519 GB.

// doc-03's `W` was measured over a checkpoint with a **bf16** `lm_head`. A
// checkpoint that packs it reads 0.675 GB there instead of
// 2.543, and that difference goes on the EXPECTED side of the cross-check as
// an itemised term - never into a widened tolerance, which is the same rule
// the padding and the fp32 widening follow.
// per model, K = hidden (Qwen3.8 in the comments).
size_t lm_head_bf16_bytes(const model::ModelDesc& d) {               // 2 542 796 800
  return size_t(d.hidden) * Qwen35::kVocab * 2;
}
size_t lm_head_int4_bytes(const model::ModelDesc& d) {
  return size_t(d.hidden) * Qwen35::kVocab / 2 +                     //   635 699 200
         size_t(d.hidden) * Qwen35::kVocab / 32;                     //    39 731 200
}

// Bytes this loader adds over the checkpoint's own bf16 by widening a tensor to
// fp32 at load. Itemised rather than hidden in a tolerance: the W cross-check
// adds exactly this to its expected side and the report prints the split.
struct Widen {
  size_t norm = 0;   // the RMSNorm family, stored fp32 (1 + w)
  size_t gdn = 0;    // conv1d, -exp(A_log), dt_bias - the fp32 recurrence
  size_t total() const { return norm + gdn; }
};

// ---------------------------------------------------------------------------
// Name mapping (requirement 1). The checkpoint carries three top-level
// namespaces; the model description knows only the language model's, with the
// prefix stripped, plus `lm_head` which is genuinely top level.
// ---------------------------------------------------------------------------
constexpr const char* kLmPrefix = "model.language_model.";

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

// Rebuilds the checkpoint name of a stripped (model-description) name: the
// prefix back on (`lm_head` is top level). Engine and checkpoint spell every
// other part of the name the same.
std::string ckpt_name(const std::string& stripped) {
  return starts_with(stripped, "lm_head") ? stripped : kLmPrefix + stripped;
}

bool has_suffix(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  return s.size() > n && s.compare(s.size() - n, n, suf) == 0;
}

// `self_attn.k_scale` / `self_attn.v_scale`: an fp8 KV cache's calibration (NameView).
bool is_kv_scale(const std::string& s) {
  return has_suffix(s, "self_attn.k_scale") || has_suffix(s, "self_attn.v_scale");
}

struct NameView {
  std::map<std::string, std::string> names;  // stripped -> checkpoint name
  std::set<std::string> consumed;            // stripped names actually loaded
  size_t mtp_skipped = 0, visual_skipped = 0, qzeros = 0, g_idx = 0;
  // compressed-tensors' fp8 KV-cache calibration (`self_attn.k_scale` / `v_scale`,
  // QuantConfig::ct_kv_cache_scheme): dropped by name - this engine's KV cache is bf16
  // or its own int8 - and counted, like qzeros.
  size_t kv_scales = 0;
  size_t top_level = 0;                      // names outside model.language_model.
};

// Every kept name is recorded under its stripped spelling here, once (the MTP
// head's top level); everything downstream binds these names only.
NameView build_view(const SafetensorsSet& set, bool keep_mtp) {
  NameView v;
  for (const auto& [name, info] : set.tensors()) {
    (void)info;
    if (starts_with(name, "model.visual.")) {          // no vision tower in v1
      ++v.visual_skipped;
    } else if (starts_with(name, "mtp.") && keep_mtp) {   // kept on request
      v.names.emplace(name, name);                          // top-level
    } else if (starts_with(name, "mtp.")) {            // no speculation unless asked
      // The RTN checkpoint's `mtp.*` are 29 tensors in their own shard
      // (`model_extra_tensors.safetensors`, pointed at by the index like any
      // other) and 8 of them are int4 rather than the published checkpoint's
      // all-bf16 15. Skipping is by NAME, before the shard matters: the file is
      // mmapped and its header parsed because the index names it, and then
      // nothing in it is ever read. It is counted here, so it lands in the
      // report's `mtp` figure and can never land in `unconsumed`.
      ++v.mtp_skipped;
    } else if (starts_with(name, kLmPrefix)) {
      std::string stripped = name.substr(std::strlen(kLmPrefix));
      if (has_suffix(stripped, ".qzeros")) ++v.qzeros;
      if (has_suffix(stripped, ".g_idx")) ++v.g_idx;
      if (is_kv_scale(stripped)) ++v.kv_scales;
      v.names.emplace(std::move(stripped), name);
    } else {
      // lm_head - `.weight` on the published checkpoint, `.qweight`/`.qzeros`/
      // `.scales` on one that packed it. The drop counters cover this branch
      // too, so an int4 head's qzeros are reported as dropped rather than
      // silently missing from the tally.
      if (has_suffix(name, ".qzeros")) ++v.qzeros;
      if (has_suffix(name, ".g_idx")) ++v.g_idx;
      ++v.top_level;
      v.names.emplace(name, name);
    }
  }
  return v;
}

const TensorInfo& take(NameView& v, const SafetensorsSet& set, const std::string& stripped) {
  auto it = v.names.find(stripped);
  if (it == v.names.end())
    throw std::runtime_error("checkpoint has no tensor '" + stripped + "' (engine name; the " +
                             "checkpoint spelling is the model's name map run backwards)");
  v.consumed.insert(stripped);
  return set.tensors().at(it->second);
}

// ---------------------------------------------------------------------------
// Small tensors: the model description's table is walked, never second-guessed.
// ---------------------------------------------------------------------------

// The device element size implied by a bake kind. small_layout.h's block
// offsets are derived from these, and load_small's bounds check pins the two
// together - a table entry that would overrun its block throws by name.
size_t bake_elem_bytes(model::SmallBake b) {
  return b == model::SmallBake::PlainBf16 ? 2 : 4;
}
size_t src_elem_bytes(const model::SmallTensor& t) {
  return std::strcmp(t.dtype, "F32") == 0 ? 4 : 2;
}

// The source bytes of one table entry, with the dtype and the exact element
// count the model description declares enforced by name.
const uint8_t* small_src(NameView& v, const SafetensorsSet& set, const std::string& full,
                         const model::SmallTensor& t) {
  const TensorInfo& info = take(v, set, full);
  if (info.dtype != t.dtype)
    throw std::runtime_error("tensor '" + full + "': dtype " + info.dtype + ", expected " +
                             t.dtype);
  const size_t esz = src_elem_bytes(t);
  if (set.bytes(info) != size_t(t.elems) * esz)
    throw std::runtime_error("tensor '" + full + "': " + std::to_string(set.bytes(info) / esz) +
                             " elements, expected " + std::to_string(t.elems));
  const uint8_t* p = set.data(info);
  check_align(p, esz, full);
  return p;
}

// The bakes themselves (docs/13-loader.md "What the loader bakes in").
void bake_small(const model::SmallTensor& t, const uint8_t* src, uint8_t* dst, Widen& widen) {
  const size_t n = t.elems;
  const uint16_t* w = reinterpret_cast<const uint16_t*>(src);
  std::vector<float> f;
  switch (t.bake) {
    case model::SmallBake::PlainBf16:
      // RMSNormGated: plain w, and bf16 - the reference's own parameter dtype
      // is bf16 and it multiplies in the bf16 domain, so widening would move
      // away from the oracle rather than towards it.
      std::memcpy(dst, src, n * 2);
      return;
    case model::SmallBake::OnePlusWFp32:
      // Gemma-style RMSNorm: x*rsqrt(mean(x^2)+eps)*(1 + w). The reference does
      // the whole product in fp32, so the `+1` is added in fp32 and STORED
      // fp32 - no cast back to bf16, which removes a rounding the oracle never
      // had (up to 0.39% on a multiplier near 1)..
      f.resize(n);
      for (size_t i = 0; i < n; ++i) f[i] = 1.0f + common::bf16_to_f32(w[i]);
      widen.norm += n * 2;
      break;
    case model::SmallBake::NegExpFp32:
      // The GDN decay is only ever used as exp(g) with
      // g = -exp(A_log) * softplus(a + dt_bias): the exp is a per-head
      // constant, hoisted out of 48 layers x every token.
      f.resize(n);
      for (size_t i = 0; i < n; ++i) f[i] = -std::exp(common::bf16_to_f32(w[i]));
      widen.gdn += n * 2;
      break;
    case model::SmallBake::RawFp32Widen:
      // The recurrence and the 4-tap depthwise conv accumulate in fp32:
      // widening once at load saves a convert per tap per token.
      f.resize(n);
      for (size_t i = 0; i < n; ++i) f[i] = common::bf16_to_f32(w[i]);
      widen.gdn += n * 2;
      break;
    case model::SmallBake::RawFp32:
      std::memcpy(dst, src, n * 4);   // already fp32 in the checkpoint
      return;
  }
  std::memcpy(dst, f.data(), n * 4);
}

const char* id_name(model::LinearId id) {
  return id == model::LinearId::kCount ? "?" : common::enum_name(id);   // kCount: the table size, not a linear
}

// Host staging, allocated once and reused, and sized from the linears this
// load will actually repack - **which is not a constant across checkpoints**.
// With a bf16 `lm_head` the largest int4 linear is `gate‖up` (2176 n-tiles x
// 80 k-groups x 136 u32 = 94.7 MB) and the bf16 tile buffer must hold
// `lm_head`'s 2.54 GB. With an int4 `lm_head` the two swap places: the int4
// buffer has to hold 15520 x 80 x 136 u32 = **675.4 MB** - 7.1x `gate‖up`, the
// largest int4 tensor this repack has ever seen - and the bf16 tile buffer
// only ever holds `a‖b` at [128][5120], 1.3 MB. Sizing both for the maximum
// would cost 2.5 GB of host RSS for nothing.
//
// The staging bound is not the only place that has to hold: `load_linear`
// throws by name if a linear does not fit what it was given, which is what
// turns a mis-sized buffer into a message instead of a heap overrun.
struct Staging {
  std::vector<int8_t> i8;           // the int8 lm_head, tiled (lm_head_int8.h)
  std::vector<float> i8_scales;     // its fp32 row scales
  std::vector<uint32_t> i4;
  std::vector<uint16_t> i4_scales;
  std::vector<uint16_t> bf_src;
  std::vector<uint16_t> bf_tiled;
};

// The int4 weight staging words one linear needs. Layout 0 keeps the GPTQ
// [K/8][N] words; layout 1 builds n-tiles x k-groups x 136 words, including
// its inline scales.
size_t int4_words(const model::GemvShape& s) {
  return s.layout == 0 ? size_t(s.K / 8) * s.N
                       : size_t(s.N / 16) * (s.K / 64) * 136;
}
size_t int4_scale_elems(const model::GemvShape& s) {
  return s.layout == 0 ? size_t(s.K / 64) * s.N : 0;
}

// the repacks on the cores, cut by output tiles (int4 layout 1, bf16) or by K groups (int4 layout 0): each
// piece writes its own bytes, so the result is the one-thread repack's.
constexpr size_t kRepackPieces = 64;
void repack_int4(const model::GemvShape& sh, const std::vector<common::ColSource>& cols, uint32_t* words,
                 uint16_t* scales) {
  const uint32_t G = sh.K / 64;
  if (sh.layout == 0) {
    const uint32_t per = uint32_t((G + kRepackPieces - 1) / kRepackPieces);
    common::parallel_for((G + per - 1) / per, 0, [&](size_t i) {
      const uint32_t g0 = uint32_t(i) * per, g1 = std::min(G, g0 + per);
      std::vector<common::ColSource> c = cols;
      for (common::ColSource& x : c) {
        x.qweight += size_t(g0) * 8 * x.n_part;
        x.scales += size_t(g0) * x.n_part;
      }
      common::repack_int4_layout0_cols((g1 - g0) * 64, sh.N, c, words + size_t(g0) * 8 * sh.N,
                                       scales + size_t(g0) * sh.N);
    });
    return;
  }
  const uint32_t NT = sh.N / 16, per = uint32_t((NT + kRepackPieces - 1) / kRepackPieces);
  common::parallel_for((NT + per - 1) / per, 0, [&](size_t i) {
    const uint32_t t0 = uint32_t(i) * per, t1 = std::min(NT, t0 + per);
    const std::vector<common::ColSource> c(cols.begin() + size_t(t0) * 16, cols.begin() + size_t(t1) * 16);
    common::repack_int4_layout1_cols(sh.K, (t1 - t0) * 16, c, words + size_t(t0) * G * 136);
  });
}
void repack_bf16(const uint16_t* w, uint32_t K, uint32_t N, uint16_t* out) {
  const uint32_t NT = N / 16, per = uint32_t((NT + kRepackPieces - 1) / kRepackPieces);
  common::parallel_for((NT + per - 1) / per, 0, [&](size_t i) {
    const uint32_t n0 = uint32_t(i) * per * 16, n1 = std::min(N, n0 + per * 16);
    common::repack_bf16_tiled(w + size_t(n0) * K, K, n1 - n0, out + size_t(n0) * K);
  });
}

// One fused linear: classify every part, check the preconditions the repack
// helpers document but cannot check (Task-3 review minor, closed here at the
// first real consumer - these run in release too, load is one-shot), repack
// into staging and upload with a single copy.
DeviceWeight load_linear(Uploader& up, const SafetensorsSet& set,
                         NameView& view, const std::string& layer_prefix,
                         const model::FusedLinear& fl, Staging& st, LoadReport& rep) {
  const model::GemvShape& sh = fl.shape;
  const std::string id = std::string(id_name(fl.id)) + " (" + layer_prefix + fl.parts[0] + ")";
  if (sh.K % 64 != 0 || sh.N % 16 != 0)
    throw std::runtime_error(id + ": shape K=" + std::to_string(sh.K) + " N=" +
                             std::to_string(sh.N) + " violates K%64==0, N%16==0");
  // `layout` is meaningful for int4 only - bf16 rows carry 0 as a documented
  // filler. Both supported int4 layouts have explicit paths below; rejecting
  // any other value here prevents it from silently taking layout 1's bytes.
  if (fl.kind == model::WeightKind::Int4 && sh.layout > 1)
    throw std::runtime_error(id + ": unsupported int4 layout " + std::to_string(sh.layout));

  std::vector<LinearSrc> srcs;
  for (const std::string& part : fl.parts) {
    // classify() checks the alignment of every pointer it casts (M6).
    LinearSrc s = LinearSrc::classify(set, ckpt_name(layer_prefix + part));
    const bool int4 = s.kind == WKind::Int4;
    if (int4 != (fl.kind == model::WeightKind::Int4))
      throw std::runtime_error(id + ": part '" + part + "' is " + (int4 ? "int4" : "bf16") +
                               " but the model description says " +
                               (fl.kind == model::WeightKind::Int4 ? "int4" : "bf16") +
                               " - the checkpoint's dynamic exclusions moved");
    for (const std::string& suffix : s.suffixes()) view.consumed.insert(layer_prefix + part + suffix);
    srcs.push_back(s);
  }
  uint32_t n_sum = 0;
  for (const auto& [part_src, part] : std::views::zip(srcs, fl.parts)) {
    if (part_src.K != sh.K)
      throw std::runtime_error(id + ": part '" + part + "' has K=" + std::to_string(part_src.K) +
                               ", the shape table says " + std::to_string(sh.K));
    n_sum += part_src.N;
  }
  // `pad_n` is the model description's *unpadded* N - the columns the checkpoint
  // actually ships; 0 means "no padding, the parts fill shape.N exactly".
  const uint32_t n_want = fl.pad_n != 0 ? fl.pad_n : sh.N;
  if (n_sum != n_want)
    throw std::runtime_error(id + ": parts sum to N=" + std::to_string(n_sum) + ", the model " +
                             "description says " + std::to_string(n_want) + " (zero-padded to " +
                             std::to_string(sh.N) + ")");
  if (n_sum > sh.N)
    throw std::runtime_error(id + ": unpadded N=" + std::to_string(n_sum) + " exceeds shape N=" +
                             std::to_string(sh.N));

  if (fl.kind == model::WeightKind::Int4) {
    // The column map (loader/ab.h): Concat or Interleave16 over the parts, and
    // the one padded int4 row, a checkpoint's int4 a||b - zero columns to shape.N.
    Int4Pad pad;
    const std::vector<common::ColSource> cols = int4_row_cols(fl, srcs, pad, id);
    const size_t words = int4_words(sh);
    if (words > st.i4.size())
      throw std::runtime_error(id + ": " + std::to_string(words * 4) +
                               " bytes exceeds the int4 staging buffer");
    const size_t scale_elems = int4_scale_elems(sh);
    if (scale_elems > st.i4_scales.size())
      throw std::runtime_error(id + ": " + std::to_string(scale_elems * 2) +
                               " bytes exceeds the layout-0 scale staging buffer");
    repack_int4(sh, cols, st.i4.data(), st.i4_scales.data());
    // The 136-u32 tile is 128 u32 of nibbles + 8 u32 of scales, so the two
    // buckets below add up to exactly the bytes uploaded. `lm_head` keeps its
    // OWN bucket in both kinds - it is the one row whose format the checkpoint
    // chooses, so the report has to show it separately for the two to be
    // comparable at all, and the W cross-check adjusts exactly this line.
    // A padded row's zero columns (nibbles and scales) are `pad`, as a bf16 row's zero
    // rows are; n_sum == sh.N on every other int4 row, so their buckets are unchanged.
    if (fl.id == model::LinearId::LmHead) {
      rep.lm_head_bytes += size_t(sh.K) * sh.N / 2 + size_t(sh.K) * sh.N / 32;
    } else {
      rep.int4_bytes += size_t(sh.K) * n_sum / 2;
      rep.scale_bytes += size_t(sh.K) * n_sum / 32;
      rep.pad_bytes += size_t(sh.K) * (sh.N - n_sum) / 2 + size_t(sh.K) * (sh.N - n_sum) / 32;
    }
    l0::Mem weight = up.upload(st.i4.data(), words * 4);
    std::unique_ptr<l0::Mem> scales;
    if (sh.layout == 0)
      scales = std::make_unique<l0::Mem>(
          up.upload(st.i4_scales.data(), scale_elems * sizeof(uint16_t)));
    return {std::move(weight), std::move(scales), sh, fl.kind};
  }

  if (fl.kind == model::WeightKind::Int8) {
    // only `lm_head`, one bf16 part, quantised on the host into the
    // tiled int8 layout gemv_i8w reads plus an fp32 scale per row.
    if (fl.id != model::LinearId::LmHead || srcs.size() != 1 || n_sum != sh.N)
      throw std::runtime_error(id + ": int8 is implemented for the unpadded lm_head only");
    if (size_t(sh.N) * sh.K > st.i8.size() || sh.N > st.i8_scales.size())
      throw std::runtime_error(id + ": exceeds the int8 staging buffer");
    const auto q0 = std::chrono::steady_clock::now();
    quantise_int8_tiled(srcs[0].weight, sh.K, sh.N, st.i8.data(), st.i8_scales.data());
    rep.lm_head_quant_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
    rep.lm_head_bytes += lm_head_int8_bytes(sh.K, sh.N);
    l0::Mem weight = up.upload(st.i8.data(), size_t(sh.N) * sh.K);
    auto scales = std::make_unique<l0::Mem>(
        up.upload(st.i8_scales.data(), size_t(sh.N) * sizeof(float)));
    return {std::move(weight), std::move(scales), sh, fl.kind};
  }

  const size_t elems = size_t(sh.N) * sh.K;
  if (elems > st.bf_tiled.size())
    throw std::runtime_error(id + ": " + std::to_string(elems * 2) +
                             " bytes exceeds the bf16 staging buffer");
  if (fl.fuse == model::Fuse::Single && n_sum == sh.N) {
    // lm_head: no concat, no padding - tile straight out of the mmap.
    repack_bf16(srcs[0].weight, sh.K, sh.N, st.bf_tiled.data());
  } else {
    // a‖b: two [48][5120] parts stacked to [96][5120], zero rows to [128][5120].
    if (elems > st.bf_src.size())
      throw std::runtime_error(id + ": row-major concat exceeds the bf16 source buffer");
    std::memset(st.bf_src.data(), 0, elems * 2);
    size_t row = 0;
    for (const LinearSrc& s : srcs) {
      std::memcpy(st.bf_src.data() + row * sh.K, s.weight, size_t(s.N) * sh.K * 2);
      row += s.N;
    }
    repack_bf16(st.bf_src.data(), sh.K, sh.N, st.bf_tiled.data());
  }
  if (fl.id == model::LinearId::LmHead)
    rep.lm_head_bytes += size_t(n_sum) * sh.K * 2;
  else
    rep.bf16_linear_bytes += size_t(n_sum) * sh.K * 2;
  rep.pad_bytes += size_t(sh.N - n_sum) * sh.K * 2;
  return {up.upload(st.bf_tiled.data(), elems * 2), nullptr, sh, fl.kind};
}

// an int4 a||b's bf16 copy for prefill (loader/ab.h) - the same parts
// load_linear just repacked (it checked them), the same column map, dequantised by the
// prefill dequant's arithmetic and tiled for pf_ab_proj. Read by nothing on decode.
DeviceWeight load_ab_prefill(Uploader& up, const SafetensorsSet& set,
                             const std::string& layer_prefix, const model::FusedLinear& fl,
                             LoadReport& rep) {
  const std::string id = "AB prefill copy (" + layer_prefix + fl.parts[0] + ")";
  std::vector<LinearSrc> srcs;
  for (const std::string& part : fl.parts)
    srcs.push_back(LinearSrc::classify(set, ckpt_name(layer_prefix + part)));
  Int4Pad pad;
  const std::vector<common::ColSource> cols = int4_row_cols(fl, srcs, pad, id);
  const model::GemvShape sh{fl.shape.K, fl.shape.N, 1, 0};
  std::vector<uint16_t> tiled(size_t(sh.N) * sh.K);
  dequant_int4_bf16_tiled(sh, cols, tiled.data());
  rep.ab_prefill_bytes += tiled.size() * 2;
  return {up.upload(tiled.data(), tiled.size() * 2), nullptr, sh, model::WeightKind::Bf16};
}

// Everything in a layer that is not a GEMV weight, packed into the two blocks
// of loader/small_layout.h. This function knows no tensor names and no offsets:
// it walks model::LayerDesc::small_tensors, which carries both (fix I3). The
// two throws below are what fires if the table and the header disagree.
SmallTensors load_small(Uploader& up, const SafetensorsSet& set,
                        NameView& view, const model::ModelDesc& desc,
                        const model::LayerDesc& ld, LoadReport& rep, Widen& widen) {
  const std::string lp = Qwen35::layer_prefix(ld.index);
  const SmallLayout sl = desc.small_layout();
  const size_t kind_bytes = ld.kind == model::LayerKind::FA ? kFaBlockBytes : sl.gdn_block_bytes;
  std::vector<uint8_t> norms(sl.norms_block_bytes, 0), kind(kind_bytes, 0);
  size_t filled_norms = 0, filled_kind = 0;

  for (const model::SmallTensor& t : ld.small_tensors) {
    const bool in_norms = t.block == model::SmallBlock::Norms;
    std::vector<uint8_t>& dst = in_norms ? norms : kind;
    const size_t bytes = size_t(t.elems) * bake_elem_bytes(t.bake);
    if (size_t(t.offset) + bytes > dst.size())
      throw std::runtime_error(
          "small tensor '" + lp + t.name + "': " + std::to_string(bytes) + " B at offset " +
          std::to_string(t.offset) + " overruns its " + std::to_string(dst.size()) +
          "-byte block - model::LayerDesc::small_tensors and loader/small_layout.h disagree");
    bake_small(t, small_src(view, set, lp + t.name, t), dst.data() + t.offset, widen);
    (in_norms ? filled_norms : filled_kind) += bytes;
  }
  if (filled_norms != norms.size() || filled_kind != kind.size())
    throw std::runtime_error(
        "layer " + std::to_string(ld.index) + ": the small-tensor table fills " +
        std::to_string(filled_norms) + "/" + std::to_string(norms.size()) + " norms B and " +
        std::to_string(filled_kind) + "/" + std::to_string(kind.size()) +
        " kind-block B - every byte of a block must have an owner");

  rep.small_bytes += norms.size() + kind.size();
  return {up.upload(norms.data(), norms.size()),
          up.upload(kind.data(), kind.size())};
}

// the MTP head. The published checkpoint ships exactly 15 bf16
// `mtp.*` tensors (docs/03-models.md); anything else (the RTN checkpoint's 29,
// 8 of them int4) is refused by name rather than half-loaded. The linears are
// laid out for gemv_bf16 (common::repack_bf16_tiled) with the main model's
// fusions: q||k||v concatenated like the FA layers' Qkv, gate/up interleaved in
// 16-column blocks like GateUp (prep_silu_mul's gflat/uflat).
std::unique_ptr<MtpHead> load_mtp(Uploader& up, const SafetensorsSet& set,
                                  NameView& view, const model::ModelDesc& desc, LoadReport& rep,
                                  Widen& widen) {
  if (desc.mtp_intermediate == 0)
    throw std::runtime_error(desc.name + ": the descriptor names no MTP head FFN");
  size_t n_mtp = 0;
  for (const auto& [name, info] : set.tensors()) {
    (void)info;
    n_mtp += starts_with(name, "mtp.");
  }
  if (n_mtp != kMtpTensors)
    throw std::runtime_error("the MTP head must be the published checkpoint's " +
                             std::to_string(kMtpTensors) + " bf16 mtp.* tensors; this one has " +
                             std::to_string(n_mtp));
  // One bf16 [rows][K] tensor, checked by name, dtype and shape.
  auto tensor = [&](const std::string& name, uint32_t rows, uint32_t K) {
    const TensorInfo info = take(view, set, name);
    const bool ok = info.dtype == "BF16" &&
                    (K == 0 ? info.shape.size() == 1 && info.shape[0] == rows
                            : info.shape.size() == 2 && info.shape[0] == rows && info.shape[1] == K);
    if (!ok)
      throw std::runtime_error("MTP tensor '" + name + "': expected BF16 [" + std::to_string(rows) +
                               (K ? "][" + std::to_string(K) : std::string()) + "], got " +
                               info.dtype);
    rep.mtp_checkpoint_bytes += set.bytes(info);
    ++rep.mtp_tensors;
    const uint8_t* p = set.data(info);
    check_align(p, 2, name);
    return reinterpret_cast<const uint16_t*>(p);
  };
  std::vector<uint16_t> rows_buf, tiled;
  // parts stacked row-major ([N][K]), or interleaved in 16-row blocks, then tiled.
  auto linear = [&](const std::vector<std::string>& parts, const std::vector<uint32_t>& ns,
                    uint32_t K, bool interleave16) {
    uint32_t N = 0;
    for (uint32_t n : ns) N += n;
    const size_t elems = size_t(N) * K;
    rows_buf.assign(elems, 0);
    tiled.resize(elems);
    std::vector<const uint16_t*> src;
    for (const auto& [part, part_n] : std::views::zip(parts, ns)) src.push_back(tensor(part, part_n, K));
    if (interleave16) {
      for (uint32_t r = 0; r < N; ++r) {
        const uint32_t blk = r / 32, in = r % 32;
        const uint16_t* s = src[in < 16 ? 0 : 1] + (size_t(blk) * 16 + in % 16) * K;
        std::memcpy(rows_buf.data() + size_t(r) * K, s, size_t(K) * 2);
      }
    } else {
      size_t row = 0;
      for (const auto& [part_rows, part_n] : std::views::zip(src, ns)) {
        std::memcpy(rows_buf.data() + row * K, part_rows, size_t(part_n) * K * 2);
        row += part_n;
      }
    }
    repack_bf16(rows_buf.data(), K, N, tiled.data());
    rep.mtp_bytes += elems * 2;
    return DeviceWeight{up.upload(tiled.data(), elems * 2), nullptr,
                        model::GemvShape{K, N, 1, 0}, model::WeightKind::Bf16};
  };
  const std::string L = "mtp.layers.0.";
  // The head's shapes are the descriptor's: its own MLP width
  // `mtp_intermediate` is 17408 on Qwen3.8; the attention follows the main model's
  // heads. Qwen3.8's numbers in the comments.
  const uint32_t H = desc.hidden, I = desc.mtp_intermediate, KV = desc.fa_kv_n();
  DeviceWeight fc = linear({"mtp.fc.weight"}, {H}, 2 * H, false);          // 5120 x 10240
  DeviceWeight qkv = linear({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight",
                             L + "self_attn.v_proj.weight"},
                            {desc.fa_q_proj_n(), KV, KV}, H, false);        // 12288, 1024, 1024
  DeviceWeight o =
      linear({L + "self_attn.o_proj.weight"}, {H}, desc.fa_value_dim(), false);   // K 6144
  auto gate_up = std::make_unique<DeviceWeight>(
      linear({L + "mlp.gate_proj.weight", L + "mlp.up_proj.weight"}, {I, I}, H, true));  // 17408
  auto down = std::make_unique<DeviceWeight>(linear({L + "mlp.down_proj.weight"}, {H}, I, false));
  auto h = std::make_unique<MtpHead>(MtpHead{
      std::move(fc), std::move(qkv), std::move(o), std::move(gate_up), std::move(down),
      l0::Mem(up.ctx(), l0::MemKind::Device, mtp_norms_bytes(desc)),
      l0::Mem(up.ctx(), l0::MemKind::Device, kFaBlockBytes)});
  // The RMSNorms, baked like every other (1 + w) fp32 norm.
  std::vector<uint8_t> norms(mtp_norms_bytes(desc)), fa(kFaBlockBytes);
  const std::pair<const char*, MtpNorm> nrm[] = {
      {"mtp.pre_fc_norm_embedding.weight", kMtpNormPreE},
      {"mtp.pre_fc_norm_hidden.weight", kMtpNormPreH},
      {"mtp.layers.0.input_layernorm.weight", kMtpNormInput},
      {"mtp.layers.0.post_attention_layernorm.weight", kMtpNormPost},
      {"mtp.norm.weight", kMtpNormFinal}};
  for (const auto& [name, row] : nrm) {
    const size_t off = mtp_norm_off(desc, row);
    const model::SmallTensor d{name, H, "BF16", model::SmallBlock::Norms,
                               uint32_t(off), model::SmallBake::OnePlusWFp32};
    bake_small(d, reinterpret_cast<const uint8_t*>(tensor(name, H, 0)), norms.data() + off,
               widen);
  }
  for (const auto& [name, off] :
       {std::pair<std::string, size_t>{L + "self_attn.q_norm.weight", kFaOffQNorm},
        std::pair<std::string, size_t>{L + "self_attn.k_norm.weight", kFaOffKNorm}}) {
    const model::SmallTensor d{name, model::Qwen35::kFaHeadDim, "BF16", model::SmallBlock::Kind,
                               uint32_t(off), model::SmallBake::OnePlusWFp32};
    bake_small(d, reinterpret_cast<const uint8_t*>(tensor(name, model::Qwen35::kFaHeadDim, 0)),
               fa.data() + off, widen);
  }
  up.copy(h->norms.ptr(), norms.data(), norms.size());
  up.copy(h->fa.ptr(), fa.data(), fa.size());
  rep.mtp_bytes += norms.size() + fa.size();
  // What was read: exactly the 15 bf16 tensors.
  if (rep.mtp_tensors != desc.mtp_checkpoint_tensors() ||
      rep.mtp_checkpoint_bytes != desc.mtp_checkpoint_bytes())
    throw std::runtime_error("the MTP head consumed " + std::to_string(rep.mtp_tensors) +
                             " tensors / " + std::to_string(rep.mtp_checkpoint_bytes) +
                             " B, expected " + std::to_string(desc.mtp_checkpoint_tensors()) +
                             " / " + std::to_string(desc.mtp_checkpoint_bytes()));
  if (rep.mtp_bytes != mtp_head_bytes(desc))
    throw std::logic_error("loader: the MTP head allocated " + std::to_string(rep.mtp_bytes) +
                           " B, not the " + std::to_string(mtp_head_bytes(desc)) +
                           " B loader::mtp_head_bytes() plans");
  return h;
}

// cos/sin[p][0..1][i] for the 64 rotary dims (partial_rotary_factor 0.25 of
// head_dim 256), i < 32. Text-mode interleaved mRoPE copies one position id
// onto every frequency stream, so this is plain RoPE (docs/03 "Layer math").
std::vector<float> rope_table(uint32_t max_len) {
  const uint32_t half = Qwen35::kRotaryDim / 2;
  std::vector<float> t(size_t(max_len) * 2 * half);
  std::vector<double> inv(half);
  for (uint32_t i = 0; i < half; ++i)
    inv[i] = std::pow(Qwen35::kRopeTheta, -2.0 * double(i) / double(Qwen35::kRotaryDim));
  for (uint32_t p = 0; p < max_len; ++p)
    for (uint32_t i = 0; i < half; ++i) {
      const double a = double(p) * inv[i];
      t[(size_t(p) * 2 + 0) * half + i] = float(std::cos(a));
      t[(size_t(p) * 2 + 1) * half + i] = float(std::sin(a));
    }
  return t;
}

// load() and set_max_len()'s one bound. `trained` 0 = config.json
// declares no max_position_embeddings: nothing to hold max_len to.
void check_max_len(const model::ModelDesc& desc, uint32_t max_len, uint32_t trained) {
  if (max_len == 0) throw std::runtime_error(desc.name + ": max_len 0 is not a model length");
  if (trained != 0 && max_len > trained)
    throw std::runtime_error(
        desc.name + ": max_len " + std::to_string(max_len) + " exceeds the trained context " +
        std::to_string(trained) + " (config.json max_position_embeddings) - positions past it "
        "are RoPE angles the model never saw");
}

// --- one card's slice (loader.h, load_tp) ----------------------------------------------------------------

// One card's slice of a fused linear: the ONE-card row's column map (load_linear's), cut to the card's columns
// (column-parallel) or its K rows (row-parallel), repacked at the card's shape. Same repack, same buckets, same
// upload as load_linear; nothing is dequantised or re-quantised except the int8 head, which is quantised per row
// (so a card's rows are the one-card rows' bytes).
DeviceWeight load_linear_tp(Uploader& up, const SafetensorsSet& set, NameView& view,
                            const std::string& layer_prefix, const model::ModelDesc& one,
                            const model::FusedLinear& one_row, const model::FusedLinear& fl, uint32_t rank,
                            Staging& st, LoadReport& rep) {
  const model::GemvShape& sh = fl.shape;
  const std::string id = std::string(id_name(fl.id)) + " (" + layer_prefix + fl.parts[0] + ", TP card " +
                         std::to_string(rank) + ")";
  if (one_row.parts != fl.parts || one_row.fuse != fl.fuse)
    throw std::logic_error(id + ": the per-card row is not the one-card row's slice");
  std::vector<LinearSrc> srcs;
  for (const std::string& part : fl.parts) {
    LinearSrc s = LinearSrc::classify(set, ckpt_name(layer_prefix + part));
    const bool int4 = s.kind == WKind::Int4;
    if (int4 != (fl.kind == model::WeightKind::Int4))
      throw std::runtime_error(id + ": part '" + part + "' is " + (int4 ? "int4" : "bf16") +
                               " but the model description says otherwise");
    if (s.K != one_row.shape.K)
      throw std::runtime_error(id + ": part '" + part + "' has K=" + std::to_string(s.K) + ", the one-card row " +
                               std::to_string(one_row.shape.K));
    for (const std::string& suffix : s.suffixes()) view.consumed.insert(layer_prefix + part + suffix);
    srcs.push_back(s);
  }
  const bool rowp = tp_row_parallel(fl.id);
  if (rowp ? (sh.K * model::kTpSize != one_row.shape.K || sh.N != one_row.shape.N)
           : (sh.K != one_row.shape.K))
    throw std::logic_error(id + ": the per-card shape is not a half of the one-card row");

  if (fl.kind == model::WeightKind::Int4) {
    if (fl.id == model::LinearId::AB)
      throw std::runtime_error(id + ": an int4 a||b is not split for TP (Qwen3.8's exports keep it bf16)");
    Int4Pad pad;
    const std::vector<common::ColSource> full = int4_row_cols(one_row, srcs, pad, id);
    std::vector<common::ColSource> cols;
    if (rowp) {
      // The card's K rows: qweight is [K/8][n_part] words, scales [K/64][n_part] f16.
      for (common::ColSource c : full) {
        c.qweight += size_t(rank) * (sh.K / 8) * c.n_part;
        c.scales += size_t(rank) * (sh.K / 64) * c.n_part;
        cols.push_back(c);
      }
    } else {
      for (uint32_t i : tp_columns(one, fl.id, rank)) cols.push_back(full.at(i));
    }
    if (cols.size() != sh.N)
      throw std::logic_error(id + ": " + std::to_string(cols.size()) + " columns for N=" + std::to_string(sh.N));
    const size_t words = int4_words(sh), scale_elems = int4_scale_elems(sh);
    if (words > st.i4.size() || scale_elems > st.i4_scales.size())
      throw std::runtime_error(id + ": exceeds the int4 staging buffers");
    repack_int4(sh, cols, st.i4.data(), st.i4_scales.data());
    if (fl.id == model::LinearId::LmHead) {
      rep.lm_head_bytes += size_t(sh.K) * sh.N / 2 + size_t(sh.K) * sh.N / 32;
    } else {
      rep.int4_bytes += size_t(sh.K) * sh.N / 2;
      rep.scale_bytes += size_t(sh.K) * sh.N / 32;
    }
    l0::Mem weight = up.upload(st.i4.data(), words * 4);
    std::unique_ptr<l0::Mem> scales;
    if (sh.layout == 0)
      scales = std::make_unique<l0::Mem>(up.upload(st.i4_scales.data(), scale_elems * sizeof(uint16_t)));
    return {std::move(weight), std::move(scales), sh, fl.kind};
  }
  if (fl.kind == model::WeightKind::Int8) {
    // The head's vocabulary half: rows [rank x N, + N) of the bf16 [V][K] tensor, quantised per row.
    if (fl.id != model::LinearId::LmHead || srcs.size() != 1 || srcs[0].N != one_row.shape.N)
      throw std::runtime_error(id + ": int8 is implemented for the unpadded lm_head only");
    if (size_t(sh.N) * sh.K > st.i8.size() || sh.N > st.i8_scales.size())
      throw std::runtime_error(id + ": exceeds the int8 staging buffer");
    const auto q0 = std::chrono::steady_clock::now();
    quantise_int8_tiled(srcs[0].weight + size_t(rank) * sh.N * sh.K, sh.K, sh.N, st.i8.data(), st.i8_scales.data());
    rep.lm_head_quant_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
    rep.lm_head_bytes += lm_head_int8_bytes(sh.K, sh.N);
    l0::Mem weight = up.upload(st.i8.data(), size_t(sh.N) * sh.K);
    auto scales = std::make_unique<l0::Mem>(up.upload(st.i8_scales.data(), size_t(sh.N) * sizeof(float)));
    return {std::move(weight), std::move(scales), sh, fl.kind};
  }
  const size_t elems = size_t(sh.N) * sh.K;
  if (elems > st.bf_tiled.size() || elems > st.bf_src.size())
    throw std::runtime_error(id + ": exceeds the bf16 staging buffers");
  size_t real = 0;
  if (fl.id == model::LinearId::LmHead) {
    repack_bf16(srcs[0].weight + size_t(rank) * sh.N * sh.K, sh.K, sh.N, st.bf_tiled.data());
    real = sh.N;
    rep.lm_head_bytes += real * sh.K * 2;
  } else {
    // a||b: the card's v-heads' rows of each part, stacked, zero rows to the padded N (load_linear's form).
    std::memset(st.bf_src.data(), 0, elems * 2);
    for (const LinearSrc& s : srcs) {
      const uint32_t n = s.N / model::kTpSize;
      std::memcpy(st.bf_src.data() + real * sh.K, s.weight + size_t(rank) * n * sh.K, size_t(n) * sh.K * 2);
      real += n;
    }
    if (real != fl.pad_n) throw std::logic_error(id + ": " + std::to_string(real) + " real rows, not pad_n");
    repack_bf16(st.bf_src.data(), sh.K, sh.N, st.bf_tiled.data());
    rep.bf16_linear_bytes += real * sh.K * 2;
  }
  rep.pad_bytes += size_t(sh.N - real) * sh.K * 2;
  return {up.upload(st.bf_tiled.data(), elems * 2), nullptr, sh, fl.kind};
}

// load_small's walk over the card's table: a sliced tensor is gathered from the one-card source by
// tp_small_elems, then baked exactly as one card bakes it.
SmallTensors load_small_tp(Uploader& up, const SafetensorsSet& set, NameView& view,
                           const model::ModelDesc& one, const model::ModelDesc& desc, const model::LayerDesc& ld,
                           uint32_t rank, LoadReport& rep, Widen& widen) {
  const std::string lp = Qwen35::layer_prefix(ld.index);
  const SmallLayout sl = desc.small_layout();
  const size_t kind_bytes = ld.kind == model::LayerKind::FA ? kFaBlockBytes : sl.gdn_block_bytes;
  std::vector<uint8_t> norms(sl.norms_block_bytes, 0), kind(kind_bytes, 0);
  size_t filled_norms = 0, filled_kind = 0;
  for (const model::SmallTensor& t : ld.small_tensors) {
    const model::SmallTensor* t1 = nullptr;
    for (const model::SmallTensor& u : one.small_tensors(ld.kind))
      if (u.name == t.name) t1 = &u;
    if (!t1) throw std::logic_error("small tensor '" + t.name + "' is not in the one-card table");
    const uint8_t* src = small_src(view, set, lp + t.name, *t1);
    const std::vector<uint32_t> pick = tp_small_elems(one, t.name, rank);
    const size_t esz = src_elem_bytes(t);
    std::vector<uint8_t> gathered;
    if (!pick.empty()) {
      if (pick.size() != t.elems)
        throw std::logic_error("small tensor '" + lp + t.name + "': the card takes " + std::to_string(pick.size()) +
                               " elements, its table says " + std::to_string(t.elems));
      gathered.resize(pick.size() * esz);
      for (size_t i = 0; i < pick.size(); ++i) std::memcpy(&gathered[i * esz], src + size_t(pick[i]) * esz, esz);
      src = gathered.data();
    } else if (t.elems != t1->elems) {
      throw std::logic_error("small tensor '" + lp + t.name + "' is whole on a card but its sizes differ");
    }
    const bool in_norms = t.block == model::SmallBlock::Norms;
    std::vector<uint8_t>& dst = in_norms ? norms : kind;
    const size_t bytes = size_t(t.elems) * bake_elem_bytes(t.bake);
    if (size_t(t.offset) + bytes > dst.size())
      throw std::runtime_error("small tensor '" + lp + t.name + "' overruns its block");
    bake_small(t, src, dst.data() + t.offset, widen);
    (in_norms ? filled_norms : filled_kind) += bytes;
  }
  if (filled_norms != norms.size() || filled_kind != kind.size())
    throw std::runtime_error("layer " + std::to_string(ld.index) + ": a small block is not filled exactly (TP card)");
  rep.small_bytes += norms.size() + kind.size();
  return {up.upload(norms.data(), norms.size()), up.upload(kind.data(), kind.size())};
}

}  // namespace

bool tp_row_parallel(model::LinearId id) {
  return id == model::LinearId::OutProj || id == model::LinearId::OProj || id == model::LinearId::Down;
}

std::vector<uint32_t> tp_columns(const model::ModelDesc& one, model::LinearId id, uint32_t rank) {
  using model::LinearId;
  const uint32_t t = model::kTpSize;
  if (rank >= t) throw std::invalid_argument("loader::tp_columns: rank " + std::to_string(rank));
  std::vector<uint32_t> out;
  const auto range = [&](uint32_t base, uint32_t width) {   // the card's share of [base, base + width)
    const uint32_t w = width / t;
    for (uint32_t i = 0; i < w; ++i) out.push_back(base + rank * w + i);
  };
  constexpr uint32_t kG = model::Qwen35::kGdnHeadDim;
  switch (id) {
    case LinearId::QkvZ: {   // q (k-heads) | k (k-heads) | v (v-heads) | z (v-heads), x 128
      const uint32_t kq = one.gdn_k_heads * kG, v = one.gdn_v_heads * kG;
      range(0, kq);
      range(kq, kq);
      range(2 * kq, v);
      range(2 * kq + v, v);
      break;
    }
    case LinearId::Qkv:   // q||gate per q-head | k | v (kv-heads x 256)
      range(0, one.fa_q_proj_n());
      range(one.fa_q_proj_n(), one.fa_kv_n());
      range(one.fa_q_proj_n() + one.fa_kv_n(), one.fa_kv_n());
      break;
    case LinearId::GateUp:   // gate||up in 16-column blocks: a card's gate half and up half are one contiguous half
      if ((one.intermediate / t) % 16 != 0) throw std::logic_error("gate||up's half is not whole 16-column blocks");
      range(0, 2 * one.intermediate);
      break;
    case LinearId::LmHead:
      range(0, model::Qwen35::kVocab);
      break;
    case LinearId::AB:   // the real columns: a (v-heads) | b (v-heads)
      range(0, one.gdn_v_heads);
      range(one.gdn_v_heads, one.gdn_v_heads);
      break;
    default:
      throw std::invalid_argument("loader::tp_columns: a row-parallel linear has no column slice");
  }
  return out;
}

std::vector<uint32_t> tp_small_elems(const model::ModelDesc& one, const std::string& name, uint32_t rank) {
  const uint32_t t = model::kTpSize;
  std::vector<uint32_t> out;
  if (name == "linear_attn.conv1d.weight") {   // [conv channels][1][4]: the card's q, k, v channels, 4 taps each
    const uint32_t kq = one.gdn_k_heads * model::Qwen35::kGdnHeadDim, v = one.gdn_v_heads * model::Qwen35::kGdnHeadDim;
    const auto chans = [&](uint32_t base, uint32_t width) {
      const uint32_t w = width / t;
      for (uint32_t c = base + rank * w; c < base + (rank + 1) * w; ++c)
        for (uint32_t tap = 0; tap < kConvTaps; ++tap) out.push_back(c * kConvTaps + tap);
    };
    chans(0, kq);
    chans(kq, kq);
    chans(2 * kq, v);
  } else if (name == "linear_attn.A_log" || name == "linear_attn.dt_bias") {   // per v-head
    const uint32_t w = one.gdn_v_heads / t;
    for (uint32_t h = rank * w; h < (rank + 1) * w; ++h) out.push_back(h);
  }
  return out;
}

size_t LoadReport::total() const {
  return int4_bytes + scale_bytes + bf16_linear_bytes + embed_bytes + lm_head_bytes + small_bytes +
         pad_bytes + mtp_bytes + ab_prefill_bytes + cand_head_bytes;
}

namespace {
double since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// B70_Q4_LOAD_HASH=1 (loader/load_hash.h): one line of hashes of every loaded buffer, read back from the card.
void print_load_hash(l0::Context& ctx, const LoadedModel& m) {
  if (!load_hash_on()) return;
  const auto t0 = std::chrono::steady_clock::now();
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  LoadHash h;
  for (const l0::Mem* x : {&m.embed, &m.final_norm, &m.rope}) h.mem(imm, x);
  for (const auto& [key, w] : m.linears) h.weight(imm, &w);
  for (const SmallTensors& s : m.layer_small) {
    h.mem(imm, &s.norms);
    h.mem(imm, &s.gdn);
  }
  for (const auto& [layer, w] : m.ab_prefill) h.weight(imm, &w);
  if (m.mtp) {
    for (const DeviceWeight* w : {&m.mtp->fc, &m.mtp->qkv, &m.mtp->o, m.mtp->gate_up.get(), m.mtp->down.get()})
      h.weight(imm, w);
    h.mem(imm, &m.mtp->norms);
    h.mem(imm, &m.mtp->fa);
  }
  std::print("  hash        {}; {:.1f} s\n", h.done(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

struct CheckpointConfig {
  const model::ModelDesc& desc;
  QuantConfig quant;
  uint32_t trained;
};

const model::ModelDesc& read_model_config(const std::string& snap, common::json::Value& config) {
  std::ifstream cf(snap + "config.json");
  if (!cf) throw std::runtime_error("cannot read " + snap + "config.json");
  std::stringstream cs;
  cs << cf.rdbuf();
  config = common::json::parse(cs.str());
  // the model is picked from the checkpoint - no flag. An unknown
  // architecture throws here, naming config.json's value.
  const common::json::Value* archs = config.find("architectures");
  if (!archs || !archs->is_array() || archs->arr().empty() || !archs->arr()[0].is_string())
    throw std::runtime_error(snap + "config.json has no architectures[0] string");
  const model::ModelDesc& one = model::desc_for_architecture(archs->arr()[0].str());
  // a described model the engine cannot run stops here, before a byte is read - and before the
  // quantisation config is parsed.
  model::require_loadable(one);
  model::check_qwen38_config(one, config);
  return one;
}

CheckpointConfig read_checkpoint_config(const std::string& snap) {
  common::json::Value config;
  const auto& one = read_model_config(snap, config);
  const QuantConfig qc = QuantConfig::parse(config);
  // the trained context bounds max_len; whether it fits on the card is the
  // memory plan's question (runtime/memory_plan.h), asked by the CLI once the weights'
  // bytes are known.
  const uint32_t trained = trained_context(config);
  return {one, qc, trained};
}

// load() and load_tp(): `tp` null is one card, exactly as before.
LoadedModel load_impl(l0::Context& ctx, const std::string& snapshot_or_repo, uint32_t max_len, bool mtp,
                      LmHeadForm lm_form, const TpSlice* tp) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string snap = resolve_snapshot(snapshot_or_repo);

  const auto [one, qc, trained] = read_checkpoint_config(snap);
  // under TP the card's descriptor; `one` stays the checkpoint's (the slices are cut from its rows).
  // the MTP head loads whole on each card (replicated at one card's shapes).
  const model::ModelDesc& desc = tp ? model::tp_card_desc(one, tp->crossing) : one;
  check_max_len(one, max_len, trained);

  SafetensorsSet set(snap);
  {
    // the scan reads every scale, zero point and g_idx - read ahead first, in file order with many reads in
    // flight, not a page fault at a time in name order (Flash-Next's form).
    std::vector<const TensorInfo*> scanned;
    for (const auto& [name, t] : set.tensors())
      if (name.ends_with(".scales") || name.ends_with(".qzeros") || name.ends_with(".g_idx") ||
          name.ends_with(".weight_scale") || name.ends_with(".weight_g_idx"))
        scanned.push_back(&t);
    set.read_ahead(set.ranges(scanned), 16);
  }
  // Requirement 6: before a single byte is repacked. Returns what it counted
  // but did not reject (subnormal f16 scales, which this checkpoint has).
  const QuantScan scan = assert_quant_invariants(set);
  // The content proof behind an auto-round config's silence on `desc_act`
  // (quant.h). A permutation needs a `g_idx` to carry it; if none is shipped
  // there is nothing for `desc_act: true` to have meant, and the layout-1
  // repack's arithmetic group index is safe. If one IS shipped under a config
  // that never declared the key, this stops - the scan already proved every
  // entry is the identity, but "the config did not say" plus "there is a
  // permutation vector" is exactly the combination nobody should assume about.
  if (!qc.desc_act_declared && scan.g_idx_tensors != 0)
    throw std::runtime_error(
        "config.json declares no desc_act (auto-round's spelling of false) but the checkpoint "
        "ships " + std::to_string(scan.g_idx_tensors) +
        " g_idx tensors - refusing to infer that no activation-order permutation exists. Add "
        "\"desc_act\": false to quantization_config if that is what the quantiser meant.");
  // The label against the bytes (GPTQ vs compressed-tensors) and compressed-tensors'
  // `actorder` "group" against its shipped g_idx (quant.h).
  check_quant_scan(qc, scan);
  // Requirement (2026-10-05): one note per load, not per tensor, when the
  // checkpoint is compressed-tensors - what is converted, and the recommended format.
  const std::string quant_note = ct_conversion_note(scan);
  if (!quant_note.empty()) std::print(stderr, "loader: {}\n", quant_note.c_str());
  NameView view = build_view(set, mtp);
  Widen widen;

  // **`lm_head`'s kind is the checkpoint's to choose, and it is chosen by
  // content.** `classify` looks for `lm_head.qweight` and falls back to
  // `lm_head.weight`, exactly as it does for every per-layer linear; the
  // config's `extra_config`/`dynamic` claims are never consulted (docs/02).
  // Everything downstream - the staging sizes, the byte buckets, the W
  // cross-check, the shape and layout the capture binds - follows from this
  // one line, so a checkpoint that packs the head and one that does not are
  // the same code path with a different row.
  const bool ckpt_int4 = LinearSrc::kind_of(set, ckpt_name("lm_head")) == WKind::Int4;
  // the int8 form is made from the bf16 tensor, so it needs one.
  if (lm_form == LmHeadForm::Int8 && ckpt_int4)
    throw std::runtime_error(
        "the int8 lm_head is quantised at load from a bf16 lm_head; this checkpoint ships it int4");
  const model::FusedLinear& lm_row = desc.lm_head(
      ckpt_int4 ? model::WeightKind::Int4
                : (lm_form == LmHeadForm::Int8 ? model::WeightKind::Int8 : model::WeightKind::Bf16));
  const bool lm_int4 = lm_row.kind == model::WeightKind::Int4;
  const bool lm_int8 = lm_row.kind == model::WeightKind::Int8;
  // embed_tokens is uploaded row-major and verbatim: it is gathered one row per
  // token, so no tiling helps and the mmap is already the canonical layout.
  // Copied, not bound by reference: gcc 13's -Wdangling-reference cannot see
  // that the referent lives in the set's map, not in the temporary name.
  const TensorInfo emb = take(view, set, "embed_tokens.weight");
  if (emb.dtype != "BF16" || emb.shape.size() != 2 || emb.shape[0] != Qwen35::kVocab ||
      emb.shape[1] != desc.hidden)
    throw std::runtime_error("embed_tokens.weight: expected BF16 [" +
                             std::to_string(Qwen35::kVocab) + "][" +
                             std::to_string(desc.hidden) + "], got " + emb.dtype);
  // The model's final pre-lm_head RMSNorm - the one norm that belongs to no
  // layer, so it is not in any LayerDesc's table; described here in the same
  // terms and baked by the same code, into its own allocation at offset 0.
  const model::SmallTensor fnorm_desc{"norm.weight",        desc.hidden,
                                      "BF16",               model::SmallBlock::Norms,
                                      0,                    model::SmallBake::OnePlusWFp32};
  std::vector<uint8_t> fnorm(desc.small_layout().final_norm_bytes);
  bake_small(fnorm_desc, small_src(view, set, fnorm_desc.name, fnorm_desc), fnorm.data(), widen);
  const std::vector<float> rope = rope_table(max_len);

  LoadedModel m{{},
                {},
                l0::Mem(ctx, l0::MemKind::Device, set.bytes(emb)),
                l0::Mem(ctx, l0::MemKind::Device, fnorm.size()),
                l0::Mem(ctx, l0::MemKind::Device, rope.size() * 4),
                {},
                max_len,
                trained,
                nullptr,
                &desc,
                {},
                nullptr};
  const double checks_s = since(t0);
  // the checkpoint is read straight from the disk into its mapping (SafetensorsSet::read_mapped), the layers
  // one ahead of the repack, which runs on the cores; the uploads run on their own thread.
  Uploader up(ctx);
  const auto direct = [&](const std::vector<const TensorInfo*>& ts, const auto& use) {
    const std::vector<FileRange> r = set.ranges(ts);
    set.read_mapped(r, LayerReadAhead::kReaders);
    use();
    set.release_mapped(r);
  };
  m.report.quant_note = quant_note;
  direct({&emb}, [&] { up.copy(m.embed.ptr(), set.data(emb), set.bytes(emb)); });
  m.report.embed_bytes += set.bytes(emb);
  up.copy(m.final_norm.ptr(), fnorm.data(), fnorm.size());
  m.report.small_bytes += fnorm.size();
  const size_t rope_bytes = rope.size() * 4;
  up.copy(m.rope.ptr(), rope.data(), rope_bytes);
  const double embed_s = since(t0) - checks_s;
  m.report.small_bytes += rope_bytes;
  m.report.rope_bytes = rope_bytes;

  const std::vector<model::LayerDesc> layers = desc.layer_descs();
  // a||b's kind is the checkpoint's too (loader/ab.h), classified by content
  // from the first GDN layer's in_proj_a: the table's bf16 row, or the descriptor's int4
  // row when the checkpoint quantised it. Every GDN layer
  // loads with that row; one in the other form throws in load_linear by name.
  const model::FusedLinear* ab_row = &desc.linear(model::LinearId::AB);
  WKind ab_kind = WKind::Bf16;
  for (const model::LayerDesc& ld : layers)
    if (ld.kind == model::LayerKind::GDN) {
      const std::string a = ckpt_name(Qwen35::layer_prefix(ld.index) + ab_row->parts[0]);
      ab_kind = LinearSrc::kind_of(set, a);
      ab_row = &ab_row_for(desc, ab_kind);
      break;
    }
  const bool ab_int4 = ab_row->kind == model::WeightKind::Int4;
  Staging st;
  const model::GemvShape& ab = desc.shape(model::LinearId::AB);
  size_t max_i4_words = lm_int4 ? int4_words(lm_row.shape) : 0;
  size_t max_i4_scales = lm_int4 ? int4_scale_elems(lm_row.shape) : 0;
  if (ab_int4) {
    max_i4_words = std::max(max_i4_words, int4_words(ab_row->shape));
    max_i4_scales = std::max(max_i4_scales, int4_scale_elems(ab_row->shape));
  }
  for (const model::LayerDesc& ld : layers)
    for (const model::FusedLinear& fl : ld.linears)
      if (fl.kind == model::WeightKind::Int4) {
        max_i4_words = std::max(max_i4_words, int4_words(fl.shape));
        max_i4_scales = std::max(max_i4_scales, int4_scale_elems(fl.shape));
      }
  st.i4.resize(max_i4_words);
  st.i4_scales.resize(max_i4_scales);
  st.bf_src.resize(size_t(ab.N) * ab.K);
  st.bf_tiled.resize(std::max(size_t(ab.N) * ab.K,
                              lm_row.kind == model::WeightKind::Bf16
                                  ? size_t(lm_row.shape.N) * lm_row.shape.K
                                  : size_t(0)));
  if (lm_int8) {
    st.i8.resize(size_t(lm_row.shape.N) * lm_row.shape.K);
    st.i8_scales.resize(lm_row.shape.N);
  }

  m.layer_small.reserve(layers.size());
  LayerReadAhead ahead(set, kLmPrefix, uint32_t(layers.size()));
  for (const model::LayerDesc& ld : layers) {
    ahead.before(ld.index);
    const std::string lp = Qwen35::layer_prefix(ld.index);
    for (const model::FusedLinear& fl : ld.linears) {
      const model::FusedLinear& row = fl.id == model::LinearId::AB ? *ab_row : fl;
      if (tp) {   // the card's slice of the one-card row
        const model::FusedLinear& row1 = fl.id == model::LinearId::AB ? ab_row_for(one, ab_kind) : one.linear(fl.id);
        m.linears.emplace(std::make_pair(ld.index, fl.id),
                          load_linear_tp(up, set, view, lp, one, row1, row, tp->rank, st, m.report));
        continue;
      }
      m.linears.emplace(std::make_pair(ld.index, fl.id),
                        load_linear(up, set, view, lp, row, st, m.report));
      if (fl.id == model::LinearId::AB && ab_int4)
        m.ab_prefill.emplace(ld.index, load_ab_prefill(up, set, lp, row, m.report));
    }
    m.layer_small.push_back(tp ? load_small_tp(up, set, view, one, desc, ld, tp->rank, m.report, widen)
                               : load_small(up, set, view, desc, ld, m.report, widen));
  }
  const double layers_s = since(t0) - checks_s - embed_s;
  std::vector<const TensorInfo*> head, head_mtp;
  for (const auto& [name, t] : set.tensors()) {
    if (name.starts_with("lm_head.")) head.push_back(&t);
    if (mtp && name.starts_with("mtp.")) head_mtp.push_back(&t);
  }
  direct(head, [&] {
    m.linears.emplace(std::make_pair(kTopLevel, model::LinearId::LmHead),
                      tp ? load_linear_tp(up, set, view, "", one, one.lm_head(lm_row.kind), lm_row, tp->rank, st,
                                          m.report)
                         : load_linear(up, set, view, "", lm_row, st, m.report));
  });
  const double head_s = since(t0) - checks_s - embed_s - layers_s;
  // The MTP head's widening goes into its own Widen: the W cross-check is over
  // the main model's read-per-token bytes, which the head is not part of.
  Widen mtp_widen;
  // under TP the head is the checkpoint's whole head on every card - `one`'s shapes, not the card's.
  if (mtp) direct(head_mtp, [&] { m.mtp = load_mtp(up, set, view, tp ? one : desc, m.report, mtp_widen); });
  const double mtp_s = since(t0) - checks_s - embed_s - layers_s - head_s;
  up.finish();
  const double finish_s = since(t0) - checks_s - embed_s - layers_s - head_s - mtp_s;

  // Up to five names, so a checkpoint that grew a family of tensors says which
  // family rather than making the reader re-run with a debugger.
  std::string unconsumed;
  for (const auto& [stripped, full] : view.names) {
    (void)full;
    if (view.consumed.contains(stripped)) continue;
    if (has_suffix(stripped, ".qzeros")) continue;
    if (has_suffix(stripped, ".g_idx")) continue;
    if (is_kv_scale(stripped)) continue;
    if (m.report.unconsumed++ < 5) unconsumed += (unconsumed.empty() ? "" : ", ") + stripped;
  }
  if (m.report.unconsumed > 5) unconsumed += ", …";

  const LoadReport& r = m.report;
  const double gb = 1e9;
  // the form, and for int8 the host quantisation time.
  std::string lm_buf;
  if (lm_int8)
    lm_buf = std::format(
   "int8 per row + fp32 scales, quantised at load from bf16 in {:.0f} ms",
   r.lm_head_quant_seconds * 1e3);
  else
    lm_buf = std::format("{}, by checkpoint content",
    lm_int4 ? "int4 g64" : "bf16");
  const std::string lm_desc = lm_buf;
  std::string mtp_buf;
  mtp_buf = std::format("MTP head: {:d} tensors, {:.3f} GB in the checkpoint",
 r.mtp_tensors, r.mtp_checkpoint_bytes / 1e9);
  const std::string mtp_line = mtp_buf;
  // The two vocabularies print as one line, naming whichever one this
  // checkpoint spoke - a report that always said "dynamic exclusion rules"
  // would be silently wrong about an auto-round config.
  const std::string rules =
      qc.compressed_tensors
          ? "compressed-tensors pack-quantized, actorder " +
                (qc.ct_actorder.empty() ? std::string("none") : qc.ct_actorder) + ", " +
                std::to_string(qc.ct_ignore) + " ignore entries, " +
                std::to_string(scan.ct_linears) + " linears repacked to GPTQ layout" +
                (view.kv_scales != 0 ? ", " + std::to_string(view.kv_scales) +
                                             " fp8 KV scales dropped"
                                       : std::string())
      : qc.dynamic_rule_count != 0
          ? std::to_string(qc.dynamic_rule_count) + " dynamic exclusion rules"
          : std::to_string(qc.extra_excluded) + " extra_config exclusions + " +
                std::to_string(qc.extra_quantised) + " explicit int4";
  // The RoPE table is resident but NOT streamed per token: the decode step reads
  // one position's 2 x 32 floats (~256 B), not the 4.19 MB table. It therefore
  // sits outside the read-per-token figure on both sides of the cross-check,
  // and outside `small` in the printout - but inside total(), because the
  // seven buckets must account for every byte allocated.
  const size_t small_resident = r.small_bytes - rope_bytes;
  const size_t per_token = r.int4_bytes + r.scale_bytes + r.bf16_linear_bytes + r.pad_bytes +
                           r.lm_head_bytes + small_resident;
  m.report.read_per_token = per_token;
  // doc-03's W measured a bf16 lm_head. A packed one is an itemised term on the
  // expected side, exactly like the padding and the fp32 widening - the check
  // stays at 2%, and the two sides move together or the load fails.
  const double lm_adjust =
      lm_int4   ? double(lm_head_int4_bytes(desc)) - double(lm_head_bf16_bytes(desc))
      : lm_int8 ? double(lm_head_int8_bytes(lm_row.shape.K, lm_row.shape.N)) -
                      double(lm_head_bf16_bytes(desc))
                : 0.0;
  const double expected = desc.doc_w + double(r.pad_bytes) + double(widen.total()) + lm_adjust;
  // An int4 a||b's zero columns are in pad_bytes; the bf16_linear line's "with padding"
  // is the bf16 rows' alone.
  const size_t ab_pad_elems =
      ab_int4 ? size_t(ab_row->shape.K) * (ab_row->shape.N - ab_row->pad_n) : 0;
  const size_t ab_i4_pad = size_t(desc.gdn_layers) * (ab_pad_elems / 2 + ab_pad_elems / 32);
  const bool have_w = desc.doc_w != 0;   // every model the engine runs has one
  const double delta = have_w ? (double(per_token) - expected) / expected : 0.0;
  m.report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  print_load_hash(ctx, m);

  std::print(
      "loader: {}\n"
      "  model     {} ({}): {:d} layers = {:d} GDN + {:d} FA, MLP intermediate {:d}\n"
      "  quant     int4 g{:d} sym desc_act=false ({}), {}\n"
      "  tensors   {:d} language-model + {:d} top-level; skipped {:d} visual, {:d} mtp;\n"
      "            dropped {:d} qzeros + {:d} g_idx (invariants asserted), {:d} unconsumed{}{}\n"
      "  scales    {:d} subnormal f16 (exact on device and in f16_to_f32; not an error)\n"
      "  linears   {:d} fused weights, {:d} layers\n"
      "  int4        {:13d} B  {:7.3f} GB\n"
      "  scales      {:13d} B  {:7.3f} GB\n"
      "  bf16_linear {:13d} B  {:7.3f} GB   (a‖b real rows; {:.3f} GB with padding)\n"
      "  lm_head     {:13d} B  {:7.3f} GB   ({})\n"
      "  small       {:13d} B  {:7.3f} GB   (per-layer blocks + final norm)\n"
      "  pad         {:13d} B  {:7.3f} GB\n"
      "  read/token  {:13d} B  {:7.3f} GB\n"
      "  embed       {:13d} B  {:7.3f} GB   (resident, gathered - not per-token)\n"
      "  rope        {:13d} B  {:7.3f} GB   (resident, ~256 B per token - not per-token)\n"
      "  mtp         {:13d} B  {:7.3f} GB   ({})\n"
      "  total       {:13d} B  {:7.3f} GB\n"
      "  W check     {:.3f} GB vs {:.3f} GB expected = {:.3f} doc-03 + {:.3f} pad + {:.6f} widen"
      " {:+.3f} lm_head\n"
      "              widen = {:d} B RMSNorm fp32 (1+w) + {:d} B GDN fp32  ->  {:+.3f}%{}\n"
      "  load        {:.1f} s\n"
      "  stages      checks {:.1f} s, the embedding {:.1f} s, the layers {:.1f} s, the head {:.1f} s, the MTP head {:.1f} s, "
      "the last uploads {:.1f} s; the uploads' thread copied for {:.1f} s, the repack waited {:.1f} s for its buffers\n"
      "{}",
      snap.c_str(), desc.name.c_str(), desc.architecture.c_str(), desc.layers, desc.gdn_layers,
      desc.fa_layers, desc.intermediate, qc.group_size,
      qc.desc_act_declared ? "declared" : "inferred, 0 g_idx",
      rules.c_str(), view.names.size() - view.top_level, view.top_level,
      view.visual_skipped, view.mtp_skipped, view.qzeros, view.g_idx, r.unconsumed,
      r.unconsumed ? " incl. " : "", unconsumed.c_str(), scan.subnormal_scales, m.linears.size(),
      m.layer_small.size(), r.int4_bytes, r.int4_bytes / gb, r.scale_bytes, r.scale_bytes / gb,
      r.bf16_linear_bytes, r.bf16_linear_bytes / gb,
      (r.bf16_linear_bytes + r.pad_bytes - ab_i4_pad) / gb,
      r.lm_head_bytes, r.lm_head_bytes / gb, lm_desc.c_str(),
      small_resident, small_resident / gb,
      r.pad_bytes, r.pad_bytes / gb, per_token, per_token / gb, r.embed_bytes, r.embed_bytes / gb,
      rope_bytes, rope_bytes / gb, r.mtp_bytes, r.mtp_bytes / gb,
      mtp ? mtp_line.c_str() : "not loaded; --spec mtp loads it", r.total(), r.total() / gb, per_token / gb, expected / gb,
      desc.doc_w / gb, r.pad_bytes / gb, widen.total() / gb, lm_adjust / gb, widen.norm, widen.gdn,
      delta * 100.0, have_w ? "" : "   (void: no measured W for this model)", m.report.seconds, checks_s, embed_s,
      layers_s, head_s, mtp_s, finish_s, up.busy(), up.waited(), ahead.line().c_str());

  // a checkpoint's int4 a||b (only then: a bf16 one prints nothing new).
  if (ab_int4)
    std::print("  a‖b       int4 g64, the checkpoint's: {:d} real columns in int4/scales, {:d} B of"
               " zero columns in pad; prefill's bf16 copy {:d} B {:.3f} GB (resident, in total,"
               " not per-token)\n",
               ab_row->pad_n, ab_i4_pad, r.ab_prefill_bytes, r.ab_prefill_bytes / gb);
  // doc_w 0: no W exists for this model - nothing to cross-check against.
  if (!have_w) {
    std::print("  W check   skipped: {} has no W (model_desc.cc doc_w)\n", desc.name.c_str());
    return m;
  }
  if (std::fabs(delta) > 0.02)
    throw std::runtime_error("resident read-per-token bytes " + std::to_string(per_token) +
                             " differ from docs/03-models.md's W plus itemised padding/widening " +
                             std::to_string(uint64_t(expected)) + " by " +
                             std::to_string(delta * 100.0) + "% (> 2%) - the table above is the breakdown");
  return m;
}

}  // namespace

LoadedModel load_stream_base(l0::Context& ctx, const std::string& snap, const SafetensorsSet& set,
                             uint32_t max_len, uint32_t chunk, bool skip_lm_head) {
  common::json::Value config;
  const auto& d = read_model_config(snap, config);
  if (&d != &model::qwen38() || config.find("quantization_config"))
    throw std::runtime_error("--stream-bf16 requires the original Qwen3.8-27B BF16 checkpoint");
  const uint32_t trained = trained_context(config);
  check_max_len(d, max_len, trained);
  NameView view = build_view(set, false);
  const auto emb = take(view, set, "embed_tokens.weight");
  if (emb.dtype != "BF16" || emb.shape != std::vector<uint64_t>{Qwen35::kVocab, d.hidden})
    throw std::runtime_error("expected BF16 Qwen3.8-27B embeddings");
  Widen widen;
  const model::SmallTensor norm{"norm.weight", d.hidden, "BF16", model::SmallBlock::Norms,
                                 0, model::SmallBake::OnePlusWFp32};
  std::vector<uint8_t> final(d.small_layout().final_norm_bytes);
  bake_small(norm, small_src(view, set, norm.name, norm), final.data(), widen);
  const auto rope = rope_table(max_len);
  Uploader up(ctx);
  LoadedModel m{{}, {}, l0::Mem(ctx, l0::MemKind::Host, size_t(chunk) * d.hidden * 2),
                up.upload(final.data(), final.size()), up.upload(rope.data(), rope.size() * 4),
                {}, max_len, trained, nullptr, &d, {}, nullptr};
  Staging st;
  st.bf_src.resize(size_t(d.hidden) * d.shape(model::LinearId::AB).N);
  st.bf_tiled.resize(st.bf_src.size());
  for (const auto& layer : d.layer_descs()) {
    if (layer.kind == model::LayerKind::GDN) {
      const auto& ab = d.linear(model::LinearId::AB);
      m.linears.emplace(std::make_pair(layer.index, ab.id),
                        load_linear(up, set, view, Qwen35::layer_prefix(layer.index), ab, st, m.report));
    }
    m.layer_small.push_back(load_small(up, set, view, d, layer, m.report, widen));
  }
  if (!skip_lm_head) {
    const auto& lm = d.lm_head(model::WeightKind::Bf16);
    st.bf_tiled.resize(size_t(lm.shape.K) * lm.shape.N);
    m.linears.emplace(std::make_pair(kTopLevel, lm.id), load_linear(up, set, view, "", lm, st, m.report));
  }
  up.finish();
  m.report.rope_bytes = rope.size() * 4;
  m.report.small_bytes += final.size() + m.report.rope_bytes;
  return m;
}

const model::ModelDesc& check_checkpoint(const std::string& snapshot_dir, uint32_t max_len, bool tp) {
  const auto [desc, quant, trained] = read_checkpoint_config(snapshot_dir);
  if (tp) (void)model::tp_card_desc(desc, model::TpCrossing::Folded);
  check_max_len(desc, max_len, trained);
  const SafetensorsSet set(snapshot_dir);
  return desc;
}

LoadedModel load(l0::Context& ctx, const std::string& snapshot_or_repo, uint32_t max_len, bool mtp,
                 LmHeadForm lm_form) {
  return load_impl(ctx, snapshot_or_repo, max_len, mtp, lm_form, nullptr);
}

LoadedModel load_tp(l0::Context& ctx, const std::string& snapshot_or_repo, const TpSlice& tp, uint32_t max_len,
                    LmHeadForm lm_head, bool mtp) {
  if (tp.rank >= model::kTpSize)
    throw std::invalid_argument("loader::load_tp: rank " + std::to_string(tp.rank) + " of " +
                                std::to_string(model::kTpSize));
  return load_impl(ctx, snapshot_or_repo, max_len, mtp, lm_head, &tp);
}

void set_max_len(l0::Context& ctx, LoadedModel& m, uint32_t max_len, uint32_t longest) {
  check_max_len(*m.desc, longest != 0 ? longest : max_len, m.trained_max_len);
  const std::vector<float> rope = rope_table(max_len);
  const size_t bytes = rope.size() * 4;
  // The planner's figure for the same table - one formula, checked here.
  if (bytes != Qwen35::rope_table_bytes(max_len))
    throw std::logic_error("loader::set_max_len: the RoPE table is " + std::to_string(bytes) +
                           " B, model::Qwen35::rope_table_bytes says " +
                           std::to_string(Qwen35::rope_table_bytes(max_len)));
  // The new table is uploaded before the old one is freed: a failed allocation leaves
  // the model as it was.
  l0::Mem fresh(ctx, l0::MemKind::Device, bytes);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(fresh.ptr(), rope.data(), bytes);
  m.rope.swap(fresh);   // `fresh` now holds the old table and frees it on return
  m.report.small_bytes = m.report.small_bytes - m.report.rope_bytes + bytes;
  m.report.rope_bytes = bytes;
  m.max_len = max_len;
}

}  // namespace loader
