#include "runtime/lfm3/lfm3_pass.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <stdexcept>

#include "common/bf16.h"
#include "common/json.h"
#include "kernels/lfm3_kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "loader/lfm3_loader.h"
#include "loader/snapshot.h"
#include "l0/cmdlist.h"
#include "runtime/control.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8_signs.h"

namespace runtime::lfm3 {

namespace kl = kernels::lfm3;
using prefill::arg_val;
using prefill::GemmBatch;
using prefill::PtrArg;

namespace {
uint32_t pad256(uint32_t n) { return (n + 255) / 256 * 256; }
// W8A8 split-K's int32 slices: at most a 128 x 256 tile a core
constexpr size_t kSplitKBytes = size_t(kernels::kBuiltXeCores) * 128 * 256 * 4;
}  // namespace

// A layer linear on the card: bf16 [K][ld] (ld = pad256(N)), or W8A8's int8 VNNI-4 [Kq / 4][ld] u32 (ld = Np, a
// multiple of 1024) with its column scales.
struct Pass::Lin {
  uint32_t K = 0, N = 0, ld = 0;
  std::unique_ptr<l0::Mem> w, ws;
};

struct Pass::Layer {
  model::Lfm3Layer kind;
  Lin mix_in, mix_out, w13, w2;
  std::unique_ptr<l0::Mem> conv_taps, qk_norm, norm_op, norm_post_op, norm_ffn, norm_post_ffn;
};

std::vector<uint32_t> question_spans(const Sequence& s) {
  const uint32_t C = uint32_t(s.ids.size());
  if (s.question.size() != C || s.state_len > C)
    throw std::invalid_argument("d1 pass: question / state_len do not fit");
  std::vector<uint32_t> span(size_t(C) * 2, 0);
  for (uint32_t r = 0; r < s.state_len; ++r) span[2 * r + 1] = C;
  for (uint32_t r = s.state_len; r < C;) {
    uint32_t e = r + 1;
    while (e < C && s.question[e] == s.question[r]) ++e;
    for (uint32_t t = e; t < C; ++t)
      if (s.question[t] == s.question[r]) throw std::invalid_argument("d1 pass: a question's tokens are not one run");
    for (uint32_t t = r; t < e; ++t) {
      span[2 * t] = r;
      span[2 * t + 1] = e;
    }
    r = e;
  }
  return span;
}

void check_media(const Sequence& s, uint32_t audio_id) {
  const size_t C = s.ids.size();
  size_t end = 0, rows = 0;
  for (const MediaRows& r : s.media) {
    const size_t n = r.n;
    if (n == 0) throw std::invalid_argument("d1 pass: a media run of no rows");
    if (r.at < end) throw std::invalid_argument("d1 pass: media runs overlap or are out of order");
    if (r.at + n > C) throw std::invalid_argument("d1 pass: a media run past the sequence");
    for (size_t i = r.at; i < r.at + n; ++i)
      if (s.ids[i] != audio_id)
        throw std::invalid_argument("d1 pass: a media run's row " + std::to_string(i) + " is not an <|audio|> id");
    end = r.at + n;
    rows += n;
  }
  if (size_t(std::count(s.ids.begin(), s.ids.end(), audio_id)) != rows)
    throw std::invalid_argument("d1 pass: " + std::to_string(std::count(s.ids.begin(), s.ids.end(), audio_id)) +
                                " <|audio|> ids and " + std::to_string(rows) + " media rows");
}

l0::Mem Pass::up(const void* p, size_t bytes) {
  l0::Mem m(ctx_, l0::MemKind::Device, bytes);
  l0::CmdList::immediate(ctx_).copy(m.ptr(), p, bytes);
  weight_bytes_ += bytes;
  return m;
}

Pass::Pass(l0::Context& ctx, const std::string& snapshot, bool w8a8)
    : ctx_(ctx),
      d_(model::lfm3_desc(loader::read_json(loader::resolve_snapshot(snapshot) + "config.json"))),
      w8a8_(w8a8),
      cx_(ctx),
      kc_(ctx) {
  static_assert(kMaxRows == kl::kRows);
  if (d_.hidden != kl::kHidden || d_.qkvg_n() != kl::kQkvN || d_.window != kl::kWindow)
    throw std::runtime_error("d1 pass: the kernels are built for d1-Omni-2B's widths");
  const loader::Lfm3Checkpoint ck(loader::resolve_snapshot(snapshot));
  {
    const common::json::Value cfg = loader::read_json(loader::resolve_snapshot(snapshot) + "config.json");
    const common::json::Value* a = cfg.is_object() ? cfg.find("audio_token_id") : nullptr;
    if (a != nullptr && a->is_number() && cfg.find("audio_encoder_config") != nullptr) audio_id_ = uint32_t(a->num());
  }
  const uint32_t H = d_.hidden, I = d_.inter, HD = d_.head_dim;
  auto mk = [&](const void* p, size_t bytes) { return std::make_unique<l0::Mem>(up(p, bytes)); };
  std::unique_ptr<loader::Lfm3W8a8> q8;
  if (w8a8) {
    const std::string file = "d1-w8a8.safetensors";
    q8 = std::make_unique<loader::Lfm3W8a8>(
        loader::resolve_snapshot(loader::lfm3_w8a8_source(d_).export_repo, file) + file, d_);
  }
  // a layer linear: the W8A8 file's (named `q8name`) or the checkpoint's bf16 [N][K] built by `rows`
  auto lin = [&](const std::string& q8name, uint32_t N, uint32_t K,
                 std::function_ref<std::vector<uint16_t>()> rows) {
    Lin L;
    L.K = K;
    L.N = N;
    if (q8) {
      const loader::Lfm3W8a8::Linear q = q8->linear(q8name, N, K);
      L.ld = q.Np;
      L.w = mk(q.w8, size_t(q.Kq) * q.Np);
      L.ws = mk(q.ws, size_t(q.Np) * 4);
    } else {
      const std::vector<uint16_t> t = rows();
      L.ld = uint32_t(t.size() / K);
      L.w = mk(t.data(), t.size() * 2);
    }
    return L;
  };
  auto plain = [&](const std::string& n, uint32_t N, uint32_t K) {
    return [&ck, n, N, K] { return loader::lfm3_transpose(ck.bf16(n, {N, K}), N, K); };
  };
  auto vec = [&](const std::string& n, uint64_t count) {
    const std::vector<float> v = ck.f32(n, count);
    return mk(v.data(), v.size() * 4);
  };
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer L;
    L.kind = d_.kinds[l];
    if (L.kind == model::Lfm3Layer::Conv) {
      L.mix_in = lin(p + "conv.in_proj", 3 * H, H, plain(p + "conv.in_proj.weight", 3 * H, H));
      {   // the taps tap-major, [conv_taps][H] (lfm3_conv.cl): one tap's channels in one block read
        const uint32_t T = d_.conv_taps;
        const std::vector<float> t = ck.f32(p + "conv.conv.weight", uint64_t(H) * T);
        std::vector<float> tm(t.size());
        for (uint32_t c = 0; c < H; ++c)
          for (uint32_t k = 0; k < T; ++k) tm[size_t(k) * H + c] = t[size_t(c) * T + k];
        L.conv_taps = mk(tm.data(), tm.size() * 4);
      }
      L.mix_out = lin(p + "conv.out_proj", H, H, plain(p + "conv.out_proj.weight", H, H));
    } else {
      const std::string a = p + "self_attn.";
      L.mix_in = lin(a + "qkvg", d_.qkvg_n(), H, [&] {
        std::vector<uint16_t> qkvg(size_t(d_.qkvg_n()) * H);
        size_t at = 0;
        for (auto [n, rows] : {std::pair{"q_proj", d_.q_n()}, {"k_proj", d_.kv_n()}, {"v_proj", d_.kv_n()},
                               {"gate_proj", d_.q_heads}}) {
          std::memcpy(qkvg.data() + at, ck.bf16(a + n + ".weight", {rows, H}), size_t(rows) * H * 2);
          at += size_t(rows) * H;
        }
        return loader::lfm3_transpose(qkvg.data(), d_.qkvg_n(), H);
      });
      std::vector<float> qk = ck.f32(a + "q_norm.weight", HD), kn = ck.f32(a + "k_norm.weight", HD);
      qk.insert(qk.end(), kn.begin(), kn.end());
      L.qk_norm = mk(qk.data(), qk.size() * 4);
      L.mix_out = lin(a + "o_proj", H, d_.q_n(), plain(a + "o_proj.weight", H, d_.q_n()));
    }
    const std::string f = p + "feed_forward.";
    L.w13 = lin(f + "w13", 2 * I, H, [&] {
      return loader::lfm3_interleave16(ck.bf16(f + "w1.weight", {I, H}), ck.bf16(f + "w3.weight", {I, H}), I, H);
    });
    L.w2 = lin(f + "w2", H, I, plain(f + "w2.weight", H, I));
    L.norm_op = vec(p + "operator_norm.weight", H);
    L.norm_post_op = vec(p + "post_operator_norm.weight", H);
    L.norm_ffn = vec(p + "ffn_norm.weight", H);
    L.norm_post_ffn = vec(p + "post_ffn_norm.weight", H);
    layers_.push_back(std::move(L));
  }
  embed_ = mk(ck.bf16("embed_tokens.weight", {d_.vocab, H}), size_t(d_.vocab) * H * 2);
  final_norm_ = vec("embedding_norm.weight", H);
  const std::vector<float> rf = model::lfm3_rope_table(d_, false, kMaxRows),
                           rs = model::lfm3_rope_table(d_, true, kMaxRows);
  rope_full_ = mk(rf.data(), rf.size() * 4);
  rope_sliding_ = mk(rs.data(), rs.size() * 4);
  ctrl_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Shared, sizeof(runtime::Control));
  std::memset(ctrl_->ptr(), 0, ctrl_->size());
}

Pass::~Pass() = default;

const l0::Mem& Pass::signs(uint32_t Kq) {
  auto sg = signs_.find(Kq);
  if (sg == signs_.end()) {
    const std::vector<float> v = prefill::int8_signs(Kq);
    sg = signs_.emplace(Kq, up(v.data(), v.size() * 4)).first;
  }
  return sg->second;
}

// out = x W: bf16 x [C][K] -> fp32 [C][w.ld] (silu: bf16 [C][N / 2], gate||up's SiLU epilogue). W8A8: x null when
// the norm or the conv before wrote the rows rotated and quantised (xq_, xs_); b16: out bf16 [C][N] (pf_gemm_i8_B16's store,
// rne of the fp32 sums: the words its readers round them to).
void Pass::linear(const Lin& w, const l0::Mem* x, uint32_t C, l0::Mem& out, bool silu, bool b16) {
  if (!w8a8_) {
    const GemmBatch gb{C, w.K, w.ld, 1, w.K, w.ld, silu ? 0 : w.ld, 0, 0, 0};
    // pf_gemm_small up to C x ld = 2^20 outputs, pf_gemm past it: over the whole N with no dequant pf_gemm wins far
    // below kPfSmallMaxRows (lfm3_kernels_test --bench-linears, card 0, us small / pf_gemm: gate||up 125 / 139 at 64
    // rows, 246 / 140 at 128, 1706 / 484 at 1024; conv in_proj 41 / 70 at 128, 82 / 65 at 200; out_proj and down
    // (ld 2048) small to 512 rows, 34 / 62 and 134 / 220, pf_gemm from 768, 115 / 58 and 506 / 207;
    // q||k||v||gate alone turns at 200, 73 / 52, and keeps the small tile to 315 rows). Bitwise the same either way.
    const uint32_t small_max = std::min(prefill::kPfSmallMaxRows, (1u << 20) / w.ld);
    if (silu)
      prefill::gemm_l0_silu(cx_, kc_, gb, x->as<uint16_t>(), w.w->as<uint16_t>(), out.as<uint16_t>(), w.N / 2, false,
                            small_max);
    else
      prefill::gemm_l0(cx_, kc_, gb, x->as<uint16_t>(), w.w->as<uint16_t>(), out.as<float>(), false, false, false,
                       small_max);
    return;
  }
  const uint32_t Mp = pad256(C), Kq = (w.K + 1023) / 1024 * 1024;
  // the columns computed: N rounded to the GEMM's 256 (q||k||v||gate: 3328 of the file's 4096)
  const uint32_t N = pad256(w.N), ldc = silu ? w.N / 2 : N;
  if (x)
    cx_.launch(kc_(kl::quant_variant(w.K), "pf_quant_had"), Mp, 1, 1,
               {PtrArg(x->ptr()), PtrArg(signs(Kq).ptr()), PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), arg_val(w.K)});
  const std::string gv = b16 ? "pf_gemm_i8_B16" : kernels::pf_gemm_i8_variant(silu);
  // in_proj, q||k||v||gate and gate||up (more than 8 column blocks): 128-row work-groups in groups of 8 row blocks,
  // so a wave reads a weight column block once for 8 row blocks; out / o_proj and w2 (8) by the table
  const bool wide = N / kernels::kPfGemmI8WgN > 8;
  const uint32_t wgm = wide ? 128 : kernels::pf_gemm_i8_wg_m(Kq, N, Mp);
  l0::Kernel& gemm = kc_(wide         ? kernels::pf_gemm_i8_m128_rg8_variant(gv)
                         : wgm == 128 ? kernels::pf_gemm_i8_m128_variant(gv)
                                      : gv,
                         "pf_gemm_i8");
  // w2 at 256 rows (K 8192, 16 work-groups on 32 cores): K split over the cores in int32 slices, their sum scaled by
  // pf_gemm_i8_skred - the same bytes, faster
  const uint32_t wgs = Mp / wgm * (N / kernels::kPfGemmI8WgN);
  if (wgm == 128 && Kq >= 8192 && wgs < kernels::kBuiltXeCores) {
    const uint32_t splits = kernels::kBuiltXeCores / wgs;
    cx_.launch(kc_("pf_gemm_i8_M128_SK", "pf_gemm_i8"), Mp / wgm, N / kernels::kPfGemmI8WgN, splits,
               {PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.w->ptr()), PtrArg(w.ws->ptr()), PtrArg(sk_->ptr()),
                arg_val(Mp), arg_val(Kq), arg_val(N), arg_val(Kq / 2), arg_val(w.ld), arg_val(N)});
    cx_.launch(kc_(b16 ? "pf_gemm_i8_skred_B16" : "pf_gemm_i8_skred", "pf_gemm_i8_skred"), N / 256, Mp, 1,
               {PtrArg(sk_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.ws->ptr()), PtrArg(out.ptr()), arg_val(Mp),
                arg_val(N), arg_val(ldc), arg_val(splits)});
    return;
  }
  if (silu)
    cx_.launch(gemm, Mp / wgm, N / kernels::kPfGemmI8WgN, 1,
               {PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.w->ptr()), PtrArg(w.ws->ptr()), PtrArg(out.ptr()),
                arg_val(Mp), arg_val(Kq), arg_val(N), arg_val(Kq / 2), arg_val(w.ld), arg_val(ldc),
                PtrArg(kc_.silu_table(cx_))});
  else
    cx_.launch(gemm, Mp / wgm, N / kernels::kPfGemmI8WgN, 1,
               {PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), PtrArg(w.w->ptr()), PtrArg(w.ws->ptr()), PtrArg(out.ptr()),
                arg_val(Mp), arg_val(Kq), arg_val(N), arg_val(Kq / 2), arg_val(w.ld), arg_val(ldc)});
}

size_t Pass::scratch_bytes(const model::Lfm3Desc& d, uint32_t rows, uint32_t head_rows, bool w8a8) {
  const size_t R = pad256(rows), H = d.hidden, hr = head_rows == 0 ? 0 : pad256(head_rows);
  const size_t q8 = w8a8 ? R * 8192 + R * 4 + kSplitKBytes : 0;
  return R * 4 + R * H * 2 * 3 /* resid, x, y */ + R * 3 * H * 4 + R * d.inter * 2 + R * d.q_n() * 2 +
         R * d.kv_n() * 2 * 2 + R * d.q_heads * 4 + R * 8 + R * 16 /* seg */ + size_t(kl::kG) * kMaxRows * 4 +
         hr * H * 2 + hr * d.vocab * 4 + q8 +
         (hr == 0 ? 0 : size_t(d.vocab) * (H * 2 + 4));   // the asked ids and their embedding rows: at most the vocabulary
}

size_t Pass::weights_bytes(const model::Lfm3Desc& d, bool w8a8) {
  const size_t H = d.hidden;
  // W8A8: Kq x Np bytes and Np column scales a linear (Kq, Np: K, N rounded up to 1024)
  const auto q8 = [](size_t K, size_t N) {
    const size_t Kq = (K + 1023) / 1024 * 1024, Np = (N + 1023) / 1024 * 1024;
    return Kq * Np + Np * 4;
  };
  size_t b = size_t(d.vocab) * H * 2 + H * 4 + size_t(2) * kMaxRows * 128 * 4;   // embed, final norm, two RoPE tables
  for (model::Lfm3Layer k : d.kinds) {
    if (w8a8)
      b += (k == model::Lfm3Layer::Conv ? q8(H, 3 * H) + H * d.conv_taps * 4 + q8(H, H)
                                        : q8(H, d.qkvg_n()) + size_t(2) * d.head_dim * 4 + q8(d.q_n(), H)) +
           q8(H, 2 * d.inter) + q8(d.inter, H) + 4 * H * 4;
    else
      b += (k == model::Lfm3Layer::Conv ? H * pad256(3 * H) * 2 + H * d.conv_taps * 4 + H * H * 2
                                        : H * kl::kQkvLd * 2 + size_t(2) * d.head_dim * 4 + size_t(d.q_n()) * H * 2) +
           H * 2 * d.inter * 2 + size_t(d.inter) * H * 2 + 4 * H * 4;
  }
  return b;
}

void Pass::reserve(uint32_t rows) {
  const uint32_t R = pad256(rows);
  if (R <= cap_) return;
  const uint32_t H = d_.hidden;
  auto dev = [&](size_t bytes) { return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes); };
  ids_ = dev(size_t(R) * 4);
  resid_ = dev(size_t(R) * H * 2);
  x_ = dev(size_t(R) * H * 2);
  part_ = dev(size_t(R) * 3 * H * 4);   // in_proj's 6144 columns, the widest fp32 output
  y_ = dev(size_t(R) * H * 2);
  h_ = dev(size_t(R) * d_.inter * 2);
  aq_ = dev(size_t(R) * d_.q_n() * 2);
  k_ = dev(size_t(R) * d_.kv_n() * 2);
  v_ = dev(size_t(R) * d_.kv_n() * 2);
  gate_ = dev(size_t(R) * d_.q_heads * 4);
  span_ = dev(size_t(R) * 8);
  if (w8a8_) {
    xq_ = dev(size_t(R) * 8192);   // the widest rotated K: w2's 7680 zero-extended
    xs_ = dev(size_t(R) * 4);
    if (!sk_) sk_ = dev(kSplitKBytes);
  }
  if (!sumsq_r_) sumsq_r_ = dev(size_t(kl::kG) * kMaxRows * 4);
  cap_ = R;
}

Answer Pass::run(const Sequence& s) {
  const Sequence* one = &s;
  return std::move(run(std::span<const Sequence* const>(&one, 1)).front());
}

std::vector<Answer> Pass::run(std::span<const Sequence* const> seqs) {
  const uint32_t H = d_.hidden, M = kMaxRows, G = kl::kG, n = uint32_t(seqs.size());
  if (n == 0) throw std::invalid_argument("d1 pass: no sequence");
  // several sequences one after another in the rows: the kernels that read across rows take their SEGS builds and
  // stop at each row's sequence (seg [C][4]: its first row, its end, the end of its state, spare), so each sequence's
  // rows are its own pass's bytes (lfm3_pass_packed_test); one sequence keeps the plain builds
  const bool segs = n > 1;
  std::vector<uint32_t> row0(n + 1, 0);   // sequence i's rows [row0[i], row0[i + 1])
  for (uint32_t i = 0; i < n; ++i) {
    const Sequence& s = *seqs[i];
    const uint32_t C = uint32_t(s.ids.size());
    if (C == 0 || C > kMaxRows) throw std::invalid_argument("d1 pass: 1 to 65536 tokens a sequence");
    for (uint32_t r : s.slot_rows)
      if (r >= C) throw std::invalid_argument("d1 pass: a slot row past the sequence");
    for (uint32_t r : s.head_rows)
      if (r >= C) throw std::invalid_argument("d1 pass: a head row past the sequence");
    if (!s.head_ids.empty() && s.head_ids.size() != s.head_rows.size())
      throw std::invalid_argument("d1 pass: head_ids needs one list a head row");
    if (s.state_rows > C) throw std::invalid_argument("d1 pass: state rows past the sequence");
    for (uint32_t id : s.ids)
      if (id >= d_.vocab) throw std::invalid_argument("d1 pass: a token id past the vocabulary");
    for (const auto& ids : s.head_ids)
      for (uint32_t id : ids)
        if (id >= d_.vocab) throw std::invalid_argument("d1 pass: an asked id past the vocabulary");
    if (!s.media.empty()) {
      if (audio_id_ == 0) throw std::invalid_argument("d1 pass: media rows, and " + d_.name + " has no audio encoder");
      check_media(s, audio_id_);
    }
    row0[i + 1] = row0[i] + C;
  }
  const uint32_t C = row0[n];
  if (C > kMaxRows) throw std::invalid_argument("d1 pass: the sequences together past 65536 tokens");
  // the rows: ids, question spans (absolute), the row table, the head rows
  std::vector<uint32_t> ids, span, seg, head_rows;
  ids.reserve(C);
  span.reserve(size_t(C) * 2);
  if (segs) seg.reserve(size_t(C) * 4);
  for (uint32_t i = 0; i < n; ++i) {
    const Sequence& s = *seqs[i];
    const uint32_t g0 = row0[i];
    ids.insert(ids.end(), s.ids.begin(), s.ids.end());
    for (uint32_t v : question_spans(s)) span.push_back(v + g0);
    for (uint32_t r = 0; segs && r < s.ids.size(); ++r) seg.insert(seg.end(), {g0, row0[i + 1], g0 + s.state_len, 0u});
    for (uint32_t r : s.head_rows) head_rows.push_back(r + g0);
  }
  // the head's columns: every head row's asked ids, each once, when every sequence with head rows asks; else the
  // whole vocabulary, an asked id read from its column (each logit the whole head's: its column's sums in the same
  // order)
  bool asked = false, whole = false;
  for (const Sequence* q : seqs)
    if (!q->head_rows.empty()) (q->head_ids.empty() ? whole : asked) = true;
  asked = asked && !whole;
  std::vector<uint32_t> cols;
  for (const Sequence* q : seqs)
    for (const auto& a : q->head_ids) cols.insert(cols.end(), a.begin(), a.end());
  std::sort(cols.begin(), cols.end());
  cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
  reserve(C);
  if (segs && (!seg_ || seg_->size() < seg.size() * 4))
    seg_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, size_t(pad256(C)) * 16);
  l0::CmdList imm = l0::CmdList::immediate(ctx_);
  imm.copy(ids_->ptr(), ids.data(), size_t(C) * 4);
  imm.copy(span_->ptr(), span.data(), span.size() * 4);
  if (segs) imm.copy(seg_->ptr(), seg.data(), seg.size() * 4);
  // the head: x [pad256(nh)][H] against the tied embedding's N rows (the vocabulary, or the asked ids'), ldc a row
  const uint32_t nh = uint32_t(head_rows.size()), N = asked ? uint32_t(cols.size()) : d_.vocab,
                 ldc = asked ? pad256(N) : d_.vocab;
  const bool head = nh != 0 && N != 0;
  auto grow = [&](std::unique_ptr<l0::Mem>& m, size_t bytes) {
    if (!m || m->size() < bytes) m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes);
  };
  if (head) {   // head_idx_: the head rows, then the asked ids
    std::vector<uint32_t> idx = head_rows;
    if (asked) idx.insert(idx.end(), cols.begin(), cols.end());
    grow(head_idx_, idx.size() * 4);
    grow(head_x_, size_t(pad256(nh)) * H * 2);
    grow(logits_, size_t(pad256(nh)) * ldc * 4);
    if (asked) grow(head_w_, size_t(ldc) * H * 2);
    imm.copy(head_idx_->ptr(), idx.data(), idx.size() * 4);
  }
  auto* ctrl = ctrl_->as<runtime::Control>();
  ctrl->pos = 0;
  ctrl->n_active = C;

  (void)cx_.take_launch_metrics();   // B70_PREFILL_PROFILE: this pass's launches only
  const size_t first = cx_.launches();
  std::vector<std::pair<size_t, const char*>> stages;   // the launch each stage starts at
  auto stage = [&](const char* name) { stages.emplace_back(cx_.launches() - first, name); };
  const auto t0 = std::chrono::steady_clock::now();
  auto go = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                std::initializer_list<prefill::KernelArg> args) { cx_.launch(kc_(v, e), gx, gy, gz, args); };
  // a SEGS build's launch: `args`, then the row table
  auto go_seg = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                    std::initializer_list<prefill::KernelArg> args) {
    std::vector<prefill::KernelArg> a(args);
    if (segs) a.push_back(PtrArg(seg_->ptr()));
    cx_.launch(kc_(v, e), gx, gy, gz, std::span<const prefill::KernelArg>(a));
  };
  auto norm = [&](const l0::Mem& w) {
    go(kl::norm_variant(), "kol_norm_finish", kl::kNormW, C, 1,
       {PtrArg(sumsq_r_->ptr()), PtrArg(resid_->ptr()), PtrArg(w.ptr()), PtrArg(x_->ptr())});
  };
  // the fused norms below 1024 rows with 4 sub-groups a 1024-block (more lanes a row), from 1024 rows 1
  const unsigned hsg = C < 1024 ? 4 : 1;
  // W8A8: in_proj, q||k||v||gate, out / o_proj and w2 stored as bf16 for the conv, the attention prep and the sandwich
  // (half the bytes written and read; the same words those readers made of the fp32 sums)
  const bool b16 = w8a8_;
  // part [C][H] -> a, Σa²; resid += post_norm(a); x = next(resid) in one launch - W8A8 with a linear after: x's rows
  // rotated and quantised into xq_ / xs_
  auto sandwich = [&](const l0::Mem& post, const l0::Mem& next, bool quant) {
    if (quant)
      go(kl::norm_quant_variant(true, hsg), "pf_sandwich_norm_quant", 1, C, 1,
         {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(post.ptr()), PtrArg(next.ptr()),
          PtrArg(signs(H).ptr()), PtrArg(xq_->ptr()), PtrArg(xs_->ptr())});
    else
      go(kl::sandwich_variant(hsg, b16), "pf_sandwich_norm", 1, C, 1,
         {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(post.ptr()), PtrArg(next.ptr()), PtrArg(x_->ptr())});
  };
  const l0::Mem* xin = w8a8_ ? nullptr : x_.get();   // a norm's output as a linear reads it

  stage("embed");
  go(kl::embed_variant(), "pf_embed_gather", 1, C, 1,
     {PtrArg(ids_->ptr()), PtrArg(embed_->ptr()), PtrArg(resid_->ptr()), arg_val(C)});
  for (uint32_t i = 0; i < n; ++i)
    for (const MediaRows& r : seqs[i]->media)   // the audio rows over their runs' embedding
      cx_.copy(resid_->as<uint16_t>() + (size_t(row0[i]) + r.at) * H, r.bf16.get(), size_t(r.n) * H * 2);
  stage("norm");
  if (w8a8_) {
    go(kl::norm_quant_variant(false, hsg), "pf_res_norm_quant", 1, C, 1,
       {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(layers_[0].norm_op->ptr()), PtrArg(signs(H).ptr()),
        PtrArg(xq_->ptr()), PtrArg(xs_->ptr()), arg_val(M)});
  } else {
    go(kl::fold_variant(false), "pf_res_fold", G, C, 1,
       {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(sumsq_r_->ptr()), arg_val(M)});
    norm(*layers_[0].norm_op);
  }
  for (size_t l = 0; l < layers_.size(); ++l) {
    const Layer& L = layers_[l];
    if (L.kind == model::Lfm3Layer::Conv) {
      stage("conv_in");
      linear(L.mix_in, xin, C, *part_, false, b16);
      stage("conv");
      // W8A8: out_proj's operand rotated and quantised by the conv itself, 4 sub-groups a block below 8k rows (the taps
      // tap-major and the hardware bf16 convert)
      if (w8a8_)
        go_seg(kl::conv_quant_variant(C < 8192 ? 4 : 1, segs), "lfm3_short_conv_quant", 1, C, 1,
           {PtrArg(part_->ptr()), PtrArg(L.conv_taps->ptr()), PtrArg(signs(H).ptr()), PtrArg(xq_->ptr()),
            PtrArg(xs_->ptr())});
      else
        go_seg(kl::conv_variant(b16, segs), "lfm3_short_conv", H / kl::kConvWg, C, 1,
           {PtrArg(part_->ptr()), PtrArg(L.conv_taps->ptr()), PtrArg(y_->ptr()), arg_val(C)});
    } else {
      const bool sliding = L.kind == model::Lfm3Layer::Sliding;
      stage("qkvg");
      linear(L.mix_in, xin, C, *part_, false, b16);
      stage("attn_prep");
      // one sub-group a head, q out as bf16
      go_seg(kl::attn_prep_variant(b16, segs), "kol_attn_prep", 1, C, 1,
         {PtrArg(ctrl_->ptr()), PtrArg(part_->ptr()), PtrArg(L.qk_norm->ptr()),
          PtrArg((sliding ? rope_sliding_ : rope_full_)->ptr()), PtrArg(aq_->ptr()), PtrArg(k_->ptr()),
          PtrArg(v_->ptr()), PtrArg(gate_->ptr())});
      stage(sliding ? "flash_sliding" : "flash_full");
      // the query in the lane, 16 rows a sub-group, faster than the 8-row form; bf16's window keeps the 8-row
      // form, whose sum order is closer to fp32 there
      const bool qlane = !sliding || w8a8_;
      const uint32_t rpw = qlane ? kl::kSetRpw : kl::kRpw;
      go_seg(!sliding ? kl::flash_set_variant(false, segs)
             : w8a8_  ? kl::flash_window_variant(segs)
                      : kl::flash_variant(true, segs),
             "kol_pf_flash_attn", (C + rpw - 1) / rpw,
         d_.kv_heads, d_.q_heads / d_.kv_heads / kl::kHpw,
         {PtrArg(aq_->ptr()), PtrArg(k_->ptr()), PtrArg(v_->ptr()), PtrArg(y_->ptr()), arg_val(0u), arg_val(C),
          arg_val(segs ? 0u : seqs[0]->state_len), PtrArg(span_->ptr()), PtrArg(gate_->ptr())});
    }
    stage(L.kind == model::Lfm3Layer::Conv ? "conv_out" : "o_proj");
    linear(L.mix_out, w8a8_ && L.kind == model::Lfm3Layer::Conv ? nullptr : y_.get(), C, *part_, false, b16);
    stage("sandwich");
    sandwich(*L.norm_post_op, *L.norm_ffn, w8a8_);
    stage("w13");
    linear(L.w13, xin, C, *h_, true);
    stage("w2");
    linear(L.w2, h_.get(), C, *part_, false, b16);
    stage("sandwich");
    const bool last = l + 1 == layers_.size();
    sandwich(*L.norm_post_ffn, last ? *final_norm_ : *layers_[l + 1].norm_op, w8a8_ && !last);   // the head: bf16
  }

  // the head at the code slots: their rows gathered on the pass's list (the embedding's gather over x: a row index is
  // below kMaxRows, inside its bound of the vocabulary), not copied on the host after a wait for the pass; asked ids:
  // their embedding rows gathered and the same GEMM over those alone, each logit the whole head's (its column's sums
  // in the same order)
  if (head) {
    stage("head");
    go(kl::embed_variant(), "pf_embed_gather", 1, nh, 1,
       {PtrArg(head_idx_->ptr()), PtrArg(x_->ptr()), PtrArg(head_x_->ptr()), arg_val(nh)});
    if (asked)
      go(kl::embed_variant(), "pf_embed_gather", 1, N, 1,
         {PtrArg(head_idx_->as<uint32_t>() + nh), PtrArg(embed_->ptr()), PtrArg(head_w_->ptr()), arg_val(N)});
    const GemmBatch gb{nh, H, N, 1, H, H, ldc, 0, 0, 0};
    prefill::gemm_l0(cx_, kc_, gb, head_x_->as<uint16_t>(), (asked ? head_w_ : embed_)->as<uint16_t>(),
                     logits_->as<float>(), true);
  }
  cx_.wait();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::map<std::pair<std::string, std::string>, std::pair<size_t, double>> profile;
  const auto metrics = cx_.take_launch_metrics();
  for (size_t i = 0, st = 0; i < metrics.each.size(); ++i) {
    while (st + 1 < stages.size() && stages[st + 1].first <= i) ++st;
    auto& e = profile[{stages[st].second, metrics.each[i].first}];
    ++e.first;
    e.second += metrics.each[i].second;
  }
  std::vector<float> lg;
  if (head) {
    lg.resize(size_t(nh) * ldc);
    imm.copy(lg.data(), logits_->ptr(), lg.size() * 4);
  }
  std::vector<Answer> outs(n);
  for (uint32_t i = 0, j0 = 0; i < n; j0 += uint32_t(seqs[i]->head_rows.size()), ++i) {
    const Sequence& s = *seqs[i];
    const size_t g0 = row0[i];
    Answer& out = outs[i];
    out.ms = ms;   // the whole pass's
    out.profile = profile;
    out.slot_hidden.resize(s.slot_rows.size() * H);
    for (size_t j = 0; j < s.slot_rows.size(); ++j)
      imm.copy(out.slot_hidden.data() + j * H, x_->as<uint16_t>() + (g0 + s.slot_rows[j]) * H, size_t(H) * 2);
    out.state_hidden.resize(size_t(s.state_rows) * H);
    if (s.state_rows != 0) imm.copy(out.state_hidden.data(), x_->as<uint16_t>() + g0 * H, out.state_hidden.size() * 2);
    if (!head) continue;
    const uint32_t nj = uint32_t(s.head_rows.size());
    if (s.head_ids.empty()) {
      out.logits.resize(size_t(nj) * ldc);
      for (size_t k = 0; k < out.logits.size(); ++k) out.logits[k] = common::f32_to_bf16(lg[size_t(j0) * ldc + k]);
    }
    for (uint32_t j = 0; !s.head_ids.empty() && j < nj; ++j)
      for (uint32_t id : s.head_ids[j])
        out.logits.push_back(common::f32_to_bf16(
            lg[size_t(j0 + j) * ldc +
               (asked ? size_t(std::lower_bound(cols.begin(), cols.end(), id) - cols.begin()) : size_t(id))]));
  }
  return outs;
}

}  // namespace runtime::lfm3
