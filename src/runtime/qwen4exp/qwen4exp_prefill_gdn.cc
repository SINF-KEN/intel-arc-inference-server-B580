#include "runtime/qwen4exp/qwen4exp_prefill_gdn.h"

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/profile.h"

// gdn_chunk_q4 - runtime/prefill/gdn.cc's launches (a MoE model's one-launch intra form: six), statement for
// statement in their order, grids and arguments, over GdnChunkBuffers instead of a PrefillScratch, on Qwen3.8's one-card
// bitwise forms (front _PL, scan _OB; a tensor-parallel card's own _GK8V24 forms); the one binding
// that differs is the head (pf_gated_head _SIG_OB). The comments of gdn.cc hold for every launch here (ordering is the Context's list's alone;
// launch 9 is the only writer of the state).
namespace runtime::qwen4exp {
namespace {

using prefill::arg_val;
using prefill::Phase;
using prefill::PtrArg;
namespace kq = kernels::qwen4exp;

// gdn.cc's constants (Qwen3.8's GDN shape, which this family shares: kq::kGdnHeads 48 v-heads, 16 k-heads, 10240
// conv channels; a tensor-parallel card's 8 / 24 heads, 5120 channels, come in through GdnChunkBuffers).
constexpr uint32_t kHd = kq::kGdnHd;
constexpr uint32_t kConvWg = 256, kStateColChunks = 4, kConvBlock = 128;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::gdn_chunk_q4: " + what);
}

// one call's launches (gdn_chunk_q4's, by their numbers)
class Call {
 public:
  Call(prefill::Context& cx, prefill::KernelCache& kc, const GdnChunkBuffers& b, uint32_t pos, uint32_t C)
      : cx_(cx), kc_(kc), b_(b), pos_(pos), C_(C), kv_(b.v_heads), conv_dim_((2 * b.k_heads + b.v_heads) * kHd),
        nch_((C + kGdnChunk - 1) / kGdnChunk), pb_(b.qkvz_bf16 ? "_PB" : "") {
    require(C > 0 && C <= kq::kPfCMax,
            "C = " + std::to_string(C) + " is outside (0, " + std::to_string(kq::kPfCMax) + "]");
    require(b.qkvz && b.ab && b.state && b.ring && b.small && (b.y || (b.had_sgn && b.xq && b.xs)) && b.xb && b.seed && b.g && b.beta && b.A2 && b.w &&
                b.u && b.o,
            "a buffer is missing");
    bool set_heads = false;   // a shape set's heads (Flash-Next's and q4d's 16 / 48, q4m's 16 / 32)
    for (const kq::Q4Shapes* s : kq::kShapeSets)   // or a tensor-parallel card's half of them
      set_heads |= (b.k_heads == s->gdn_k_heads && kv_ == s->gdn_v_heads) ||
                   (2 * b.k_heads == s->gdn_k_heads && 2 * kv_ == s->gdn_v_heads);
    require(set_heads, "the GDN heads are a shape set's (16 / 48, 16 / 32) or a tensor-parallel card's (8 / 24, 8 / 16)");
    require(conv_dim_ % kConvWg == 0, "the conv channels are whole work-groups");
    require(b.ab_pitch == 128 || b.ab_pitch == kq::kPfAbPitch, "a||b's row pitch is neither 128 nor the GEMM's");
  }
  //  1 - lift the ring's three older slots (pos-3..pos-1) into a flat seed.
  void seed() const {
    cx_.launch(kc_(conv(), "pf_gdn_seed"), conv_dim_ / kConvWg, 1, 1, {PtrArg(b_.ring), PtrArg(b_.seed), arg_val(pos_)});
    prefill::profile_wait(cx_, Phase::kGdnSeed);
  }
  //  2-3 - conv + SiLU + q / k l2norm in one launch (gdn.cc's pf_gdn_front; _PL, a lane's
  //        partials read first), bitwise.
  void front() const {
    cx_.launch(kc_(kernels::pf_gdn_front_variant(b_.k_heads, kv_) + "_PL" + pb_, "pf_gdn_front"), conv_dim_ / kConvWg,
               (C_ + 31) / 32, 1,
               {PtrArg(b_.qkvz), PtrArg(b_.seed), PtrArg(b_.small), PtrArg(b_.xb), PtrArg(b_.ring), arg_val(pos_),
                arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kGdnConv);
  }
  //  4 - head scalars and the intra-chunk cumulative gate.
  void gate() const {
    const std::string gate =
        b_.ab_pitch == 128 ? conv() : kernels::pf_gdn_gate_gemm_variant(b_.k_heads, kv_, kq::kPfAbPitch);
    cx_.launch(kc_(gate, "pf_gdn_gate"), kv_, nch_, 1,
               {PtrArg(b_.ab), PtrArg(b_.small), PtrArg(b_.g), PtrArg(b_.beta), arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kGdnGate);
  }
  //  5-8 (as Qwen3.8's one-card walk) - A, T, w / u and A2 in one launch: gdn.cc's
  //      pf_gdn_intra, one work-group per (v-head, 64-row sub-chunk), the scan's inputs in its layouts. Judged, not
  //      bitwise against pf_gdn_wy's four (DPAS dots, a blocked solve, T as hi / lo limbs; Q1-Q4 bf16 as before).
  //      Every walk binds it: one card and a pipeline stage at 16 / 48 heads (Qwen3.8's binary), a tensor-parallel
  //      card at 8 / 24 (pf_gdn_intra_GK8V24), INTRA_WU2 both; b.intra names the int8 pass's own. b.A is not read.
  void intra() const {
    cx_.launch(kc_(b_.intra.empty() ? kernels::pf_gdn_intra_variant(b_.k_heads, kv_) : b_.intra, "pf_gdn_intra"), kv_, nch_, 1,
               {PtrArg(b_.xb), PtrArg(b_.g), PtrArg(b_.beta), PtrArg(b_.w), PtrArg(b_.u), PtrArg(b_.A2), arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kGdnWu);
  }
  //  9 - the sequential chunk-to-chunk state scan; the only writer of the state. (_OB): o written as the bf16
  //      word the head rounds it to, q.S beside w.S, two barriers a step - bitwise.
  void scan() const {
    // a tensor-parallel card's 24 heads: the 16-column scan (_OB_V16, twice the work-groups - 96 left the card part idle)
    const bool v16 = kv_ == kq::kTpGdnV;
    cx_.launch(kc_(kernels::pf_gdn_scan_variant(b_.k_heads, kv_) + (v16 ? "_OB_V16" : "_OB"), prefill::gdn_scan_entry_name()),
               kv_, v16 ? 2 * kStateColChunks : kStateColChunks, 1,
               {PtrArg(b_.xb), PtrArg(b_.w), PtrArg(b_.u), PtrArg(b_.A2), PtrArg(b_.g), PtrArg(b_.state), PtrArg(b_.o),
                arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kGdnScan);
  }
  // 10 - the gated head with the model's gate (sigmoid: pf_gated_head _SIG_OB, bitwise _SIG; silu: _OB), one sub-group
  //      a (position, head), 8 heads a work-group, on the bf16 o: the mixer's last launch, y post-gate.
  //      The int8 pass: pf_gated_head_had, a position's heads a work-group, the row rotated and quantised into xq / xs.
  void head() const {
    const void* gated_w = static_cast<const uint8_t*>(b_.small) + b_.gated_norm_off;
    const std::string head = kernels::pf_gated_head_variant(b_.k_heads, kv_) + (b_.gate_silu ? "_OB" : "_SIG_OB") + pb_;
    if (b_.xq)
      cx_.launch(kc_(kernels::fp32_form(head, b_.had_f32), "pf_gated_head_had"), 1, C_, 1,
                 {PtrArg(b_.qkvz), PtrArg(b_.o), PtrArg(gated_w), PtrArg(b_.had_sgn), PtrArg(b_.xq), PtrArg(b_.xs)});
    else
      cx_.launch(kc_(head, "pf_gated_head_sg"), kv_ / 8, C_, 1,
                 {PtrArg(b_.qkvz), PtrArg(b_.o), PtrArg(gated_w), PtrArg(b_.y), arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kGdnHead);
  }

 private:
  std::string conv() const { return kernels::pf_gdn_conv_variant(b_.k_heads, kv_); }
  prefill::Context& cx_;
  prefill::KernelCache& kc_;
  const GdnChunkBuffers& b_;
  const uint32_t pos_, C_, kv_, conv_dim_, nch_;
  const std::string pb_;   // the qkv||z partials as bf16 words (gdn.cc's partials_bf16)
};

}  // namespace

// Each call: seed -> front (reads the seed, writes xb and the ring) and gate (writes g and beta) -> intra -> scan ->
// head. The next call's seed reads the ring this call's front wrote and may overwrite the seed rows from then on; its
// front and gate may overwrite xb, g and beta once this call's scan, their last reader, is done. So those three run
// beside this call's intra and head, which touch none of what they write. The groups hold launches of one register
// count only (the scan's may differ): between two counts the card drains, and nothing overlaps.
void gdn_calls_q4(prefill::Context& cx, prefill::KernelCache& kc, std::span<const GdnCall> calls) {
  if (calls.empty()) return;
  std::vector<Call> c;
  c.reserve(calls.size());
  for (const GdnCall& k : calls) c.emplace_back(cx, kc, k.b, k.pos, k.C);
  const void* const small = calls[0].b.small;   // the layer's weights
  c[0].seed();
  cx.group({small}, [&] {
    c[0].front();
    c[0].gate();
  });
  for (size_t i = 0; i < c.size(); ++i) {
    const Call* next = i + 1 < c.size() ? &c[i + 1] : nullptr;
    cx.group({}, [&] {
      c[i].intra();
      if (next) next->seed();
    });
    c[i].scan();
    cx.group({small}, [&] {
      c[i].head();
      if (next) {
        next->front();
        next->gate();
      }
    });
  }
}

void gdn_chunk_q4(prefill::Context& cx, prefill::KernelCache& kc, const GdnChunkBuffers& b, uint32_t pos, uint32_t C) {
  const GdnCall call{b, pos, C};
  gdn_calls_q4(cx, kc, {&call, 1});
}

}  // namespace runtime::qwen4exp
