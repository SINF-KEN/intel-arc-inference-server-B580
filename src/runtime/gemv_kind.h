#pragma once
// gemv_kind.h - which linear kernel a captured list binds, by its row count.
//
//   runtime::gemv_kind(M)   LinearKind::Gemv at M = 1, LinearKind::SmallM at M >= 2.
//
// The ONE rule, applied where a list binds a linear: runtime/capture.cc's gemv() / gemv_i8w() helpers (every
// decode, verify, tap-verify, stage and row list; the DFlash drafter's own lists stay on gemv_i8w).
// `Gemv` binds the gemv / gemv_i8w binaries - every M = 1 list (plain decode, ingest, generate,
// the MTP draft list, the prefill tail's head) (the enum and the rule itself live in
// kernels/linear_kind.h so the kernels-side name lists apply the same rule). `SmallM` binds gemm_sm / gemm_sm_i8w
// for the shapes of kernels::kSmallMTuning and gemv / gemv_i8w for the rest (kernels::int4_linear_variant /
// int8_linear_variant, src/kernels/kernels.h). Not a user flag and not an environment variable:
// the only override is `CaptureOptions::force_linear`, for tests and probes that compare the two
// kernels inside one list.
//
// Interface kept small on purpose: verify_attn_kind(M, keys, kv) sits beside this rule and reads
// nothing from it.
#include <cstddef>
#include <cstdint>

#include "kernels/linear_kind.h"
#include "runtime/verify_attn.h"

namespace l0 { class CmdList; }

namespace runtime {

struct ProfileEvents;

using kernels::LinearKind;
using kernels::gemv_kind;   // constexpr LinearKind gemv_kind(unsigned M): Gemv at M = 1, SmallM at M >= 2

// Test / probe only: force one kernel at every M of a capture (`Auto` = gemv_kind).
enum class LinearForce : uint8_t { Auto, Gemv, SmallM };
// `force_attn` forces the verify attention (v2 or attn_verify_dpas) at every M >= 2 instead of
// runtime/verify_attn.h's rule - tests, probes and the engines' second (deep) verify lists.
struct CaptureOptions {
  LinearForce force_linear = LinearForce::Auto;
  VerifyAttnForce force_attn = VerifyAttnForce::Auto;
  // Test / probe only: Qwen3.8-Flash-Next's verify lists bind the per-row MoE (q4_moe) instead of the union-read one
  // (q4_moe_union) - the timing pairs against the per-row form.
  bool force_per_row_moe = false;
  // Test / probe only: Qwen3.8-Flash-Next with the MTP head also captures the 8-row verify lists (M = 5..8, the
  // DFlash drafter's; here with the head's KV pass), so the head's engine checks and times them.
  bool eight_rows = false;
  // Test / probe only (tools/probe/probe_vattn_ab.cc): a device buffer of fa_layers x kAttnDumpLayerBytes. Set, every
  // FA layer f of the walk appends three copies after its attention pair into slice f: attn_q (fp32 [8][6144]),
  // attn_gate (fp32 [8][6144]) and attn_out (bf16 [8][6144]); rows past the list's M are left as they were. Null
  // (every production capture): nothing is appended.
  void* attn_dump = nullptr;
  // DFlash tests / probes only: one event per launch; one pool per live profiled list.
  ProfileEvents* profile = nullptr;
  uint32_t profile_m = 0;   // tap verify: instrument this width only; 0 leaves verify uninstrumented
  uint32_t profile_keys = 1;   // select its shallow/deep list at this row-0 key count
  // Test / probe: the same projection with timestamps, used instead of a pending production projection.
  l0::CmdList* profile_projection = nullptr;
  // Test / probe: isolate the DFlash target head from its body when comparing linear arithmetic.
  LinearForce force_dflash_head = LinearForce::Auto;
  // DFlash's H1/B4 geometry; tests/probes may force the H4/B8 one with zeros.
  uint32_t dflash_attn_heads = 1;
  uint32_t dflash_attn_rows = 4;
  // df_attn_part on DPAS (df_attn_dpas.cl; the reduce stays the H1/B4 binary's) - production; tests
  // and probes clear it for the scalar part (the grid forms above).
  bool dflash_attn_dpas = true;
  // The DPAS part's key split a head (df_attn_dpas.cl's KS: 1, 2 or 4) on one card. KS 2 is the 2D-read build. A TP
  // card's half keeps KS 4 (its shape has no KS 2 build).
  uint32_t dflash_attn_ks = 2;
  // verify-cost-m8 probe only: a tap verify list binds gdn_step_slots_M<M>_N8_P1 (row 0's state stored alone - wrong
  // states, timing only).
  bool probe_gdn_one_store = false;
  // verify-cost-m8 probe: a||b's K split at any M >= 2 (0: gemv_bf16_tiling's).
  uint32_t probe_ab_ksplit = 0;
  // verify-cost-m8 probe: the DPAS verify attention's key blocks a row (0: DecodeScratch::kAttnV2Blocks).
  uint32_t probe_attn_tgt = 0;
};
// One FA layer's slice of CaptureOptions::attn_dump (Qwen3.8's 24 x 256 q heads, 8 rows).
inline constexpr size_t kAttnDumpRow = 24 * 256;
inline constexpr size_t kAttnDumpLayerBytes = 8 * kAttnDumpRow * (4 + 4 + 2);
inline CaptureOptions attn_forced(VerifyAttnForce f) {
  CaptureOptions o;
  o.force_attn = f;
  return o;
}
constexpr LinearKind linear_kind(uint32_t M, const CaptureOptions& o) {
  return o.force_linear == LinearForce::Gemv     ? LinearKind::Gemv
         : o.force_linear == LinearForce::SmallM ? LinearKind::SmallM
                                                 : gemv_kind(M);
}

}  // namespace runtime
