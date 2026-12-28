#pragma once
// which attention an M-row verify list binds - the v2 pair
// (attn_v2_M<M>_T32[_KV8]: attn_decode_v2 + attn_reduce_v2) or attn_verify_dpas (src/kernels/attn_verify_dpas.cl,
// the DPAS kernel writing v2's partials) + the SAME v2 binary's attn_reduce_v2. Header-only, no Level Zero: the
// capture (runtime/capture.cc's attn_pair) asks it, tests/runtime/verify_attn_test.cc checks it on the host.
//
// The rule: V2 at M = 1 (plain decode never switches), at any heads but
// Qwen3.8's 24 / 4 (and per-card 12 / 2, verify_attn_heads), for an (M, KV form) the table lacks (no binary is built there); else the
// table: Dpas from `dpas_from` keys of row 0 (pos + 1) on. Ties keep v2 (dpas needs
// v2 / dpas >= 1.03 with the range's low end > 1.00).
//
// Not a user flag and not an environment variable (no new env vars in the engine): the
// only override is `CaptureOptions::force_attn` (runtime/gemv_kind.h, beside force_linear), for tests and probes that compare the two kernels inside one list
// (V2 / Dpas at every M >= 2 the table has a row for; M = 1 and other heads stay V2 whatever it says).
//
// Depth is not known at capture: a captured list replays at every position. Where every row's dpas_from is 0 or
// never (verify_attn_depth_free), the capture decides by M alone (keys = 1 decides like any other depth there).
//
// This sits beside gemv_kind(M) (the capture's GEMM choice by M).
#include <cstdint>

namespace runtime {

enum class VerifyAttn : uint8_t { V2, Dpas };
// Test / probe only: force one verify attention at every M >= 2 of a capture (`Auto` = the table).
enum class VerifyAttnForce : uint8_t { Auto, V2, Dpas };
inline constexpr uint32_t kDpasNever = UINT32_MAX;

struct VerifyAttnRow {
  uint32_t m;
  bool kv8;
  uint32_t dpas_from;   // row 0's key count (pos + 1) from which DPAS is bound; kDpasNever: never
};

// dpas_from = the smallest of 512, 1448, 4096, 11585, 32768 and 130816 keys from which DPAS is at least 3 % faster
// than v2, there and at every deeper one.
// One row per built (M, KV form): bf16 and int8 at M = 2..8 (including the int8 DFlash rows).
// The kernel carries P as hi + lo bf16 halves (PSPLIT = 1, attn_verify_dpas.cl's header).
inline constexpr VerifyAttnRow kVerifyAttnTable[] = {
    {2, false, 11585},
    {3, false, 4096},
    {4, false, 4096},
    {5, false, 4096},
    {6, false, 0},      // DFlash only, M = 6..8
    {7, false, 0},
    {8, false, 0},
    {16, false, 0},     // the wide list's 16 rows - no v2 there (DPAS KS 1 at 32 key blocks)
    {32, false, 0},     // the deep lists - the 16-row line in row chunks of 16 (RCHUNK)
    {64, false, 0},
    // int8
    {2, true, 11585},
    {3, true, 4096},
    {4, true, 4096},
    {5, true, 0},      // DPAS at every depth; one list
    {6, true, 0},
    {7, true, 0},
    {8, true, 0},
};

// the per-depth cap of the deep lookup verify lists: a width is used at a key count only while it emits at least
// 1.10x the next narrower width's ids a plain step when fully accepted. 32 rows against 16 pass at every depth;
// 64 against 32 reach 1.10x near 93,700 keys.
inline constexpr uint32_t kDeep64MaxKeys = 90112;

inline const VerifyAttnRow* verify_attn_row(uint32_t M, bool kv8) {
  for (const VerifyAttnRow& r : kVerifyAttnTable)
    if (r.m == M && r.kv8 == kv8) return &r;
  return nullptr;
}

inline const char* verify_attn_force_name(VerifyAttnForce f) {
  return f == VerifyAttnForce::V2 ? "v2" : f == VerifyAttnForce::Dpas ? "dpas" : "rule";
}

// The heads attn_verify_dpas is built at: Qwen3.8's 24 / 4, and a tensor-parallel card's 12 / 2 - the same
// groups of 6, the same walk per work-group, half the work-groups; the table's crossovers are the one-card build's
// (the per-card lists bind at the same depths).
inline bool verify_attn_heads(uint32_t q_heads, uint32_t kv_heads) {
  return (q_heads == 24 && kv_heads == 4) || (q_heads == 12 && kv_heads == 2);
}

inline VerifyAttn verify_attn_kind(uint32_t M, uint32_t keys, bool kv8, uint32_t q_heads, uint32_t kv_heads,
                                   VerifyAttnForce f = VerifyAttnForce::Auto) {
  if (M < 2 || !verify_attn_heads(q_heads, kv_heads))
    return VerifyAttn::V2;   // before the table or the override
  if (f == VerifyAttnForce::V2) return VerifyAttn::V2;
  const VerifyAttnRow* r = verify_attn_row(M, kv8);
  if (r == nullptr) return VerifyAttn::V2;
  if (f == VerifyAttnForce::Dpas) return VerifyAttn::Dpas;
  return r->dpas_from != kDpasNever && keys >= r->dpas_from ? VerifyAttn::Dpas : VerifyAttn::V2;
}

// dpas_from is 0 / 1 or never (or the row is absent): one list serves every depth.
inline bool verify_attn_depth_free(uint32_t M, bool kv8) {
  const VerifyAttnRow* r = verify_attn_row(M, kv8);
  return r == nullptr || r->dpas_from <= 1 || r->dpas_from == kDpasNever;   // keys >= 1 always
}

// The engines' second list: the key count from which the
// list at M must bind DPAS while the list captured by the rule (at keys 1) binds v2 - a finite dpas_from > 1 at
// Qwen3.8's heads - or kDpasNever when one list serves every depth.
inline uint32_t verify_attn_deep_from(uint32_t M, bool kv8, uint32_t q_heads, uint32_t kv_heads) {
  const VerifyAttnRow* r = verify_attn_row(M, kv8);
  if (r == nullptr || verify_attn_depth_free(M, kv8)) return kDpasNever;
  return verify_attn_kind(M, kDpasNever - 1, kv8, q_heads, kv_heads) == VerifyAttn::Dpas ? r->dpas_from : kDpasNever;
}

// the key blocks a row of a list's DPAS verify attention (its TGT and its v2 reduce's) - 8
// at M = 8 (the DFlash K 7 verify, one card, a TP card, paged or not), v2's 32 at every other M.
inline constexpr uint32_t kVerify8AttnBlocks = 8;
inline constexpr uint32_t verify_attn_blocks(uint32_t M) { return M == 8 ? kVerify8AttnBlocks : 32; }

// A several-request server (the KV page pool, --max-num-seqs > 1) binds ONE attention form at Qwen3.8's heads in
// every list of the target: the plain step, a slot's own 2..8-row lists (a request alone too) and the row lists -
// attn_verify_dpas at 8 key blocks a row with its v2 reduce. A row's bits then do not depend on the list that
// computes it: v2's fp32 dot and the DPAS round apart, and the key blocks split a row's keys (ppw = keys / blocks), so
// both are fixed. The levers (PAIR, SOLO, PVX, DSPLIT) only move who computes a value. One sequence keeps the table
// above.
inline constexpr uint32_t kPoolAttnBlocks = 8;
inline bool pool_attn(uint32_t M, uint32_t q_heads, uint32_t kv_heads) {
  return M <= 8 && verify_attn_heads(q_heads, kv_heads);
}
// One sequence on one card binds the pool's one form in every list of the target too - the plain step, verify(0), 2..8
// rows and, bf16, the 16-, 32- and 64-row lists as chunks of 8 rows (the 8-row build at pos + 8 c, attn_verify_dpas.cl
// RCHUNK) - so speculative greedy text is plain greedy text. The table above (now the tensor-parallel cards' and other
// heads' rule) binds v2 at one row and at shallow 2..5 rows, DPAS at 32 key blocks elsewhere and KS 1 at 16 rows: rows
// that part from the plain step at the first FA layer's attention output.
inline bool one_form_attn(uint32_t M, bool kv8, uint32_t q_heads, uint32_t kv_heads) {
  return q_heads == 24 && kv_heads == 4 && (M <= 8 || (!kv8 && (M == 16 || M == 32 || M == 64)));
}

}  // namespace runtime
