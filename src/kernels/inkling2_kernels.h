#pragma once
#include <array>
#include <string_view>
#include "kernels/inkling2_prefill_variants.h"
#include "kernels/inkling2_variants.h"
#include "kernels/kernels.h"
#include "model/inkling2.h"

// The names below are looked up in Inkling's kernel tables (kVariants, kPrefillVariants), generated from the
// b70_variant rows of src/kernels/CMakeLists.txt: a role and the numbers the host agrees on (rows, rank, the tiling it
// launches with) name each binary there, and only there. The shared linears (int8, bf16_linear) keep kernels.h's name
// functions; their rows only list the names.
namespace kernels::inkling2 {

using D = model::Inkling2Desc;
inline std::string name(std::string_view role, std::array<unsigned, 4> key = {}) {
  return std::string(variant(kVariants, role, key));
}
inline std::string prefill_name(std::string_view role, std::array<unsigned, 4> key = {}) {
  return std::string(variant(kPrefillVariants, role, key));
}
// The experts' format as the rows' number (kol_moe.cl / pf_moe_q4gemm.cl WFMT).
inline constexpr unsigned wfmt(common::ExpertFpFormat format) { return format == common::ExpertFpFormat::Nvfp4 ? 1 : 2; }
inline constexpr unsigned kPartitions = 32;
// tp's verify rows' attention: a (kv head, block)'s rows over this many work-groups (kol_attn.cl
// ATTN_RSPLIT, the `_RS2` builds at 2..8 rows; grid z), so its half heads keep one card's work-group count. One card
// splits from 4 rows (2 rows are faster whole).
inline constexpr unsigned kTpAttnRowSplit = 2, kOneCardAttnRowSplitFrom = 4;
inline constexpr unsigned kWindowRing = 4096, kDraftRing = 2048;
inline constexpr std::array<std::pair<unsigned, unsigned>, 6> kInt8Linears{{
    {D::hidden, D::q_n}, {D::hidden, D::kv_n}, {D::hidden, D::q_heads * D::relative_dim}, {D::hidden, 64},
    {D::hidden, D::head_rows}, {D::q_n, D::hidden}
}};
inline constexpr std::array<std::pair<unsigned, unsigned>, 4> kBf16Linears{{
    {D::hidden, D::experts}, {2 * D::hidden, D::controller_rank}, {D::controller_rank, D::hidden},
    {D::hidden, D::kv_n}
}};
inline constexpr std::array<std::pair<unsigned, unsigned>, 4> kDraftBf16Linears{{
    {D::hidden, D::q_n}, {D::q_n, D::hidden}, {D::hidden, D::draft_inter}, {D::draft_inter, D::hidden}
}};

inline std::string int8(unsigned m, unsigned k, unsigned n) {
  return int8_linear_variant(LinearKind::SmallM, m, k, n);   // one row: gemm_sm where its row is built at M 1
}
// o_proj at one row on gemm_sm's in-work-group K split (36 column work-groups alone read at ~290 GB/s), the output
// convolution and partial sum in its epilogue (gemm_sm.cl INK_ATTN_POST): 256 work-items, grid N / 32.
inline std::string attn_post() { return name("attn_post"); }
// The same at a row step's 2..16 rows (INK_ATTN_POST with the row table: a row's convolution over its run's earlier
// rows and its request's history, the one-row build's values): the row table and the histories' stride after `next`.
inline std::string attn_post_rows(unsigned m) { return name("attn_post_rows", {m}); }
inline constexpr unsigned kTapColumns = 64;   // the full visits' k / v tap projections (gemv_i8w at every width)
inline constexpr unsigned kTapKSplit = 16;    // their verify rows' K split (gemv_i8w GEMV_KSPLIT, M > 1)
inline std::string qkv(unsigned m) { return name("qkv", {m}); }
// The down projection (K 4608, N 64): a 16-column tile a work-group, K in 16 slices (256 work-items, grid N / 16);
// the up projection: gemv_bf16's 64 columns a work-group.
inline constexpr GemvBf16Tiling kControllerDown{16, 16};
inline std::string controller(unsigned m, bool down) {
  const GemvBf16Tiling t = down ? kControllerDown : GemvBf16Tiling{64, 1};
  return name("controller", {m, down, t.cols, t.ksplit});
}
// The bf16 linears (the drafter's): outputs up to 3072 wide split K in 16 slices (a 16-column tile a work-group), so
// the launch has the work-groups to keep memory busy; the 9216-wide gate / up keep gemv_bf16's 64 columns.
inline constexpr GemvBf16Tiling bf16_tiling(unsigned n) {
  return n <= 3072 ? GemvBf16Tiling{16, 16} : GemvBf16Tiling{64, 1};
}
inline std::string bf16_linear(unsigned m, unsigned k, unsigned n) { return gemv_bf16_variant(m, k, n, bf16_tiling(n)); }
inline std::string markov_linear() { return bf16_linear(1, 2 * (D::markov_rank + D::hidden), 3 * D::markov_rank); }
inline std::string route() { return name("route"); }
// The selection the engine binds: only the candidates ranked (ROUTE_CAND), bitwise route()'s kol_route.
inline std::string route_select() { return name("route_select"); }
// greedy head: df_candidate's top 64 a row over the 2-bit logits, head_cand.cl at the hidden width.
inline constexpr std::string_view kHeadCandidates = variant(kVariants, "head_candidates");
inline std::string head_candidates() { return head_cand_variant(D::hidden); }
// The fused route's K split (ROUTE_KS): its work-group is 128 x kRouteSplit.
inline constexpr unsigned kRouteSplit = 8;
inline std::string moe(unsigned m, common::ExpertFpFormat format) { return name("moe", {m, wfmt(format)}); }
// Their rows are bf16 (each sum rounded once), what the prompt pass's SwiGLU and combine read.
inline std::string prefill_expert(common::ExpertFpFormat format, bool gate_up) {
  return prefill_name("prefill_expert", {wfmt(format), gate_up});
}
// Two cards' int8 prompt pass: the NVFP4 gate||up on the s4 g64 copy (pf_moe_w4a8.cl INK_S4, n its columns: a whole
// expert's 2,304, `tp`'s 1,152), with that binary's int8 row quantiser and gather; the copy from ink_int8_K2304's
// ink_s4_weight.
inline std::string prefill_expert_s4(unsigned n) { return prefill_name("prefill_expert_s4", {n}); }
inline constexpr unsigned kPrefillExpertS4WgN = 64;    // its columns a work-group (NB 2 x 16 x WGN 2)
inline constexpr unsigned kPrefillExpertS4Step = 256;  // the s4 copy's k a step (its S4_GK)
// The expert GEMM's work item (the sort's MI) and work-group: 4 x 4 sub-groups, 64 rows by 32 columns each.
inline constexpr unsigned kPrefillExpertRows = 256, kPrefillExpertGroup = 256;
inline constexpr std::string_view kPrefillSort = variant(kPrefillVariants, "prefill_sort");
inline constexpr std::string_view kPrefillMoe = variant(kPrefillVariants, "prefill_moe");
inline std::string attn(unsigned m, bool local) { return name("attn", {m, local, kPartitions}); }
// A row step's experts' union with its finish over each row's request (several requests' rows, M 2..16); its attention
// is attn_rows below.
inline std::string moe_rows(unsigned m, common::ExpertFpFormat format) { return name("moe_rows", {m, wfmt(format)}); }
// A row step's decode attention over the row table (kol_attn.cl BATCH_ROWS, M 2..16; kv8: the full visits' int8
// cache): each row's bits the one-request attn(m, local) gives it. Under --deterministic a request's own verify takes
// the full visits' form too (runtime::inkling2::Engine::lone_rows_attn).
inline std::string attn_rows(unsigned m, bool local, bool kv8) { return name("attn_rows", {m, local, kv8}); }
// The 16-row step's embedding (ink_embed_norm): its ids in Control::wide_cur (argmax(16) writes wide_out).
inline constexpr std::string_view kWideGlue = variant(kVariants, "wide_glue");
inline std::string prefill_attn(bool local) { return prefill_name("prefill_attn", {local}); }
// The bound form is prefill_attn's `_PAIR`: a kv head's three q heads, two sub-groups each, on
// 16 rows - grid (ceil(rows / 16), kv heads, 1).
inline constexpr uint32_t kPrefillAttnGroup = 16 * 2 * (D::q_heads / D::kv_heads);
inline constexpr std::string_view kPrefillPrep = variant(kPrefillVariants, "prefill_prep");
// The prompt prep (and tp's) runs one sub-group a (head, row): grid (heads, rows).
inline constexpr uint32_t kPrefillPrepGroup = 16;
// The prompt pass's glue (its rows between kernels bf16) and the drafter's context store.
inline constexpr std::string_view kPrefillGlue = variant(kPrefillVariants, "prefill_glue");
inline constexpr std::string_view kDraftContextPrefill = variant(kPrefillVariants, "draft_context_prefill");
inline std::string embed(unsigned m) { return name("embed", {m}); }
inline std::string argmax(unsigned m) { return name("argmax", {m}); }

inline constexpr std::string_view kDraftPrep = variant(kVariants, "draft_prep");
inline constexpr std::string_view kDraftWindow = variant(kVariants, "draft_window");
inline constexpr std::string_view kGlue = variant(kVariants, "glue");
inline constexpr std::string_view kControllerGlue = variant(kVariants, "controller_glue");
// Decode's mixes and norms, a row over 8 work-groups of one sub-group (ink_glue.cl INK_GLUE_SPLIT, bitwise).
inline constexpr std::string_view kSplitGlue = variant(kVariants, "split_glue");
// A controller's four launches (the mix and its A row, the down and the up projection, the blend and its norm) as one,
// entry ink_controller on the fused chains' work-group and grid: the file of an m-row list's controllers of `streams`
// streams (3: q, k and v; 1: the experts'). The engine binds it where the build holds it; the same bits.
inline std::string controller_one(unsigned m, unsigned streams) {
  return std::string(kSplitGlue) + "_ONE_M" + std::to_string(m) + "_S" + std::to_string(streams);
}
// Its work-group a (row, stream) fills an Xe-core, so the launch is for a card with a core a work-group: on fewer
// cores some of them wait for a second turn and the four launches are the faster ones.
inline constexpr bool controller_one_fits(unsigned m, unsigned streams, unsigned xe_cores) {
  return m * streams <= xe_cores;
}
inline constexpr std::string_view kPrep = variant(kVariants, "prep");
inline constexpr std::string_view kDraftRecurrent = variant(kVariants, "draft_recurrent");
// ink_draft_argmax1's grid: a work-group a 1024 live ids (ink_draft.cl ARGMAX_CHUNK).
inline constexpr unsigned kDraftArgmaxChunks = (D::vocab_used + 1023) / 1024;
inline constexpr std::string_view kDraftGlobal = variant(kVariants, "draft_global");
inline constexpr std::string_view kDraftGlobalDpas = variant(kVariants, "draft_global_dpas");   // its part on DPAS
// `--parallel tp`: a card's half of every visit's heads and of every expert's width. The fused attention
// projections at its rows (q / gate 1,536, k / v 512, relative 192, the sinks' 64 whole), o_proj at its K (gemm_sm's
// in-work-group K split at every row count), the 12 q / 4 kv head attention and prep, the 576-wide experts, the
// commit's 512 k / v channels, and the all-reduce (tp.cl's slices form at one slice: tp_send, then tp_sum) a rank.
inline constexpr unsigned kTpQHeads = D::q_heads / 2, kTpKvHeads = D::kv_heads / 2, kTpInter = D::inter / 2;
inline constexpr unsigned kTpFoldG = 9;   // the all-reduce's chunks a row: 256 columns each
inline std::string tp_qkv(unsigned m) { return name("tp_qkv", {m}); }
inline std::string tp_o_proj(unsigned m) { return name("tp_o_proj", {m}); }
inline std::string tp_attn(unsigned m, bool local) { return name("tp_attn", {m, local, kPartitions}); }
inline std::string tp_moe(unsigned m, common::ExpertFpFormat format) { return name("tp_moe", {m, wfmt(format)}); }
// Past one row the bf16 wire (tp.cl TP_WIRE_BF16): half the bytes, the order kept, not bitwise the fp32 wire - the
// DSpark drafter's crossings only. A 16-row step crosses on its own landing laid out for 16 rows (TP_MROWS 16).
inline std::string tp_cross(unsigned m, unsigned rank) { return name("tp_cross", {m, rank, kTpFoldG}); }
// The crossing on the fp32 wire at 2..16 rows (9..16 on the 16-row landing): a row's sum the one-row crossing's.
inline std::string tp_cross_f32(unsigned m, unsigned rank) { return name("tp_cross_f32", {m, rank, kTpFoldG}); }
inline std::string tp_attn_rows(unsigned m, bool local, bool kv8) { return name("tp_attn_rows", {m, local, kv8}); }
inline constexpr std::string_view kTpPrep = variant(kVariants, "tp_prep");
inline constexpr std::string_view kTpGlue = variant(kVariants, "tp_glue");
// The tp prompt pass's: the glue (with the all-reduce's ink_tp_sum), prep and flash, the experts at 576 columns.
inline constexpr std::string_view kTpPrefillGlue = variant(kPrefillVariants, "tp_prefill_glue");
inline constexpr std::string_view kTpPrefillPrep = variant(kPrefillVariants, "tp_prefill_prep");
// The prompt pass's partial sums as int8 rows (pf_tp_i8.cl: pf_tp_pack_i8 of fp32 rows, pf_tp_sum_i8 to fp32), in
// work-groups of kTpSumsI8Group lanes, kPfTpI8Rows (prefill/pf_kernels.h) rows each.
inline constexpr std::string_view kTpPrefillSumsI8 = variant(kPrefillVariants, "tp_prefill_sums_i8");
inline constexpr uint32_t kTpSumsI8Group = 64, kTpSumsI8Rows = 4;
// The flash's stem: only its forms are built (the engine binds `+ "_PAIR"`).
inline std::string tp_prefill_attn(bool local) {
  return std::string("kol_pf_flash_attn_Q12KV4_REL16_SINK_GATE_") + (local ? "W1024_R4096" : "F");
}
inline std::string tp_prefill_expert(common::ExpertFpFormat format, bool gate_up) {
  return prefill_name("tp_prefill_expert", {wfmt(format), gate_up});
}
inline constexpr std::string_view kTpPrefillMoe = variant(kPrefillVariants, "tp_prefill_moe");
// `tp`'s int8 gate||up: the s4 copy against the rows read in place (ink_quant_rot_g64's int8 a 64-k group), the
// softcapped SwiGLU in its epilogue; grid (1,152 / its columns a work-group, 4 x the sort's items).
inline constexpr std::string_view kTpPrefillExpertI8 = variant(kPrefillVariants, "tp_prefill_expert_i8");
inline constexpr unsigned kTpPrefillExpertI8WgN = 288;
inline constexpr unsigned kTpPrefillExpertI8Wgr = 2;   // two sub-groups of 32 rows each 32 columns (WGR)
inline constexpr unsigned kTpSwigluGroup = 48;
// The drafter's layers under tp: a card's 12 q / 4 kv heads and 4,608 MLP columns (bf16_linear at those widths, the
// context k / v at 512), their prep and attention; the prompt pass's context store at 4 kv heads.
inline constexpr std::array<std::pair<unsigned, unsigned>, 4> kTpDraftBf16Linears{{
    {D::hidden, D::q_n / 2}, {D::q_n / 2, D::hidden}, {D::hidden, D::draft_inter / 2}, {D::draft_inter / 2, D::hidden}
}};
inline constexpr std::string_view kTpDraftPrep = variant(kVariants, "tp_draft_prep");
inline constexpr std::string_view kTpDraftWindow = variant(kVariants, "tp_draft_window");
inline constexpr std::string_view kTpDraftGlobal = variant(kVariants, "tp_draft_global");
inline constexpr std::string_view kTpDraftGlobalDpas = variant(kVariants, "tp_draft_global_dpas");
inline constexpr std::string_view kTpDraftContextPrefill = variant(kPrefillVariants, "tp_draft_context_prefill");
// The drafter's head and Markov fold by rows under tp: a card's half (kTpHeadHalf rows from rank x kTpHeadHalf) on the
// whole head's k-major tiles, and its pick (the all-reduce between).
inline constexpr unsigned kTpHeadHalf = D::head_rows / 2;
inline constexpr std::string_view kTpDraftHead = variant(kVariants, "tp_draft_head");
inline constexpr std::string_view kTpDraftFold = variant(kVariants, "tp_draft_fold");
inline std::string tp_draft_recurrent(unsigned rank) { return name("tp_draft_recurrent", {rank}); }
// ... its candidate merge at the batched draft's 31 rows (DF_ROWS 31)
inline std::string tp_draft_recurrent_seqs(unsigned rank) { return name("tp_draft_recurrent_seqs", {rank}); }
}  // namespace kernels::inkling2
