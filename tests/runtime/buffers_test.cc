// The decode step's allocations are baked into a command list that is
// recorded once and replayed for every token, so their sizes are a contract,
// not an implementation detail: a buffer that is one element short is a
// silent out-of-bounds write on token 2, not a crash at construction. This
// test pins both byte totals to numbers computed by hand from the model
// constants (below), so any change to a size shows up here as a diff with an
// arithmetic explanation rather than as a wrong logit somewhere.
//
// Persistent state @ max_len = 16384 (48 GDN layers, 16 FA layers):
//   control      832 B (thirteen cache lines)              =           832
//   gdn_state    48 x 48 v-heads x 128 k x 128 v x 4 B (fp32)     =   150,994,944
//   conv_ring    48 x 32 slots x 10240 channels x 2 B (bf16)      =    31,457,280
//   kv_k         16 x 16384 pos x 4 kv-heads x 256 x 2 B (bf16)   =   536,870,912
//   kv_v         same                                             =   536,870,912
//                                                           total = 1,240,465,600  (1240.47 MB)
//
// Per-step scratch, M = 8:
//   resid        8 x 5120 x 2 B                                   =        81,920
//   x            8 x 17408 x 2 B                                  =       278,528
//   partials      8 (S_max) x 8 x 34816 (2 x intermediate) x 4 B  =     8,912,896
//   ab_out       8 x 128 (a||b padded N) x 4 B                    =         4,096
//   norm_sumsq   20 (kNormGroups) x 8 x 4 B                       =           640
//   gdn_o        8 x 48 x 128 x 4 B                               =       196,608
//   attn_q       8 x 24 q-heads x 256 x 4 B                       =       196,608
//   attn_gate    same                                             =       196,608
//   attn_part    24 x (16384/64 = 256 blocks) x 8 x 258 x 4 B     =    50,724,864
//                (the plain decode attention's; the v2 form's: 24 x 32 x 8 x 258 x 4 B = 6,340,608 at any max_len,
//                total 24,268,608)
//   attn_out     8 x 24 x 256 x 2 B                               =        98,304
//   logits       8 x 248320 x 4 B                                 =     7,946,240
//   argmax_part  8 x ceil(248320/1024) = 243 x 2 x 4 B            =        15,552
//                                                           total =    68,652,864  (68.65 MB)
//
// `attn_part` is strided by the block count, `DecodeBuffers::kAttnBlock` = 64 KV positions per
// `attn_decode` work-group. It is the ONE home
// for that number on the host - `attn_part`'s size, `attn_decode`'s grid in
// capture.cc, and the `_B64` half of both compiled variant names all read it,
// so a host that disagrees with the kernel's `ATTN_BLOCK` names a binary that
// does not exist and throws at capture instead of striding `attn_part` wrongly.
//
// `attn_part` is the largest line in this table. It is not
// persistent (1240.47 MB of KV and GDN state dwarf it) and it is not close to
// any limit on a device holding a 15.5 GB checkpoint.
//
// `norm_sumsq` belongs to the pair `prep_res_fold`, which writes one
// fp32 sum-of-squares per (work-group, token), and `prep_norm_finish`, which
// folds the 20 of them into the rms. `DecodeBuffers::kNormGroups` = 20 is the
// one home for that count - it is also stage A's grid and half of both
// compiled variant names.
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include "check.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/model_desc.h"
#include "runtime/buffers.h"
#include "runtime/control.h"

// Prefill scratch @ kC = 2048, max_len = 16384, every figure computed from model::Qwen35.
//
// `slab_buffer()` (17408 x 1024 x 2 B = 35,651,584 B, the L0 backend's expansion) is allocated lazily on first use;
// `lazy_bytes()` reports whichever lazy buffers a session has actually built.
//
//   ids          2048 x 4 B                                    =         8,192
//   resid        2048 x 5120 x 2 B                             =    20,971,520
//   x            2048 x 17408 x 2 B  (largest GEMV K: down)     =    71,303,168
//   partials     2048 x 34816 x 4 B  (S=1 max-N: gate||up, R1)  =   285,212,672
//   ab_out       2048 x 256 x 4 B    (a||b's dense GEMM rows)    =     2,097,152
//   norm_sumsq   20 x 2048 x 4 B                                =       163,840
//   gdn_o        2048 x 48 x 128 x 4 B                          =    50,331,648
//   mixer_out    2048 x 6144 x 2 B   (out_proj/o_proj input, R2) =   25,165,824
//   logits       1 x 248320 x 4 B    (last position only)        =       993,280
//   argmax_part  1 x 243 x 2 x 4 B                              =         1,944
//   gdn_xb       2048 x 10240 x 2 B                             =    41,943,040
//   gdn_seed     3 x 10240 x 2 B                                =        61,440
//   gdn_g        2048 x 48 x 4 B                                =       393,216
//   gdn_beta     same                                           =       393,216
//   gdn_A        32 x 48 x 64 x 64 x 4 B                        =    25,165,824
//   gdn_A2       same                                           =    25,165,824
//   gdn_w        2048 x 48 x 128 x 2 B                          =    25,165,824
//   gdn_u        same                                           =    25,165,824
//   pf_q         2048 x 24 x 256 x 2 B  (bf16)      =    25,165,824
//   pf_attn      same                                           =    25,165,824
//   pf_o         24 x 2048 x 256 x 4 B                          =    50,331,648
//   pf_rowsum    24 x 2048 x 4 B                                =       196,608
//                                                        total =   700,563,352
//
// `pf_s` / `pf_p` are LAZY, `pf_s_buffer()` / `pf_p_buffer()`, built on
// the first composed `attn_chunk`; the default flash path never builds them:
//   pf_s         6 x 2048 x max_len x 4 B (kSHeads = one GQA grp) = 805,306,368 @16384
//   pf_p         6 x 2048 x max_len x 2 B                       =   402,653,184 @16384
// Nothing in `bytes()` depends on max_len, so the same total holds at 131072, where these two would
// be 9,663,676,416 B (derived: 6 x 2048 x 131072 x 6).
//
// Cross-checks, each of which fails loudly if a row above is wrong:
//   * the prefill-owned rows alone (everything but the six pf_* ones) = 598,654,872;
//   * the six pf_* rows = 1,308,819,456; the four
//     eager (pf_q, pf_attn, pf_o, pf_rowsum) = 100,859,904;
//   * 598,654,872 + 100,859,904 = 699,514,776, + 1,048,576 for ab_out at the a||b GEMM's pitch 256
//     = 700,563,352.
static void check_prefill_scratch(l0::Context& ctx) {
  // at max_len 131072 no score scratch exists until a composed call asks for it.
  {
    runtime::PrefillScratch big(ctx, 131072, model::qwen38(), runtime::PrefillScratch::kCDefault);
    std::printf("prefill scratch @131072: %zu B, lazy %zu B, pf_s %zu B\n", big.bytes(),
                big.lazy_bytes(), big.pf_s_bytes());
    CHECK_EQ(big.bytes(), size_t{700563352});
    CHECK_EQ(big.lazy_bytes(), size_t{0});
    CHECK_EQ(big.pf_s_bytes(), size_t{0});
  }
  runtime::PrefillScratch pf(ctx, 16384, model::qwen38(), runtime::PrefillScratch::kCDefault);
  std::printf("prefill scratch %zu B (%.3f GB)\n", pf.bytes(), pf.bytes() / 1e9);
  CHECK_EQ(pf.bytes(), size_t{700563352});
  CHECK_EQ(pf.lazy_bytes(), size_t{0});
  CHECK_EQ(pf.pf_s_bytes(), size_t{0});
  // The composed path's two, on first use: 6 x 2048 x 16384 x 4 B and x 2 B.
  CHECK_EQ(pf.pf_s_buffer().size(), size_t{805306368});
  CHECK_EQ(pf.pf_s_bytes(), size_t{805306368});
  CHECK_EQ(pf.lazy_bytes(), size_t{805306368});
  CHECK_EQ(pf.pf_p_buffer().size(), size_t{402653184});
  CHECK_EQ(&pf.pf_s_buffer(), &pf.pf_s_buffer());   // built once
  CHECK_EQ(pf.lazy_bytes(), size_t{805306368 + 402653184});
  CHECK_EQ(pf.bytes(), size_t{700563352});          // lazy buffers are not in bytes()
  // 17408 x 1024 x 2 B (derived: qwen38().intermediate * 1024 * kBf16, the formula in PrefillScratch::slab_buffer()).
  CHECK_EQ(pf.slab_buffer().size(), size_t{35651584});
  CHECK_EQ(pf.lazy_bytes(), size_t{805306368 + 402653184 + 35651584});
  CHECK_EQ(runtime::PrefillScratch::kCDefault, 2048u);
  CHECK_EQ(pf.chunk_cap(), 2048u);
  CHECK_EQ(runtime::PrefillScratch::kGdnChunk, 64u);
  CHECK_EQ(pf.s_heads(), 6u);
  CHECK_EQ(pf.max_len, 16384u);
  // The six composed-attention rows, as one group, are one figure of their own.
  CHECK_EQ(pf.pf_q.size() + pf.pf_attn.size() + pf.pf_s_buffer().size() +
               pf.pf_p_buffer().size() + pf.pf_o.size() + pf.pf_rowsum.size(),
           size_t{1308819456});
  // `ids` is the one host-resident field: the host writes C ids per chunk.
  CHECK(pf.ids.kind() == l0::MemKind::Host);
  CHECK(pf.resid.kind() == l0::MemKind::Device);
  // the same scratch at a 4096-row chunk cap - memory_plan_test's 4096 table,
  // every row recomputed (1,400,070,040 B: +699,506,688), against real allocations.
  {
    runtime::PrefillScratch pf4(ctx, 16384, model::qwen38(), runtime::PrefillScratch::kCMax);
    std::printf("prefill scratch at cap 4096: %zu B (%.3f GB)\n", pf4.bytes(), pf4.bytes() / 1e9);
    CHECK_EQ(pf4.chunk_cap(), 4096u);
    CHECK_EQ(pf4.bytes(), size_t{1400070040});
    CHECK_EQ(pf4.partials.size(), size_t{4096} * 34816 * 4);
    CHECK_EQ(pf4.gdn_A.size(), size_t{64} * 48 * 64 * 64 * 4);
    CHECK_EQ(pf4.slab_buffer().size(), size_t{35651584});
    CHECK_EQ(pf4.pf_s_buffer().size(), size_t{2} * 805306368);
  }
}

int main() {
  CHECK_EQ(sizeof(runtime::Control), size_t{832});   // the deep lists' ids, the rope shift

  l0::Context ctx(0);
  std::printf("device: %s\n", ctx.name().c_str());

  // The split must not move decode's numbers by a byte, and the view must
  // alias the groups rather than copy them.
  {
    runtime::PersistentBuffers p(ctx, 16384, model::qwen38());
    runtime::DecodeScratch s(ctx, 16384, model::qwen38());
    CHECK_EQ(p.bytes(), size_t{1240465600 + 640 + 15728640});   // the ring 32 deep; Control 832 B
    CHECK_EQ(s.bytes(), size_t{2} * (68652864 - 50724864 + 6340608));   // 16 rows (64 only where the deep lists build)
    runtime::DecodeBuffers view(p, s);
    CHECK_EQ(view.persistent_bytes(), p.bytes());
    CHECK_EQ(view.scratch_bytes(), s.bytes());
    CHECK_EQ(view.control.ptr(), p.control.ptr());
    CHECK_EQ(view.gdn_state.ptr(), p.gdn_state.ptr());
    CHECK_EQ(view.kv_v.ptr(), p.kv_v.ptr());
    CHECK_EQ(view.attn_part.ptr(), s.attn_part.ptr());
    CHECK_EQ(view.argmax_part.ptr(), s.argmax_part.ptr());
    CHECK_EQ(view.max_len, 16384u);
    check_prefill_scratch(ctx);
  }

  // 128k context. The KV cache is bf16
  // 16 FA layers x 131072 x 4 kv heads x 256 x 2 B, x 2 for K and V = 8,589,934,592 B, and
  // attn_part is v2's 6,340,608 B (the removed v1 strided 2048 blocks: 405,798,912 B).
  {
    runtime::PersistentBuffers p(ctx, 131072, model::qwen38());
    runtime::DecodeScratch s(ctx, 131072, model::qwen38());
    std::printf("max_len 131072: kv %zu B, attn_part %zu B, persistent %zu B, scratch %zu B\n",
                p.kv_k.size() + p.kv_v.size(), s.attn_part.size(), p.bytes(), s.bytes());
    CHECK_EQ(p.kv_k.size() + p.kv_v.size(), size_t{16} * 131072 * 4 * 256 * 2 * 2);
    CHECK_EQ(p.kv_k.size() + p.kv_v.size(), size_t{8589934592});
    // attn_part is decode attention v2's fixed [24][kAttnV2Blocks = 32][M = 16][258] fp32 =
    // 12,681,216 B at any max_len (16 rows).
    CHECK_EQ(runtime::DecodeScratch::kAttnV2Blocks, 32u);
    CHECK_EQ(s.attn_part.size(), size_t{24} * 32 * 16 * 258 * 4);
    CHECK_EQ(s.attn_part.size(), size_t{2} * 6340608);
    runtime::DecodeBuffers view(p, s);
    CHECK_EQ(view.max_len, 131072u);
  }

  runtime::DecodeBuffers b(ctx, 16384, model::qwen38());
  std::printf("persistent %zu B, scratch %zu B\n", b.persistent_bytes(), b.scratch_bytes());

  CHECK_EQ(b.max_len, 16384u);
  CHECK(size_t{24} * runtime::DecodeScratch::kAttnV2Blocks * runtime::DecodeScratch::kM * 258 * 4 <=
        b.attn_part.size());
  CHECK_EQ(b.persistent_bytes(), size_t{1240465600 + 640 + 15728640});
  // 68,652,864 B with the removed v1's attn_part (50,724,864 B at 16384); v2's is 6,340,608 B.
  CHECK_EQ(b.scratch_bytes(), size_t{2} * (68652864 - 50724864 + 6340608));

  // The control block is shared memory: the host reads and writes it directly,
  // and the constructor left it zeroed - including the padding, which the
  // kernels index as a flat uint array.
  const uint32_t* words = b.control.as<uint32_t>();
  for (size_t i = 0; i < sizeof(runtime::Control) / sizeof(uint32_t); ++i) CHECK_EQ(words[i], 0u);

  runtime::Control* c = b.control.as<runtime::Control>();
  c->pos = 1234;
  c->n_active = 1;
  c->cur_token[0] = 151643;
  c->cur_token[7] = 9;
  c->out_token[0] = 42;
  c->out_token[7] = 7;
  c->debug_flag = 5;
  const runtime::Control* rc = b.control.as<runtime::Control>();
  CHECK_EQ(rc->pos, 1234u);
  CHECK_EQ(rc->n_active, 1u);
  CHECK_EQ(rc->cur_token[0], 151643u);
  CHECK_EQ(rc->cur_token[7], 9u);
  CHECK_EQ(rc->out_token[0], 42u);
  CHECK_EQ(rc->out_token[7], 7u);
  CHECK_EQ(rc->debug_flag, 5u);

  *c = runtime::Control{};  // re-zero, the state the engine starts a run in
  for (size_t i = 0; i < sizeof(runtime::Control) / sizeof(uint32_t); ++i) CHECK_EQ(words[i], 0u);

  // The persistent device state is zero-filled at construction too: a decode
  // run starts from an empty GDN state, an empty conv ring and an empty KV
  // cache, and nothing else ever writes those before token 0 does.
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  const size_t probe = 4096;
  l0::Mem host(ctx, l0::MemKind::Host, probe);
  const l0::Mem* state[] = {&b.gdn_state, &b.conv_ring, &b.kv_k, &b.kv_v};
  for (const l0::Mem* m : state) {
    for (uint32_t half = 0; half < 2; ++half) {
      // Head and tail of each buffer: a fill that stopped early shows up here.
      const size_t off = half == 0 ? 0 : m->size() - probe;
      imm.copy(host.ptr(), static_cast<const uint8_t*>(m->ptr()) + off, probe);
      const uint32_t* w = host.as<uint32_t>();
      for (size_t i = 0; i < probe / sizeof(uint32_t); ++i) CHECK_EQ(w[i], 0u);
    }
  }

  // the MTP head's buffers, constructed only when the model
  // carries the head (Engine), so none of the sizes above moved.
  //   hctl       128 B (a second Control)                          =           128
  //   gdn_spec   3 slots x 48 x 48 x 128 x 128 x 4 B               =   452,984,832
  //   kv_k/kv_v  2 x 16384 x 4 x 256 x 2 B                         =    67,108,864
  //   hh         (8 + 1) x 5120 x 2 B                              =        92,160
  //   dh         5120 x 2 B                                        =        10,240
  //   logits     3 x 248320 x 4 B                                  =     2,979,840
  //                                                          total =   523,176,064
  {
    runtime::MtpBuffers mb(ctx, 16384, model::qwen38());
    CHECK_EQ(mb.gdn_spec->size(), size_t{3} * 150994944);
    CHECK_EQ(mb.kv_k.size(), size_t{33554432});
    CHECK_EQ(mb.kv_v.size(), size_t{33554432});
    CHECK_EQ(mb.hh.size(), size_t{665600});   // (64 + 1) rows since (the deep verify lists)
    CHECK_EQ(mb.logits.size(), size_t{2979840});
    CHECK_EQ(mb.bytes(), size_t{523176128 + 573440 + 640});   // the 65 hh rows, Control 832 B
    const uint32_t* hw = mb.hctl.as<uint32_t>();
    for (size_t i = 0; i < sizeof(runtime::Control) / sizeof(uint32_t); ++i) CHECK_EQ(hw[i], 0u);
    CHECK_EQ(runtime::MtpBuffers::kSlots, 4u);
    // The live-slot index sits in what was Control's padding: the persistent sizes
    // above are what they were.
    CHECK_EQ(offsetof(runtime::Control, gdn_live), size_t{76});
  }

  // `--kv-cache int8`: the same groups in the int8 form. kv_k / kv_v are
  // 16 x 16384 x 4 x 256 int8 rows + 16 x 16384 x 4 fp16 scales = 270,532,608 B each
  // (32 KiB + 256 B per position for K and V together), zero-filled to the last byte (the
  // scales are the tail); the MTP head's one layer is 16384 x 1032 B; everything else is
  // the bf16 engine's, byte for byte.
  {
    const runtime::KvCache i8 = runtime::KvCache::Int8;
    runtime::PersistentBuffers p(ctx, 16384, model::qwen38(), i8);
    CHECK(p.kv_lay.form == i8);
    CHECK_EQ(p.kv_k.size(), size_t{16} * 16384 * 4 * (256 + 2));
    CHECK_EQ(p.kv_k.size(), size_t{270532608});
    CHECK_EQ(p.kv_v.size(), p.kv_k.size());
    CHECK_EQ(p.bytes() - p.kv_k.size() - p.kv_v.size(), size_t{1240465600 + 640 + 15728640} - 2 * size_t{536870912});
    CHECK_EQ(p.kv_lay.scales_offset(0), size_t{16} * 16384 * 1024);
    for (const l0::Mem* m : {&p.kv_k, &p.kv_v}) {
      const size_t off = m->size() - probe;
      imm.copy(host.ptr(), static_cast<const uint8_t*>(m->ptr()) + off, probe);
      const uint32_t* w = host.as<uint32_t>();
      for (size_t i = 0; i < probe / sizeof(uint32_t); ++i) CHECK_EQ(w[i], 0u);
    }
    runtime::DecodeScratch s(ctx, 16384, model::qwen38());
    runtime::DecodeBuffers view(p, s);
    CHECK(view.kv_lay.form == i8);
    CHECK_EQ(view.kv_lay.bytes(), p.kv_k.size());
    runtime::MtpBuffers mb(ctx, 16384, model::qwen38(), i8);
    CHECK_EQ(mb.kv_k.size(), size_t{16384} * 1032);
    CHECK_EQ(mb.kv_lay.layers, 1u);
    CHECK_EQ(mb.bytes(), size_t{523176128 + 573440 + 640} - 2 * size_t{16384} * (2048 - 1032));
  }

  std::puts("buffers_test OK");
  return 0;
}
