// Host-only planner test for Muse Glimmer 1.5 (runtime/muse/muse_sizes.h):
// the global layers' page pool and the l0 pass's weight copies on one card and two, both prompt passes, with and without
// the vision tower and the drafter, at 1, 2, 4, 8 and 16 requests, at --max-len auto, the largest and a short context;
// tight cards and refusal messages; and the drafter's staging of a prompt pass's tapped rows over every way a prompt is
// cut.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "model/dflash.h"
#include "model/muse15.h"
#include "runtime/muse/muse_sizes.h"

namespace {
bool refuses(const std::function<void()>& f, const std::vector<std::string>& says) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    const std::string m = e.what();
    return std::ranges::all_of(says, [&](const std::string& w) { return m.find(w) != std::string::npos; });
  }
  return false;
}
}  // namespace

int main() {
  namespace rm = runtime::muse;
  using runtime::PoolShape;
  const model::Muse15Desc& d = model::muse15();
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const size_t card_32g = size_t(32650) << 20;    // Arc Pro B70 usable VRAM
  const size_t vision_2g = size_t(2200) << 20;    // vision tower + scratch headroom
  const uint32_t whole = runtime::kv_pages(d.trained_max_len);   // the pages of one request of the trained context
  CHECK_EQ(whole, 512u);

  // A position of the global layers: 13 x 320 bytes (4-bit K and V and their scales), half of them on each of two cards.
  CHECK_EQ(rm::page_bytes(d), size_t(4160) * runtime::kKvPage);
  CHECK_EQ(rm::page_bytes(d, 2), size_t(2080) * runtime::kKvPage);
  // Sixteen requests of the trained context, over both cards: more than two cards hold beside the model.
  CHECK_EQ(2 * rm::page_bytes(d, 2) * 16 * whole, size_t(69793218560));

  // The plan grows by a page's bytes a page, by the RoPE table and the bf16 K and V a position of the longest context,
  // and by a table entry a page of each request's context.
  for (uint32_t tw : {1u, 2u})
    for (uint32_t seqs : {1u, 2u, 4u, 8u, 16u})
      for (bool int8 : {false, true}) {
        const size_t base = rm::sizes(d, PoolShape{seqs, 600, 65536}, int8, tw).total();
        CHECK_EQ(rm::sizes(d, PoolShape{seqs, 601, 65536}, int8, tw).total() - base, rm::page_bytes(d, tw));
        CHECK_EQ(rm::sizes(d, PoolShape{seqs, 600, 131072}, int8, tw).total() - base,
                 size_t(65536) * (d.head_dim * 4 + d.kv_n() / tw * 4) + size_t(seqs) * 32 * 4);
      }
  // l0-int8 uses less prefill scratch than l0 (no 531 MB pf_w_).
  CHECK(rm::sizes(d, rm::whole_pool(8192, 1), true).prefill < rm::sizes(d, rm::whole_pool(8192, 1), false).prefill);

  // Muse DFlash 2 descriptor validation (fractional_q4 g256).
  {
    const std::string cfg = R"({
      "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
      "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
      "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
      "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
      "vocab_size": 202048, "hidden_act": "silu", "attention_bias": false,
      "is_causal": false, "num_target_layers": 52, "sliding_window": 2048,
      "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
      "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1,13,25,37,49],
                        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
      "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}
    })";
    const model::DFlashDesc df = model::dflash_desc_from_config(common::json::parse(cfg));
    model::check_muse_dflash2(df);
    bool refused = false;
    try {
      model::DFlashDesc bad = df;
      bad.block = 8;
      model::check_muse_dflash2(bad);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused);
  }

  // The served pool: every request may grow to the trained context, whatever their number, the pool holds one such
  // request at least and takes all the room there is; under l0 its pages past the first kPoolBase hold weight copies until
  // requests need them. What is planned, the copies beside the pool and the reserve fit the card, and the engine takes
  // the pool's pages at every --max-len.
  size_t every_linear[3] = {0, 0, 0};   // every layer linear's bf16 copy, by cards
  for (uint32_t tw : {1u, 2u})
    for (model::MuseLinearId id : d.layer_linears())
      every_linear[tw] += size_t(d.layers) * d.linear(id).K * d.linear(id).N / tw * 2;
  for (uint32_t tw : {1u, 2u}) {
    CHECK_EQ(rm::weight_cache_bytes(d, ~size_t(0), 0, tw), every_linear[tw]);
    CHECK_EQ(rm::weight_cache_bytes(d, 0, 0, tw), size_t(0));
    for (uint32_t seqs : {1u, 2u, 4u, 8u, 16u}) {
      if (seqs > rm::max_seqs(tw)) continue;
      for (bool int8 : {false, true}) {
        for (size_t vision : {size_t(0), vision_2g}) {
          for (size_t df : {size_t(0), rm::muse_dflash_bytes(d, seqs, tw)}) {
            // the most a card holds beside the plan, for one longest context: a page more does not fit
            const auto fits = [&](const PoolShape& p) {
              return rm::sizes(d, p, int8, tw).total() + vision + df + reserve <= card_32g;
            };
            const PoolShape most =
                rm::pool_that_fits(d, seqs, card_32g, reserve, d.trained_max_len, int8, vision, df, tw);
            CHECK(fits(most) && most.cap == d.trained_max_len);
            CHECK(most.pages == seqs * whole || !fits({seqs, most.pages + 1, most.cap}));
            for (uint32_t asked : {0u, d.trained_max_len, 100000u, 33280u, 4096u}) {   // 0: --max-len auto
              const PoolShape p = rm::served_pool(d, seqs, card_32g, reserve, asked == 0, asked, int8, vision, df, tw);
              CHECK_EQ(p.seqs, seqs);
              CHECK_EQ(p.cap, asked ? asked : d.trained_max_len);
              const uint32_t all = seqs * runtime::kv_pages(p.cap), seg = int8 ? 1 : rm::kPoolSeg;
              const uint32_t base = rm::pool_base(p.pages, int8);
              CHECK(p.pages >= runtime::kv_pages(p.cap) && p.pages < all + seg);
              CHECK(fits(p) && (p.pages >= all || !fits({seqs, p.pages + seg, p.cap})));
              CHECK(int8 || all <= rm::kPoolBase + rm::kPoolSeg ? base <= p.pages : base == rm::kPoolBase);
              CHECK(rm::pool_starts(p.pages, base));   // the engine takes it
              const size_t beside = rm::weight_cache_budget(d, card_32g, reserve, p, int8, vision, df, tw);
              const size_t lent = size_t(p.pages - base) * rm::page_bytes(d, tw);
              const size_t kept = rm::weight_cache_bytes(d, beside, 0, tw);
              const size_t copies = int8 ? 0 : rm::weight_cache_bytes(d, beside, lent, tw);
              CHECK(rm::sizes(d, p, int8, tw).total() + kept + vision + df + reserve <= card_32g);
              CHECK(int8 ? kept == 0 && lent == 0 : copies > 0 && copies <= kept + lent && copies < every_linear[tw]);
              if (asked == 0)
                std::printf("%u card%s, %2u request%s, %s, vision %d, drafter %d: pool %4u pages = %8llu tokens "
                            "(%.2f GB a card), %4u from the start; copies %.2f GB, %.2f with the pool full\n",
                            tw, tw > 1 ? "s" : "", seqs, seqs > 1 ? "s" : "", int8 ? "l0-int8" : "l0", vision != 0,
                            df != 0, p.pages, (unsigned long long)p.positions(),
                            double(p.pages * rm::page_bytes(d, tw)) / 1e9, base, double(copies) / 1e9,
                            double(kept) / 1e9);
            }
          }
        }
        // the tower's bytes come out of the copies' room, byte for byte
        const PoolShape p{seqs, whole, d.trained_max_len};
        if (!int8)
          CHECK_EQ(rm::weight_cache_budget(d, card_32g, reserve, p, false, vision_2g, 0, tw) + vision_2g,
                   rm::weight_cache_budget(d, card_32g, reserve, p, false, 0, 0, tw));
      }
    }
  }

  // The copies in the segments lie back to back in layer order, none past the end.
  for (uint32_t tw : {1u, 2u}) {
    const size_t lent = size_t(40 * rm::kPoolSeg) * rm::page_bytes(d, tw);
    size_t at = 0, own = 0;
    for (const rm::WeightCopy& c : rm::weight_copies(d, size_t(2) << 30, lent, tw)) {
      if (c.in == rm::WeightCopy::In::Own) own += c.bytes;
      if (c.in != rm::WeightCopy::In::Segments) continue;
      CHECK_EQ(c.at, at);
      at += c.bytes;
    }
    CHECK(own > 0 && own <= size_t(2) << 30 && at > lent / 2 && at <= lent);
  }

  // Tight cards: auto takes the context that fits, an explicit longer one is refused with that number, and a card that
  // does not hold the weights is refused.
  for (uint32_t tw : {1u, 2u}) {
    const size_t tight = size_t(tw == 1 ? 18000 : 11500) << 20;
    const std::string where = tw == 1 ? "one card" : "TP=2";
    for (uint32_t seqs : {1u, 4u}) {
      for (bool int8 : {false, true}) {
        const PoolShape p = rm::served_pool(d, seqs, tight, reserve, true, 0, int8, 0, 0, tw);
        CHECK(p.cap >= rm::kAutoMinLen && p.cap < d.trained_max_len && p.pages >= runtime::kv_pages(p.cap));
        CHECK_EQ(rm::served_pool(d, seqs, tight, reserve, false, p.cap, int8, 0, 0, tw).cap, p.cap);
        CHECK(refuses([&] { (void)rm::served_pool(d, seqs, tight, reserve, false, d.trained_max_len, int8, 0, 0, tw); },
                      {where, "max_len that fits is " + std::to_string(p.cap)}));
        CHECK(refuses([&] { (void)rm::served_pool(d, seqs, size_t(8000) << 20, reserve, true, 0, int8, 0, 0, tw); },
                      {where, "max_len that fits is 0"}));
      }
    }
  }
  // The verify lists' scratch on a card of two holds 128 key blocks a row at 16 rows.
  CHECK(rm::sizes(d, PoolShape{2, 1, 2048}, false, 2).decode - rm::sizes(d, PoolShape{1, 1, 2048}, false, 2).decode >=
        size_t(d.q_heads / 2) * rm::kFullTgt * 16 * (d.head_dim * 4 + 8));

  // The drafter's staging of a prompt pass's tapped rows. A chunk stages at most kDflashRing rows of a request, and the
  // kSnapRows behind a snapshot point inside it, and they are projected before the lane's next chunk starts; with several requests a lane's staging holds what a pass they
  // share taps (pass_tap_rows), the same for two and for sixteen. The drafter's ring holds its window's rows at every snapshot point
  // and at the call's end: one card and two, both passes, with and without --deterministic and the hook, a call that
  // starts at 0 or at a restart position of a prefix cache hit, and the cuts the scheduler makes for several requests.
  {
    const size_t staging = size_t(rm::kDflashRing) * rm::kDflashTaps * d.hidden * 2;
    const size_t ring_pair = size_t(2) * rm::kDflashLayers * (rm::kDflashRing + rm::kSnapRows) * 128 * 2;   // a kv head's K and V rings
    for (uint32_t tw : {1u, 2u}) {
      CHECK(rm::muse_dflash_bytes(d, 1, tw) > tw * staging);
      // the verify scratch is the plan's with several requests (sizes), the drafter's with one: counted once; several
      // also have the scratch of a step and a draft pass of 32 rows in place of 16 (at most 64 MB) and the wider staging
      const size_t one = rm::muse_dflash_bytes(d, 1, tw) + ring_pair * (8u / tw);
      const size_t two = rm::muse_dflash_bytes(d, 2, tw) + rm::verify_scratch_bytes(d, tw);
      const size_t wider = tw * size_t(rm::pass_tap_rows(2, tw) - rm::pass_tap_rows(1, tw)) * rm::kDflashTaps * d.hidden * 2;
      CHECK(two > one + wider && two - one - wider < (size_t(64) << 20));
      for (uint32_t seqs = 3; seqs <= rm::max_seqs(tw); ++seqs)   // each further request: its rings
        CHECK_EQ(rm::muse_dflash_bytes(d, seqs, tw),
                 rm::muse_dflash_bytes(d, 2, tw) + (seqs - 2) * ring_pair * (8u / tw));
      for (bool pf_w4a8 : {false, true}) {   // a second request: its rings, its table, a Control of a pass and the row steps' scratch
        const PoolShape one_pool{1, 4, 4096}, two_pool{2, 4, 4096};
        const rm::Plan one = rm::plan(d, one_pool, pf_w4a8, tw);
        CHECK_EQ(rm::sizes(d, two_pool, pf_w4a8, tw).total() - rm::sizes(d, one_pool, pf_w4a8, tw).total(),
                 one.persistent.ring_k + one.persistent.ring_v + one.persistent.page_table + one.prefill.pf_ctrl +
                     rm::verify_scratch_bytes(d, tw, rm::kRowsMost) + rm::tp_mail_bytes(d.hidden) +
                     rm::tp_ctr_bytes(d.hidden));
      }
    }
    // a call's chunks: (tapped positions, the ring's window whole at `at`)
    const auto walk = [&](uint32_t start, uint32_t n, uint32_t chunk_rows, bool hooked, bool grid, bool det,
                          uint32_t tw, std::vector<bool>& in_ring) {
      const uint32_t end = start + n;
      uint32_t at = start, chunks = 0;
      const auto chunk = [&](uint32_t off, uint32_t c0, uint32_t rows) {
        CHECK_EQ(c0, at);
        CHECK_EQ(off, at - start);
        CHECK(rows > 0 && rows <= rm::kPrefillChunk && c0 + rows <= end);
        const rm::TapRows t = rm::prefill_tap_rows(c0, rows, end, hooked);
        CHECK(t.rows <= rm::kDflashRing && t.row0 + t.rows <= rows);
        for (uint32_t r = 0; r < t.rows; ++r) in_ring[c0 + t.row0 + r] = true;
        at = c0 + rows;
        ++chunks;
        // a snapshot may follow a hooked chunk, and the call's end is decoded from: the window's rows are in the ring
        if (hooked || at == end)
          for (uint32_t q = at > rm::kDflashRing ? at - rm::kDflashRing : 0; q < at; ++q) CHECK(in_ring[q]);
      };
      rm::for_prefill_chunks(start, n, chunk_rows, hooked, grid, det, tw, chunk);
      CHECK_EQ(at, end);
      return chunks;
    };
    const uint32_t starts[] = {0, 64, 1984, 2048, 4096, 6144, 12352};
    const uint32_t lens[] = {1, 63, 64, 320, 384, 448, 449, 1023, 1024, 2047, 2048, 2049, 4095, 4096, 4097, 8191, 10000, 32785};
    for (uint32_t tw : {1u, 2u}) {
      for (bool pf_w4a8 : {false, true}) {
        for (bool det : {false, true}) {
          const bool grid = !pf_w4a8 || det;   // MuseEngine::restore_grid_on
          for (bool hooked : {false, true}) {
            for (uint32_t chunk_rows : {0u, 64u, 1024u, 4096u}) {
              for (uint32_t start : starts) {
                for (uint32_t n : lens) {
                  // the rows before `start` are the ring's already: a reset (nothing) or a restored snapshot
                  std::vector<bool> in_ring(start + n, false);
                  std::fill(in_ring.begin(), in_ring.begin() + start, true);
                  const uint32_t chunks = walk(start, n, chunk_rows, hooked, grid, det, tw, in_ring);
                  // two cards keep two chunks in flight from 1,024 ids on
                  if (tw == 2u && chunk_rows == 0 && !det && !hooked && n >= 1024) CHECK(chunks >= 2u);
                }
              }
            }
          }
          // Several requests: the scheduler cuts each prompt (the adapter's prefill_cut) and each cut is a call of
          // its own with no hook, snapshots between the calls; up to 8 prompts in turn, beside decoding requests,
          // whose row step stages its rows apart from the prompt's.
          for (bool cache_on : {false, true}) {
            for (uint32_t start : starts) {
              for (uint32_t n : lens) {
                std::vector<bool> in_ring(start + n, false);
                std::fill(in_ring.begin(), in_ring.begin() + start, true);
                for (uint32_t pos = start; pos < start + n;) {
                  const uint32_t cut = runtime::prefill_chunk_rows(pos, start + n - pos, rm::kPrefillChunk, cache_on,
                                                                   rm::kBlock, tw == 2, grid ? 0 : 1, grid);
                  CHECK(cut > 0 && cut <= rm::kPrefillChunk);
                  (void)walk(pos, cut, 0, false, grid, det, tw, in_ring);
                  pos += cut;
                }
              }
            }
          }
        }
      }
    }
  }

  std::printf("muse_plan_test OK\n");
  return 0;
}
