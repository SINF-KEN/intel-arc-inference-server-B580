#include "loader/qwen4exp_loader.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <future>
#include <optional>
#include <string_view>
#include <print>
#include <stdexcept>

#include "common/copy_chunks.h"
#include "common/json.h"
#include "common/repack.h"
#include "l0/cmdlist.h"
#include "loader/load_hash.h"
#include "loader/qwen4exp_repack.h"
#include "loader/uploader.h"
#include "loader/qwen4exp_tp_split.h"
#include "loader/quant.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "loader/weights_cache.h"
#include "runtime/memory_plan.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace loader {
namespace {

double since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// A layer's host bytes as one --weights-cache piece: every field in Q4HostLayer's order (the write and the read
// below the same walk).
template <class Io, class L>
void cache_layer(Io& io, L& h) {
  const auto weight = [&](auto& w) {
    io.pod(w.shape);
    io.pod(w.kind);
    io.vec(w.words);
    io.vec(w.scales);
    io.vec(w.tiles);
  };
  io.vec(h.hc_attn);
  io.vec(h.hc_mlp);
  weight(h.gdn_qkvz);
  weight(h.gdn_ab);
  weight(h.gdn_out);
  io.vec(h.gdn_small);
  weight(h.qsa_qkvg);
  weight(h.qsa_idx);
  weight(h.qsa_o);
  io.vec(h.qsa_small);
  weight(h.router);
  io.vec(h.gate_up);
  io.vec(h.down);
  io.vec(h.shared);
  io.pod(h.shared_gate_up);
  io.vec(h.ple);
  weight(h.mlp_gate_up);
  weight(h.mlp_down);
  io.pod(h.src_int4_bytes);
  io.pod(h.src_bf16_bytes);
}

void write_layer(const WeightsCache& c, const std::string& piece, const Q4HostLayer& h) {
  WeightsCache::Writer w(c, piece);
  cache_layer(w, h);
  w.close();
}

void read_layer(const WeightsCache& c, const std::string& piece, Q4HostLayer& h) {
  WeightsCache::Reader r(c, piece);
  cache_layer(r, h);
  r.close();
}

// The routed experts' form for the cache key and the startup line: int4 g64, or the int3 layers named as ranges.
std::string routed_form(const model::Qwen4ExpDesc& d) {
  if (d.forms.int8()) return "routed experts int8 g64 (the W8A16 export)";
  if (!d.forms.any_int3()) return "routed experts int4 g64";
  std::string layers;
  uint32_t n = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.forms.int3(l) || (l > 0 && d.forms.int3(l - 1))) continue;
    uint32_t e = l;
    while (e + 1 < d.layers && d.forms.int3(e + 1)) ++e;
    layers += (layers.empty() ? "" : ",") + (e == l ? std::to_string(l) : std::format("{:d}-{:d}", l, e));
    n += e - l + 1;
  }
  return std::format("routed experts int3 g64 (GPTQ, Hadamard-128 rotation), lossy, layers {}{}", layers,
                     n == d.layers ? "" : "; int4 g64 in the other layers");
}

// A group's form in the startup line and the cache key: bf16, or the export's GPTQ width (int4, int8).
const char* form_name(const model::Qwen4ExpDesc& d, model::Q4Form f) {
  return f == model::Q4Form::Int4 && d.forms.int8() ? "int8" : model::q4_form_name(f);
}

// The cache's layout text and line (load_qwen4exp's --weights-cache).
std::string cache_layout(const model::Qwen4ExpDesc& d, const char* form) {
  return std::format("{} {:d} layers, dense {}, shared {}, {}", form, d.layers, form_name(d, d.forms.dense),
                     form_name(d, d.forms.shared), routed_form(d));
}

std::string cache_line(const WeightsCache& c, double s) {
  if (!c.on()) return "";
  size_t bytes = 0;
  for (const std::filesystem::directory_entry& e : std::filesystem::directory_iterator(c.path()))
    if (e.path().extension() == ".bin") bytes += e.file_size();
  return std::format("  cache       {} {:.3f} GB {} {} in {:.1f} s\n", c.hit() ? "read" : "wrote", bytes / 1e9,
                     c.hit() ? "from" : "to", c.path(), s);
}

std::unique_ptr<DeviceWeight> upload_w(Uploader& up, const Q4HostWeight& w, size_t& bytes) {
  bytes += w.bytes();
  if (w.kind == model::WeightKind::Int4)
    return std::make_unique<DeviceWeight>(
        DeviceWeight{up.upload(w.words.data(), w.words.size() * 4),
                     std::make_unique<l0::Mem>(up.upload(w.scales.data(), w.scales.size() * 2)), w.shape,
                     model::WeightKind::Int4});
  return std::make_unique<DeviceWeight>(
      DeviceWeight{up.upload(w.tiles.data(), w.tiles.size() * 2), nullptr, w.shape, model::WeightKind::Bf16});
}

// a layer's routed experts by the tier's row `res` ([experts], 1 = VRAM): the resident experts'
// blocks into the layer's VRAM arena (id order), the rest into its pinned host mirror (gate||up blocks, then down
// blocks, id order); `row` gets the 1024 block addresses (gate||up of expert e at [e], down at [512 + e]). `host_s`
// adds the mirror's allocation and copy time.
void upload_experts(Uploader& up, const Q4HostLayer& h, uint32_t experts, const uint8_t* res,
                    Q4Layer& L, size_t& bytes, size_t& host_bytes, double& host_s, uint64_t* row,
                    const Q4Layer* share = nullptr) {
  const size_t gu = h.gate_up.size() * 4 / experts, dn = h.down.size() * 4 / experts;
  const uint8_t* gsrc = reinterpret_cast<const uint8_t*>(h.gate_up.data());
  const uint8_t* dsrc = reinterpret_cast<const uint8_t*>(h.down.data());
  uint32_t nv = 0;
  for (uint32_t e = 0; e < experts; ++e) nv += res[e] != 0;
  const uint32_t nh = experts - nv;
  if (nv != 0) {   // each run of consecutive resident ids one copy from the layer's rows (gathering them into new host
                   // buffers first was two thirds of a cached tp load's upload: 38.8 of 54 s over both cards)
    L.gate_up = std::make_unique<l0::Mem>(up.ctx(), l0::MemKind::Device, size_t(nv) * gu);
    L.down = std::make_unique<l0::Mem>(up.ctx(), l0::MemKind::Device, size_t(nv) * dn);
    for (uint32_t e = 0, s = 0; e < experts;) {
      if (!res[e]) {
        ++e;
        continue;
      }
      uint32_t f = e;
      while (f < experts && res[f]) ++f;
      up.copy(L.gate_up->as<uint8_t>() + size_t(s) * gu, gsrc + size_t(e) * gu, size_t(f - e) * gu);
      up.copy(L.down->as<uint8_t>() + size_t(s) * dn, dsrc + size_t(e) * dn, size_t(f - e) * dn);
      s += f - e;
      e = f;
    }
    bytes += size_t(nv) * (gu + dn);
  }
  if (nh != 0 && share) {   // a second pair's load: the host copy another load made of this layer's mirror
    if (!share->mirror || share->mirror->size() != size_t(nh) * (gu + dn))
      throw std::invalid_argument("load_qwen4exp: the shared load's expert mirror is not this load's (another tier)");
    L.mirror = share->mirror;
  } else if (nh != 0) {
    const auto h0 = std::chrono::steady_clock::now();
    // One pinned range a layer, at most experts x 2.6 MB (1.34 GB): under the 4 GiB a range both cards may map.
    // Plain Host, not HostLocked: a locked mirror failed tp's startup copies (OUT_OF_DEVICE_MEMORY); it waits for the
    // two-card startup fix.
    L.mirror = std::make_unique<l0::Mem>(up.ctx(), l0::MemKind::Host, size_t(nh) * (gu + dn), size_t(2) << 20);
    uint8_t* m = L.mirror->as<uint8_t>();
    for (uint32_t e = 0, s = 0; e < experts; ++e)
      if (!res[e]) {
        std::memcpy(m + size_t(s) * gu, gsrc + size_t(e) * gu, gu);
        std::memcpy(m + size_t(nh) * gu + size_t(s) * dn, dsrc + size_t(e) * dn, dn);
        ++s;
      }
    host_bytes += L.mirror->size();
    host_s += since(h0);
  }
  if (!row) return;
  for (uint32_t e = 0, s = 0, t = 0; e < experts; ++e) {
    if (res[e]) {
      row[e] = uint64_t(uintptr_t(L.gate_up->as<uint8_t>() + size_t(s) * gu));
      row[experts + e] = uint64_t(uintptr_t(L.down->as<uint8_t>() + size_t(s) * dn));
      ++s;
    } else {
      row[e] = uint64_t(uintptr_t(L.mirror->as<uint8_t>() + size_t(t) * gu));
      row[experts + e] = uint64_t(uintptr_t(L.mirror->as<uint8_t>() + size_t(nh) * gu + size_t(t) * dn));
      ++t;
    }
  }
}

// One host layer onto its device (the fields of the other layer kind stay null). `res` / `row`: the expert tier
// (upload_experts); null `res`: every expert in one VRAM range.
Q4Layer upload_layer(Uploader& up, const Q4HostLayer& h, size_t& bytes,
                     const uint8_t* res = nullptr, uint32_t experts = 0, size_t* host_bytes = nullptr,
                     double* host_s = nullptr, uint64_t* row = nullptr, const Q4Layer* share = nullptr) {
  Q4Layer L;
  const auto blob = [&](const std::vector<uint8_t>& v) {
    bytes += v.size();
    return v.empty() ? nullptr : std::make_unique<l0::Mem>(up.upload(v.data(), v.size()));
  };
  L.hc_attn = blob(h.hc_attn);
  L.hc_mlp = blob(h.hc_mlp);
  if (h.gdn_qkvz.bytes()) {
    L.gdn_qkvz = upload_w(up, h.gdn_qkvz, bytes);
    L.gdn_ab = upload_w(up, h.gdn_ab, bytes);
    L.gdn_out = upload_w(up, h.gdn_out, bytes);
    L.gdn_small = blob(h.gdn_small);
  }
  if (h.qsa_qkvg.bytes()) {
    L.qsa_qkvg = upload_w(up, h.qsa_qkvg, bytes);
    L.qsa_idx = upload_w(up, h.qsa_idx, bytes);
    L.qsa_o = upload_w(up, h.qsa_o, bytes);
    L.qsa_small = blob(h.qsa_small);
  }
  if (h.mlp_gate_up.bytes()) {   // a dense layer has no router, routed or shared experts
    L.mlp_gate_up = upload_w(up, h.mlp_gate_up, bytes);
    L.mlp_down = upload_w(up, h.mlp_down, bytes);
    L.ple = blob(h.ple);
    return L;
  }
  L.router = upload_w(up, h.router, bytes);
  if (res) {
    upload_experts(up, h, experts, res, L, bytes, *host_bytes, *host_s, row, share);
  } else {
    L.gate_up = std::make_unique<l0::Mem>(up.upload(h.gate_up.data(), h.gate_up.size() * 4));
    L.down = std::make_unique<l0::Mem>(up.upload(h.down.data(), h.down.size() * 4));
    bytes += (h.gate_up.size() + h.down.size()) * 4;
  }
  L.shared = blob(h.shared);
  L.shared_down_offset = h.shared_gate_up;
  L.ple = blob(h.ple);
  return L;
}

// The embedding's rows into the page cache before its upload faults on them, many reads in flight (faulted in one at a
// time beside the PLE table's reads it took ~45 s of a start).
void read_embed_ahead(const SafetensorsSet& set, const model::Qwen4ExpDesc& d) {
  const auto it = set.tensors().find(d.prefix + "embed_tokens.weight");
  if (it != set.tensors().end()) set.read_ahead(set.ranges({&it->second}), 4);
}

// One layer's buffers into `h` (the expert tables hold addresses and are left out).
void hash_layer(LoadHash& h, l0::CmdList& imm, const Q4Layer& L) {
  for (const l0::Mem* m : {L.hc_attn.get(), L.hc_mlp.get(), L.gdn_small.get(), L.qsa_small.get(), L.gate_up.get(),
                           L.down.get(), L.mirror.get(), L.shared.get(), L.ple.get()})
    h.mem(imm, m);
  for (const DeviceWeight* w : {L.gdn_qkvz.get(), L.gdn_ab.get(), L.gdn_out.get(), L.qsa_qkvg.get(), L.qsa_idx.get(),
                                L.qsa_o.get(), L.router.get(), L.mlp_gate_up.get(), L.mlp_down.get()})
    h.weight(imm, w);
}

void print_load_hash(const std::vector<l0::Context*>& devices, const Q4LoadedModel& m) {
  if (!load_hash_on()) return;
  const auto t0 = std::chrono::steady_clock::now();
  LoadHash h;
  std::string line = "  hash       ";
  for (const Q4DevicePart& P : m.parts) {
    l0::CmdList imm = l0::CmdList::immediate(*devices[P.device]);
    h.mem(imm, P.embed.get());
    h.mem(imm, P.rope.get());
    for (const Q4Layer& L : P.layers) hash_layer(h, imm, L);
    h.mem(imm, P.final_mixer.get());
    h.weight(imm, P.lm_head.get());
    if (P.mtp) hash_layer(h, imm, *P.mtp);
    h.mem(imm, P.mtp_fc.get());
    h.mem(imm, P.mtp_mixer.get());
    line += std::format(" device {:d} {};", P.device, h.done());
  }
  l0::CmdList imm = l0::CmdList::immediate(*devices[m.ple_device]);
  for (const auto& q : m.ple.q) h.mem(imm, q.get());
  for (const auto& s : m.ple.s) h.mem(imm, s.get());
  std::print("{} PLE {}{}; {:.1f} s\n", line, h.done(), m.ple.q.empty() ? " (the scales: the q rows are on the drive)" : "",
             since(t0));
}

// --n-gram-location ssd: the reader over the int8 file's q shards (the bf16-scale file: the staged gather's), its line printed.
std::unique_ptr<Q4PleReader> open_reader(const Q4PleHost& h) {
  if (h.scale() != Q4PleScale::Bf16)
    throw std::runtime_error("--n-gram-location ssd reads the int8 n-gram table with bf16 scales (ple_int8.py's default and the "
                             "shipped ple-int8/); " + h.dir + " has f32 scales - use --n-gram-location ram");
  std::string line;
  std::unique_ptr<Q4PleReader> r = q4_ple_open_reader(h, &line);
  std::print("{}\n", line);
  return r;
}

// The checkpoint's PLE I64 tensors against the formula for `d`: refused naming the tensor.
void check_ple_constants(const model::Qwen4ExpDesc& d, const Q4PleConstants& c) {
  const std::string p = model::Qwen4ExpDesc::layer_prefix(d.ple_layer) + "ple.ple_embedding.";
  if (c.multipliers != q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed))
    throw std::runtime_error("load_qwen4exp: '" + p + "layer_multipliers' differs from the formula (M:1040-1049, seed " +
                             std::to_string(d.ple_seed) + ")");
  const std::vector<uint64_t> sizes = q4_ple_primes(d.ple_base, d.ple_heads, 0);
  if (c.sizes != sizes)
    throw std::runtime_error("load_qwen4exp: '" + p + "ngram_heads_vocab_sizes' differs from the primes after " +
                             std::to_string(d.ple_base) + " (ngram_vocab_size_base)");
  if (c.offsets != q4_ple_offsets(sizes))
    throw std::runtime_error("load_qwen4exp: '" + p + "ngram_heads_offsets' is not the head sizes' running sum");
}

struct Opened {
  std::string snap;
  common::json::Value cfg;
};
Opened open(const std::string& snapshot_or_repo) {
  Opened o;
  o.snap = resolve_snapshot(snapshot_or_repo);
  o.cfg = read_json(o.snap + "config.json");
  const std::string mt = model_type_of(o.cfg);
  if (!model::is_qwen4exp_model_type(mt))
    throw std::runtime_error("load_qwen4exp: " + o.snap + " is model_type '" + mt + "', not qwen4_exp");
  return o;
}

// The checkpoint's tensors, without opening the files that hold only the PLE table's bf16 shards (~96 GB): the engine
// reads the int8 table (q4_ple_dir), so a download may leave them out.
SafetensorsSet q4_set(const std::string& snap, const model::Qwen4ExpDesc& pre) {
  return SafetensorsSet(snap, [&](const std::string& name) { return q4_ple_shard(pre, name); });
}

// The PLE table's stages for the load lines: the rows read and compared, or what the row check's record
// (q4_ple_checked) saved.
std::string ple_stages(const Q4PleTable& t) {
  const double gb = 1e9;
  std::string s = std::format("ranges allocated {:.1f} s", t.alloc_seconds);
  s += std::format(", rows read {:.1f} s = {:.2f} GB/s, page tags {:.1f} s", t.copy_seconds,
                   t.copy_seconds > 0 ? t.bytes / gb / t.copy_seconds : 0.0, t.tag_seconds);
  if (t.check_skipped)
    s += std::format(", rows compared: skipped ({:d} compared by an earlier load of these files)", t.rows_checked);
  else
    s += std::format(", {:d} rows compared {:.1f} s", t.rows_checked,
                     t.seconds - t.alloc_seconds - t.tag_seconds - t.copy_seconds);
  return s;
}

model::Qwen4ExpDesc limited(const model::Qwen4ExpDesc& full, uint32_t layers_limit) {
  if (layers_limit == 0) return full;
  if (layers_limit > full.layers)
    throw std::runtime_error("--layers " + std::to_string(layers_limit) + ": the checkpoint has " +
                             std::to_string(full.layers) + " layers");
  return runtime::qwen4exp::truncated(full, layers_limit);
}

// A second load's PLE table over an earlier load's host ranges and reader: the same q / s ranges, a pointer table of
// its own on `ctx`'s device (the ranges are host USM of the one Level Zero context, visible to every device).
void share_ple(Q4LoadedModel& m, const Q4LoadedModel& from, l0::Context& ctx) {
  const Q4PleTable& t = from.ple;
  m.ple.q = t.q;
  m.ple.s = t.s;
  m.ple.bytes = t.bytes;
  m.ple.scale = t.scale;
  m.ple.tag_checksum = t.tag_checksum;
  m.ple.page_words = t.page_words;
  m.ple.rows_checked = t.rows_checked;
  m.ple.check_skipped = true;
  m.ple.mem_before = t.mem_before;
  m.ple.mem_after = t.mem_after;
  m.ple_reader = from.ple_reader;
  const size_t H = t.s.size();   // the pointer table of q4_ple_alloc: q[0..H) (0 without them), s[0..H)
  std::vector<uint64_t> ptrs(2 * H);
  for (size_t i = 0; i < H; ++i) {
    ptrs[i] = t.q.empty() ? 0 : reinterpret_cast<uint64_t>(t.q[i]->ptr());
    ptrs[H + i] = reinterpret_cast<uint64_t>(t.s[i]->ptr());
  }
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  m.ple.ptrs = upload_u(ctx, imm, ptrs.data(), ptrs.size() * 8);
}

// The same pointer table on card 1 (tp).
void share_ple_ptrs(Q4LoadedModel& m, l0::Context& ctx) {
  const size_t H = m.ple.s.size();
  std::vector<uint64_t> ptrs(2 * H);
  for (size_t i = 0; i < H; ++i) {
    ptrs[i] = m.ple.q.empty() ? 0 : reinterpret_cast<uint64_t>(m.ple.q[i]->ptr());
    ptrs[H + i] = reinterpret_cast<uint64_t>(m.ple.s[i]->ptr());
  }
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  m.ple_ptrs1 = upload_u(ctx, imm, ptrs.data(), ptrs.size() * 8);
}

// load_qwen4exp under the tensor-parallel placement (qwen4exp_loader.h). Each layer is repacked once and
// cut into both cards' halves; everything else as the one-card load, per card.
Q4LoadedModel load_tp(const std::vector<l0::Context*>& devices, const Opened& o, Q4Checkpoint& ck,
                      const SafetensorsSet& set, const model::Qwen4ExpDesc& full, const model::Qwen4ExpDesc& d,
                      const QuantScan& scan, uint32_t max_len, const model::Q4Placement& placement, LmHeadForm lm_form,
                      const std::array<size_t, model::kQ4TpCards>& caps, size_t reserve, const char* forced,
                      const runtime::qwen4exp::ExpertTier* tier, const runtime::qwen4exp::ExpertTier* tier1, bool mtp,
                      uint32_t pf_rows, std::chrono::steady_clock::time_point t0, double open_s, double checks_s,
                      bool ple_ssd, const std::string& weights_cache, const Q4LoadedModel* share) {
  namespace rq = runtime::qwen4exp;
  const bool int8 = lm_form == LmHeadForm::Int8;
  const model::Qwen4ExpDesc card[2] = {model::q4_tp_card(d, 0), model::q4_tp_card(d, 1)};
  rq::ExpertTier T[2];
  for (uint32_t r = 0; r < 2; ++r) {
    const rq::ExpertTier* given = r == 0 ? tier : tier1;
    T[r] = given ? *given
           : forced && *forced
               ? rq::tp_fill_tier(d, rq::tp_expert_budget(d, placement, max_len, int8, mtp, true, caps, reserve, pf_rows), r,
                                  nullptr, forced)
               : rq::all_resident(d);
    if (T[r].layers != d.layers || T[r].experts != d.experts)
      throw std::invalid_argument("load_qwen4exp: card " + std::to_string(r) + "'s expert tier is not " +
                                  std::to_string(d.layers) + " layers x " + std::to_string(d.experts) + " experts");
  }
  {
    const std::vector<rq::DevicePlan> pl = rq::tp_plan(d, placement, max_len, int8, mtp);
    std::vector<rq::DevicePlan> fit;
    for (uint32_t r = 0; r < 2; ++r) {
      std::vector<rq::DevicePlan> one{pl[r]};
      rq::apply_tier(one, card[r], T[r]);
      one[0].device = r;
      fit.push_back(one[0]);
    }
    rq::require_fits(fit, caps, reserve);
  }
  // A model without a PLE layer has no n-gram table: none of its files, constants, pins or reads.
  const std::string ple_dir = d.has_ple() ? q4_ple_dir(o.snap) : std::string();
  if (d.has_ple()) check_ple_constants(d, ck.ple_constants());

  Q4LoadedModel m;
  m.desc = d;
  m.placement = placement;
  m.max_len = max_len;
  m.pf_rows = pf_rows;
  m.int8_head = int8;
  m.mtp = mtp;
  m.checkpoint_layers = full.layers;
  m.subnormal_scales = scan.subnormal_scales;
  if (d.layers < full.layers) m.skipped += ck.skip_layers_from(d.layers);
  const size_t visual = ck.skip_prefix("model.visual."), shards = d.has_ple() ? ck.skip_ple_shards() : 0;
  const size_t mtp_skipped = mtp ? 0 : ck.skip_prefix("mtp.");
  std::optional<Q4PleHost> ple_host;
  if (d.has_ple()) ple_host.emplace(ple_dir);
  if (!share)
    check_q4_host_fit(ple_host ? q4_ple_pinned_bytes(*ple_host, ple_ssd) : 0,
                      T[0].host_bytes(card[0]) + T[1].host_bytes(card[1]) + q4_embed_bytes(d), 0,
                      q4_mem_available());
  m.ple_device = 0;
  if (ple_host && share) {
    share_ple(m, *share, *devices[0]);
    share_ple_ptrs(m, *devices[1]);
  } else if (ple_host) {
    m.ple = q4_ple_alloc(*devices[0], d, *ple_host, ple_ssd);
    if (ple_ssd) m.ple_reader = open_reader(*ple_host);
    std::vector<uint64_t> ptrs(m.ple.ptrs->size() / 8);
    l0::CmdList imm0 = l0::CmdList::immediate(*devices[0]);
    imm0.copy(ptrs.data(), m.ple.ptrs->ptr(), ptrs.size() * 8);
    l0::CmdList imm1 = l0::CmdList::immediate(*devices[1]);
    m.ple_ptrs1 = upload_u(*devices[1], imm1, ptrs.data(), ptrs.size() * 8);
  }
  m.tier = T[0];
  m.tier1 = T[1];

  const std::vector<float> rope = q4_rope_table(d, max_len);
  const std::vector<uint16_t> sig = q4_hc_sig_table();
  if (!share) read_embed_ahead(set, d);
  std::vector<l0::CmdList> imm;
  std::vector<std::unique_ptr<Uploader>> ups;   // each card's layers through pinned buffers on its own thread
  std::vector<std::vector<uint64_t>> rows(2);
  m.parts.resize(2);
  for (uint32_t r = 0; r < 2; ++r) {
    imm.push_back(l0::CmdList::immediate(*devices[r]));
    ups.push_back(std::make_unique<Uploader>(*devices[r]));
    Q4DevicePart& P = m.parts[r];
    P.device = r;
    P.first = 0;
    P.end = d.layers;
    if (r == 0 && share) {
      P.embed = share->parts[0].embed;
      ck.embed();   // read as consumed: the first load's table is the one in use
    } else if (r == 0) {   // the table in host RAM, card 0's part owning it: both cards gather a token's row there
      P.embed = std::make_shared<l0::Mem>(*devices[0], l0::MemKind::Host, q4_embed_bytes(d));
      std::memcpy(P.embed->ptr(), ck.embed(), q4_embed_bytes(d));
    }
    P.rope = upload_u(*devices[r], imm[r], rope.data(), rope.size() * 4);
    P.rope_bytes = rope.size() * 4;
    P.hc_sig = upload_u(*devices[r], imm[r], sig.data(), sig.size() * 2);
    rows[r].assign(size_t(d.layers) * 2 * d.experts, 0);
  }
  // Where the layer loop's time goes (the stages line): the repack, then each card's cut into its half, VRAM uploads
  // and copies into the host experts' mirrors - the two cards on two threads, layer l's while layer l + 1 is repacked
  // into the other host layer.
  Q4HostLayer hosts[2];
  double repack_s = 0, split_s[2] = {0, 0}, host_s[2] = {0, 0}, upload_s[2] = {0, 0}, check_ms[2] = {0, 0};
  double cache_s[2] = {0, 0};   // --weights-cache: each card's halves read (a hit) or written (a miss)
  size_t mirror_bytes[2] = {0, 0};
  // --weights-cache: each card's halves as pieces `layer-<l>.card-<r>`; a hit reads them in place of the repack and
  // the cut, the next layer's while this one uploads.
  const WeightsCache cache(weights_cache, d.name + "-tp", o.snap, cache_layout(d, "tp halves,"), "repack v" + std::to_string(kRepackVersion));
  const auto piece = [](uint32_t l, uint32_t r) { return std::format("layer-{:02d}.card-{:d}", l, r); };
  // a hit reads each card's layer l into cached[card][l % 2]: the same two host layers each time, so the reads land
  // in pages already mapped (into a new layer each time they waited 13.6 s of a 22.4 s warm cached tp layer loop)
  std::future<void> reading[2];
  Q4HostLayer cached[2][2];
  const auto read_half = [&](uint32_t l, uint32_t r) { read_layer(cache, piece(l, r), cached[r][l % 2]); };
  if (cache.hit()) {
    ck.cached_layers(d.layers);
    for (uint32_t r = 0; r < 2; ++r) reading[r] = std::async(std::launch::async, read_half, 0u, r);
  }
  const auto layers0 = std::chrono::steady_clock::now();
  const double before_s = std::chrono::duration<double>(layers0 - t0).count() - checks_s;
  // The table's rows are read from the disk while the layers load (one disk: its time is the two reads' bytes).
  std::future<void> ple_fill = std::async(std::launch::async, [&] {
    if (ple_host && !share) q4_ple_fill(m.ple, *ple_host);
  });
  LayerReadAhead ahead(set, d.prefix, d.layers);
  std::future<void> cards[2];
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!cache.hit()) {
      ahead.before(l);
      const auto r0 = std::chrono::steady_clock::now();
      ck.repack_layer(l, hosts[l % 2]);
      repack_s += since(r0);
    }
    for (std::future<void>& c : cards)
      if (c.valid()) c.get();
    const auto card_layer = [&, l](uint32_t r) {
      const auto c0 = std::chrono::steady_clock::now();
      Q4HostLayer split;   // a miss: the card's half cut now
      Q4HostLayer& half = cache.hit() ? cached[r][l % 2] : split;
      if (cache.hit()) {
        reading[r].get();
        if (l + 1 < d.layers) reading[r] = std::async(std::launch::async, read_half, l + 1, r);
        cache_s[r] += since(c0);
      } else {
        split = q4_tp_layer(d, l, hosts[l % 2], r);
        split_s[r] += since(c0);
        if (cache.on()) {
          const auto w0 = std::chrono::steady_clock::now();
          write_layer(cache, piece(l, r), half);
          cache_s[r] += since(w0);
        }
      }
      Q4DevicePart& P = m.parts[r];
      uint64_t* row = rows[r].empty() ? nullptr : rows[r].data() + size_t(l) * 2 * d.experts;
      const auto u0 = std::chrono::steady_clock::now();
      const double h0 = host_s[r];
      if (T[r].n_vram(l) == d.experts && !row)
        P.layers.push_back(upload_layer(*ups[r], half, P.bytes));
      else
        P.layers.push_back(upload_layer(*ups[r], half, P.bytes, T[r].vram.data() + size_t(l) * d.experts,
                                        d.experts, &mirror_bytes[r], &host_s[r], row,
                                        share ? &share->parts[r].layers[l] : nullptr));
      upload_s[r] += since(u0) - (host_s[r] - h0);
      if (!row) return;
      const auto s0 = std::chrono::steady_clock::now();
      const uint32_t base = uint32_t(row - rows[r].data());
      for (uint32_t i = 0; i < 2 * d.experts; ++i) {   // the load check's samples, as one card's
        const bool up = i < d.experts;
        const size_t B = (up ? half.gate_up.size() : half.down.size()) * 4 / d.experts;
        const uint32_t e = up ? i : i - d.experts;
        const uint8_t* src =
            reinterpret_cast<const uint8_t*>(up ? half.gate_up.data() : half.down.data()) + size_t(e) * B;
        const auto take = [&](size_t off) {
          uint64_t w = 0;
          std::memcpy(&w, src + off, 8);
          P.check_idx.push_back(base + i);
          P.check_off.push_back(uint32_t(off));
          P.check_words.push_back(w);
        };
        for (size_t off = 0; off + 8 < B; off += size_t(1) << 20) take(off);
        take(B - 8);
      }
      check_ms[r] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
    };
    for (uint32_t r = 0; r < 2; ++r) cards[r] = std::async(std::launch::async, card_layer, r);
  }
  for (std::future<void>& c : cards)
    if (c.valid()) c.get();
  for (uint32_t r = 0; r < 2; ++r) {   // the copies still queued
    const auto f0 = std::chrono::steady_clock::now();
    ups[r]->finish();
    upload_s[r] += since(f0);
  }
  if (cache.on() && !cache.hit()) cache.finish();
  m.mirror_bytes = mirror_bytes[0] + mirror_bytes[1];
  m.expert_check_ms = check_ms[0] + check_ms[1];
  const double layers_s = since(layers0);
  const auto pw0 = std::chrono::steady_clock::now();
  ple_fill.get();
  const double ple_wait_s = since(pw0);
  const auto tail0 = std::chrono::steady_clock::now();
  const std::vector<uint8_t> fm = ck.final_mixer();
  const uint16_t* lm = ck.lm_head();
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Context& ctx = *devices[r];
    Q4DevicePart& P = m.parts[r];
    if (!rows[r].empty()) {
      P.expert_table = upload_u(ctx, imm[r], rows[r].data(), rows[r].size() * 8);
      std::vector<uint64_t> back(rows[r].size());
      imm[r].copy(back.data(), P.expert_table->ptr(), back.size() * 8);
      if (back != rows[r])
        throw std::runtime_error("load_qwen4exp: card " + std::to_string(r) + "'s expert table reads back different "
                                 "addresses than were written");
      for (uint32_t l = 0; l < d.layers; ++l)
        P.layers[l].expert_row = P.expert_table->as<uint8_t>() + size_t(l) * 2 * d.experts * 8;
    }
    P.final_mixer = upload_u(ctx, imm[r], fm.data(), fm.size());
    P.bytes += fm.size();
    P.lm_head = upload_lm_head(ctx, imm[r], lm + size_t(r) * card[r].vocab * d.hidden, d.hidden, card[r].vocab, int8,
                               m.lm_head_quant_seconds, P.bytes);
    const bool head = mtp && placement.holds_mtp(r);   // the MTP head whole, one card's layer
    if (head) {
      ck.repack_mtp(hosts[0]);
      P.mtp = std::make_unique<Q4Layer>(upload_layer(*ups[r], hosts[0], P.bytes));
      ups[r]->finish();
      const std::vector<uint8_t> fc = ck.mtp_fc(), mx = ck.mtp_mixer();
      P.mtp_fc = upload_u(ctx, imm[r], fc.data(), fc.size());
      P.mtp_mixer = upload_u(ctx, imm[r], mx.data(), mx.size());
      P.bytes += fc.size() + mx.size();
    }
    size_t host_experts = 0;
    for (uint32_t l = 0; l < d.layers; ++l)
      host_experts += size_t(d.experts - T[r].n_vram(l)) * q4_expert_bytes(card[r], l);
    const size_t want = q4_device_weight_bytes(card[r], model::Q4Placement::one(card[r]), 0, int8, false) - host_experts +
                        (head ? q4_mtp_bytes(d) : 0);
    if (P.bytes != want)
      throw std::logic_error("load_qwen4exp: card " + std::to_string(r) + " allocated " + std::to_string(P.bytes) +
                             " B of weights, the card plan says " + std::to_string(want));
  }
  const double tail_s = since(tail0);
  std::string names;
  m.unconsumed = ck.unconsumed(&names);
  if (m.unconsumed != 0)
    throw std::runtime_error("load_qwen4exp: " + std::to_string(m.unconsumed) + " checkpoint tensors were not loaded: " +
                             names);
  for (uint32_t l = 0; l < d.layers; ++l) m.read_per_token += q4_layer_read_per_token(card[0], l);
  m.read_per_token += q4_final_mixer_bytes(d) + q4_lm_head_bytes(card[0], int8);
  m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double gb = 1e9;
  std::print("load_qwen4exp: {}\n  model       {} ({}): {:d} of {:d} layers, tensor parallel over two cards (the "
             "embedding in host RAM), dense {}, hyper-connections int8, {}; {:d} tensors, 0 "
             "unconsumed\n", o.snap.c_str(), d.name.c_str(), d.architecture.c_str(), d.layers, full.layers,
             form_name(d, d.forms.dense), routed_form(d), set.tensors().size());
  if (d.forms.any_int3() && T[0].all() && T[1].all())
    std::print("  experts     every routed expert half resident on both cards (int3): the expert tier has nothing more "
               "to take, so the idle prefill scratch is not lent and stays scratch\n");
  std::print("  skipped     by design: {:d} visual tensors, {:d} bf16 PLE shards{}\n", visual, shards,
             mtp ? "" : (", " + std::to_string(mtp_skipped) + " mtp.* (the head not loaded)").c_str());
  for (const Q4DevicePart& P : m.parts) {
    uint32_t nv = 0;
    for (uint32_t l = 0; l < d.layers; ++l) nv += (P.device == 0 ? T[0] : T[1]).n_vram(l);
    std::print("  card {:d}      its half of every layer: weights {:13d} B {:7.3f} GB + the {} head's half{}, {:d} of "
               "{:d} experts' halves in VRAM (f {:.3f})\n", P.device, P.bytes, P.bytes / gb, int8 ? "int8" : "bf16", P.mtp ? (d.forms.int8() ? " + the MTP head whole (int8 g64 experts)" : " + the MTP head whole (RTN int4 g64 experts)") : "", nv,
               d.layers * d.experts, d.experts ? double(nv) / (d.layers * d.experts) : 1.0);
  }
  std::print("  host        the n-gram table {:.3f} GB (pointer tables on both cards), the embedding {:.3f} GB, the experts' "
             "halves {:.3f} GB pinned; read/token a card {:.3f} GB (derived); load {:.1f} s\n", m.ple.bytes / gb,
             q4_embed_bytes(d) / gb, m.mirror_bytes / gb,
             m.read_per_token / gb, m.seconds);
  std::print("{}{}", cache.hit() ? "" : ahead.line(), cache_line(cache, std::max(cache_s[0], cache_s[1])));
  std::print("  stages      the files opened {:.1f} s, checks {:.1f} s, the n-gram table's ranges, the embedding and the tier {:.1f} s; "
             "the layers {:.1f} s: waited for the disk {:.1f} s, repacked {:.1f} s, then on a thread a card: cut into halves {:.1f} / {:.1f} s, uploaded {:.1f} / {:.1f} s, "
             "host experts copied {:.1f} / {:.1f} s; beside them the n-gram table {:.1f} s ({}), waited for after the "
             "layers {:.1f} s; final mixer, head and MTP head {:.1f} s\n",
             open_s, checks_s - open_s, before_s, layers_s, ahead.waited(), repack_s, split_s[0], split_s[1], upload_s[0],
             upload_s[1], host_s[0], host_s[1], m.ple.seconds,
             ple_stages(m.ple), ple_wait_s, tail_s);
  print_load_hash(devices, m);
  return m;
}

}  // namespace

bool is_qwen4exp_checkpoint(const std::string& snapshot_dir) {
  return model::is_qwen4exp_model_type(model_type_of(read_json(snapshot_dir + "config.json")));
}

std::vector<uint32_t> load_q4_profile(const std::string& snapshot_or_repo, const model::Qwen4ExpDesc& full,
                                      std::string* path_out) {
  if (full.experts == 0) return {};
  std::string s = resolve_snapshot(snapshot_or_repo);
  while (!s.empty() && s.back() == '/') s.pop_back();
  struct stat st {};
  std::string path = s + "/expert-profile.safetensors";   // shipped in the model repo
  if (::stat(path.c_str(), &st) != 0) path = s + "-expert-profile.safetensors";
  if (const char* v = std::getenv("B70_Q4_PROFILE_PATH"); v && *v)
    path = v;
  else if (::stat(path.c_str(), &st) != 0)
    return {};
  if (path_out) *path_out = path;
  const MappedFile f(path);
  uint64_t hlen = 0;
  if (f.size() >= 8) std::memcpy(&hlen, f.data(), 8);
  if (f.size() < 8 || hlen > f.size() - 8 ||
      std::string_view(reinterpret_cast<const char*>(f.data()) + 8, hlen).find("\"spec22-profile-1\"") ==
          std::string_view::npos)
    throw std::runtime_error(path + " is not a routing profile written by tools/oracle/offload_curve.py profile - "
                             "move it away, or remake it with that command");
  for (const auto& [name, t] : SafetensorsSet::parse_header(f.data(), f.size())) {
    if (name != "counts") continue;
    const uint64_t n = uint64_t(full.layers) * full.experts;
    if (t.dtype != "U32" || t.shape.size() != 2 || t.shape[0] != full.layers || t.shape[1] != full.experts ||
        t.end < t.begin || t.end - t.begin != n * 4 || t.end > f.size() - 8 - hlen)
      throw std::runtime_error(path + ": 'counts' is not u32 [" + std::to_string(full.layers) + "][" +
                               std::to_string(full.experts) + "] - a profile of another model");
    std::vector<uint32_t> c(n);
    std::memcpy(c.data(), f.data() + 8 + hlen + t.begin, n * 4);
    return c;
  }
  throw std::runtime_error(path + " holds no 'counts' tensor (offload_curve.py profile writes it)");
}

model::Qwen4ExpDesc qwen4exp_checkpoint_desc(const std::string& snapshot_or_repo, uint32_t layers_limit, bool kv8,
                                             bool pf_int8, bool kv4) {
  const Opened o = open(snapshot_or_repo);
  const model::Qwen4ExpDesc pre = model::qwen4exp_desc(o.cfg, model::Q4Forms{});
  const SafetensorsSet set = q4_set(o.snap, pre);   // the headers only: the forms are read from the names
  model::Qwen4ExpDesc d = model::qwen4exp_desc(o.cfg, q4_forms(set, pre));
  d.kv8 = kv8 || kv4;
  d.kv4 = kv4;
  d.pf_int8 = pf_int8;
  return limited(d, layers_limit);
}

Q4LoadedModel load_qwen4exp(const std::vector<l0::Context*>& devices, const std::string& snapshot_or_repo,
                            uint32_t max_len, const model::Q4Placement& placement, LmHeadForm lm_form,
                            uint32_t layers_limit, bool mtp, const runtime::qwen4exp::ExpertTier* tier,
                            const runtime::qwen4exp::ExpertTier* tier1, uint32_t pf_rows, bool kv8, bool ple_ssd,
                            bool pf_int8, const std::string& weights_cache, const Q4LoadedModel* host_share, bool kv4) {
  const auto t0 = std::chrono::steady_clock::now();
  const Opened o = open(snapshot_or_repo);
  const QuantConfig qc = check_qwen4exp_checkpoint_config(o.cfg);
  // The checkpoint's own descriptor (every layer), then its forms from the names.
  const model::Qwen4ExpDesc pre = model::qwen4exp_desc(o.cfg, model::Q4Forms{});
  SafetensorsSet set = q4_set(o.snap, pre);
  const double open_s = since(t0);
  model::Qwen4ExpDesc full = model::qwen4exp_desc(o.cfg, q4_forms(set, pre));
  full.kv8 = kv8 || kv4;
  full.kv4 = kv4;
  full.pf_int8 = pf_int8;
  if (full.forms.any_int3() && qc.extra_int3 == 0)
    throw std::runtime_error("load_qwen4exp: the checkpoint's routed experts are 3-bit in some layers but its "
                             "quantization_config has no int3 experts rule and expert_rotation - refusing to guess "
                             "their basis");
  if (full.forms.int8() != (qc.bits == 8))
    throw std::runtime_error("load_qwen4exp: quantization_config says bits " + std::to_string(qc.bits) +
                             " but the qweight tensors are int" + std::to_string(full.forms.bits) + " - refusing to "
                             "guess which to believe");
  if (full.forms.int8() && !placement.tp)
    throw std::runtime_error(std::format("{}: the int8 (W8A16) export's weights are {:.1f} GB, more than one 32 GB card "
                                         "holds - run it on two cards (--parallel tp) or four (--parallel replica-tp)",
                                         model::q4_model_name(full),
                                         q4_device_weight_bytes(full, model::Q4Placement::one(full), 0, true, false) / 1e9));
  if (full.forms.any_int3() && !placement.tp)
    throw std::runtime_error(full.name + ": int3 routed experts run under --parallel tp only (the int3 export does "
                             "not fit one 32 GB card with every expert resident, and the CPU route computes int4 "
                             "experts only)");
  if (full.dense() && full.forms.dense != model::Q4Form::Int4)
    throw std::runtime_error(full.name + ": its dense MLP is bf16 - this engine serves the int4 export of a dense model; "
                             "quantise it with the quantizer repo's tools/quantize/quantize_qwen4exp.sh "
                             "(https://github.com/urakozz/intel-arc-inference-server-quantizer)");
  if (full.dense() && pf_int8)
    throw std::runtime_error(full.name + ": --prefill-backend l0-int8 is not built for a dense model's MLP; use "
                             "--prefill-backend l0, or omit it");
  if (max_len == 0) throw std::runtime_error(full.name + ": max_len 0 is not a model length");
  if (max_len > full.trained_max_len)
    throw std::runtime_error(full.name + ": max_len " + std::to_string(max_len) + " exceeds the trained context " +
                             std::to_string(full.trained_max_len));
  if (max_len % runtime::kMaxLenQuantum != 0)
    throw std::runtime_error(full.name + ": max_len " + std::to_string(max_len) + " is not a multiple of " +
                             std::to_string(runtime::kMaxLenQuantum) + " (the indexer's blocks of 4 and the prefill grid)");
  {
    // The scan reads every scale, zero point and g_idx: read ahead first, in file order with many reads in flight
    // (walked in name order, a page fault at a time, they took 55 s of a start). The layer loop finds them cached.
    std::vector<const TensorInfo*> scanned;
    for (const auto& [name, t] : set.tensors())
      if (name.ends_with(".scales") || name.ends_with(".qzeros") || name.ends_with(".g_idx")) scanned.push_back(&t);
    set.read_ahead(set.ranges(scanned), 16);
  }
  const QuantScan scan = assert_quant_invariants(set);
  if (!qc.desc_act_declared && scan.g_idx_tensors != 0)
    throw std::runtime_error("load_qwen4exp: config.json declares no desc_act but the checkpoint ships " +
                             std::to_string(scan.g_idx_tensors) + " g_idx tensors");
  check_quant_scan(qc, scan);
  if (scan.ct_linears != 0)
    throw std::runtime_error("load_qwen4exp: compressed-tensors linears in a qwen4_exp checkpoint - this engine serves "
                             "AutoRound auto_round:auto_gptq exports only (one format)");
  if (qc.group_size != 64)
    throw std::runtime_error("load_qwen4exp: quantization_config.group_size is " + std::to_string(qc.group_size) +
                             " - this engine serves the int4 g64 export (AutoRound W4A16 g64)");
  Q4Checkpoint ck(full, set);
  ck.check_names(mtp);   // by name, both ways, before a byte is repacked
  const double checks_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const model::Qwen4ExpDesc d = limited(full, layers_limit);
  model::validate(placement, d);
  if (devices.size() != placement.devices)
    throw std::invalid_argument("load_qwen4exp: " + std::to_string(devices.size()) + " device(s) for a " +
                                std::to_string(placement.devices) + "-device placement");
  const bool int8 = lm_form == LmHeadForm::Int8;
  // The expert tier: where each routed expert lives, and which form the layers bind. Without
  // one, every expert is resident - or B70_Q4_RESIDENT's test placement (any caller: the golden tests and tools run
  // under it unchanged).
  std::array<size_t, model::kQ4TpCards> caps{};
  for (uint32_t i = 0; i < placement.devices; ++i) caps[i] = devices[i]->memory_bytes();
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const char* forced = std::getenv("B70_Q4_RESIDENT");
  if (placement.tp) {
    return load_tp(devices, o, ck, set, full, d, scan, max_len, placement, lm_form, caps, reserve, forced, tier, tier1, mtp,
                   pf_rows, t0, open_s, checks_s, ple_ssd, weights_cache, host_share);
  }
  const runtime::qwen4exp::ExpertTier T =
      tier ? *tier
      : forced && *forced
          ? runtime::qwen4exp::fill_tier(
                d, runtime::qwen4exp::expert_budget(d, placement, max_len, lm_form == LmHeadForm::Int8, mtp, true, caps, reserve,
                                                    pf_rows),
                nullptr, forced)
          : runtime::qwen4exp::all_resident(d);
  if (T.layers != d.layers || T.experts != d.experts)
    throw std::invalid_argument("load_qwen4exp: the expert tier is not " + std::to_string(d.layers) + " layers x " +
                                std::to_string(d.experts) + " experts");
  // The plan before the first allocation: a model that does not fit is refused here, naming the bytes.
  {
    std::vector<runtime::qwen4exp::DevicePlan> pl = runtime::qwen4exp::plan(d, placement, max_len, int8, mtp);
    runtime::qwen4exp::apply_tier(pl, d, T);
    runtime::qwen4exp::require_fits(pl, caps, reserve);
  }
  // A model without a PLE layer has no n-gram table: none of its files, constants, pins or reads.
  const std::string ple_dir = d.has_ple() ? q4_ple_dir(o.snap) : std::string();
  if (d.has_ple()) check_ple_constants(d, ck.ple_constants());

  Q4LoadedModel m;
  m.desc = d;
  m.placement = placement;
  m.max_len = max_len;
  m.pf_rows = pf_rows;
  m.int8_head = int8;
  m.mtp = mtp;
  m.checkpoint_layers = full.layers;
  m.subnormal_scales = scan.subnormal_scales;
  if (d.layers < full.layers) m.skipped += ck.skip_layers_from(d.layers);
  const size_t visual = ck.skip_prefix("model.visual."), shards = d.has_ple() ? ck.skip_ple_shards() : 0;
  const size_t mtp_skipped = mtp ? 0 : ck.skip_prefix("mtp.");
  // Everything this load pins - the PLE table and the experts' mirrors - against host memory before the first pin.
  // The prefix cache is 0 here: settle counted an explicit --prefix-cache-gb, and auto sizes itself after the load.
  std::optional<Q4PleHost> ple_host;
  if (d.has_ple()) ple_host.emplace(ple_dir);
  if (!host_share)
    check_q4_host_fit(ple_host ? q4_ple_pinned_bytes(*ple_host, ple_ssd) : 0, T.host_bytes(d) + q4_embed_bytes(d), 0,
                      q4_mem_available());
  // The PLE table, once, through device 0's context; its rows are read from the disk while the layers load.
  m.ple_device = 0;
  if (ple_host && host_share) {
    share_ple(m, *host_share, *devices[m.ple_device]);
  } else if (ple_host) {
    m.ple = q4_ple_alloc(*devices[m.ple_device], d, *ple_host, ple_ssd);
    if (ple_ssd) m.ple_reader = open_reader(*ple_host);
  }
  if (!host_share) read_embed_ahead(set, d);
  std::future<void> ple_fill = std::async(std::launch::async, [&] {
    if (ple_host && !host_share) q4_ple_fill(m.ple, *ple_host);
  });
  m.tier = T;

  const std::vector<float> rope = q4_rope_table(d, max_len);
  const std::vector<uint16_t> sig = q4_hc_sig_table();
  Q4HostLayer hosts[2];
  double repack_s = 0, upload_s = 0, host_s = 0;   // the layer loop's parts (where a load's time goes)
  LayerReadAhead ahead(set, d.prefix, d.layers);
  // --weights-cache: each layer whole as the piece `layer-<l>` (one card places whole layers); a hit reads it in
  // place of the repack.
  const WeightsCache cache(weights_cache, d.name + "-whole", o.snap, cache_layout(d, "whole layers,"),
                           "repack v" + std::to_string(kRepackVersion));
  if (cache.hit()) ck.cached_layers(d.layers);
  double cache_s = 0;
  m.parts.resize(placement.devices);
  for (uint32_t dev = 0; dev < placement.devices; ++dev) {
    l0::Context& ctx = *devices[dev];
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    Uploader up(ctx);   // the layers through pinned buffers on its own thread
    Q4DevicePart& P = m.parts[dev];
    P.device = dev;
    P.first = 0;
    P.end = d.layers;
    if (dev == 0 && host_share) {
      P.embed = host_share->parts[0].embed;
      ck.embed();   // read as consumed: the first load's table is the one in use
    } else if (dev == 0) {   // the table in host RAM, device 0's part owning it
      P.embed = std::make_shared<l0::Mem>(ctx, l0::MemKind::Host, q4_embed_bytes(d));
      std::memcpy(P.embed->ptr(), ck.embed(), q4_embed_bytes(d));
    }
    P.hc_sig = upload_u(ctx, imm, sig.data(), sig.size() * 2);
    if (q4_device_has_qsa(d, placement, dev, mtp)) {
      P.rope = upload_u(ctx, imm, rope.data(), rope.size() * 4);
      P.rope_bytes = rope.size() * 4;
      if (P.rope_bytes != d.rope_table_bytes(max_len))
        throw std::logic_error("load_qwen4exp: the RoPE table is not Qwen4ExpDesc::rope_table_bytes");
    }
    std::vector<uint64_t> rows(size_t(P.end - P.first) * 2 * d.experts);
    std::future<void> uploading;   // layer l's uploads on a thread while layer l + 1 is repacked into the other host layer
    for (uint32_t l = P.first; l < P.end; ++l) {
      const std::string piece = std::format("layer-{:02d}", l);
      const auto r0 = std::chrono::steady_clock::now();
      if (cache.hit()) {
        read_layer(cache, piece, hosts[l % 2]);
        cache_s += since(r0);
      } else {
        ahead.before(l);
        ck.repack_layer(l, hosts[l % 2]);
        repack_s += since(r0);
        if (cache.on()) {
          const auto w0 = std::chrono::steady_clock::now();
          write_layer(cache, piece, hosts[l % 2]);
          cache_s += since(w0);
        }
      }
      if (uploading.valid()) uploading.get();
      uploading = std::async(std::launch::async, [&, l] {
        const Q4HostLayer& host = hosts[l % 2];
        const auto u0 = std::chrono::steady_clock::now();
        uint64_t* row = rows.empty() ? nullptr : rows.data() + size_t(l - P.first) * 2 * d.experts;
        if (T.n_vram(l) == d.experts && !row)
          P.layers.push_back(upload_layer(up, host, P.bytes));
        else
          P.layers.push_back(upload_layer(up, host, P.bytes, T.vram.data() + size_t(l) * d.experts, d.experts,
                                          &m.mirror_bytes, &host_s, row,
                                          host_share ? &host_share->parts[dev].layers[l - P.first] : nullptr));
        upload_s += since(u0);
        if (!row) return;
        // The load check's samples of this layer's 1024 blocks, from the checkpoint's bytes (Q4DevicePart::check_*).
        const auto s0 = std::chrono::steady_clock::now();
        const uint32_t base = uint32_t(row - rows.data());
        for (uint32_t i = 0; i < 2 * d.experts; ++i) {
          const bool up = i < d.experts;
          const size_t B = (up ? host.gate_up.size() : host.down.size()) * 4 / d.experts;
          const uint32_t e = up ? i : i - d.experts;
          const uint8_t* src =
              reinterpret_cast<const uint8_t*>(up ? host.gate_up.data() : host.down.data()) + size_t(e) * B;
          const auto take = [&](size_t o) {
            uint64_t w = 0;
            std::memcpy(&w, src + o, 8);
            P.check_idx.push_back(base + i);
            P.check_off.push_back(uint32_t(o));
            P.check_words.push_back(w);
          };
          for (size_t o = 0; o + 8 < B; o += size_t(1) << 20) take(o);
          take(B - 8);
        }
        m.expert_check_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
      });
    }
    if (uploading.valid()) uploading.get();
    {   // the copies still queued
      const auto f0 = std::chrono::steady_clock::now();
      up.finish();
      upload_s += since(f0);
    }
    if (!rows.empty()) {
      // The table, then read back: the rows the kernels will read are the rows the map says.
      P.expert_table = upload_u(ctx, imm, rows.data(), rows.size() * 8);
      std::vector<uint64_t> back(rows.size());
      imm.copy(back.data(), P.expert_table->ptr(), back.size() * 8);   // an immediate list: complete on return
      if (back != rows)
        throw std::runtime_error("load_qwen4exp: device " + std::to_string(dev) + "'s expert table reads back different "
                                 "addresses than were written");
      for (uint32_t l = P.first; l < P.end; ++l)
        P.layers[l - P.first].expert_row = P.expert_table->as<uint8_t>() + size_t(l - P.first) * 2 * d.experts * 8;
    }
    if (dev + 1 == placement.devices) {
      const std::vector<uint8_t> fm = ck.final_mixer();
      P.final_mixer = upload_u(ctx, imm, fm.data(), fm.size());
      P.bytes += fm.size();
      // lm_head: int8 rows + fp32 scales for gemv_i8w, or bf16 tiles for gemv_bf16.
      P.lm_head = upload_lm_head(ctx, imm, ck.lm_head(), d.hidden, d.vocab, int8, m.lm_head_quant_seconds, P.bytes);
      if (mtp) {
        ck.repack_mtp(hosts[0]);
        P.mtp = std::make_unique<Q4Layer>(upload_layer(up, hosts[0], P.bytes));
        up.finish();
        const std::vector<uint8_t> fc = ck.mtp_fc(), mm = ck.mtp_mixer();
        P.mtp_fc = upload_u(ctx, imm, fc.data(), fc.size());
        P.mtp_mixer = upload_u(ctx, imm, mm.data(), mm.size());
        P.bytes += fc.size() + mm.size();
      }
    }
    size_t host_experts = 0;
    for (uint32_t l = P.first; l < P.end; ++l)
      host_experts += size_t(d.experts - T.n_vram(l)) * q4_expert_bytes(d, l);
    const size_t want = q4_device_weight_bytes(d, placement, dev, int8, mtp) - host_experts;
    if (P.bytes != want)
      throw std::logic_error("load_qwen4exp: device " + std::to_string(dev) + " allocated " + std::to_string(P.bytes) +
                             " B of weights, loader::q4_device_weight_bytes less the experts in host memory says " +
                             std::to_string(want));
  }

  if (cache.on() && !cache.hit()) cache.finish();
  const auto pw0 = std::chrono::steady_clock::now();
  ple_fill.get();
  const double ple_wait_s = since(pw0);

  std::string names;
  m.unconsumed = ck.unconsumed(&names);
  if (m.unconsumed != 0)
    throw std::runtime_error("load_qwen4exp: " + std::to_string(m.unconsumed) + " checkpoint tensors were not loaded: " +
                             names);
  for (uint32_t l = 0; l < d.layers; ++l) m.read_per_token += q4_layer_read_per_token(d, l);
  m.read_per_token += q4_final_mixer_bytes(d) + q4_lm_head_bytes(d, int8);
  m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const double gb = 1e9;
  std::print("load_qwen4exp: {}\n  model       {} ({}): {:d} of {:d} layers ({:d} QSA), dense {}, shared {}, "
             "hyper-connections int8, {}, {:d} subnormal f16 scales; {:d} tensors, every name "
             "accounted for, 0 unconsumed\n",
             o.snap.c_str(), d.name.c_str(), d.architecture.c_str(), d.layers, full.layers, d.qsa_before(d.layers),
             form_name(d, d.forms.dense), form_name(d, d.forms.shared), routed_form(d),
             scan.subnormal_scales, set.tensors().size());
  std::print("  skipped     by design: {:d} visual tensors, {:d} bf16 PLE shards (the int8 file replaces them){}\n", visual,
             shards, mtp ? "" : (", " + std::to_string(mtp_skipped) + " mtp.* (the head not loaded)").c_str());
  if (m.skipped)
    std::print("  note        development mode (--layers {:d}): layers {:d}..{:d} not loaded ({:d} tensors consumed by "
               "design); the final mixer reads layer {:d}'s streams\n",
               d.layers, d.layers, full.layers - 1, m.skipped, d.layers - 1);
  for (const Q4DevicePart& P : m.parts)
    std::print("  device {:d}    layers [{:d}, {:d}): weights {:13d} B {:7.3f} GB{}{}{}, RoPE {:d} B (max_len {:d})\n", P.device, P.first,
               P.end, P.bytes, P.bytes / gb, P.embed ? " (the embedding in host RAM)" : "",
               P.lm_head ? (int8 ? " + int8 head" : " + bf16 head") : "", P.mtp ? (d.forms.int8() ? " + MTP head (int8 g64 experts)" : " + MTP head (RTN int4 g64 experts)") : "",
               P.rope_bytes, max_len);
  if (d.has_ple())
    std::print("  host n-gram {:d} + {:d} host-USM ranges via device {:d}: {:13d} B {:7.3f} GB ({} scales), pinned in {:.1f} s ({}); "
               "{:d} page words recorded; MemAvailable {:.1f} GB before, {:.1f} GB after\n",
               d.ple_heads, d.ple_heads, m.ple_device, m.ple.bytes, m.ple.bytes / gb, q4_ple_scale_name(m.ple.scale),
               m.ple.seconds, ple_stages(m.ple), m.ple.page_words.size(), m.ple.mem_before / gb, m.ple.mem_after / gb);
  else
    std::print("  host n-gram none (the model has no per-layer embedding layer)\n");
  if (d.dense()) {
    std::print("  mlp         dense: gate||up {:d} x {:d}, down {:d} x {:d}, int4 g64 (no router or experts)\n", d.hidden,
               2 * d.dense_inter, d.dense_inter, d.hidden);
  } else {
    uint32_t nv = 0;
    size_t samples = 0;
    for (uint32_t l = 0; l < d.layers; ++l) nv += T.n_vram(l);
    for (const Q4DevicePart& P : m.parts) samples += P.check_words.size();
    std::print("  experts     {:d} of {:d} routed experts in VRAM (f {:.3f}; {}), {:d} B {:.3f} GB in pinned host memory "
               "(one range a layer); the kernels read them through {}\n",
               nv, d.layers * d.experts, double(nv) / (d.layers * d.experts), T.source.c_str(), m.mirror_bytes,
               m.mirror_bytes / gb,
               std::format("each layer's table of block addresses (read back equal; {:d} block words "
                           "sampled for the device's check)", samples).c_str());
  }
  std::print("  read/token  {:13d} B {:7.3f} GB   (top-{:d} + shared experts, HC, mixers, routers, head; derived)\n"
             "{}"
             "  load        {:.1f} s: the headers and the quantisation checks {:.1f} s, the layers repacked in {:.1f} s, "
             "uploaded (and mirrored to host memory) in {:.1f} s\n",
             m.read_per_token, m.read_per_token / gb, d.top_k, (cache.hit() ? "" : ahead.line()) + cache_line(cache, cache_s), m.seconds, checks_s, repack_s, upload_s);
  std::print("  stages      the files opened {:.1f} s; of the uploads, host experts copied {:.1f} s; beside the layers "
             "the n-gram table {:.1f} s (ranges allocated {:.1f} s, rows read {:.1f} s = {:.2f} GB/s, page tags {:.1f} s, rows "
             "compared {:.1f} s), waited for after them {:.1f} s\n",
             open_s, host_s, m.ple.seconds, m.ple.alloc_seconds, m.ple.copy_seconds,
             m.ple.copy_seconds > 0 ? m.ple.bytes / gb / m.ple.copy_seconds : 0.0,
             m.ple.tag_seconds,
             m.ple.seconds - m.ple.alloc_seconds - m.ple.tag_seconds - m.ple.copy_seconds, ple_wait_s);
  print_load_hash(devices, m);
  return m;
}

}  // namespace loader
