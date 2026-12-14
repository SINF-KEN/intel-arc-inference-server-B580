#include "loader/qwen3_loader.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <print>
#include <sstream>
#include <stdexcept>

#include "common/copy_chunks.h"
#include "common/json.h"
#include "common/repack.h"
#include "l0/cmdlist.h"
#include "loader/qwen3_repack.h"
#include "loader/quant.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "loader/trained_context.h"

namespace loader {
namespace {

void check_len(const model::Qwen3Desc& d, uint32_t max_len, uint32_t trained) {
  if (max_len == 0) throw std::runtime_error(d.name + ": max_len 0 is not valid");
  const uint32_t cap = trained ? trained : d.trained_max_len;
  if (max_len > cap)
    throw std::runtime_error(d.name + ": max_len " + std::to_string(max_len) + " exceeds trained context " +
                             std::to_string(cap));
}

model::Qwen3Desc desc_of(const common::json::Value& cfg, model::WeightKind lm_kind, uint32_t layers_limit) {
  model::Qwen3Desc d = model::qwen3_desc(cfg, lm_kind);
  if (layers_limit != 0) {
    if (layers_limit > d.layers)
      throw std::runtime_error("--layers " + std::to_string(layers_limit) + ": checkpoint has " +
                               std::to_string(d.layers) + " layers");
    d.layers = layers_limit;
  }
  return d;
}

std::unique_ptr<DeviceWeight> upload_int4(l0::Context& ctx, l0::CmdList& imm, const std::vector<uint32_t>& tiles,
                                          model::GemvShape sh, size_t& bytes) {
  bytes += tiles.size() * 4;
  return std::make_unique<DeviceWeight>(
      DeviceWeight{upload(ctx, imm, tiles.data(), tiles.size() * 4), nullptr, sh, model::WeightKind::Int4});
}

}  // namespace

bool is_qwen3_checkpoint(const std::string& snapshot_dir) {
  return model::is_qwen3_model_type(model_type_of(read_json(snapshot_dir + "config.json")));
}

model::Qwen3Desc qwen3_checkpoint_desc(const std::string& snapshot_or_repo, uint32_t layers_limit) {
  const std::string snap = resolve_snapshot(snapshot_or_repo);
  const common::json::Value cfg = read_json(snap + "config.json");
  model::WeightKind lm_kind = model::WeightKind::Bf16;
  if (std::ifstream ix(snap + "model.safetensors.index.json"); ix) {
    std::stringstream s;
    s << ix.rdbuf();
    const common::json::Value idx = common::json::parse(s.str());
    if (const common::json::Value* wm = idx.find("weight_map"); wm && wm->is_object()) {
      if (wm->find("lm_head.qweight")) lm_kind = model::WeightKind::Int4;
    }
  }
  return desc_of(cfg, lm_kind, layers_limit);
}

Qwen3LoadedModel load_qwen3(l0::Context& ctx, const std::string& snapshot_or_repo, uint32_t max_len,
                            LmHeadForm lm_form, uint32_t layers_limit) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string snap = resolve_snapshot(snapshot_or_repo);
  const common::json::Value cfg = read_json(snap + "config.json");
  const std::string mt = model_type_of(cfg);
  if (!model::is_qwen3_model_type(mt))
    throw std::runtime_error("load_qwen3: " + snap + " is model_type '" + mt + "', not qwen3");
  const QuantConfig qc = QuantConfig::parse(cfg);
  const uint32_t trained = trained_context(cfg);

  SafetensorsSet set(snap);
  const model::WeightKind ck_lm_kind = qwen3_lm_head_kind(set);
  model::Qwen3Desc full = model::qwen3_desc(cfg, ck_lm_kind);
  check_len(full, max_len, trained);
  const QuantScan scan = assert_quant_invariants(set);
  if (!qc.desc_act_declared && scan.g_idx_tensors != 0)
    throw std::runtime_error("load_qwen3: config.json declares no desc_act but checkpoint ships " +
                             std::to_string(scan.g_idx_tensors) + " g_idx tensors");
  check_quant_scan(qc, scan);
  if (scan.ct_linears != 0)
    throw std::runtime_error("load_qwen3: compressed-tensors linears are not supported; use auto_round:auto_gptq");

  Qwen3Checkpoint ck(full, set);
  ck.check_names();

  const model::Qwen3Desc d = desc_of(cfg, ck_lm_kind, layers_limit);
  const bool want_int8 = lm_form == LmHeadForm::Int8;
  if (want_int8 && ck_lm_kind == model::WeightKind::Int4)
    throw std::runtime_error("load_qwen3: --lm-head int8 requires a bf16 lm_head in the checkpoint (this one is int4)");
  const model::WeightKind active_lm_kind = want_int8 ? model::WeightKind::Int8 : ck_lm_kind;

  Qwen3LoadedModel m;
  m.desc = d;
  m.max_len = max_len;
  m.trained_max_len = trained ? trained : d.trained_max_len;
  m.lm_head_kind = active_lm_kind;
  m.checkpoint_layers = full.layers;
  m.subnormal_scales = scan.subnormal_scales;
  size_t skipped = 0;
  if (d.layers < full.layers) skipped = ck.skip_layers_from(d.layers);

  l0::CmdList imm = l0::CmdList::immediate(ctx);
  // Give each completed part of the 1.24 GB embedding back to the file before
  // faulting in the next. The immediate list completes the upload synchronously.
  const auto* embed = reinterpret_cast<const uint8_t*>(ck.embed());
  const TensorInfo& t = set.tensors().at("model.embed_tokens.weight");
  m.embed = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, qwen3_embed_bytes(d));
  common::for_each_copy_chunk(m.embed->size(), common::kMaxCopyChunk, [&](size_t off, size_t n) {
    imm.copy(m.embed->as<uint8_t>() + off, embed + off, n);
    const uint64_t begin = set.file_offset(t) + off;
    set.release_mapped({{t.file, begin, begin + n}});
  });
  m.weight_bytes += m.embed->size();

  const std::vector<float> rope = qwen3_rope_table(d, max_len);
  m.rope = upload_u(ctx, imm, rope.data(), rope.size() * 4);
  m.rope_bytes = rope.size() * 4;

  LayerReadAhead read(set, "model.", d.layers);
  Qwen3HostLayer host;
  m.layers.reserve(d.layers);
  for (uint32_t l = 0; l < d.layers; ++l) {
    read.before(l);
    ck.repack_layer(l, host);
    Qwen3Layer L;
    L.qkv = upload_int4(ctx, imm, host.qkv_tiles, d.linear(model::Qwen3LinearId::Qkv).shape, m.weight_bytes);
    L.oproj = upload_int4(ctx, imm, host.oproj_tiles, d.linear(model::Qwen3LinearId::OProj).shape, m.weight_bytes);
    L.gate_up =
        upload_int4(ctx, imm, host.gate_up_tiles, d.linear(model::Qwen3LinearId::GateUp).shape, m.weight_bytes);
    L.down = upload_int4(ctx, imm, host.down_tiles, d.linear(model::Qwen3LinearId::Down).shape, m.weight_bytes);
    L.norms = upload_u(ctx, imm, host.norms.data(), host.norms.size() * 4);
    m.weight_bytes += host.norms.size() * 4;
    m.layers.push_back(std::move(L));
  }

  host = {};
  const std::vector<float> fn = ck.final_norm();
  m.final_norm = upload_u(ctx, imm, fn.data(), fn.size() * 4);
  m.weight_bytes += fn.size() * 4;

  if (ck_lm_kind == model::WeightKind::Int4) {
    // Layout 1 stores consecutive groups of 16 columns contiguously. Stage only 8.5 MiB at a time.
    const LinearSrc head = ck.lm_head_int4();
    constexpr uint32_t width = 4096;
    std::vector<uint32_t> tiles(qwen3_int4_bytes(head.K, width) / 4);
    l0::Mem mem(ctx, l0::MemKind::Device, qwen3_int4_bytes(head.K, head.N));
    for (uint32_t n = 0; n < head.N; n += width) {
      const uint32_t count = std::min(width, head.N - n);
      common::repack_int4_layout1(head.qweight + n, head.scales + n, head.K, head.N, tiles.data(), count);
      imm.copy(mem.as<uint8_t>() + qwen3_int4_bytes(head.K, n), tiles.data(), qwen3_int4_bytes(head.K, count));
    }
    m.weight_bytes += mem.size();
    m.lm_head = std::make_unique<DeviceWeight>(
        DeviceWeight{std::move(mem), nullptr, d.lm_head(ck_lm_kind).shape, ck_lm_kind});
  } else {
    m.lm_head = upload_lm_head(ctx, imm, ck.lm_head_bf16(), d.hidden, d.vocab, want_int8, m.lm_head_quant_seconds,
                               m.weight_bytes);
  }

  const size_t want_bytes = qwen3_weight_bytes(d, active_lm_kind);
  if (m.weight_bytes != want_bytes)
    throw std::logic_error("load_qwen3: allocated " + std::to_string(m.weight_bytes) +
                           " B of weights, qwen3_weight_bytes says " + std::to_string(want_bytes));

  std::string names;
  m.unconsumed = ck.unconsumed(&names);
  if (m.unconsumed != 0)
    throw std::runtime_error("load_qwen3: " + std::to_string(m.unconsumed) +
                             " checkpoint tensors were not loaded: " + names);

  m.read_per_token = qwen3_read_per_token(d, active_lm_kind);
  m.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const char* head_label = active_lm_kind == model::WeightKind::Int4 ? "int4"
                         : active_lm_kind == model::WeightKind::Int8 ? "int8"
                                                                     : "bf16";
  const double gb = 1e9;
  std::print("load_qwen3: {}\n  model       {} ({}): {:d} of {:d} layers, int4 g{:d} sym, {} head, "
             "{:d} subnormal f16 scales; {:d} tensors, 0 unconsumed\n",
             snap.c_str(), d.name.c_str(), d.architecture.c_str(), d.layers, full.layers, qc.group_size, head_label,
             scan.subnormal_scales, set.tensors().size());
  if (skipped)
    std::print("  note        development mode (--layers {:d}): layers {:d}..{:d} not loaded ({:d} tensors skipped)\n",
               d.layers, d.layers, full.layers - 1, skipped);
  std::print("  weights     {:13d} B {:7.3f} GB, RoPE {:d} B (max_len {:d})\n"
             "  read/token  {:13d} B {:7.3f} GB\n"
             "  load        {:.1f} s\n",
             m.weight_bytes, m.weight_bytes / gb, m.rope_bytes, max_len, m.read_per_token, m.read_per_token / gb,
             m.seconds);
  return m;
}

}  // namespace loader
