// muse_vision_plan_test - Muse Glimmer 1.5's vision tower's sizes and description, host only (no card, no checkpoint):
//
//   1. muse_vision_desc reads config.json's vision_config, out_hidden_size, projector_hidden_size and text_config as
//      Muse Glimmer 1.5 ships them and refuses, naming the field, each value the Muse vision kernels are not built for
//   2. weight_bytes is the exact sum of the 50-layer quantized ViT (int4_affine + int8_symmetric gs=32) plus bf16 patch
//      embed, 32x32 position table, 2-layer vision_adapter and vision_projection, each piece 256-byte aligned
//   3. scratch_bytes is the residual stream, norm output, head-major q/k/v, reusable dequant slab, chunked GEMM buffers
//      and host-prepared window/position index tables across representative patch counts
//   4. cli::MuseVisionSide::planned_bytes, max_tokens and check_width agree with weight_bytes + scratch_bytes and
//      refuse a pixel cap below one 28 x 28 token
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "check.h"
#include "cli/muse_vision_side.h"
#include "runtime/vision/muse_tower.h"

namespace {
namespace rv = runtime::vision;

// the release's layout: every fourth block and the last attend over the whole picture
bool full_attention(uint32_t i) { return i % 4 == 3 || i == 49; }

std::string layer_types_json() {
  std::string out = "[";
  for (uint32_t i = 0; i < 50; ++i) {
    if (i) out += ", ";
    out += full_attention(i) ? "\"full_attention\"" : "\"window_attention\"";
  }
  out += "]";
  return out;
}

std::string write_config(const std::string& vision_config, const std::string& top_extra = "") {
  const auto dir = std::filesystem::temp_directory_path() / ("muse_vision_plan_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << "{\"model_type\": \"muse_glimmer\", \"out_hidden_size\": 6144,"
                                     << " \"projector_hidden_size\": 4096,"
                                     << " \"text_config\": {\"hidden_size\": 6656, \"rms_norm_eps\": 1e-05},"
                                     << top_extra << " \"vision_config\": " << vision_config << "}";
  return dir.string() + "/";
}

std::string refusal(const std::string& vision_config, const std::string& top_extra = "") {
  try {
    (void)rv::muse_vision_desc(write_config(vision_config, top_extra));
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

size_t up256(size_t v) { return (v + 255) / 256 * 256; }
size_t pad256(size_t v) { return up256(v); }
size_t pad32(size_t v) { return (v + 31) / 32 * 32; }
}  // namespace

int main() {
  const std::string shipped =
      "{\"model_type\": \"muse_glimmer_vision\", \"num_hidden_layers\": 50, \"hidden_size\": 1536,"
      " \"num_attention_heads\": 16, \"intermediate_size\": 8960, \"patch_size\": 14, \"patch_temporal\": 2,"
      " \"merge_size\": 2, \"pos_emb_height\": 32, \"pos_emb_width\": 32, \"layer_norm_eps\": 1e-05,"
      " \"hidden_act\": \"gelu\", \"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"},"
      " \"layer_types\": " +
      layer_types_json() + "}";

  rv::MuseDesc built;
  built.full_attn.assign(50, false);
  for (uint32_t i = 0; i < 50; ++i) built.full_attn[i] = full_attention(i);
  CHECK(rv::muse_vision_desc(write_config(shipped)) == built);
  CHECK(built.patch_dim() == 1176 && built.tile() == 28);

  auto with = [&](const std::string& key, const std::string& value) {
    std::string s = shipped;
    const size_t at = s.find("\"" + key + "\":");
    CHECK(at != std::string::npos);
    const size_t from = s.find(':', at) + 1, to = s.find_first_of(",}", from);
    return s.replace(from, to - from, " " + value);
  };
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"num_hidden_layers", "24"},
                                   {"hidden_size", "1024"}, {"num_attention_heads", "8"},
                                   {"intermediate_size", "4096"}, {"patch_size", "16"}, {"patch_temporal", "1"},
                                   {"merge_size", "3"}, {"pos_emb_height", "16"}, {"pos_emb_width", "16"},
                                   {"model_type", "\"qwen\""}, {"layer_norm_eps", "1e-06"},
                                   {"hidden_act", "\"gelu_pytorch_tanh\""}, {"rope_type", "\"yarn\""}}) {
    const std::string what = refusal(with(key, value));
    std::printf("  %-20s -> %s\n", key, what.c_str());
    CHECK(what.find(key) != std::string::npos);
  }
  CHECK(refusal(shipped, " \"projector_hidden_act\": \"silu\",").find("projector_hidden_act") != std::string::npos);
  CHECK(refusal("{\"model_type\": \"muse_glimmer_vision\", \"layer_types\": [\"full_attention\"]}")
            .find("layer_types") != std::string::npos);
  {
    std::string bad_lt = "[";
    for (uint32_t i = 0; i < 50; ++i) bad_lt += (i ? ", " : "") + std::string("\"linear_attention\"");
    bad_lt += "]";
    CHECK(refusal("{\"model_type\": \"muse_glimmer_vision\", \"layer_types\": " + bad_lt + "}")
              .find("layer_type") != std::string::npos);
  }
  {  // no vision_config at all
    const auto dir = std::filesystem::temp_directory_path() / ("muse_vision_plan_none_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "config.json") << "{\"model_type\": \"muse_glimmer\"}";
    std::string what;
    try {
      (void)rv::muse_vision_desc(dir.string());
    } catch (const std::exception& e) {
      what = e.what();
    }
    CHECK(what.find("no vision_config") != std::string::npos);
    CHECK(!rv::has_muse_vision(dir.string()));
    std::filesystem::remove_all(dir);
  }

  // Exact weight_bytes formula.
  const rv::MuseDesc& d = built;
  const size_t H = 1536, qkv = 3 * H, mlp = 8960, mw = 6144, proj = 4096, out = 6656, pdk = pad32(1176);
  size_t w = 0;
  auto take = [&](size_t bytes) { w += up256(bytes); };
  auto take_q4 = [&](size_t N, size_t K) {
    take(N * (K / 2));
    take(N * (K / 32) * 2);
    take(N * (K / 32) * 2);
  };
  auto take_i8 = [&](size_t N, size_t K) {
    take(N * K);
    take(N * (K / 32) * 2);
  };
  take(pdk * H * 2);                       // patch embed
  take(32 * 32 * H * 2);                   // 32x32 position table
  take(24 * 4);                            // inv_freq (head_dim / 4)
  take(std::max({H, proj, out}) * 2);      // zero bias
  take(H * 2), take(H * 2);                // ln_pre
  take(H * 2), take(H * 2);                // ln_post
  for (uint32_t l = 0; l < 50; ++l) {
    take(H * 2), take(H * 2);              // ln1
    take(H * 2), take(H * 2);              // ln2
    take_q4(H, H);                         // q
    take_q4(H, H);                         // k
    take_i8(H, H);                         // v
    take(qkv * 2);                         // qkv bias
    take_q4(H, H);                         // proj
    take(H * 2);                           // proj bias
    take_q4(mlp, H);                       // fc1
    take(mlp * 2);                         // fc1 bias
    take_i8(H, mlp);                       // fc2
    take(H * 2);                           // fc2 bias
  }
  take(mw * proj * 2);                     // vision_adapter.fc1
  take(proj * proj * 2);                   // vision_adapter.fc2
  take(proj * out * 2);                    // vision_projection
  CHECK_EQ(rv::weight_bytes(d), w);
  std::printf("weight_bytes %zu (%.1f MiB)\n", rv::weight_bytes(d), double(w) / (1 << 20));

  // Exact scratch_bytes formula across representative patch counts.
  for (uint32_t n : {4u, 10368u, 16384u, 65536u}) {
    const size_t rows = pad256(n), chunk = rows < 2048 ? rows : 2048;
    const size_t merged = pad256(n / 4);
    size_t s = 0;
    auto add = [&](size_t bytes) { s += up256(bytes); };
    add(std::max(rows * H, merged * mw) * 2);                // x
    add(rows * H * 2);                                       // xn
    add(size_t(3) * 16 * rows * 96 * 2);                     // qkv
    add(std::max(H * mlp, H * qkv) * 2);                     // wslab
    add(chunk * std::max({qkv, mlp, proj, out}) * 4);        // c
    add(chunk * std::max(mlp, proj) * 2);                    // act
    add(chunk * out * 2);                                    // out
    add(chunk * pdk * 2);                                    // pin
    add(size_t(n) * 4 * 4);                                  // interp_idx
    add(size_t(n) * 4 * 4);                                  // interp_wt
    add(size_t(n) * 4);                                      // win_idx
    add(size_t(n) * 4);                                      // rev_idx
    add(size_t(n) * 2 * 4);                                  // pos_wh
    CHECK_EQ(rv::scratch_bytes(d, n), s);
    std::printf("scratch_bytes(%u) %zu (%.1f MiB)\n", n, rv::scratch_bytes(d, n), double(s) / (1 << 20));
  }

  // MuseVisionSide::planned_bytes / max_tokens / check_width / refusal below one 28x28 token.
  {
    const std::string dir = write_config(shipped);
    std::ofstream(dir + "processor_config.json")
        << R"({"image_processor": {"image_processor_type": "MuseGlimmerImageProcessor",)"
        << R"( "do_resize": true, "do_rescale": true, "do_normalize": true,)"
        << R"( "patch_size": 14, "merge_size": 2, "temporal_patch_size": 2, "max_image_tokens": 4096,)"
        << R"( "rescale_factor": 0.00392156862745098, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}})";
    using Side = cli::MuseVisionSide;
    const auto cfg = Side::config(dir);
    CHECK_EQ(cfg.tile(), 28u);
    CHECK_EQ(Side::max_tokens(cfg, 4194304), 4096u);  // capped by max_image_tokens = 4096
    CHECK_EQ(Side::max_tokens(cfg, 784), 1u);
    CHECK_EQ(Side::planned_bytes(dir, 4194304), rv::weight_bytes(d) + rv::scratch_bytes(d, 4 * 4096));
    CHECK_EQ(Side::planned_bytes(dir, 784), rv::weight_bytes(d) + rv::scratch_bytes(d, 4));
    Side::check_width("--vision on", dir, 6656);
    std::string what;
    try {
      (void)Side::planned_bytes(dir, 783);
    } catch (const std::exception& e) {
      what = e.what();
    }
    CHECK(what.find("--vision-max-pixels 783 is below one image token's 28 x 28 pixels") != std::string::npos);
    std::printf("planned_bytes: 4,194,304 pixels %zu B (%.1f MiB)\n", Side::planned_bytes(dir, 4194304),
                double(Side::planned_bytes(dir, 4194304)) / (1 << 20));
  }

  std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                              ("muse_vision_plan_" + std::to_string(::getpid())));
  std::printf("PASS\n");
  return 0;
}
