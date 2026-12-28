// lfm3_plan_test - d1-Omni-2B's one pass on the host (no device): the descriptor of its config.json and its refusals,
// the weights' host layouts against the checkpoint's [N][K], a sequence's question spans and its media runs (refused
// where they break d1's placeholder rule), the device bytes of a pass, bf16 and W8A8, at one row, the 4096 of the
// bench and the largest (65536 rows) with d1-Omni-2B's audio encoder at a clip of one row and at the 600 s cap (7,500
// rows) inside one 32 GB card, and each model's W8A8 export: its repo, and an export's recorded source checkpoint held
// to the model run.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include "check.h"
#include "cli/d1.h"
#include "common/json.h"
#include "loader/lfm3_loader.h"
#include "loader/snapshot.h"
#include "model/lfm3.h"
#include "runtime/lfm3/audio_encoder.h"
#include "runtime/lfm3/lfm3_pass.h"

namespace {

const char* kConfig = R"({"model_type": "lfm3_omni", "text_config": {"bos_token_id": 124894, "conv_L_cache": 7,
 "conv_bias": false, "head_dim": 128, "hidden_size": 2048, "intermediate_size": 7680, "layer_types": ["conv", "conv",
 "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
 "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
 "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"], "model_type": "lfm3",
 "norm_eps": 1e-05, "num_attention_heads": 16, "num_hidden_layers": 24, "num_key_value_heads": 4,
 "pad_token_id": 124893, "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0,
 "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}}, "sliding_window": 256,
 "tie_word_embeddings": true, "use_sandwich_norm": true, "vocab_size": 128000}})";

// A W8A8 export with no tensors, its `b70` header naming `repo` at `revision` and d's layer types.
std::string w8a8_file(const std::filesystem::path& dir, const model::Lfm3Desc& d, const std::string& repo,
                      const std::string& revision) {
  std::string types;
  for (model::Lfm3Layer k : d.kinds)
    types += std::string(types.empty() ? "\"" : ", \"") +
             (k == model::Lfm3Layer::Conv   ? "conv"
              : k == model::Lfm3Layer::Full ? "full_attention"
                                            : "sliding_attention") +
             "\"";
  const std::string b70 = R"({"format": "b70-d1-w8a8", "version": 1, "model": {"repo": ")" + repo +
                          R"(", "revision": ")" + revision + R"(", "layer_types": [)" + types + "]}}";
  std::string quoted;   // b70 as a JSON string
  for (char c : b70) quoted += c == '"' ? std::string("\\\"") : std::string(1, c);
  const std::string header = R"({"__metadata__": {"b70": ")" + quoted + "\"}}";
  const std::string path = (dir / (repo.substr(repo.find('/') + 1) + ".safetensors")).string();
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = header.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f << header;
  return path;
}

bool loads(const std::string& path, const model::Lfm3Desc& d, std::string* why = nullptr) {
  try {
    loader::Lfm3W8a8 q(path, d);
  } catch (const std::runtime_error& e) {
    if (why) *why = e.what();
    return false;
  }
  return true;
}

bool refuses(std::string text, const std::string& from, const std::string& to, const std::string& names) {
  text.replace(text.find(from), from.size(), to);
  try {
    (void)model::lfm3_desc(common::json::parse(text));
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(names) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  const model::Lfm3Desc d = model::lfm3_desc(common::json::parse(kConfig));
  CHECK_EQ(d.layers, 24u);
  CHECK_EQ(d.count(model::Lfm3Layer::Conv), 13u);
  CHECK_EQ(d.count(model::Lfm3Layer::Full), 6u);
  CHECK_EQ(d.count(model::Lfm3Layer::Sliding), 5u);
  CHECK(d.kinds[2] == model::Lfm3Layer::Full && d.kinds[4] == model::Lfm3Layer::Sliding);
  CHECK_EQ(d.qkvg_n(), 3088u);
  CHECK(refuses(kConfig, "\"hidden_size\": 2048", "\"hidden_size\": 2560", "hidden_size"));
  CHECK(refuses(kConfig, "\"sliding_window\": 256", "\"sliding_window\": 512", "sliding_window"));
  CHECK(refuses(kConfig, "\"partial_rotary_factor\": 0.5", "\"partial_rotary_factor\": 0.25", "partial_rotary_factor"));
  CHECK(refuses(kConfig, "\"use_sandwich_norm\": true", "\"use_sandwich_norm\": false", "use_sandwich_norm"));
  CHECK(refuses(kConfig, "\"conv\", \"conv\",", "\"conv\", \"mamba\",", "layer_types"));
  CHECK(d.name == "d1-Omni-2B");
  // d1-2B: the same text model under `lfm3_vl` (vision in place of audio), named for the W8A8 refusal
  std::string vl = kConfig;
  vl.replace(vl.find("lfm3_omni"), 9, "lfm3_vl");
  const model::Lfm3Desc v = model::lfm3_desc(common::json::parse(vl));
  CHECK(v.name == "d1-2B" && v.layers == 24 && v.kinds == d.kinds && v.qkvg_n() == d.qkvg_n());
  CHECK(model::is_lfm3_model_type("lfm3_vl") && !model::is_lfm3_model_type("lfm2_vl"));
  CHECK(refuses(vl, "\"text_config\"", "\"text\"", "text_config"));
  std::printf("1. the descriptor of d1-Omni-2B's config.json: 13 conv, 6 full, 5 sliding layers; 5 refusals name "
              "their key; d1-2B's (lfm3_vl) the same layers\n");

  // the RoPE tables: zero-tail partial on the full layers (pairs 32..63 cos 1, sin 0), the whole head on the sliding
  const std::vector<float> rf = model::lfm3_rope_table(d, false, 300), rs = model::lfm3_rope_table(d, true, 300);
  CHECK(rf[size_t(299) * 128 + 40] == 1.0f && rf[size_t(299) * 128 + 64 + 40] == 0.0f);
  CHECK(rs[size_t(299) * 128 + 40] != 1.0f && rf[size_t(299) * 128 + 5] != 1.0f);
  CHECK(rf[0] == 1.0f && rf[64] == 0.0f);

  // the layouts: [N][K] -> [K][pad256(N)] (zero columns past N); gate / up -> 16-column blocks
  {
    const uint32_t N = 300, K = 128, I = 48;
    std::vector<uint16_t> w(size_t(N) * K), g(size_t(I) * K), u(size_t(I) * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint16_t(i * 7 + 1);
    for (size_t i = 0; i < g.size(); ++i) {
      g[i] = uint16_t(i * 3 + 1);
      u[i] = uint16_t(i * 5 + 2);
    }
    const std::vector<uint16_t> t = loader::lfm3_transpose(w.data(), N, K);
    CHECK_EQ(t.size(), size_t(K) * 512);
    for (uint32_t k = 0; k < K; ++k)
      for (uint32_t n = 0; n < 512; ++n) CHECK_EQ(t[size_t(k) * 512 + n], n < N ? w[size_t(n) * K + k] : uint16_t(0));
    const std::vector<uint16_t> x = loader::lfm3_interleave16(g.data(), u.data(), I, K);
    for (uint32_t k = 0; k < K; ++k)
      for (uint32_t n = 0; n < 2 * I; ++n) {
        const uint32_t c = n / 32 * 16 + n % 16;
        CHECK_EQ(x[size_t(k) * 2 * I + n], (n % 32 < 16 ? g : u)[size_t(c) * K + k]);
      }
  }
  std::printf("2. RoPE tables and the weights' host layouts (transpose with zero columns, gate||up in 16-column "
              "blocks) element for element\n");

  // the question spans
  {
    runtime::lfm3::Sequence s;
    s.ids.assign(10, 1);
    s.state_len = 4;
    s.question = {-1, -1, -1, -1, 0, 0, 1, 1, 1, 2};
    const std::vector<uint32_t> sp = runtime::lfm3::question_spans(s);
    CHECK(sp[2 * 0 + 1] == 10 && sp[2 * 4] == 4 && sp[2 * 5 + 1] == 6 && sp[2 * 6] == 6 && sp[2 * 8 + 1] == 9 &&
          sp[2 * 9] == 9 && sp[2 * 9 + 1] == 10);
    s.question = {-1, -1, -1, -1, 0, 0, 1, 1, 0, 2};
    bool threw = false;
    try {
      (void)runtime::lfm3::question_spans(s);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    const runtime::lfm3::Sequence b = cli::d1::synthetic(200, 16, d.vocab);
    CHECK_EQ(b.state_len, 104u);
    CHECK_EQ(b.head_rows.size(), size_t(16));
    CHECK_EQ(b.head_rows.back(), 199u);
    CHECK(b.head_ids.size() == 16 && b.head_ids[0].size() == cli::d1::kAsked && b.head_ids[0][51] < d.vocab);
    (void)runtime::lfm3::question_spans(b);
  }
  {   // the media runs' checks: a run over <|audio|> ids only, inside the sequence, in order, covering every one
    constexpr uint32_t kAudio = 125031;
    runtime::lfm3::Sequence s;
    s.ids = {1, 2, kAudio, kAudio, kAudio, 3, kAudio, kAudio, 4};
    s.question.assign(s.ids.size(), -1);
    s.state_len = uint32_t(s.ids.size());
    auto rows = [](uint32_t at, uint32_t n) { return runtime::lfm3::MediaRows{at, n, nullptr}; };
    auto refused = [&](std::vector<runtime::lfm3::MediaRows> media, const char* why) {
      s.media = std::move(media);
      try {
        runtime::lfm3::check_media(s, kAudio);
      } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(why) != std::string::npos;
      }
      return false;
    };
    s.media = {rows(2, 3), rows(6, 2)};
    runtime::lfm3::check_media(s, kAudio);
    CHECK(refused({rows(1, 3), rows(6, 2)}, "row 1 is not an <|audio|> id"));
    CHECK(refused({rows(2, 4), rows(6, 2)}, "row 5 is not an <|audio|> id"));
    CHECK(refused({rows(6, 2), rows(2, 3)}, "overlap or are out of order"));
    CHECK(refused({rows(2, 3)}, "5 <|audio|> ids and 3 media rows"));
    CHECK(refused({rows(2, 3), rows(7, 3)}, "past the sequence"));
    CHECK(refused({rows(2, 0)}, "of no rows"));
  }
  std::printf("3. question spans (state rows see all, a question its own run; a split question refused), the media "
              "runs' checks and the bench's layouts\n");

  const double card = 32e9 * 0.95;
  using runtime::lfm3::AudioEncoder;
  const double enc_weights = double(AudioEncoder::weights_bytes());
  for (bool w8a8 : {false, true}) {
    const double weights = double(runtime::lfm3::Pass::weights_bytes(d, w8a8));
    for (uint32_t rows : {1u, 4096u, runtime::lfm3::Pass::kMaxRows}) {
      const double scratch = double(runtime::lfm3::Pass::scratch_bytes(d, rows, 64, w8a8));
      for (uint32_t clip : {1u, 7500u}) {   // the audio encoder at a clip of one row and at the 600 s cap
        const double enc = double(AudioEncoder::scratch_bytes(clip));
        // the rows of every live clip: 2048 bf16 a 1,280 samples, at the server's bound on live audio
        const double held = double(cli::d1::kLiveAudioBytes) / sizeof(float) / 1280 * AudioEncoder::kOutHidden * 2;
        std::printf("   %s %5u rows, a %4u-row clip: weights %.2f GB + pass %.2f GB + encoder %.2f GB + its scratch "
                    "%.3f GB + live clips %.2f GB\n", w8a8 ? "W8A8" : "bf16", rows, clip, weights / 1e9, scratch / 1e9, enc_weights / 1e9,
                    enc / 1e9, held / 1e9);
        CHECK(weights + scratch + enc_weights + enc + held < card);
      }
    }
  }
  CHECK(AudioEncoder::scratch_bytes(7500) < size_t(320) << 20);   // the downsampler's chunks keep a 600 s clip small
  std::printf("4. the device bytes, bf16 and W8A8, at 1, 4096 and 65536 rows (64 head rows), with the audio encoder "
              "at a clip of 1 and 7500 rows, inside one card\n");

  // each model's W8A8 export: d1-2B looks for its own repo (missing: the hf download line), and an export is loaded
  // only for the model its header names
  {
    const loader::Lfm3W8a8Source &so = loader::lfm3_w8a8_source(d), &sv = loader::lfm3_w8a8_source(v);
    CHECK(std::string(so.export_repo) == "urakozz/d1-Omni-2B-W8A8-AutoRound" &&
          std::string(so.repo) == "LiquidAI/d1-Omni-2B" &&
          std::string(so.revision) == "a0b7ef8eb06a45718a171cf08ac774a5d34432b8");
    CHECK(std::string(sv.export_repo) == "urakozz/d1-2B-W8A8-AutoRound" && std::string(sv.repo) == "LiquidAI/d1-2B" &&
          std::string(sv.revision) == "8d1a2371d74692795ed438fef5c425f2978c80f0");
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("lfm3_plan_test_" + std::to_string(::getpid()));
    fs::create_directories(dir / "hf");
    ::setenv("HF_HOME", (dir / "hf").c_str(), 1);
    std::string why;
    try {
      (void)loader::resolve_snapshot(sv.export_repo, "d1-w8a8.safetensors");
    } catch (const std::runtime_error& e) {
      why = e.what();
    }
    CHECK(why.find("hf download urakozz/d1-2B-W8A8-AutoRound") != std::string::npos);
    const std::string omni = w8a8_file(dir, d, so.repo, so.revision), d12b = w8a8_file(dir, v, sv.repo, sv.revision);
    CHECK(loads(omni, d) && loads(d12b, v));
    CHECK(!loads(omni, v, &why) && why.find("not d1-2B's LiquidAI/d1-2B") != std::string::npos);
    CHECK(!loads(d12b, d, &why) && why.find("quantised from LiquidAI/d1-2B") != std::string::npos);
    CHECK(!loads(w8a8_file(dir, d, so.repo, sv.revision), d));   // the right repo at another revision
    fs::remove_all(dir);
  }
  std::printf("5. W8A8 exports: d1-Omni-2B's and d1-2B's repos; each loads for its own model, the other model's "
              "refused by its recorded repo and revision\n");
  std::printf("lfm3_plan_test OK\n");
  return 0;
}
