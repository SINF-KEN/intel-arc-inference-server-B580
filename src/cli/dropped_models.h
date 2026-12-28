#pragma once
// b70-serve's and b70-decode's first check of the model argument: a model the engine does not serve is refused at
// startup with one line (model::kQwen35MoeRefusal, kKolibriRefusal), by its name or by its config.json's
// architectures[0] / model_type, before any flag check, download or device. The name is the repo id, or a directory's own name (a Hugging Face cache snapshot's
// models--<org>--<name> folder); the folders above it are not read, so a checkout path naming the model refuses nothing.
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "loader/snapshot.h"
#include "model/model_desc.h"

namespace cli {

// Kolibri-1's kernels and engine are in the tree; b70-serve and b70-decode have no mode that runs it.
inline constexpr const char* kKolibriRefusal =
    "Kolibri-1 is not supported";

inline void refuse_dropped_model(const std::string& path) {
  std::string name = path;
  while (name.size() > 1 && name.back() == '/') name.pop_back();
  if (const size_t s = name.find("/snapshots/"); s != std::string::npos) name.resize(s);
  if (std::filesystem::is_directory(name)) name = std::filesystem::path(name).filename().string();
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
  if (name.find("ornith") != std::string::npos) throw std::runtime_error(model::kQwen35MoeRefusal);
  common::json::Value config;
  try {
    config = loader::read_json(loader::resolve_snapshot(path) + "config.json");
  } catch (const std::exception&) {
    return;   // the chosen loader reports a bad path or config
  }
  const common::json::Value* archs = config.find("architectures");
  if (archs && archs->is_array() && !archs->arr().empty() && archs->arr()[0].is_string() &&
      archs->arr()[0].str() == "Qwen3_5MoeForConditionalGeneration")
    throw std::runtime_error(model::kQwen35MoeRefusal);
  if (loader::model_type_of(config) == "kolibri1") throw std::runtime_error(kKolibriRefusal);
}

}  // namespace cli
