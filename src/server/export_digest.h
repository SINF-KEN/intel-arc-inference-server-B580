#pragma once
// The snapshot identity shared by the server fingerprint and the vision sidecar handshake. This is
// deliberately a header: the daemon's protocol target must not link the HTTP server library.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "server/sha256.h"

namespace server {

// A hex sha256 over the snapshot's config.json and its weights index (model.safetensors.index.json,
// else each *.safetensors file's name and size), file names sorted. Empty when there is no config.json.
inline std::string snapshot_export_digest(const std::string& snapshot) {
  namespace fs = std::filesystem;
  const auto read = [](const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  const fs::path dir(snapshot);
  if (!fs::is_regular_file(dir / "config.json")) return "";
  std::string bytes = "config.json\n" + read(dir / "config.json");
  if (fs::is_regular_file(dir / "model.safetensors.index.json")) {
    bytes += "model.safetensors.index.json\n" + read(dir / "model.safetensors.index.json");
  } else {
    std::vector<std::string> files;
    for (const auto& e : fs::directory_iterator(dir))
      if (e.path().extension() == ".safetensors")
        files.push_back(e.path().filename().string() + " " + std::to_string(fs::file_size(e.path())));
    std::sort(files.begin(), files.end());
    for (const std::string& f : files) bytes += f + "\n";
  }
  return sha256_hex(bytes.data(), bytes.size());
}

}  // namespace server
