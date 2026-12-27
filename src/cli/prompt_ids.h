#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli {

// Qwen3 and Mistral 5 accept a whitespace-separated stream of unsigned ids.
inline std::vector<uint32_t> read_ids_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open --ids file: " + path);
  std::vector<uint32_t> out;
  uint32_t v = 0;
  while (f >> v) out.push_back(v);
  if (out.empty()) throw std::runtime_error("--ids file is empty: " + path);
  return out;
}

}  // namespace cli
