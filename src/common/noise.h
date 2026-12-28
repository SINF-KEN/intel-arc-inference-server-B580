#pragma once
// df_select.cl's murmur3_uniform on the host: a uniform in (0, 1) from a request's key, a salted position and an id.
#include <cstdint>

namespace common {

inline float murmur3_uniform(uint64_t key, uint32_t salted_pos, uint32_t id) {
  const auto rotl = [](uint32_t v, uint32_t s) { return (v << s) | (v >> (32u - s)); };
  uint32_t h = 0;
  for (uint32_t w : {uint32_t(key), uint32_t(key >> 32), salted_pos, id}) {
    w *= 0xCC9E2D51u;
    w = rotl(w, 15);
    w *= 0x1B873593u;
    h ^= w;
    h = rotl(h, 13);
    h = h * 5u + 0xE6546B64u;
  }
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return float(h >> 16) * 0x1p-16f + (float(h & 0xFFFFu) + 0.5f) * 0x1p-32f;
}

}  // namespace common
