// Rotated K and V, one binary16 scale per head. Even dimensions occupy the
// low nibble, odd dimensions the high nibble. Expand before the int8/bf16 dot.
#pragma once
#if KV4
#define KV_BYTES(n) ((n) / 2)
#define KV_MAX 7.0f
inline uint kv4_code(float y, float scale) {
  return scale == 0.0f ? 0u : (uint)clamp(convert_int_rte(y / scale), -7, 7) & 15u;
}
inline char kv4_at(__global const char* p, size_t i) {
  const int n = ((uchar)p[i / 2] >> (4 * (i & 1))) & 15;
  return (char)((n ^ 8) - 8);
}
// Interleave four low/high nibble pairs. Sign-extend independently in each byte.
inline uint2 kv4_expand(uint w) {
  const uint lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
  const uchar4 a = as_uchar4(lo | ((lo & 0x08080808u) * 30u));
  const uchar4 b = as_uchar4(hi | ((hi & 0x08080808u) * 30u));
  return as_uint2((uchar8)(a.s0,b.s0,a.s1,b.s1,a.s2,b.s2,a.s3,b.s3));
}
inline uint4 kv4_load16(__global const char* p) {
  const uint2 w = vload2(0, (__global const uint*)p);
  return (uint4)(kv4_expand(w.s0), kv4_expand(w.s1));
}
inline uint8 kv4_load32(__global const char* p) {
  return (uint8)(kv4_load16(p), kv4_load16(p + 8));
}
#else
#define KV_BYTES(n) (n)
#define KV_MAX 127.0f
#endif
