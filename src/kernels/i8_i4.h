// i8_i4.h - the int8 x int4 k32 DPAS (intel_sub_group_i8_i4_matrix_mad_k32) and its int8 x int8 form.
// A weight operand is a W4K32: a column's 32 signed nibbles a lane, made once with w4k32() from the int4 the
// builtin takes and then used in any number of i8_i4_mad() calls.
//   I8_I4_DPAS 1 (the default): W4K32 is that int4, w4k32() changes nothing and i8_i4_mad() is the builtin.
//   I8_I4_DPAS 0: w4k32() widens each nibble to a signed byte -
//     nibble k of the int4 (bits 4 (k % 8) of word k / 8) is byte k of the int8 (bits 8 (k % 4) of word k / 4), the k
//     order of both builtins - and i8_i4_mad() is intel_sub_group_i8_i8_matrix_mad_k32. The products are the same
//     integers, so the int32 sums and every output byte are the mixed multiply's. A W4K32 is then 8 registers a
//     sub-group of 16 in place of 4.
// The includer has cl_intel_subgroups.
#ifndef I8_I4_DPAS
#define I8_I4_DPAS 1
#endif
#if I8_I4_DPAS
#define W4K32 int4
#define w4k32(b) (b)
#define i8_i4_mad(a, b, acc) intel_sub_group_i8_i4_matrix_mad_k32(a, b, acc)
#else
#define W4K32 int8
inline int8 w4k32(int4 b) {
  const uint4 w = as_uint4(b);
  const uint4 lo = w & (uint4)(0xFFFFu), hi = w >> 16;   // a word's nibbles 0..3 and 4..7
  uint8 x = (uint8)(lo.s0, hi.s0, lo.s1, hi.s1, lo.s2, hi.s2, lo.s3, hi.s3);
  x = (x | (x << 8)) & (uint8)(0x00FF00FFu);    // two nibbles a 16-bit half
  x = (x | (x << 4)) & (uint8)(0x0F0F0F0Fu);    // one nibble a byte
  x |= (x & (uint8)(0x08080808u)) * 0x1Eu;      // the nibble's sign bit copied into the byte's high four bits
  return as_int8(x);
}
#define i8_i4_mad(a, b, acc) intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc)
#endif
