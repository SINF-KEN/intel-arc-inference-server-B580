// bf16.h - the bf16 <-> fp32 pair the kernels share (cmake/ocloc.cmake puts src/kernels on every kernel's include
// path). fp32 -> bf16 rounds to nearest even with the hardware's convert: common::f32_to_bf16's word for every value but
// NaN (compared over all 2^32 patterns), NaN not expected and not handled. The add-and-shift stays in two places: where
// a source defines BF16_SHIFT before the include (the convert is slower there), and in the int8 experts' builds
// (EXP_BITS 8): with the convert a served run of them on two cards lost its device, without it 160 of 160 requests ran.
#ifndef B70_BF16_H
#define B70_BF16_H

inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

#if defined(BF16_SHIFT) || (defined(EXP_BITS) && EXP_BITS == 8)
inline ushort rne_bf16(float f) {
  uint u = as_uint(f);
  uint rounding = ((u >> 16) & 1u) + 0x7FFFu;
  return (ushort)((u + rounding) >> 16);
}
#else
inline ushort rne_bf16(float f) { return intel_convert_bfloat16_as_ushort(f); }
#endif

#endif
