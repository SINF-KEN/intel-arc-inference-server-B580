#pragma once
// The B70's 32 Xe-cores, the count the gemv_bf16 tilings are sized for. The grids are the same on every card.
namespace kernels {
inline constexpr unsigned kBuiltXeCores = 32;
}  // namespace kernels
