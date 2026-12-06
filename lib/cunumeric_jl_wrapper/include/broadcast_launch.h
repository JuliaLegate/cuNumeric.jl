#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace ufi {

// Shared with Julia; one supported launch contract for all broadcast ranks.
inline constexpr std::uint32_t broadcast_launch_version = 3;
inline constexpr std::uint32_t broadcast_items_per_thread = 8;

// CUDA per-axis launch limits.
inline constexpr std::uint64_t cuda_max_grid_x = 2147483647;
inline constexpr std::uint64_t cuda_max_grid_yz = 65535;
inline constexpr std::uint64_t cuda_max_block_z = 64;

inline std::uint64_t broadcast_ceil_div(std::uint64_t n, std::uint64_t d) {
  return (n - 1) / d + 1;
}

inline std::uint32_t broadcast_blocks(std::uint64_t n, std::uint64_t threads,
                                     std::uint64_t limit) {
  return static_cast<std::uint32_t>(
      std::min(broadcast_ceil_div(n, threads), limit));
}

// 1D uses linear tiles; 3D maps directly to XYZ. Other ranks flatten their
// outer dimensions into Y/Z row tiles. Capped grids retain coverage loops.
// This pure helper is also tested without CUDA or Legate.
template <typename Launch, std::size_t N>
bool broadcast_launch_dims(Launch &lp, const std::array<std::uint64_t, N> &dims,
                           std::uint32_t items = broadcast_items_per_thread) {
  static_assert(N >= 1 && N <= 6);
  // Only these two layouts can be inferred by the device traversal.
  if (items != 1 && items != broadcast_items_per_thread) return false;
  for (auto extent : dims)
    if (extent == 0) return false;
  const std::uint32_t budget = std::max(lp.tx, 1u);
  const auto cols = dims[N - 1];
  lp.tx = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget, cols));
  lp.ty = lp.tz = lp.by = lp.bz = 1;
  if constexpr (N == 1) {
    lp.bx = broadcast_blocks(cols, std::uint64_t{lp.tx} * items,
                             cuda_max_grid_x);
  } else {
    std::uint64_t rows = 1;
    if constexpr (N == 3) {
      rows = dims[1];
    } else {
      for (std::size_t i = 0; i < N - 1; ++i) rows *= dims[i];
    }
    lp.ty = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(budget / lp.tx, rows));
    lp.bx = broadcast_blocks(cols, lp.tx, cuda_max_grid_x);
    const auto tiles = broadcast_ceil_div(
        rows, std::uint64_t{lp.ty} * items);
    lp.by = static_cast<std::uint32_t>(std::min(tiles, cuda_max_grid_yz));
    if constexpr (N == 3) {
      lp.tz = static_cast<std::uint32_t>(
          std::min<std::uint64_t>({budget / lp.tx / lp.ty, dims[0], cuda_max_block_z}));
      lp.bz = broadcast_blocks(dims[0], lp.tz, cuda_max_grid_yz);
    } else {
      lp.bz = broadcast_blocks(tiles, lp.by, cuda_max_grid_yz);
    }
  }
  return true;
}

// All three capped dimensions fit in uint64_t when multiplied together.
template <typename Launch>
bool broadcast_underfills(const Launch &lp, std::uint64_t resident_blocks) {
  return std::uint64_t{lp.bx} * lp.by * lp.bz < resident_blocks;
}

}  // namespace ufi
