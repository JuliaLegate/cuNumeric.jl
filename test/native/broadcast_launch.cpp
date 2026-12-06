// Standalone: c++ -std=c++17 -Ilib/cunumeric_jl_wrapper/include
//            test/native/broadcast_launch.cpp -o broadcast_launch && ./broadcast_launch
#include "broadcast_launch.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>

struct Launch {
  std::uint32_t bx = 0, by = 0, bz = 0;
  std::uint32_t tx = 0, ty = 0, tz = 0;
};

int main() {
  using namespace ufi;
  Launch lp;
  auto launch_rows = [&](std::uint64_t rows, std::uint64_t cols) {
    return broadcast_launch_dims(lp, std::array{rows, cols});
  };
  assert(!launch_rows(0, 17));
  assert(!launch_rows(17, 0));
  assert(launch_rows(1, 1));
  assert(lp.tx == 1 && lp.ty == 1 && lp.tz == 1);
  assert(lp.bx == 1 && lp.by == 1 && lp.bz == 1);

  // At one thread per row the next tile after Y's limit must enter Z.
  for (auto rows : {cuda_max_grid_yz * broadcast_items_per_thread,
                    cuda_max_grid_yz * broadcast_items_per_thread + 1}) {
    lp.tx = 256;
    assert(launch_rows(rows, 256));
    assert(lp.by == cuda_max_grid_yz);
    assert(lp.bz == (rows % broadcast_items_per_thread == 0 ? 1 : 2));
  }
  lp.tx = 1;
  assert(launch_rows(cuda_max_grid_yz * cuda_max_grid_yz *
                                      broadcast_items_per_thread + 1,
                                  cuda_max_grid_x + 1));
  assert(lp.bx == cuda_max_grid_x && lp.by == cuda_max_grid_yz && lp.bz == cuda_max_grid_yz);

  const std::uint64_t columns[] = {1, 3, 33, 1024, cuda_max_grid_x + 1};
  const std::uint64_t row_counts[] = {
      1, 7, 9, 257, cuda_max_grid_yz * broadcast_items_per_thread + 1,
      cuda_max_grid_yz * cuda_max_grid_yz * broadcast_items_per_thread + 1,
      std::uint64_t{std::numeric_limits<std::int64_t>::max()}};
  for (std::uint32_t budget : {1u, 32u, 128u, 256u, 1024u}) {
    for (const auto cols : columns) {
      for (const auto rows : row_counts) {
        lp.tx = budget;
        assert(launch_rows(rows, cols));
        assert(lp.tx * lp.ty <= budget && lp.tz == 1);
        assert(lp.bx > 0 && lp.bx <= cuda_max_grid_x);
        assert(lp.by > 0 && lp.by <= cuda_max_grid_yz);
        assert(lp.bz > 0 && lp.bz <= cuda_max_grid_yz);
        const auto row_coverage = std::uint64_t{lp.by} * lp.bz * lp.ty * broadcast_items_per_thread;
        const auto col_coverage = std::uint64_t{lp.bx} * lp.tx;
        assert(row_coverage >= rows || (lp.by == cuda_max_grid_yz && lp.bz == cuda_max_grid_yz));
        assert(col_coverage >= cols || lp.bx == cuda_max_grid_x);
      }
    }
  }
  // Dedicated rank-1/rank-3 mappings retain their bounded tiles and caps.
  lp.tx = 64;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 1>{513}));
  assert(lp.tx == 64 && lp.bx == 2 && lp.by == 1 && lp.bz == 1);
  lp.tx = 1;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 1>{
      cuda_max_grid_x * broadcast_items_per_thread + 1}));
  assert(lp.bx == cuda_max_grid_x);
  lp.tx = 64;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 3>{17, 5, 1301}));
  assert(lp.tx == 64 && lp.ty == 1 && lp.tz == 1);
  assert(lp.bx == 21 && lp.by == 1 && lp.bz == 17);
  lp.tx = 1024;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 3>{100, 1, 1}));
  assert(lp.tz == cuda_max_block_z && lp.bz == 2);
  lp.tx = 1;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 3>{
      cuda_max_grid_yz + 1, cuda_max_grid_yz * broadcast_items_per_thread + 1,
      cuda_max_grid_x + 1}));
  assert(lp.bx == cuda_max_grid_x && lp.by == cuda_max_grid_yz && lp.bz == cuda_max_grid_yz);
  assert(!broadcast_launch_dims(lp, std::array<std::uint64_t, 1>{0}));
  assert(!broadcast_launch_dims(lp, std::array<std::uint64_t, 3>{1, 0, 1}));
  // Ranks 4-6 flatten all outer dimensions, independent of their factorization.
  lp.tx = 64;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 4>{2, 3, 7, 33}));
  const auto expected = lp;
  lp.tx = 64;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 5>{1, 2, 3, 7, 33}));
  assert(lp.tx == expected.tx && lp.ty == expected.ty && lp.tz == expected.tz);
  assert(lp.bx == expected.bx && lp.by == expected.by && lp.bz == expected.bz);
  lp.tx = 64;
  assert(broadcast_launch_dims(lp, std::array<std::uint64_t, 6>{1, 1, 2, 3, 7, 33}));
  assert(lp.tx == expected.tx && lp.ty == expected.ty && lp.tz == expected.tz);
  assert(lp.bx == expected.bx && lp.by == expected.by && lp.bz == expected.bz);
  std::cout << "Native broadcast launch geometry passed\n";
}
