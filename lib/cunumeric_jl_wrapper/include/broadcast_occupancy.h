#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace ufi {

// Owned by one loaded function in processor-local storage. Shapes may change
// its actual block size, but each distinct size needs only one resource query.
struct BroadcastOccupancy {
  std::uint32_t last_threads = 0;
  std::uint64_t last_blocks = 0;
  std::vector<std::pair<std::uint32_t, std::uint64_t>> observed;

  template <typename Query>
  std::uint64_t get(std::uint32_t threads, Query &&query) {
    if (threads == last_threads) return last_blocks;
    for (const auto &[count, blocks] : observed) {
      if (count == threads) {
        last_threads = threads;
        return last_blocks = blocks;
      }
    }
    const auto blocks = query(threads);
    observed.emplace_back(threads, blocks);
    last_threads = threads;
    return last_blocks = blocks;
  }
};

}  // namespace ufi
