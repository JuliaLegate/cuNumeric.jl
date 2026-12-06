#include "broadcast_occupancy.h"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <new>

static std::size_t allocations = 0;
void *operator new(std::size_t size) {
  ++allocations;
  if (auto ptr = std::malloc(size ? size : 1)) return ptr;
  throw std::bad_alloc();
}
void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
  ufi::BroadcastOccupancy cache;
  std::uint32_t queries = 0;
  const auto query = [&](std::uint32_t threads) {
    ++queries;
    return std::uint64_t{4096} / threads;
  };
  constexpr std::uint32_t counts[] = {1,17,32,64,128,1024};
  for (auto threads : counts)
    assert(cache.get(threads,query) == 4096 / threads);
  assert(queries == 6);
  const auto warm_allocations = allocations;
  for (std::uint32_t iteration=0; iteration<100000; ++iteration) {
    // Alternating sizes exercise the observed-size cache; the duplicate then
    // exercises the common last-entry fast path.
    const auto threads = counts[iteration % 6];
    assert(cache.get(threads,query) == 4096 / threads);
    assert(cache.get(threads,query) == 4096 / threads);
  }
  assert(queries == 6);
  assert(allocations == warm_allocations);
  std::cout << "Occupancy cache: six distinct queries, zero steady-state allocations, 200000 hits passed\n";
}
