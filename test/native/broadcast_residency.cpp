#include "broadcast_launch.h"
#include <cassert>
#include <iostream>
#include <limits>
struct Launch { std::uint32_t bx=0,by=0,bz=0,tx=0,ty=0,tz=0; };
int main() {
 using namespace ufi;
 Launch lp;
 // H200-like mocked capacity is independent of hardware and benchmark code.
 constexpr std::uint64_t resident=132*28;
 lp.tx=32;
 assert(broadcast_launch_dims(lp,std::array<std::uint64_t,2>{524288,1}));
 assert(lp.bx==1 && lp.by==2048 && lp.bz==1);
 assert(broadcast_underfills(lp,resident));
 lp.tx=32;
 assert(broadcast_launch_dims(lp,std::array<std::uint64_t,2>{524288,1},1));
 assert(lp.by==16384 && !broadcast_underfills(lp,resident));
 assert(!broadcast_underfills(lp,16384));
 assert(broadcast_underfills(lp,16385));
 assert(!broadcast_underfills(lp,0));
 lp.tx=32;
 assert(broadcast_launch_dims(lp,std::array<std::uint64_t,2>{4194304,1}));
 assert(!broadcast_underfills(lp,resident));
 lp.tx=32;
 assert(!broadcast_launch_dims(lp,std::array<std::uint64_t,2>{17,33},0));
 assert(!broadcast_launch_dims(lp,std::array<std::uint64_t,2>{17,33},2));
 assert(!broadcast_launch_dims(lp,std::array<std::uint64_t,2>{0,33},1));
 for (auto items : {1u,broadcast_items_per_thread})
  for (auto budget : {1u,32u,128u,1024u})
   for (auto cols : {std::uint64_t{1},std::uint64_t{17},std::uint64_t{33},cuda_max_grid_x+1})
    for (auto rows : {std::uint64_t{1},std::uint64_t{65},cuda_max_grid_yz*items+1,
         cuda_max_grid_yz*cuda_max_grid_yz*items+1,std::uint64_t{std::numeric_limits<std::int64_t>::max()}}) {
      lp.tx=budget;
      assert(broadcast_launch_dims(lp,std::array{rows,cols},items));
      assert(lp.tx*lp.ty<=budget);
      const auto cover=std::uint64_t{lp.by}*lp.bz*lp.ty;
      assert(cover*items>=rows || (lp.by==cuda_max_grid_yz && lp.bz==cuda_max_grid_yz));
      // The device's inferred width always covers even capped one-item grids.
      const auto inferred=rows<=cover ? 1u : broadcast_items_per_thread;
      assert(cover*inferred>=rows || (lp.by==cuda_max_grid_yz && lp.bz==cuda_max_grid_yz));
    }
 lp={static_cast<std::uint32_t>(cuda_max_grid_x),65535,65535,1,1,1};
 assert(!broadcast_underfills(lp,132*32));
 std::cout << "Adaptive native threshold and cap assertions passed\n";
}
