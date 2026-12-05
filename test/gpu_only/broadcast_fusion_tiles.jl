using cuNumeric, Test, Random

@testset "Broadcast tile coverage selection" begin
    fits(dims) = cuNumeric._broadcast_grid_fits(dims, 8)
    @test fits((2147483647 * 8,))
    @test !fits((2147483647 * 8 + 1,))
    @test fits((65535 * 8, 2147483647))
    @test !fits((65535 * 8 + 1, 1))
    @test !fits((1, 2147483648))
    @test fits((65535, 65535 * 8, 2147483647))
    @test !fits((65536, 1, 1))
    @test !fits((1, 65535 * 8 + 1, 1))
    @test !fits((1, 1, 2147483648))
    @test fits((2, 2, 2, 2147483647))
    @test !fits((2, 2, 2, 2147483648))
    @test !fits((typemax(Int), typemax(Int), 2, 2))
    @test !cuNumeric._broadcast_grid_fits((8, 8), 0)
    spec = cuNumeric.SingleBroadcastKernel(+, (), (), Val(2))
    selected = cuNumeric._broadcast_launch_spec(spec, (8, 8))
    @test selected.coverage === Val(cuNumeric._BROADCAST_TILED_LAUNCH)
    @test cuNumeric._broadcast_launch_spec(spec, (65535 * 8 + 1, 1)).coverage === Val(false)
    choices = Union{
        cuNumeric.TiledBroadcastKernel{typeof(spec),Val{true}},
        cuNumeric.TiledBroadcastKernel{typeof(spec),Val{false}},
    }
    @test (@inferred choices cuNumeric._broadcast_launch_spec(spec, (8, 8))) === selected
end

_tile_affine(x, y) = x * oftype(x, 2) + y
_tile_second(x, y) = y * oftype(y, 3) - x

function _tile_plan_allocations(spec, arrays, policy)
    return @allocated cuNumeric._broadcast_plan(spec, arrays, policy)
end

@testset "Shared traversal inference and cached allocations" begin
    for dims in ((31,), (37, 43), (3, 5, 7), (3, 2, 5, 2), (3, 2, 5, 2, 2, 2),
        (65535 * 8 + 1, 1))
        a, b = cuNumeric.zeros(Float32, dims), cuNumeric.zeros(Float32, dims)
        d1, d2 = similar(a), similar(a)
        runtime, static, args = cuNumeric.split_broadcast_args_for_kernel((a, b))
        single = cuNumeric.SingleBroadcastKernel(_tile_affine, args, static, Val(length(dims)))
        multi = cuNumeric.MultiBroadcastKernel(
            ((_tile_affine, args), (_tile_second, args)), static, Val(length(dims)))
        for (spec, arrays) in ((single, (d1, runtime...)), (multi, (d1, d2, runtime...)))
            for policy in (cuNumeric.FixedOffsets{Int32}(), cuNumeric.FixedOffsets{Int64}(),
                cuNumeric.AdaptiveOffsets())
                cuNumeric._broadcast_plan(spec, arrays, policy)
                _tile_plan_allocations(spec, arrays, policy)
                @test _tile_plan_allocations(spec, arrays, policy) == 0
                policy isa cuNumeric.FixedOffsets || continue
                for coverage in (Val(true), Val(false))
                    selected = cuNumeric.TiledBroadcastKernel(spec, coverage)
                    factory = @inferred cuNumeric._broadcast_kernel(selected, policy)
                    @test isconcretetype(typeof(factory))
                end
                index = length(dims) in (2, 3) ? CartesianIndex(ntuple(_ -> 1, length(dims))) : 1
                device_types = map(cuNumeric.map_cuda_type, typeof.(arrays))
                tt = Tuple{typeof(spec),Tuple{device_types...},typeof(index),typeof(policy)}
                inferred = only(Base.return_types(cuNumeric._broadcast_apply!, tt))
                @test isconcretetype(inferred)
            end
        end
        foreach(cuNumeric.destroy!, (d1, d2, a, b))
    end
end

@testset "Bounded broadcast tiles: tails, slices and ranks" begin
    for dims in ((9001,), (37, 1301), (1301, 37), (1, 9001), (3, 37, 1301), (17, 5, 1301),
        (3, 5, 7, 11), (3, 2, 5, 2, 7), (3, 2, 5, 2, 7, 3),
        (65535 * 8 + 1, 1), (65536, 2, 1))
        for T in (Float32, Float64)
            rng = MersenneTwister(930)
            ah, bh = rand(rng, T, dims), rand(rng, T, dims)
            a, b = NDArray(ah), NDArray(bh)
            d1, d2 = similar(a), similar(a)
            for policy in (
                cuNumeric.FixedOffsets{Int32}(),
                cuNumeric.FixedOffsets{Int64}(),
                cuNumeric.AdaptiveOffsets(),
            )
                cuNumeric.fuse_broadcast_tree!(policy, d1, Base.broadcasted(_tile_affine, a, b))
                @test Array(d1) ≈ _tile_affine.(ah, bh)
                cuNumeric.copyto_fused_siblings!(policy, (d1, d2),
                    (Base.broadcasted(_tile_affine, a, b), Base.broadcasted(_tile_second, a, b)))
                @test Array(d1) ≈ _tile_affine.(ah, bh)
                @test Array(d2) ≈ _tile_second.(ah, bh)
            end
            # Public native slice support currently covers ranks one through three.
            if length(dims) <= 3
                # Unequal parent pitches with interior views and output guards.
                pa = NDArray(rand(rng, T, ntuple(i -> dims[i] + 2, length(dims))))
                pb = NDArray(rand(rng, T, ntuple(i -> dims[i] + 4, length(dims))))
                pd = cuNumeric.zeros(T, ntuple(i -> dims[i] + 6, length(dims)))
                ia = ntuple(i -> 2:(dims[i] + 1), length(dims))
                ib = ntuple(i -> 3:(dims[i] + 2), length(dims))
                id = ntuple(i -> 4:(dims[i] + 3), length(dims))
                va, vb, vd = view(pa, ia...), view(pb, ib...), view(pd, id...)
                expected = zeros(T, size(pd))
                expected[id...] .= _tile_affine.(Array(va), Array(vb))
                cuNumeric.fuse_broadcast_tree!(
                    cuNumeric.AdaptiveOffsets(), vd, Base.broadcasted(_tile_affine, va, vb)
                )
                @test Array(pd) ≈ expected
                cuNumeric.issue_execution_fence(; block=true)
                for arr in (va, vb, vd, pa, pb, pd)
                    cuNumeric.destroy!(arr)
                end
            end
            cuNumeric.issue_execution_fence(; block=true)
            for arr in (d1, d2, a, b)
                cuNumeric.destroy!(arr)
            end
            GC.gc()
        end
    end
end
