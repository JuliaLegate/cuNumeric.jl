using cuNumeric, Test, Random

@testset "Broadcast tile coverage selection" begin
    fits(dims) = cuNumeric._broadcast_grid_fits(dims, 8)
    @test fits((2147483647 * 8,))
    @test !fits((2147483647 * 8 + 1,))
    @test fits((65535 * 8, 2147483647))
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
    @test selected.coverage === Val(true)
    @test cuNumeric._broadcast_launch_spec(spec, (1, 2147483648)).coverage === Val(false)
    choices = Union{
        cuNumeric.TiledBroadcastKernel{typeof(spec),Val{true}},
        cuNumeric.TiledBroadcastKernel{typeof(spec),Val{false}},
    }
    @test (@inferred choices cuNumeric._broadcast_launch_spec(spec, (8, 8))) === selected
    @test cuNumeric.BROADCAST_LAUNCH_VERSION == 2
    row_limit = 65535^2 * 8
    @test fits((row_limit, 1))
    @test !fits((row_limit + 1, 1))
    @test fits((65535, 65535, 8, 1, 1, 2147483647))
    @test !fits((65535, 65535, 9, 1, 1, 1))
    @test !fits((1, 1, 1, 2147483648))
    @test fits((0, 1))
end

@testset "Outer-row coordinate decoding" begin
    for N in 1:5
        for dims in (ntuple(_ -> 3, N), ntuple(d -> isodd(d) ? 1 : 5, N))
            # Independent Cartesian iterator: the final outer dimension varies fastest.
            expected = [reverse(Tuple(I)) for I in CartesianIndices(reverse(dims))]
            for (row, coordinates) in enumerate(expected)
                @test (@inferred cuNumeric._broadcast_outer_coordinates(row, dims)) == coordinates
            end
        end
    end
    @test cuNumeric._broadcast_outer_coordinates(typemax(Int), (typemax(Int),)) == (typemax(Int),)
    @test cuNumeric._broadcast_outer_coordinates(2^32 + 1, (2^32 + 1, 1)) == (2^32 + 1, 1)
end

_tile_affine(x, y) = x * oftype(x, 2) + y
_tile_second(x, y) = y * oftype(y, 3) - x

function _tile_plan_allocations(spec, arrays, policy)
    return @allocated cuNumeric._broadcast_plan(spec, arrays, policy)
end

@testset "Shape reuse and coverage in the plan cache" begin
    for N in 1:6
        dims = ntuple(_ -> 3, N)
        larger = ntuple(d -> d == N ? 7 : 2, N)
        a, b = cuNumeric.zeros(Float32, dims), cuNumeric.zeros(Float32, larger)
        spec = cuNumeric.SingleBroadcastKernel(identity,
            (cuNumeric.RuntimeBroadcastArg{1}(),), (), Val(N))
        policy = cuNumeric.FixedOffsets{Int64}()
        covered = cuNumeric._broadcast_plan(spec, (a, a), policy)
        @test covered === cuNumeric._broadcast_plan(spec, (b, b), policy)
        striding = cuNumeric._broadcast_plan_for_launch(
            cuNumeric.TiledBroadcastKernel(spec, Val(false)), typeof((a, a)), policy)
        @test covered !== striding
        @test striding === cuNumeric._broadcast_plan_for_launch(
            cuNumeric.TiledBroadcastKernel(spec, Val(false)), typeof((b, b)), policy)
        foreach(cuNumeric.destroy!, (a, b))
    end
end

@testset "Shared traversal inference and cached allocations" begin
    for dims in ((31,), (37, 43), (3, 5, 7), (3, 2, 5, 2), (3, 2, 5, 2, 2),
            (3, 2, 5, 2, 2, 2), (65535 * 8 + 1, 1)),
        T in (Float32, Float64)

        a, b = cuNumeric.zeros(T, dims), cuNumeric.zeros(T, dims)
        d1, d2 = similar(a), similar(a)
        runtime, static, args = cuNumeric.split_broadcast_args_for_kernel((a, b))
        single = cuNumeric.SingleBroadcastKernel(_tile_affine, args, static, Val(length(dims)))
        multi = cuNumeric.MultiBroadcastKernel(
            ((_tile_affine, args), (_tile_second, args)), static, Val(length(dims)))
        for (spec, arrays) in ((single, (d1, runtime...)), (multi, (d1, d2, runtime...)))
            for policy in (cuNumeric.FixedOffsets{Int32}(), cuNumeric.FixedOffsets{Int64}(),
                cuNumeric.AdaptiveOffsets())
                plan = cuNumeric._broadcast_plan(spec, arrays, policy)
                outputs = spec === single ? (d1,) : (d1, d2)
                scalars = (Int32(length(arrays)), ntuple(i -> Int32(i - 1), length(arrays))...)
                launch_types = Tuple{typeof(plan),typeof(runtime),typeof(outputs),typeof(scalars)}
                @test only(Base.return_types(cuNumeric._launch_broadcast, launch_types)) === Nothing
                _tile_plan_allocations(spec, arrays, policy)
                bytes = _tile_plan_allocations(spec, arrays, policy)
                bytes == 0 ||
                    @info "Allocating cached plan" dims spec = typeof(spec) policy = typeof(policy) bytes
                @test bytes == 0
                policy isa cuNumeric.FixedOffsets || continue
                for coverage in (Val(true), Val(false))
                    selected = cuNumeric.TiledBroadcastKernel(spec, coverage)
                    factory = @inferred cuNumeric._broadcast_kernel(selected, policy)
                    @test isconcretetype(typeof(factory))
                end
                cartesian = length(dims) > 1
                index = cartesian ? CartesianIndex(ntuple(_ -> 1, length(dims))) : 1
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
                fill!(d1, T(NaN))
                cuNumeric.fuse_broadcast_tree!(policy, d1, Base.broadcasted(_tile_affine, a, b))
                @test Array(d1) ≈ _tile_affine.(ah, bh)
                fill!(d1, T(NaN))
                fill!(d2, T(NaN))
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
