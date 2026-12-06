using cuNumeric, Test
using CUDA: CUDA

struct ResidencyVisits end
@inline function cuNumeric._broadcast_apply!(::ResidencyVisits, args, index, policy)
    counts, errors = args
    I = index isa Int ? (index,) : Tuple(index)
    linear, stride = 1, 1
    for d in 1:length(I)
        if !(1 <= I[d] <= size(counts, d))
            CUDA.atomic_add!(pointer(errors), Int32(1))
            return nothing
        end
        linear += (I[d] - 1) * stride
        stride *= size(counts, d)
    end
    CUDA.atomic_add!(pointer(counts, linear), Int32(1))
    return nothing
end

function _residency_device_kernel(arrays, rank, coverage)
    obj = cuNumeric.make_tiled_broadcast_kernel(
        ResidencyVisits(), Val(rank), cuNumeric.FixedOffsets{Int64}(), coverage,
    )(cuNumeric.CUDACore.CUDAKernels.CUDABackend())
    args = map(CUDA.cudaconvert, arrays)
    _, ctx = cuNumeric._threads_from_occupancy(obj, typeof.(args)...)
    kernel = CUDA.cufunction(obj.f, Tuple{typeof(ctx),typeof.(args)...})
    return kernel, ctx, args
end

@testset "Adaptive tile choice is inferred and bounded" begin
    for (n, coverage) in (
        (0, 1), (1, 1), (8, 1), (9, 8), (8, 8), (513, 512),
        (typemax(Int), typemax(Int)), (typemax(Int), 1),
    )
        items = @inferred cuNumeric._broadcast_tile_items(n, coverage)
        @test items == (n <= coverage ? 1 : cuNumeric._BROADCAST_TILE_ITEMS)
    end
end

@testset "All-rank one/eight-item and capped traversal visits exactly once" begin
    for N in 1:6
        shapes = (
            ntuple(d -> d == N ? 17 : 5, N),
            ntuple(d -> d == N ? 33 : (d == 1 ? 65 : 1), N),
            ntuple(d -> d == 1 ? 65 : 1, N),
            ntuple(d -> d == 1 ? 0 : 3, N),
        )
        for dims in shapes
            counts = CUDA.zeros(Int32, dims)
            errors = CUDA.zeros(Int32, 1)
            threads = N == 1 ? (4, 1, 1) : N == 3 ? (4, 2, 2) : (4, 2, 1)
            for items in (1, cuNumeric._BROADCAST_TILE_ITEMS)
                full = if N == 1
                    (max(1, cld(prod(dims), threads[1] * items)), 1, 1)
                elseif N == 3
                    (
                        max(1, cld(dims[3], threads[1])),
                        max(1, cld(dims[2], threads[2] * items)),
                        max(1, cld(dims[1], threads[3])),
                    )
                else
                    (
                        max(1, cld(last(dims), threads[1])),
                        max(1, cld(prod(Base.front(dims)), threads[2] * items)),
                        1,
                    )
                end
                for (coverage, blocks) in (
                    (Val(true), full), (Val(false), full), (Val(false), (1, 1, 1)),
                )
                    fill!(counts, 0)
                    fill!(errors, 0)
                    kernel, ctx, args = _residency_device_kernel((counts, errors), N, coverage)
                    kernel(ctx, args...; threads, blocks)
                    CUDA.synchronize()
                    @test all(==(1), Array(counts))
                    @test only(Array(errors)) == 0
                end
            end
        end
    end
end

@testset "Native partial-width and singleton launches across ranks" begin
    for dims in (
        (513,), (1,), (257, 17), (257, 33), (257, 1), (1, 129),
        (5, 7, 33), (65, 1, 1), (1, 7, 17), (2, 3, 7, 33), (2, 1, 7, 1),
        (2, 2, 3, 7, 33), (1, 2, 1, 7, 1),
        (2, 2, 2, 3, 7, 33), (1, 2, 1, 3, 7, 1),
    )
        host = reshape(Float32.(1:prod(dims)), dims)
        a = NDArray(host)
        out = similar(a)
        cuNumeric.fuse_broadcast_tree!(
            cuNumeric.AdaptiveOffsets(), out, Base.broadcasted(x -> 2x + 1, a),
        )
        @test Array(out) == 2 .* host .+ 1
        cuNumeric.issue_execution_fence(; block=true)
        cuNumeric.destroy!(out)
        cuNumeric.destroy!(a)
    end
end
