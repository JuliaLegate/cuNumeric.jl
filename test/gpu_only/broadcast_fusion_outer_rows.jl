using cuNumeric, Test, Random
using CUDA: CUDA

# Exercise the production traversal with an atomic visit counter in place of
# the element expression. Small explicit grids test caps without huge arrays.
struct OuterRowVisits end
@inline function cuNumeric._broadcast_apply!(::OuterRowVisits, args, I, policy)
    counts, errors = args
    linear, stride = 1, 1
    for d in 1:length(Tuple(I))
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

function _outer_row_device_kernel(spec, policy, coverage, arrays)
    obj = cuNumeric.make_outer_row_broadcast_kernel(spec, policy, coverage)(
        cuNumeric.CUDACore.CUDAKernels.CUDABackend())
    args = map(CUDA.cudaconvert, arrays)
    _, ctx = cuNumeric._threads_from_occupancy(obj, typeof.(args)...)
    kernel = CUDA.cufunction(obj.f, Tuple{typeof(ctx),typeof.(args)...})
    return kernel, ctx, args
end

@testset "Outer-row traversal visits each element exactly once" begin
    for N in 2:6
        for dims in (ntuple(d -> d == N ? 13 : 3, N),
            ntuple(d -> if d == N
                    5
                elseif d == 1
                    53
                else
                    1
                end, N),
            ntuple(d -> d == 1 ? 0 : 3, N),
            ntuple(d -> d == N ? 0 : 3, N))
            counts = CUDA.zeros(Int32, dims)
            errors = CUDA.zeros(Int32, 1)
            threads = (4, 2, 1)
            complete_grid = (max(1, cld(last(dims), threads[1])),
                max(1, cld(prod(Base.front(dims)), 2 * cuNumeric._BROADCAST_TILE_ITEMS)), 1)
            for (coverage, blocks) in ((Val(true), complete_grid),
                (Val(false), (1, 1, 1)),
                (Val(false), (2, 2, 3)),
                (Val(false), (4, 3, 2)))
                fill!(counts, 0)
                fill!(errors, 0)
                kernel, ctx, args = _outer_row_device_kernel(OuterRowVisits(),
                    cuNumeric.FixedOffsets{Int64}(), coverage, (counts, errors))
                kernel(ctx, args...; threads, blocks)
                CUDA.synchronize()
                @test all(==(1), Array(counts))
                @test only(Array(errors)) == 0
            end
        end
    end
end

_outer_row_affine(x, y) = 2x + y
_outer_row_second(x, y) = 3y - x

function _outer_row_buffer(rng, ::Type{T}, dims, padding; column_major=false) where {T}
    parent_dims = dims .+ padding
    strides = ntuple(
        d -> column_major ? prod(parent_dims[1:(d - 1)]) :
             prod(parent_dims[(d + 1):end]), length(dims))
    offset = sum(strides)
    host = rand(rng, T, prod(parent_dims))
    device = CUDA.CuArray(host)
    ptr = pointer(CUDA.cudaconvert(device)) + offset * sizeof(T)
    desc = cuNumeric.CuStridedDeviceArray(ptr, sizeof(host), dims, strides, prod(dims))
    return (; host, device, desc, offset, strides)
end
function _outer_row_position(buffer, I)
    return buffer.offset + 1 +
           sum((I[d] - 1) * buffer.strides[d] for d in 1:length(Tuple(I)))
end

@testset "Outer-row expressions respect each operand's strides" begin
    rng = MersenneTwister(7281)
    for N in 2:6, T in (Float32, Float64)
        dims = ntuple(d -> if d == N
                17
            elseif d == 2
                1
            else
                3
            end, N)
        a = _outer_row_buffer(rng, T, dims, 2)
        b = _outer_row_buffer(rng, T, dims, 4; column_major=true)
        out = _outer_row_buffer(rng, T, dims, 6)
        out2 = _outer_row_buffer(rng, T, dims, 8; column_major=true)
        plan = (cuNumeric.RuntimeBroadcastArg{1}(), cuNumeric.RuntimeBroadcastArg{2}())
        single = cuNumeric.SingleBroadcastKernel(_outer_row_affine, plan, (), Val(N))
        sibling = cuNumeric.MultiBroadcastKernel(
            ((_outer_row_affine, plan), (_outer_row_second, plan)), (), Val(N))
        expected, expected2 = copy(out.host), copy(out2.host)
        for I in CartesianIndices(dims)
            x, y = a.host[_outer_row_position(a, I)], b.host[_outer_row_position(b, I)]
            expected[_outer_row_position(out, I)] = _outer_row_affine(x, y)
            expected2[_outer_row_position(out2, I)] = _outer_row_second(x, y)
        end
        for policy in (cuNumeric.FixedOffsets{Int32}(), cuNumeric.FixedOffsets{Int64}()),
            coverage in (Val(true), Val(false)), spec in (single, sibling)
            # Keep guards finite; reset only the intended output to NaN.
            initial, initial2 = copy(out.host), copy(out2.host)
            for I in CartesianIndices(dims)
                initial[_outer_row_position(out, I)] = T(NaN)
                initial2[_outer_row_position(out2, I)] = T(NaN)
            end
            copyto!(out.device, initial)
            copyto!(out2.device, initial2)
            arrays =
                spec === single ? (out.desc, a.desc, b.desc) :
                (out.desc, out2.desc, a.desc, b.desc)
            kernel, ctx, args = _outer_row_device_kernel(spec, policy, coverage, arrays)
            blocks = if coverage === Val(true)
                (cld(last(dims), 4), cld(prod(Base.front(dims)), 16), 1)
            else
                (2, 1, 2)
            end
            GC.@preserve a b out out2 begin
                kernel(ctx, args...; threads=(4, 2, 1), blocks)
                CUDA.synchronize()
            end
            @test Array(out.device) ≈ expected
            if spec === sibling
                @test Array(out2.device) ≈ expected2
            end
        end
    end
end
