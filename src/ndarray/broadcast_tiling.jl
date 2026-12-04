# The native launcher exports its tile width. Older wrappers retain the
# original grid-stride kernels: a capped grid cannot cover one tile per block.
const _BROADCAST_TILE_ITEMS = if isdefined(@__MODULE__, :NATIVE_BROADCAST_TILE_ITEMS)
    Int(NATIVE_BROADCAST_TILE_ITEMS)
else
    0
end

# Prove coverage using the global output shape and minimum block dimensions.
# Local partitions cannot be larger, so this holds on every participating GPU.
# Shapes beyond these conservative limits keep the original grid-stride loops.
function _broadcast_grid_fits(dims::Tuple, items::Int)
    items > 0 || return false
    if length(dims) == 2
        return dims[1] <= 65535 * items && dims[2] <= 2147483647
    elseif length(dims) == 3
        return dims[1] <= 65535 && dims[2] <= 65535 * items && dims[3] <= 2147483647
    end
    # Checked division avoids overflow even for synthetic shape-only tests.
    remaining = 2147483647 * items
    for extent in dims
        extent == 0 && return true
        extent > remaining && return false
        remaining = div(remaining, extent)
    end
    return true
end

# The type separates tiled and grid-stride variants in the compilation cache.
struct TiledBroadcastKernel{S}
    inner::S
end
_always_inline(s::TiledBroadcastKernel) = _always_inline(s.inner)
function _broadcast_launch_spec(spec, dims::Tuple)
    return _broadcast_grid_fits(dims, _BROADCAST_TILE_ITEMS) ? TiledBroadcastKernel(spec) : spec
end
function _broadcast_kernel(s::TiledBroadcastKernel, p::FixedOffsets)
    return _tiled_broadcast_kernel(s.inner, p)
end
function _tiled_broadcast_kernel(s::SingleBroadcastKernel, p::FixedOffsets)
    bc = Base.Broadcast.Broadcasted(s.f, ())
    return make_tiled_broadcast_kernel(s.rank, bc, s.args, s.static_args, p)
end
function _tiled_broadcast_kernel(s::MultiBroadcastKernel, p::FixedOffsets)
    return make_tiled_multi_kernel(s.segments, Val(length(s.segments)), s.static_args, s.rank, p)
end

# Each thread reuses its argument setup for a small neighboring tile. When
# coverage is proven above, no outer grid-stride loops or indices are needed.
function make_tiled_broadcast_kernel(
    ::Val, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    f = bc.f
    @kernel unsafe_indices = true function broadcast_kernel_tiled_1d(dest, runtime_args...)
        @inbounds begin
            width = Int(CUDACore.blockDim().x)
            I =
                (Int(CUDACore.blockIdx().x) - 1) * width * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().x)
            last = min(length(dest), I + (_BROADCAST_TILE_ITEMS - 1) * width)
            while I <= last
                args_modified = _materialize_broadcast_args(
                    arg_plan, runtime_args, static_args, I, policy
                )
                _broadcast_store!(
                    policy, dest, Base.Broadcast._broadcast_getindex_evalf(f, args_modified...), I
                )
                I += width
            end
        end
    end
    return broadcast_kernel_tiled_1d
end

function make_tiled_broadcast_kernel(
    ::Val{2}, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    f = bc.f
    @kernel unsafe_indices = true function broadcast_kernel_tiled_2d(dest, runtime_args...)
        @inbounds begin
            height = Int(CUDACore.blockDim().y)
            row =
                (Int(CUDACore.blockIdx().y) - 1) * height * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().y)
            col =
                (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
                Int(CUDACore.threadIdx().x)
            last = min(size(dest, 1), row + (_BROADCAST_TILE_ITEMS - 1) * height)
            if col <= size(dest, 2)
                while row <= last
                    I = CartesianIndex(row, col)
                    args_modified = _materialize_broadcast_args(
                        arg_plan, runtime_args, static_args, I, policy
                    )
                    _broadcast_store!(
                        policy,
                        dest,
                        Base.Broadcast._broadcast_getindex_evalf(f, args_modified...),
                        I,
                    )
                    row += height
                end
            end
        end
    end
    return broadcast_kernel_tiled_2d
end

function make_tiled_broadcast_kernel(
    ::Val{3}, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    f = bc.f
    @kernel unsafe_indices = true function broadcast_kernel_tiled_3d(dest, runtime_args...)
        @inbounds begin
            height = Int(CUDACore.blockDim().y)
            row =
                (Int(CUDACore.blockIdx().y) - 1) * height * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().y)
            plane =
                (Int(CUDACore.blockIdx().z) - 1) * Int(CUDACore.blockDim().z) +
                Int(CUDACore.threadIdx().z)
            col =
                (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
                Int(CUDACore.threadIdx().x)
            last = min(size(dest, 2), row + (_BROADCAST_TILE_ITEMS - 1) * height)
            if plane <= size(dest, 1) && col <= size(dest, 3)
                while row <= last
                    I = CartesianIndex(plane, row, col)
                    args_modified = _materialize_broadcast_args(
                        arg_plan, runtime_args, static_args, I, policy
                    )
                    _broadcast_store!(
                        policy,
                        dest,
                        Base.Broadcast._broadcast_getindex_evalf(f, args_modified...),
                        I,
                    )
                    row += height
                end
            end
        end
    end
    return broadcast_kernel_tiled_3d
end

function make_tiled_multi_kernel(
    segs, ::Val{NOUT}, static_args, ::Val, policy::FixedOffsets
) where {NOUT}
    @kernel unsafe_indices = true function broadcast_kernel_tiled_multi_1d(args...)
        dest = getfield(args, 1)
        @inbounds begin
            width = Int(CUDACore.blockDim().x)
            I =
                (Int(CUDACore.blockIdx().x) - 1) * width * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().x)
            last = min(length(dest), I + (_BROADCAST_TILE_ITEMS - 1) * width)
            while I <= last
                _run_segments(
                    segs, _take(args, Val(NOUT)), _drop(args, Val(NOUT)), static_args, (), I, policy
                )
                I += width
            end
        end
    end
    return broadcast_kernel_tiled_multi_1d
end

function make_tiled_multi_kernel(
    segs, ::Val{NOUT}, static_args, ::Val{2}, policy::FixedOffsets
) where {NOUT}
    @kernel unsafe_indices = true function broadcast_kernel_tiled_multi_2d(args...)
        dest = getfield(args, 1)
        @inbounds begin
            height = Int(CUDACore.blockDim().y)
            row =
                (Int(CUDACore.blockIdx().y) - 1) * height * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().y)
            col =
                (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
                Int(CUDACore.threadIdx().x)
            last = min(size(dest, 1), row + (_BROADCAST_TILE_ITEMS - 1) * height)
            if col <= size(dest, 2)
                while row <= last
                    I = CartesianIndex(row, col)
                    _run_segments(
                        segs,
                        _take(args, Val(NOUT)),
                        _drop(args, Val(NOUT)),
                        static_args,
                        (),
                        I,
                        policy,
                    )
                    row += height
                end
            end
        end
    end
    return broadcast_kernel_tiled_multi_2d
end

function make_tiled_multi_kernel(
    segs, ::Val{NOUT}, static_args, ::Val{3}, policy::FixedOffsets
) where {NOUT}
    @kernel unsafe_indices = true function broadcast_kernel_tiled_multi_3d(args...)
        dest = getfield(args, 1)
        @inbounds begin
            height = Int(CUDACore.blockDim().y)
            row =
                (Int(CUDACore.blockIdx().y) - 1) * height * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().y)
            plane =
                (Int(CUDACore.blockIdx().z) - 1) * Int(CUDACore.blockDim().z) +
                Int(CUDACore.threadIdx().z)
            col =
                (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
                Int(CUDACore.threadIdx().x)
            last = min(size(dest, 2), row + (_BROADCAST_TILE_ITEMS - 1) * height)
            if plane <= size(dest, 1) && col <= size(dest, 3)
                while row <= last
                    I = CartesianIndex(plane, row, col)
                    _run_segments(
                        segs,
                        _take(args, Val(NOUT)),
                        _drop(args, Val(NOUT)),
                        static_args,
                        (),
                        I,
                        policy,
                    )
                    row += height
                end
            end
        end
    end
    return broadcast_kernel_tiled_multi_3d
end
