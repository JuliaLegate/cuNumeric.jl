# Older wrappers may cap the grid. The same tile traversal handles them,
# retaining coverage loops instead of assuming one tile per block is sufficient.
const _BROADCAST_TILED_LAUNCH = isdefined(@__MODULE__, :NATIVE_BROADCAST_TILE_ITEMS)
const _BROADCAST_TILE_ITEMS = _BROADCAST_TILED_LAUNCH ? Int(NATIVE_BROADCAST_TILE_ITEMS) : 8

# Prove coverage using the global output shape and minimum block dimensions.
# Local partitions cannot be larger, so this holds on every participating GPU.
# Shapes beyond these conservative limits retain the outer tile-coverage loops.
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

# Keep the coverage fact in a Val type. Capturing a plain Bool in a KA kernel
# loses that fact during type-only compilation and retains traversal overhead.
@inline _broadcast_complete(::Val{C}) where {C} = C
@inline _broadcast_grid_stride(axis) =
    Int(getproperty(CUDACore.gridDim(), axis)) * Int(getproperty(CUDACore.blockDim(), axis))

struct TiledBroadcastKernel{S,C}
    inner::S
    coverage::C
end
_always_inline(s::TiledBroadcastKernel) = _always_inline(s.inner)
function _broadcast_launch_spec(spec, dims::Tuple)
    if _BROADCAST_TILED_LAUNCH && _broadcast_grid_fits(dims, _BROADCAST_TILE_ITEMS)
        return TiledBroadcastKernel(spec, Val(true))
    end
    return TiledBroadcastKernel(spec, Val(false))
end
function _broadcast_kernel(s::TiledBroadcastKernel, p::FixedOffsets)
    return make_tiled_broadcast_kernel(s.inner, s.inner.rank, p, s.coverage)
end
function _broadcast_kernel(s::Union{SingleBroadcastKernel,MultiBroadcastKernel}, p::FixedOffsets)
    return make_tiled_broadcast_kernel(s, s.rank, p, Val(false))
end

# Traversal is shared by single and sibling outputs. Specialize only the work
# at an index; these calls inline into each of the three rank-specific kernels.
@inline function _broadcast_apply!(s::SingleBroadcastKernel, args, I, policy)
    values = _materialize_broadcast_args(s.args, Base.tail(args), s.static_args, I, policy)
    return _broadcast_store!(
        policy, getfield(args, 1), Base.Broadcast._broadcast_getindex_evalf(s.f, values...), I
    )
end
@inline function _broadcast_apply!(s::MultiBroadcastKernel, args, I, policy)
    nout = Val(length(s.segments))
    return _run_segments(
        s.segments, _take(args, nout), _drop(args, nout), s.static_args, (), I, policy
    )
end

# The outer coverage loops disappear when one tile per block is sufficient.
function make_tiled_broadcast_kernel(
    spec, ::Val, policy::FixedOffsets, coverage::Val{C}
) where {C}
    @kernel unsafe_indices = true function broadcast_kernel_linear_splat(args...)
        dest = getfield(args, 1)
        @inbounds begin
            width = Int(CUDACore.blockDim().x)
            tile_first =
                (Int(CUDACore.blockIdx().x) - 1) * width * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().x)
            while _broadcast_complete(coverage) || tile_first <= length(dest)
                tile_last = min(length(dest), tile_first + (_BROADCAST_TILE_ITEMS - 1) * width)
                I = tile_first
                while I <= tile_last
                    _broadcast_apply!(spec, args, I, policy)
                    I += width
                end
                _broadcast_complete(coverage) && break
                tile_first += _broadcast_grid_stride(:x) * _BROADCAST_TILE_ITEMS
            end
        end
    end
    return broadcast_kernel_linear_splat
end

function make_tiled_broadcast_kernel(
    spec, ::Val{2}, policy::FixedOffsets, coverage::Val{C}
) where {C}
    @kernel unsafe_indices = true function broadcast_kernel_cartesian_splat(args...)
        dest = getfield(args, 1)
        @inbounds begin
            height = Int(CUDACore.blockDim().y)
            row_first =
                (Int(CUDACore.blockIdx().y) - 1) * height * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().y)
            col =
                (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
                Int(CUDACore.threadIdx().x)
            while col <= size(dest, 2)
                tile_first = row_first
                while _broadcast_complete(coverage) || tile_first <= size(dest, 1)
                    tile_last = min(
                        size(dest, 1), tile_first + (_BROADCAST_TILE_ITEMS - 1) * height
                    )
                    row = tile_first
                    while row <= tile_last
                        I = CartesianIndex(row, col)
                        _broadcast_apply!(spec, args, I, policy)
                        row += height
                    end
                    _broadcast_complete(coverage) && break
                    tile_first += _broadcast_grid_stride(:y) * _BROADCAST_TILE_ITEMS
                end
                _broadcast_complete(coverage) && break
                col += _broadcast_grid_stride(:x)
            end
        end
    end
    return broadcast_kernel_cartesian_splat
end

function make_tiled_broadcast_kernel(
    spec, ::Val{3}, policy::FixedOffsets, coverage::Val{C}
) where {C}
    @kernel unsafe_indices = true function broadcast_kernel_cartesian_3d_splat(args...)
        dest = getfield(args, 1)
        @inbounds begin
            height = Int(CUDACore.blockDim().y)
            row_first =
                (Int(CUDACore.blockIdx().y) - 1) * height * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().y)
            plane_first =
                (Int(CUDACore.blockIdx().z) - 1) * Int(CUDACore.blockDim().z) +
                Int(CUDACore.threadIdx().z)
            col =
                (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
                Int(CUDACore.threadIdx().x)
            while col <= size(dest, 3)
                plane = plane_first
                while plane <= size(dest, 1)
                    tile_first = row_first
                    while _broadcast_complete(coverage) || tile_first <= size(dest, 2)
                        tile_last = min(
                            size(dest, 2), tile_first + (_BROADCAST_TILE_ITEMS - 1) * height
                        )
                        row = tile_first
                        while row <= tile_last
                            I = CartesianIndex(plane, row, col)
                            _broadcast_apply!(spec, args, I, policy)
                            row += height
                        end
                        _broadcast_complete(coverage) && break
                        tile_first += _broadcast_grid_stride(:y) * _BROADCAST_TILE_ITEMS
                    end
                    _broadcast_complete(coverage) && break
                    plane += _broadcast_grid_stride(:z)
                end
                _broadcast_complete(coverage) && break
                col += _broadcast_grid_stride(:x)
            end
        end
    end
    return broadcast_kernel_cartesian_3d_splat
end
