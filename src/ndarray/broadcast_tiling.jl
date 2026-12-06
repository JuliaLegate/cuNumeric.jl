# Rank selects the same traversal in Julia and the native launcher.
# Coverage loops handle capped grids unless complete coverage is proven.
const _BROADCAST_TILE_ITEMS = Int(NATIVE_BROADCAST_TILE_ITEMS)
const _BROADCAST_MAX_GRID_X = Int(NATIVE_CUDA_MAX_GRID_X)
const _BROADCAST_MAX_GRID_YZ = Int(NATIVE_CUDA_MAX_GRID_YZ)

# Prove coverage using the global output shape and minimum block dimensions.
# Local partitions cannot be larger, so this holds on every participating GPU.
# Shapes beyond these conservative limits retain the outer tile-coverage loops.
function _broadcast_grid_fits(dims::Tuple, items::Int)
    items > 0 || return false
    if length(dims) == 1
        return only(dims) <= _BROADCAST_MAX_GRID_X * items
    elseif length(dims) == 3
        return dims[1] <= _BROADCAST_MAX_GRID_YZ &&
               dims[2] <= _BROADCAST_MAX_GRID_YZ * items && dims[3] <= _BROADCAST_MAX_GRID_X
    end
    last(dims) <= _BROADCAST_MAX_GRID_X || return false
    # Minimum block dimensions give a conservative, overflow-safe global proof.
    remaining = _BROADCAST_MAX_GRID_YZ^2 * items
    for extent in Base.front(dims)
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

# Keep each traversal's loop bound constant behind a uniform launch-wide branch.
# Native launch chooses one item only by expanding the grid enough to cover
# the local extent. Otherwise keep the original bounded row tile, including
# capped grids whose remaining work is covered by the existing outer loops.
# A comparison, rather than a division, keeps this uniform per-launch choice cheap.
@inline _broadcast_tile_items(extent::Int, grid_coverage::Int) =
    ifelse(extent <= grid_coverage, 1, _BROADCAST_TILE_ITEMS)

struct TiledBroadcastKernel{S,C}
    inner::S
    coverage::C
end
_always_inline(s::TiledBroadcastKernel) = _always_inline(s.inner)
function _broadcast_launch_spec(spec, dims::Tuple)
    if _broadcast_grid_fits(dims, _BROADCAST_TILE_ITEMS)
        return TiledBroadcastKernel(spec, Val(true))
    end
    return TiledBroadcastKernel(spec, Val(false))
end
function _broadcast_kernel(s::TiledBroadcastKernel, p::FixedOffsets)
    return make_tiled_broadcast_kernel(s.inner, s.inner.rank, p, s.coverage)
end
# Decode an outer-row ordinal in last-dimension-first order. The leading
# coordinate is the remaining quotient: rank 2 therefore needs no division.
@inline _broadcast_outer_coordinates(row::Int, ::Tuple{Int}) = (row,)
@inline function _broadcast_outer_coordinates(row::Int, dims::Tuple)
    index = _bitcast_uint(row - 1)
    extent = _bitcast_uint(last(dims))
    quotient = _bitcast_int(Core.Intrinsics.udiv_int(index, extent))
    remainder = _bitcast_int(Core.Intrinsics.urem_int(index, extent))
    return (_broadcast_outer_coordinates(quotient + 1, Base.front(dims))..., remainder + 1)
end

@inline function _broadcast_outer_rows!(
    spec, args, policy, coverage::Val{C}, ::Val{ITEMS}
) where {C,ITEMS}
    dest = getfield(args, 1)
    @inbounds begin
        dims = size(dest)
        outer_dims = Base.front(dims)
        rows = prod(outer_dims)
        height = Int(CUDACore.blockDim().y)
        # Widen each factor before combining Y and Z; blockDim.z is one.
        tile =
            (Int(CUDACore.blockIdx().y) - 1) +
            (Int(CUDACore.blockIdx().z) - 1) * Int(CUDACore.gridDim().y)
        row_first = tile * height * ITEMS + Int(CUDACore.threadIdx().y)
        col =
            (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
            Int(CUDACore.threadIdx().x)
        while col <= last(dims)
            tile_first = row_first
            while _broadcast_complete(coverage) || tile_first <= rows
                tile_last = min(rows, tile_first + (ITEMS - 1) * height)
                row = tile_first
                while row <= tile_last
                    I = CartesianIndex((_broadcast_outer_coordinates(row, outer_dims)..., col))
                    _broadcast_apply!(spec, args, I, policy)
                    row += height
                end
                _broadcast_complete(coverage) && break
                tile_first +=
                    _broadcast_grid_stride(:y) *
                    Int(CUDACore.gridDim().z) * ITEMS
            end
            _broadcast_complete(coverage) && break
            col += _broadcast_grid_stride(:x)
        end
    end
end

function make_outer_row_broadcast_kernel(spec, policy::FixedOffsets, coverage::Val{C}) where {C}
    @kernel unsafe_indices = true function broadcast_kernel_outer_rows(args...)
        dest = getfield(args, 1)
        extent = prod(Base.front(size(dest)))
        covered = _broadcast_grid_stride(:y) * Int(CUDACore.gridDim().z)
        if _broadcast_tile_items(extent, covered) == 1
            _broadcast_outer_rows!(spec, args, policy, coverage, Val(1))
        else
            _broadcast_outer_rows!(spec, args, policy, coverage, Val(_BROADCAST_TILE_ITEMS))
        end
    end
    return broadcast_kernel_outer_rows
end

# Traversal is shared by single and sibling outputs. Specialize only the work
# at an index; these calls inline into the selected traversal.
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
@inline function _broadcast_linear!(
    spec, args, policy, coverage::Val{C}, ::Val{ITEMS}
) where {C,ITEMS}
    dest = getfield(args, 1)
    @inbounds begin
        width = Int(CUDACore.blockDim().x)
        tile_first =
            (Int(CUDACore.blockIdx().x) - 1) * width * ITEMS +
            Int(CUDACore.threadIdx().x)
        while _broadcast_complete(coverage) || tile_first <= length(dest)
            tile_last = min(length(dest), tile_first + (ITEMS - 1) * width)
            I = tile_first
            while I <= tile_last
                _broadcast_apply!(spec, args, I, policy)
                I += width
            end
            _broadcast_complete(coverage) && break
            tile_first += _broadcast_grid_stride(:x) * ITEMS
        end
    end
end

function make_tiled_broadcast_kernel(
    spec, ::Val{1}, policy::FixedOffsets, coverage::Val{C}
) where {C}
    @kernel unsafe_indices = true function broadcast_kernel_linear_splat(args...)
        dest = getfield(args, 1)
        if _broadcast_tile_items(length(dest), _broadcast_grid_stride(:x)) == 1
            _broadcast_linear!(spec, args, policy, coverage, Val(1))
        else
            _broadcast_linear!(spec, args, policy, coverage, Val(_BROADCAST_TILE_ITEMS))
        end
    end
    return broadcast_kernel_linear_splat
end

function make_tiled_broadcast_kernel(
    spec, ::Val, policy::FixedOffsets, coverage::Val
)
    return make_outer_row_broadcast_kernel(spec, policy, coverage)
end

# Direct 3D coordinates avoid the decoder cost measured for small and
# singleton-heavy arrays. This is a rank specialization, not a second protocol.
@inline function _broadcast_cartesian_3d!(
    spec, args, policy, coverage::Val{C}, ::Val{ITEMS}
) where {C,ITEMS}
    dest = getfield(args, 1)
    @inbounds begin
        height = Int(CUDACore.blockDim().y)
        row_first =
            (Int(CUDACore.blockIdx().y) - 1) * height * ITEMS +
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
                        size(dest, 2), tile_first + (ITEMS - 1) * height
                    )
                    row = tile_first
                    while row <= tile_last
                        I = CartesianIndex(plane, row, col)
                        _broadcast_apply!(spec, args, I, policy)
                        row += height
                    end
                    _broadcast_complete(coverage) && break
                    tile_first += _broadcast_grid_stride(:y) * ITEMS
                end
                _broadcast_complete(coverage) && break
                plane += _broadcast_grid_stride(:z)
            end
            _broadcast_complete(coverage) && break
            col += _broadcast_grid_stride(:x)
        end
    end
end

function make_tiled_broadcast_kernel(
    spec, ::Val{3}, policy::FixedOffsets, coverage::Val{C}
) where {C}
    @kernel unsafe_indices = true function broadcast_kernel_cartesian_3d_splat(args...)
        dest = getfield(args, 1)
        if _broadcast_tile_items(size(dest, 2), _broadcast_grid_stride(:y)) == 1
            _broadcast_cartesian_3d!(spec, args, policy, coverage, Val(1))
        else
            _broadcast_cartesian_3d!(spec, args, policy, coverage, Val(_BROADCAST_TILE_ITEMS))
        end
    end
    return broadcast_kernel_cartesian_3d_splat
end
