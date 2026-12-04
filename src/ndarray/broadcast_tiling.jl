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
    complete = _BROADCAST_TILED_LAUNCH && _broadcast_grid_fits(dims, _BROADCAST_TILE_ITEMS)
    return TiledBroadcastKernel(spec, Val(complete))
end
function _broadcast_kernel(s::TiledBroadcastKernel, p::FixedOffsets)
    return _tiled_broadcast_kernel(s.inner, p, s.coverage)
end
function _broadcast_kernel(s::Union{SingleBroadcastKernel,MultiBroadcastKernel}, p::FixedOffsets)
    return _tiled_broadcast_kernel(s, p, Val(false))
end
function _tiled_broadcast_kernel(s::SingleBroadcastKernel, p::FixedOffsets, coverage)
    bc = Base.Broadcast.Broadcasted(s.f, ())
    return make_tiled_broadcast_kernel(s.rank, bc, s.args, s.static_args, p, coverage)
end
function _tiled_broadcast_kernel(s::MultiBroadcastKernel, p::FixedOffsets, coverage)
    return make_tiled_multi_kernel(
        s.segments, Val(length(s.segments)), s.static_args, s.rank, p, coverage
    )
end

# A single tiled traversal handles every shape. Its outer loops disappear
# during compilation when complete coverage by one tile per block is proven.
function make_tiled_broadcast_kernel(
    ::Val,
    bc::Base.Broadcast.Broadcasted,
    arg_plan,
    static_args,
    policy::FixedOffsets,
    coverage::Val{C},
) where {C}
    f = bc.f
    @kernel unsafe_indices = true function broadcast_kernel_linear_splat(dest, runtime_args...)
        @inbounds begin
            width = Int(CUDACore.blockDim().x)
            tile_first =
                (Int(CUDACore.blockIdx().x) - 1) * width * _BROADCAST_TILE_ITEMS +
                Int(CUDACore.threadIdx().x)
            while _broadcast_complete(coverage) || tile_first <= length(dest)
                tile_last = min(length(dest), tile_first + (_BROADCAST_TILE_ITEMS - 1) * width)
                I = tile_first
                while I <= tile_last
                    args_modified = _materialize_broadcast_args(
                        arg_plan, runtime_args, static_args, I, policy
                    )
                    _broadcast_store!(
                        policy,
                        dest,
                        Base.Broadcast._broadcast_getindex_evalf(f, args_modified...),
                        I,
                    )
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
    ::Val{2},
    bc::Base.Broadcast.Broadcasted,
    arg_plan,
    static_args,
    policy::FixedOffsets,
    coverage::Val{C},
) where {C}
    f = bc.f
    @kernel unsafe_indices = true function broadcast_kernel_cartesian_splat(dest, runtime_args...)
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
    ::Val{3},
    bc::Base.Broadcast.Broadcasted,
    arg_plan,
    static_args,
    policy::FixedOffsets,
    coverage::Val{C},
) where {C}
    f = bc.f
    @kernel unsafe_indices = true function broadcast_kernel_cartesian_3d_splat(
        dest, runtime_args...
    )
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

function make_tiled_multi_kernel(
    segs, ::Val{NOUT}, static_args, ::Val, policy::FixedOffsets, coverage::Val{C}
) where {NOUT,C}
    @kernel unsafe_indices = true function broadcast_kernel_multi_linear(args...)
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
                    _run_segments(
                        segs,
                        _take(args, Val(NOUT)),
                        _drop(args, Val(NOUT)),
                        static_args,
                        (),
                        I,
                        policy,
                    )
                    I += width
                end
                _broadcast_complete(coverage) && break
                tile_first += _broadcast_grid_stride(:x) * _BROADCAST_TILE_ITEMS
            end
        end
    end
    return broadcast_kernel_multi_linear
end

function make_tiled_multi_kernel(
    segs, ::Val{NOUT}, static_args, ::Val{2}, policy::FixedOffsets, coverage::Val{C}
) where {NOUT,C}
    @kernel unsafe_indices = true function broadcast_kernel_multi_2d(args...)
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
                    _broadcast_complete(coverage) && break
                    tile_first += _broadcast_grid_stride(:y) * _BROADCAST_TILE_ITEMS
                end
                _broadcast_complete(coverage) && break
                col += _broadcast_grid_stride(:x)
            end
        end
    end
    return broadcast_kernel_multi_2d
end

function make_tiled_multi_kernel(
    segs, ::Val{NOUT}, static_args, ::Val{3}, policy::FixedOffsets, coverage::Val{C}
) where {NOUT,C}
    @kernel unsafe_indices = true function broadcast_kernel_multi_3d(args...)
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
    return broadcast_kernel_multi_3d
end
