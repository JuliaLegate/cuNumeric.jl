
struct RuntimeBroadcastArg{J} end
struct StaticBroadcastArg{J} end

Base.@propagate_inbounds @inline _gpu_broadcast_getindex(p::FixedOffsets, x, I) =
    Base.Broadcast._broadcast_getindex(x, I)
Base.@propagate_inbounds _gpu_broadcast_getindex(p::FixedOffsets, x::Number, I) = x
Base.@propagate_inbounds @inline _gpu_broadcast_getindex(
    p::FixedOffsets, x::CuStridedDeviceArray, I
) =
    _broadcast_load(p, x, I)

Base.@propagate_inbounds @inline function _materialize_broadcast_arg(
    ::RuntimeBroadcastArg{J},
    runtime_args,
    static_args,
    I, policy::FixedOffsets,
) where {J}
    arg = getfield(runtime_args, J)
    return @inbounds _gpu_broadcast_getindex(policy, arg, I)
end

Base.@propagate_inbounds @inline function _materialize_broadcast_arg(
    ::StaticBroadcastArg{J},
    runtime_args,
    static_args,
    I, policy::FixedOffsets,
) where {J}
    return getfield(static_args, J)
end

Base.@propagate_inbounds @inline function _materialize_broadcast_args(
    ::Tuple{},
    runtime_args,
    static_args,
    I, policy::FixedOffsets,
)
    return ()
end

Base.@propagate_inbounds @inline function _materialize_broadcast_args(
    plan::Tuple,
    runtime_args,
    static_args,
    I, policy::FixedOffsets,
)
    head = getfield(plan, 1)
    tail = Base.tail(plan)

    return (
        @inbounds(_materialize_broadcast_arg(head, runtime_args, static_args, I, policy)),
        @inbounds(_materialize_broadcast_args(tail, runtime_args, static_args, I, policy))...,
    )
end

_is_runtime_broadcast_arg(x::NDArray) = true
_is_runtime_broadcast_arg(x::Base.Broadcast.Extruded) = true
_is_runtime_broadcast_arg(x::Number) = true
_is_runtime_broadcast_arg(x) = false

function _check_static_broadcast_arg(x)
    isbits(x) || throw(
        ArgumentError(
            "Broadcast fusion cannot statically capture non-isbits broadcast leaf " *
            "$(repr(x)) of type $(typeof(x))",
        ),
    )

    # Static leaves are captured by the kernel closure, which the launcher does
    # not pass to the device; only zero-size values (functions, `Val`) are safe.
    # TODO pass isbits values such as structs as runtime scalars; the C++
    # launcher would need to align each scalar in the argument buffer.
    sizeof(x) == 0 || throw(
        ArgumentError(
            "Broadcast fusion cannot pass $(repr(x)) of type $(typeof(x)) to the GPU " *
            "kernel; pass numbers or NDArrays instead",
        ),
    )
    return nothing
end

function _push_static_arg!(static_args, arg_plan, x)
    _check_static_broadcast_arg(x)
    push!(static_args, x)
    push!(arg_plan, StaticBroadcastArg{length(static_args)}())
    return nothing
end

# Preserve the types and positions of heterogeneous leaves throughout planning.
# Numeric values stay runtime arguments, including numbers wrapped in Ref.
_shift_runtime_arg(::RuntimeBroadcastArg{J}) where {J} = RuntimeBroadcastArg{J + 1}()
_shift_runtime_arg(arg::StaticBroadcastArg) = arg
_shift_static_arg(::StaticBroadcastArg{J}) where {J} = StaticBroadcastArg{J + 1}()
_shift_static_arg(arg::RuntimeBroadcastArg) = arg

split_broadcast_args_for_kernel(::Tuple{}) = ((), (), ())

function split_broadcast_args_for_kernel(args::Tuple)
    arg = first(args)
    value = arg isa Base.RefValue ? arg[] : arg
    is_runtime = arg isa Base.RefValue ? value isa Number : _is_runtime_broadcast_arg(arg)

    if is_runtime
        runtime_args, static_args, arg_plan = split_broadcast_args_for_kernel(Base.tail(args))
        return (
            (value, runtime_args...), static_args,
            (RuntimeBroadcastArg{1}(), map(_shift_runtime_arg, arg_plan)...),
        )
    end

    if arg isa Base.RefValue || isbits(arg)
        _check_static_broadcast_arg(value)
        runtime_args, static_args, arg_plan = split_broadcast_args_for_kernel(Base.tail(args))
        return (
            runtime_args, (value, static_args...),
            (StaticBroadcastArg{1}(), map(_shift_static_arg, arg_plan)...),
        )
    end

    return throw(
        ArgumentError(
            "Broadcast fusion does not know how to lower argument " *
            "$(repr(arg)) of type $(typeof(arg))",
        ),
    )
end

##############

@inline function _broadcast_linear_work_id()
    return (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
           Int(CUDACore.threadIdx().x)
end

# Widen before multiplying. C++ caps the grid; loops must still visit every element.
@inline _broadcast_grid_stride(axis) =
    Int(getproperty(CUDACore.gridDim(), axis)) * Int(getproperty(CUDACore.blockDim(), axis))

function make_linear_kernel(
    dest, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    f = bc.f

    @kernel unsafe_indices = true function broadcast_kernel_linear_splat(dest, runtime_args...)
        I = _broadcast_linear_work_id()
        while I <= length(dest)
            @inbounds args_modified = _materialize_broadcast_args(
                arg_plan, runtime_args, static_args, I, policy
            )
            @inbounds _broadcast_store!(
                policy, dest, Base.Broadcast._broadcast_getindex_evalf(f, args_modified...), I
            )
            I += _broadcast_grid_stride(:x)
        end
    end

    return broadcast_kernel_linear_splat
end

@inline function _broadcast_cartesian_work_id()
    row =
        (Int(CUDACore.blockIdx().y) - 1) * Int(CUDACore.blockDim().y) +
        Int(CUDACore.threadIdx().y)
    col =
        (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
        Int(CUDACore.threadIdx().x)
    return CartesianIndex(row, col)
end

function make_cartesian_kernel(
    dest, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    f = bc.f

    @kernel unsafe_indices = true function broadcast_kernel_cartesian_splat(
        dest, runtime_args...
    )
        start = _broadcast_cartesian_work_id()
        I = start
        while I[2] <= size(dest, 2)
            while I[1] <= size(dest, 1)
                @inbounds args_modified = _materialize_broadcast_args(
                    arg_plan, runtime_args, static_args, I, policy
                )
                @inbounds _broadcast_store!(
                    policy, dest, Base.Broadcast._broadcast_getindex_evalf(f, args_modified...), I
                )
                I += CartesianIndex(_broadcast_grid_stride(:y), 0)
            end
            I = CartesianIndex(start[1], I[2] + _broadcast_grid_stride(:x))
        end
    end

    return broadcast_kernel_cartesian_splat
end

@inline function _broadcast_cartesian_work_id_3d()
    i =
        (Int(CUDACore.blockIdx().z) - 1) * Int(CUDACore.blockDim().z) +
        Int(CUDACore.threadIdx().z)
    j =
        (Int(CUDACore.blockIdx().y) - 1) * Int(CUDACore.blockDim().y) +
        Int(CUDACore.threadIdx().y)
    k =
        (Int(CUDACore.blockIdx().x) - 1) * Int(CUDACore.blockDim().x) +
        Int(CUDACore.threadIdx().x)
    return CartesianIndex(i, j, k)
end

function make_cartesian_kernel_3d(
    dest, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    f = bc.f

    @kernel unsafe_indices = true function broadcast_kernel_cartesian_3d_splat(
        dest, runtime_args...
    )
        start = _broadcast_cartesian_work_id_3d()
        I = start
        while I[3] <= size(dest, 3)
            while I[2] <= size(dest, 2)
                while I[1] <= size(dest, 1)
                    @inbounds args_modified = _materialize_broadcast_args(
                        arg_plan, runtime_args, static_args, I, policy
                    )
                    @inbounds _broadcast_store!(policy, dest,
                        Base.Broadcast._broadcast_getindex_evalf(
                            f, args_modified...
                        ), I)
                    I += CartesianIndex(_broadcast_grid_stride(:z), 0, 0)
                end
                I = CartesianIndex(start[1], I[2] + _broadcast_grid_stride(:y), I[3])
            end
            I = CartesianIndex(start[1], start[2], I[3] + _broadcast_grid_stride(:x))
        end
    end

    return broadcast_kernel_cartesian_3d_splat
end

function make_broadcast_kernel(
    dest::Val{2}, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    return make_cartesian_kernel(dest, bc, arg_plan, static_args, policy)
end

function make_broadcast_kernel(
    dest::Val{3}, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    return make_cartesian_kernel_3d(dest, bc, arg_plan, static_args, policy)
end

function make_broadcast_kernel(
    dest, bc::Base.Broadcast.Broadcasted, arg_plan, static_args, policy::FixedOffsets
)
    return make_linear_kernel(dest, bc, arg_plan, static_args, policy)
end

# Every NDArray leaf must match `dest` shape. Shape-mismatched broadcasts
# (e.g. matrix .+ vector) are handled by the unfused path.
#
# Slice views are allowed: RunPTXBroadcastTask packs their element strides.
@inline _can_fuse_linear_broadcast_leaf(dest, ::Number) = true
@inline _can_fuse_linear_broadcast_leaf(dest, ::Base.RefValue) = true
@inline function _can_fuse_linear_broadcast_leaf(dest, x::NDArray)
    return size(x) == size(dest)
end
@inline function _can_fuse_linear_broadcast_leaf(dest, x::Base.Broadcast.Extruded)
    return _can_fuse_linear_broadcast_leaf(dest, x.x)
end
@inline function _can_fuse_linear_broadcast_leaf(dest, bc::Base.Broadcast.Broadcasted)
    return _can_fuse_linear_broadcast_args(dest, bc.args)
end
@inline _can_fuse_linear_broadcast_leaf(dest, @nospecialize(x)) = false

@inline _can_fuse_linear_broadcast_args(dest, ::Tuple{}) = true
@inline function _can_fuse_linear_broadcast_args(dest, args::Tuple)
    return _can_fuse_linear_broadcast_leaf(dest, getfield(args, 1)) &&
           _can_fuse_linear_broadcast_args(dest, Base.tail(args))
end

"""
Return true when same-shaped broadcast fusion is safe for `bc` into `dest`.

Requires every NDArray leaf to have the same size as `dest`. Scalars / RefValues
are allowed. Unknown leaf types refuse fusion (fall back to unfused).

Also refuses 0-d destinations: `RunPTXBroadcastTask` only supports dims in
`[1, 6]`; 0-d falls back to the unfused path.
"""
@inline function can_fuse_linear_broadcast(dest::NDArray, bc::Base.Broadcast.Broadcasted)
    # Device-side launch dims require at least one dimension.
    ndims(dest) >= 1 || return false
    return _can_fuse_linear_broadcast_leaf(dest, bc)
end

# Same-shaped operands do not need Broadcast's dynamic index projection.
#
# Size-1 dimensions are special: Broadcast marks them `keeps=false` even when the
# leaf shape matches `dest` (e.g. length-1 vectors). Linear `I` is still valid in
# that case because the dimension only has index 1.
@inline function _extruded_ok_for_fusion(x::Base.Broadcast.Extruded)
    keeps = x.keeps
    for i in eachindex(keeps)
        if !keeps[i] && size(x.x, i) != 1
            return false
        end
    end
    return true
end

@inline function _unwrap_fusion_arg(x::Base.Broadcast.Extruded)
    if _extruded_ok_for_fusion(x)
        return x.x
    end
    throw(
        ArgumentError(
            "Broadcast fusion does not support shape-mismatched " *
            "Extruded arguments; use the unfused broadcast path",
        ),
    )
end
@inline _unwrap_fusion_arg(x) = x
@inline _unwrap_fusion_args(args::Tuple) = _unwrap_fusion_arg.(args)

# `Broadcast.flatten` discards the result types of nested scalar-only nodes.
# Materialize those nodes first so an explicit conversion such as
# `Float32.(1.0)` reaches runtime-argument alignment as a `Float32` scalar.
@inline _fold_fused_scalar_broadcasts(x) = x
@inline function _fold_fused_scalar_broadcasts(
    bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle{0}}
)
    args = map(_fold_fused_scalar_broadcasts, bc.args)
    scalar_bc = Base.Broadcast.Broadcasted(bc.style, bc.f, args, bc.axes)
    return Base.Broadcast.materialize(scalar_bc)
end
@inline function _fold_fused_scalar_broadcasts(bc::Base.Broadcast.Broadcasted)
    args = map(_fold_fused_scalar_broadcasts, bc.args)
    return Base.Broadcast.Broadcasted(bc.style, bc.f, args, bc.axes)
end

# Host-side scalar alignment for fusion — same as unfused
# `T_IN = __my_promote_type(...); unchecked_promote_arr.(args, T_IN)`, but
# `unchecked_promote_scalar` keeps Numbers as scalars for the PTX arg buffer.
#
# Must run on the host *before* `_broadcast_plan` so the PTX cache key sees the
# promoted scalar types. `a .^ 2` is unaffected: `Val{N}` is static; op-aware
# checks stay in pre-flatten `_assert_fused_broadcast_promotion`.
function _align_fused_runtime_args(runtime_args::Tuple)
    isempty(runtime_args) && return runtime_args
    all(a -> !(a isa Number), runtime_args) && return runtime_args
    numeric_types = filter(T -> T <: Number, map(eltype, runtime_args))
    isempty(numeric_types) && return runtime_args
    T_IN = __my_promote_type(numeric_types...)
    return _align_fused_runtime_args(runtime_args, T_IN)
end

# Capture the target as a type parameter: capturing the DataType value in the
# map closure loses scalar return-type inference on Julia 1.10.
function _align_fused_runtime_args(runtime_args::Tuple, ::Type{T}) where {T}
    return map(a -> unchecked_promote_scalar(a, T), runtime_args)
end

cudevice_array_offset(::Type{T}) where {T<:CuStridedDeviceArray} = 0
cudevice_array_offset(::Type{T}) where {T<:Base.Broadcast.Extruded} = Int(fieldoffset(T, 1))

stores_cudevicearray(::Type{T}) where {T<:CuStridedDeviceArray} = true
stores_cudevicearray(::Type{T}) where {T<:Base.Broadcast.Extruded} = true
stores_cudevicearray(::Type{T}) where {T<:Number} = false
stores_cudevicearray(::Type{T}) where {T<:Bool} = false

function stores_cudevicearray(::Type{T}) where {T}
    return throw(error("Broadcast fusion. Don't know what to do with type: $T"))
end

function find_cudevicearray_offsets_and_indices(::Type{BC_ARGS}) where {BC_ARGS}
    offsets = Vector{Int}()
    indices = Vector{Int}()
    for (i, T) in enumerate(fieldtypes(BC_ARGS))
        if stores_cudevicearray(T)
            offset = fieldoffset(BC_ARGS, i) + cudevice_array_offset(T)
            push!(offsets, offset)
            push!(indices, i)
        end
    end
    return tuple(offsets...), tuple(indices...)
end

function find_scalar_offsets_and_indices(::Type{BC_ARGS}) where {BC_ARGS}
    offsets = Vector{Int}()
    indices = Vector{Int}()
    for (i, T) in enumerate(fieldtypes(BC_ARGS))
        if (T <: Number)
            offset = fieldoffset(BC_ARGS, i)
            push!(offsets, offset)
            push!(indices, i)
        end
    end
    return tuple(offsets...), tuple(indices...)
end

get_ndarray(x::T) where {T<:NDArray} = x
get_ndarray(x::T) where {T<:Base.Broadcast.Extruded} = x.x
get_ndarray(x::T) where {T} = throw(error("Broadcast fusion. Don't know what to do with type: $T"))

"""
Host-side occupancy probe: return a thread *budget* and a minimal KA `ctx` for
PTX compilation. Final blocks/threads are chosen in `RunPTXBroadcastTask` from
each GPU's local `PhysicalArray` shape.
"""
function _threads_from_occupancy(
    obj::KA.Kernel{CUDACore.CUDAKernels.CUDABackend},
    ::Type{DEST_T},
    ARG_TYPES...;
    ndrange=(1024,),
    always_inline=KA.backend(obj).always_inline,
) where {DEST_T}
    backend = KA.backend(obj)

    # Compile-time iterspace only — not used for multi-GPU launch coverage.
    ndrange, workgroupsize, iterspace, dynamic = KA.launch_config(obj, ndrange, nothing)
    ctx = KA.mkcontext(obj, ndrange, iterspace)

    maxthreads =
        if KA.workgroupsize(obj) <: KA.StaticSize
            prod(KA.get(KA.workgroupsize(obj)))
        else
            nothing
        end

    tt = Base.to_tuple_type((typeof(ctx), DEST_T, ARG_TYPES...))
    host_kernel = CUDACore.cufunction(
        obj.f,
        tt;
        kernel=true,
        maxthreads=maxthreads,
        always_inline,
    )
    config = CUDACore.launch_configuration(host_kernel.fun; max_threads=prod(ndrange))
    threads = Int(config.threads)

    # Bake ctx workitems to the occupancy budget so KA metadata stays consistent
    # with the thread count we pass to the device as a budget.
    workgroupsize = CUDACore.CUDAKernels.threads_to_workgroupsize(threads, ndrange)
    iterspace, dynamic = KA.partition(obj, ndrange, workgroupsize)
    ctx = KA.mkcontext(obj, ndrange, iterspace)
    threads = length(KA.workitems(iterspace))

    return threads, ctx
end

"""
    get_ptx(obj, DEST_T, arg_types...) -> (ptx, threads, ctx)

Compile a KA CUDA kernel using types only and choose an occupancy thread budget.
"""
function get_ptx(
    obj::KA.Kernel{CUDACore.CUDAKernels.CUDABackend},
    ::Type{DEST_T},
    arg_types...;
    always_inline=KA.backend(obj).always_inline,
) where {DEST_T}
    threads, ctx = _threads_from_occupancy(obj, DEST_T, arg_types...; always_inline)
    threads == 0 && return "", 0, ctx

    buf = IOBuffer()
    _emit_compatible_ptx(buf, obj.f, (typeof(ctx), DEST_T, arg_types...); always_inline)

    return String(take!(buf)), threads, ctx
end

# Descriptions contain computation identity only, never arrays or scalar values.
struct SingleBroadcastKernel{F,P,S,N}
    f::F
    args::P
    static_args::S
    rank::Val{N}
end
struct MultiBroadcastKernel{S,A,N}
    segments::S
    static_args::A
    rank::Val{N}
end

function _broadcast_kernel(s::SingleBroadcastKernel, p::FixedOffsets)
    bc = Base.Broadcast.Broadcasted(s.f, ())
    return make_broadcast_kernel(s.rank, bc, s.args, s.static_args, p)
end
function _broadcast_kernel(s::MultiBroadcastKernel, p::FixedOffsets)
    return make_multi_output_kernel(s.segments, Val(length(s.segments)), s.static_args, s.rank, p)
end
_always_inline(::SingleBroadcastKernel) = false
_always_inline(::MultiBroadcastKernel) = true

include("broadcast_tiling.jl")

const _BROADCAST_PLAN_CACHE = Dict{Any,Any}()
const _BROADCAST_VARIANT_CACHE = Dict{Any,Any}()
const _BROADCAST_CACHE_LOCK = ReentrantLock()

function _compile_broadcast(spec, argtypes, policy::FixedOffsets)
    obj = _broadcast_kernel(spec, policy)(CUDACore.CUDAKernels.CUDABackend())
    ptx, threads, ctx = try
        get_ptx(obj, argtypes...; always_inline=_always_inline(spec))
    catch err
        err isa InterruptException && rethrow()
        error("GPU broadcast function failed to fuse: $(sprint(showerror, err))")
    end
    orig = extract_kernel_name(ptx)
    name = orig * "_" * string(hash(ptx); base=16)
    ptx_task(replace(ptx, orig => name), name)
    return CompiledBroadcast(CUDATask(name, argtypes), ctx, threads)
end

# Called only on a plan miss, under the same lock. Fixed variants are shared
# between plans so default-then-aggressive compiles the wide kernel only once.
function _broadcast_variant(spec, argtypes, policy::FixedOffsets)
    key = (typeof(spec), argtypes, typeof(policy))
    return get!(_BROADCAST_VARIANT_CACHE, key) do
        return _compile_broadcast(spec, argtypes, policy)
    end
end
function _build_broadcast_plan(spec, argtypes, p::FixedOffsets)
    return FixedBroadcastPlan(_broadcast_variant(spec, argtypes, p))
end
function _build_broadcast_plan(spec, argtypes, ::AdaptiveOffsets)
    _require_adaptive_broadcast_wrapper()
    return AdaptiveBroadcastPlan(
        _broadcast_variant(spec, argtypes, FixedOffsets{Int64}()),
        _broadcast_variant(spec, argtypes, FixedOffsets{Int32}()),
    )
end

_has_struct_storage(::Any) = false
_has_struct_storage(a::NDArray) = _struct_storage_type(eltype(a))
_has_struct_storage(a::Base.Broadcast.Extruded) = _has_struct_storage(a.x)
_effective_offset_policy(p::FixedOffsets, arrays) = p
function _effective_offset_policy(p::AdaptiveOffsets, arrays)
    return any(_has_struct_storage, arrays) ? FixedOffsets{Int64}() : p
end

function _broadcast_plan(spec, arrays::Tuple, policy::BroadcastOffsetPolicy)
    policy = _effective_offset_policy(policy, arrays)
    spec = _broadcast_launch_spec(spec, size(first(arrays)))
    argtypes = map(map_cuda_type, typeof.(arrays))
    key = (typeof(spec), argtypes, typeof(policy))
    lock(_BROADCAST_CACHE_LOCK) do
        return get!(_BROADCAST_PLAN_CACHE, key) do
            return _build_broadcast_plan(spec, argtypes, policy)
        end
    end
end

# Fused-broadcast introspection. Set `cuNumeric.BCAST_FUSION_DEBUG[] = true` to
# dump each kernel's expr/inputs/scalars/launch geometry before launch.
const BCAST_FUSION_DEBUG = Ref(false)

_fname(f::Function) = string(nameof(f))
_fname(@nospecialize(f)) = string(f)

# Reconstruct the op tree; call before `flatten`, while nesting mirrors the source.
function _bcast_tree_str(leaf_name, bc::Base.Broadcast.Broadcasted)
    args = (_bcast_tree_str(leaf_name, arg) for arg in bc.args)
    return string(_fname(bc.f), "(", join(args, ", "), ")")
end
_bcast_tree_str(leaf_name, x::Base.Broadcast.Extruded) = _bcast_tree_str(leaf_name, x.x)
_bcast_tree_str(leaf_name, x) = leaf_name(x)

function _bcast_tree_str(bc::Base.Broadcast.Broadcasted)
    return _bcast_tree_str(bc) do x
        x isa NDArray && return "NDArray"
        x isa Number && return repr(x)
        x isa Base.RefValue && return string("^", repr(x[]))
        return string("<", typeof(x), ">")
    end
end

function _bcast_runtime_tree_str(
    bc::Base.Broadcast.Broadcasted, ndarray_to_input_idx, actual_scalars=nothing
)
    scalar_idx = 0
    return _bcast_tree_str(bc) do x
        if x isa NDArray
            input_idx = get(ndarray_to_input_idx, objectid(x), nothing)
            return input_idx === nothing ? "NDArray" : "input{$input_idx}"
        end

        if x isa Number
            idx = scalar_idx
            scalar_idx += 1
            value = isnothing(actual_scalars) ? x : actual_scalars[idx + 1]
            return repr(value)
        end

        if x isa Base.RefValue
            value = x[]
            if value isa Number
                idx = scalar_idx
                scalar_idx += 1
                runtime_value =
                    isnothing(actual_scalars) ? value : actual_scalars[idx + 1]
                return repr(runtime_value)
            end
            return repr(value)
        end

        return string("<", typeof(x), ">")
    end
end

function _bcast_scope_name(
    bc::Base.Broadcast.Broadcasted, ndarray_to_input_idx, actual_scalars=nothing
)
    return string(
        "broadcast.",
        _bcast_runtime_tree_str(bc, ndarray_to_input_idx, actual_scalars),
    )
end

# Recover the kernel's plain name
function _demangle_head(s::AbstractString)
    m = match(r"^_Z([0-9]+)(.*)$", s)
    m === nothing && return s
    return first(m.captures[2], parse(Int, m.captures[1]))
end

# `arg_map` records the kernel's argument order (0=output, ≥1=input idx+1,
# <0=scalar idx). Scalar slots are replaced with their values in the signature.
function _kernel_arg_name(a::Integer)
    return if a == 0
        "output"
    elseif a > 0
        "input{$(a - 1)}"
    else
        "scalar{$(-a - 1)}"
    end
end

function _kernel_signature(
    dest::NDArray,
    unique_ndarrays::AbstractVector{<:NDArray},
    actual_scalars::AbstractVector,
    arg_map::AbstractVector{<:Integer},
    func::AbstractString,
)
    token(a) = a < 0 ? repr(actual_scalars[-a]) : _kernel_arg_name(a)
    call_args = [token(a) for a in arg_map if a != 0]
    return string("broadcast.", _demangle_head(func), "(", join(call_args, ", "), ")")
end

function _ndarray_debug_summary(nd::NDArray)
    summary = "NDArray{$(eltype(nd)), $(ndims(nd))} $(size(nd))"
    if _is_ndarray_slice(nd)
        return "$summary slice, parent $(size(nd.parent))"
    end
    return summary
end

function _describe_fused_broadcast(
    dest, tree_str, unique_ndarrays, actual_scalars, static_args, arg_map, fkm, ndrange
)
    io = IOBuffer()
    field(k, v) = println(io, "  ", rpad(k, 8), v)
    println(io, "\n", "="^40, " fused broadcast kernel")
    field("expr", tree_str)
    field("output", _ndarray_debug_summary(dest))
    field("inputs", "input{N} ($(length(unique_ndarrays)) unique)")
    println(io, "    ", rpad("N", 4), "value")
    for (i, nd) in enumerate(unique_ndarrays)
        alias = objectid(nd) == objectid(dest) ? "  (aliases output)" : ""
        println(io, "    ", rpad(string(i - 1), 4), _ndarray_debug_summary(nd), alias)
    end
    isempty(static_args) || field("static", join(repr.(static_args), ", "))
    indexing = ndims(dest) in (2, 3) ? "cartesian" : "linear"
    field(
        "launch",
        "host thread budget=$(fkm.threads), indexing=$indexing, " *
        "blocks=device(local tile), global_ndrange=$ndrange",
    )
    field(
        "call",
        _kernel_signature(dest, unique_ndarrays, actual_scalars, arg_map, fkm.cuda_task.func),
    )
    print(String(take!(io)))
    return nothing
end

# Pre-launch promotion policy for fused broadcast. Mirrors unfused
# `unravel_broadcast_tree` (`__checked_promote_op` / `__my_promote_type` per
# tree node) and the dest-side widen check of `checked_promote_arr` in
# `_copyto_unfused!`. Fused writes `dest` in place, so there is no post-fuse
# promote / `nda_move` — this must run before kernel launch.
#
# The tree walk is typed on `Broadcasted{S,Ax,F,Args}` and the concrete
# `Args` Tuple, so Julia specializes/inlines per broadcast shape. Same-eltype
# trees (e.g. all Float32) constant-fold `is_wider_type` to false and DCE the
# `assertpromotion` calls; residual cost is only the specialize/inline frame.
@inline function _assert_fused_broadcast_promotion(
    dest::NDArray{DT}, bc::B
) where {DT,B<:Base.Broadcast.Broadcasted}
    T_OUT = _assert_fused_broadcast_tree(bc)
    is_wider_type(DT, T_OUT) && assertpromotion(promote_type, T_OUT, DT)
    return nothing
end

# Leaf NDArray / Number / RefValue / etc.
@inline _assert_fused_broadcast_tree(x) = eltype(x)

# Nested node: recurse through typed Args, then op/input promote checks.
@inline function _assert_fused_broadcast_tree(
    bc::Base.Broadcast.Broadcasted{S,Ax,F,Args}
) where {S,Ax,F,Args}
    eltypes = _fused_checked_eltypes(bc.args)
    T_OUT = if length(bc.args) > 2 && _is_flattened_associative(bc.f)
        _checked_promote_associative(bc.f, eltypes.parameters...)
    else
        __checked_promote_op(bc.f, eltypes)
    end
    if bc.f isa StructConstructor
        # Constructing a record keeps each field's declared type; its numeric
        # inputs are not operands of a common arithmetic operation.
    elseif bc.f === Base.literal_pow
        __my_promote_type(eltypes.parameters...)
    else
        numeric_types = _numeric_broadcast_types(eltypes)
        isempty(numeric_types) || __my_promote_type(numeric_types...)
    end
    return T_OUT
end

# Typed Tuple walk — method selection replaces runtime `isa` / Any iteration.
# Returns `Type{Tuple{...}}` for `__checked_promote_op(f, ::Type{Tuple{...}})`.
@inline _fused_checked_eltypes(::Tuple{}) = Tuple{}

@inline function _fused_checked_eltypes(args::Tuple{A}) where {A}
    T1 = _assert_fused_broadcast_tree(getfield(args, 1))
    return Tuple{T1}
end

@inline function _fused_checked_eltypes(args::Tuple{A,B}) where {A,B}
    T1 = _assert_fused_broadcast_tree(getfield(args, 1))
    T2 = _assert_fused_broadcast_tree(getfield(args, 2))
    return Tuple{T1,T2}
end

# literal_pow and other ternary broadcast args
@inline function _fused_checked_eltypes(args::Tuple{A,B,C}) where {A,B,C}
    T1 = _assert_fused_broadcast_tree(getfield(args, 1))
    T2 = _assert_fused_broadcast_tree(getfield(args, 2))
    T3 = _assert_fused_broadcast_tree(getfield(args, 3))
    return Tuple{T1,T2,T3}
end

@inline function _fused_checked_eltypes(args::Tuple)
    T1 = _assert_fused_broadcast_tree(getfield(args, 1))
    rest = _fused_checked_eltypes(Base.tail(args))
    return Tuple{T1,rest.parameters...}
end

# Like static leaves, the broadcast function is captured by the kernel closure,
# which the launcher does not pass to the device.
# TODO pass the closure's captured state to the kernel so closures can fuse.
@inline function _assert_kernel_function_has_no_data(f)
    sizeof(f) == 0 || throw(
        ArgumentError(
            "Broadcast fusion cannot pass the captured variables of $(typeof(f)) to " *
            "the GPU kernel; pass them as broadcast arguments instead",
        ),
    )
    return nothing
end

fuse_broadcast_tree!(dest, bc) = fuse_broadcast_tree!(FixedOffsets{Int64}(), dest, bc)

function fuse_broadcast_tree!(
    policy::BroadcastOffsetPolicy, dest::D, bc::B
) where {D<:NDArray,B<:Base.Broadcast.Broadcasted}
    # Promotion checks use the pre-flatten tree (same shape as unfused unravel).
    _assert_fused_broadcast_promotion(dest, bc)

    # Preserve the values and types produced by scalar-only subtrees before
    # flattening turns their inputs into top-level runtime arguments.
    bc = _fold_fused_scalar_broadcasts(bc)

    # Capture the readable tree before flatten collapses the nesting.
    bc_scope = bc

    bc = Base.Broadcast.preprocess(dest, bc)
    bc = Base.Broadcast.instantiate(bc)
    bc = _broadcast_flatten(bc)
    _assert_kernel_function_has_no_data(bc.f)

    # Things like exponentiation generate arguments like Base.RefValue
    # which do not work with our pattern for making CUDA kernels as they are
    # not is-bits types. We split these out manually into static args and handle
    # them separately from runtime args (i.e., arrays, scalars)
    runtime_args, static_args, arg_plan = split_broadcast_args_for_kernel(
        _unwrap_fusion_args(bc.args)
    )
    # Host-only, before PTX cache: same `__my_promote_type` + Number convert as
    # unfused `T_IN` / `unchecked_promote_arr`. Kernel sees already-aligned types.
    runtime_args = _align_fused_runtime_args(runtime_args)

    spec = SingleBroadcastKernel(bc.f, arg_plan, static_args, Val(ndims(dest)))
    plan = _broadcast_plan(spec, (dest, runtime_args...), policy)
    fkm = _wide_kernel(plan)
    ndrange = size(dest)

    num_outputs = 1

    unique_ndarrays = NDArray[]
    ndarray_to_input_idx = Dict{UInt,Int}()

    arg_map = Int32[]
    actual_scalars = Any[]

    # First PTX argument after ctx is dest.
    push!(arg_map, Int32(0))

    # Now map only runtime args, not original bc.args.
    for arg in runtime_args
        if stores_cudevicearray(map_cuda_type(typeof(arg)))
            nda = get_ndarray(arg)
            oid = objectid(nda)

            if !haskey(ndarray_to_input_idx, oid)
                push!(unique_ndarrays, nda)
                ndarray_to_input_idx[oid] = length(unique_ndarrays) - 1
            end

            input_idx = ndarray_to_input_idx[oid]
            push!(arg_map, Int32(num_outputs + input_idx))
        else
            push!(arg_map, Int32(-1 - length(actual_scalars)))
            push!(actual_scalars, arg)
        end
    end

    input_ndarrays = tuple(unique_ndarrays...)

    # Legion forbids overlapping input and output regions in one task.
    output = if any(nda -> nda_overlaps(dest, nda), unique_ndarrays)
        _undef_array(dest)
    else
        dest
    end

    if BCAST_FUSION_DEBUG[]
        tree_str = _bcast_runtime_tree_str(
            bc_scope, ndarray_to_input_idx, actual_scalars
        )
        _describe_fused_broadcast(
            dest,
            tree_str,
            unique_ndarrays,
            actual_scalars,
            static_args,
            arg_map,
            fkm,
            ndrange,
        )
    end

    try
        @task_scope _bcast_scope_name(bc_scope, ndarray_to_input_idx, actual_scalars) begin
            # `blocks=1` is a placeholder; RunPTXBroadcastTask overwrites grid dims
            # from the local PhysicalArray. `threads` is only the occupancy budget (tx).
            # Scalars after ctx: num_kernel_args, arg_map...
            _launch_broadcast(
                plan,
                input_ndarrays,
                (output,),
                (Int32(length(arg_map)), arg_map..., actual_scalars...),
            )
        end
        output === dest || nda_assign(dest, output)
    finally
        output === dest || destroy!(output)
    end

    return dest
end

# ============================================================================
# Multi-output fused broadcast: materialize named intermediates in one launch.
# Segments (dependency order, root last) are flattened independently; a
# `MatRef{K}` leaf reads the K-th segment's per-element local. One kernel
# computes each segment into a local, stores it to that segment's output buffer,
# and chains locals into parents (segmented flatten + chained-local multi-store).
# ============================================================================

# Opaque scalar-like leaf that survives `Base.Broadcast.flatten` (never descended
# into, never wrapped in a Ref).
struct MatRef{K} end
MatRef(k::Int) = MatRef{k}()
Base.broadcastable(m::MatRef) = m
Base.Broadcast.BroadcastStyle(::Type{<:MatRef}) = Base.Broadcast.DefaultArrayStyle{0}()
Base.axes(::MatRef) = ()
Base.ndims(::Type{<:MatRef}) = 0

# Third arg-plan variant (alongside Runtime/Static): read the K-th chained local.
struct LocalBroadcastArg{K} end

Base.@propagate_inbounds @inline _materialize_ml_arg(
    ::RuntimeBroadcastArg{J}, rt, sa, locals, I, policy
) where {J} = _gpu_broadcast_getindex(policy, getfield(rt, J), I)
Base.@propagate_inbounds @inline _materialize_ml_arg(
    ::StaticBroadcastArg{J}, rt, sa, locals, I, policy
) where {J} = getfield(sa, J)
Base.@propagate_inbounds @inline _materialize_ml_arg(
    ::LocalBroadcastArg{K}, rt, sa, locals, I, policy
) where {K} = getfield(locals, K)

Base.@propagate_inbounds @inline _materialize_ml_args(::Tuple{}, rt, sa, locals, I, policy) = ()
Base.@propagate_inbounds @inline function _materialize_ml_args(
    plan::Tuple, rt, sa, locals, I, policy
)
    return (
        @inbounds(_materialize_ml_arg(getfield(plan, 1), rt, sa, locals, I, policy)),
        @inbounds(_materialize_ml_args(Base.tail(plan), rt, sa, locals, I, policy))...,
    )
end

# Device-side: run each segment in order, store to its output, chain the local.
# Generate straight-line code because recursive tuple traversal eventually hits
# Julia's inference limit and leaves a dynamic call in GPU kernels on Julia 1.10.
Base.@propagate_inbounds @inline @generated function _run_segments(
    segs::S, outs, rt, sa, locals::L, I, policy::FixedOffsets
) where {S<:Tuple,L<:Tuple}
    body = Expr(:block)
    local_values = Any[:(getfield(locals, $k)) for k in 1:fieldcount(L)]

    for k in 1:fieldcount(S)
        seg = gensym(:seg)
        vals = gensym(:vals)
        value = gensym(:value)
        local_tuple = Expr(:tuple, local_values...)
        push!(
            body.args,
            quote
                $seg = getfield(segs, $k)
                $vals = _materialize_ml_args(
                    getfield($seg, 2), rt, sa, $local_tuple, I, policy
                )
                $value = Base.Broadcast._broadcast_getindex_evalf(
                    getfield($seg, 1), $vals...
                )
                _broadcast_store!(policy, getfield(outs, $k), $value, I)
            end,
        )
        push!(local_values, value)
    end

    push!(body.args, :(nothing))
    return body
end

# Split `args` at compile time; range-slicing the heterogeneous tuple
# (`args[1:NOUT]`) can spill every kernel argument to local memory.
@inline _take(args::Tuple, ::Val{N}) where {N} = ntuple(i -> getfield(args, i), Val(N))
@inline _drop(args::Tuple, ::Val{0}) = args
@inline _drop(args::Tuple, ::Val{N}) where {N} = _drop(Base.tail(args), Val(N - 1))

# Dimension-dispatched (mirrors the single-output linear/cartesian kernels).
# `args` = (outputs[1:NOUT]..., runtime_args...); bounds from the first output.
function make_multi_output_kernel(
    segs, ::Val{NOUT}, static_args, ::Val{2}, policy::FixedOffsets
) where {NOUT}
    @kernel unsafe_indices = true function broadcast_kernel_multi_2d(args...)
        start = _broadcast_cartesian_work_id()
        I = start
        dest = getfield(args, 1)
        @inbounds while I[2] <= size(dest, 2)
            while I[1] <= size(dest, 1)
                _run_segments(
                    segs, _take(args, Val(NOUT)), _drop(args, Val(NOUT)), static_args, (),
                    I, policy,
                )
                I += CartesianIndex(_broadcast_grid_stride(:y), 0)
            end
            I = CartesianIndex(start[1], I[2] + _broadcast_grid_stride(:x))
        end
    end
    return broadcast_kernel_multi_2d
end

function make_multi_output_kernel(
    segs, ::Val{NOUT}, static_args, ::Val{3}, policy::FixedOffsets
) where {NOUT}
    @kernel unsafe_indices = true function broadcast_kernel_multi_3d(args...)
        start = _broadcast_cartesian_work_id_3d()
        I = start
        dest = getfield(args, 1)
        @inbounds while I[3] <= size(dest, 3)
            while I[2] <= size(dest, 2)
                while I[1] <= size(dest, 1)
                    _run_segments(
                        segs, _take(args, Val(NOUT)), _drop(args, Val(NOUT)), static_args, (),
                        I, policy,
                    )
                    I += CartesianIndex(_broadcast_grid_stride(:z), 0, 0)
                end
                I = CartesianIndex(start[1], I[2] + _broadcast_grid_stride(:y), I[3])
            end
            I = CartesianIndex(start[1], start[2], I[3] + _broadcast_grid_stride(:x))
        end
    end
    return broadcast_kernel_multi_3d
end

# 1-D and any other rank: linear indexing (matches the single-output default).
function make_multi_output_kernel(
    segs, ::Val{NOUT}, static_args, ::Val, policy::FixedOffsets
) where {NOUT}
    @kernel unsafe_indices = true function broadcast_kernel_multi_linear(args...)
        I = _broadcast_linear_work_id()
        @inbounds while I <= length(getfield(args, 1))
            _run_segments(
                segs, _take(args, Val(NOUT)), _drop(args, Val(NOUT)), static_args, (), I, policy
            )
            I += _broadcast_grid_stride(:x)
        end
    end
    return broadcast_kernel_multi_linear
end

# Flatten a segment and classify its leaves, deduping NDArrays into shared
# `runtime_args` and static leaves into shared `static_args`.
function _split_segment!(seg_bc, runtime_args, static_args, ndarray_idx)
    flat = _broadcast_flatten(seg_bc)
    _assert_kernel_function_has_no_data(flat.f)
    plan = Any[]
    for leaf in flat.args
        if leaf isa MatRef
            push!(plan, LocalBroadcastArg{_matref_k(leaf)}())
        elseif leaf isa Base.RefValue
            v = leaf[]
            if v isa Number
                push!(runtime_args, v)
                push!(plan, RuntimeBroadcastArg{length(runtime_args)}())
            else
                _push_static_arg!(static_args, plan, v)
            end
        elseif leaf isa NDArray || leaf isa Base.Broadcast.Extruded
            nda = get_ndarray(leaf)
            j = get!(() -> (push!(runtime_args, leaf); length(runtime_args)),
                ndarray_idx, objectid(nda))
            push!(plan, RuntimeBroadcastArg{j}())
        elseif leaf isa Number
            push!(runtime_args, leaf)
            push!(plan, RuntimeBroadcastArg{length(runtime_args)}())
        elseif isbits(leaf)
            _push_static_arg!(static_args, plan, leaf)
        else
            throw(ArgumentError("multi-output fusion: cannot lower leaf $(typeof(leaf))"))
        end
    end
    return (flat.f, tuple(plan...))
end

_matref_k(::MatRef{K}) where {K} = K

# First NDArray leaf across all segments; used as an allocation template.
function _first_ndarray(seg_bcs::Tuple)
    for seg_bc in seg_bcs
        for leaf in _broadcast_flatten(seg_bc).args
            leaf isa NDArray && return leaf
            leaf isa Base.Broadcast.Extruded && return get_ndarray(leaf)
        end
    end
    return throw(ArgumentError("multi-output fusion: no NDArray leaf to size buffers from"))
end

# Result eltype of a segment, resolving `MatRef{k}` to `eltype(bufs[k])` (earlier
# segments already allocated). Lets each intermediate use its own eltype.
function _segment_eltype(flat, bufs)
    ets = map(flat.args) do leaf
        if leaf isa MatRef
            eltype(bufs[_matref_k(leaf)])
        elseif leaf isa NDArray
            eltype(leaf)
        elseif leaf isa Base.Broadcast.Extruded
            eltype(leaf.x)
        else
            typeof(leaf)
        end
    end
    T = Base.promote_op(flat.f, ets...)
    # Fall back to promoting the leaf eltypes when promote_op can't infer.
    return isconcretetype(T) ? T : promote_type(ets...)
end

# Render a segment's broadcast tree, showing `MatRef{k}` leaves as `seg{k}`.
function _bcast_multi_tree_str(bc)
    return _bcast_tree_str(bc) do x
        x isa MatRef && return "seg{$(_matref_k(x))}"
        x isa NDArray && return "NDArray"
        x isa Base.Broadcast.Extruded && return "NDArray"
        x isa Number && return repr(x)
        x isa Base.RefValue && return string("^", repr(x[]))
        return string("<", typeof(x), ">")
    end
end

# Fused multi-output introspection (mirrors `_describe_fused_broadcast`). Enable
# with `cuNumeric.BCAST_FUSION_DEBUG[] = true`.
function _describe_fused_multi(
    out_arrs, seg_bcs, input_ndarrays, actual_scalars, argmap, threads, ndrange
)
    io = IOBuffer()
    field(k, v) = println(io, "  ", rpad(k, 8), v)
    NOUT = length(out_arrs)
    println(io, "\n", "="^40, " fused multi-output broadcast ($NOUT outputs)")
    println(io, "  segments (each materialized to its own output):")
    for (i, seg) in enumerate(seg_bcs)
        role = i == NOUT ? "root" : "seg{$i}"
        println(
            io, "    ", rpad(role, 7), _ndarray_debug_summary(out_arrs[i]),
            "  <- ", _bcast_multi_tree_str(seg),
        )
    end
    field("inputs", "input{N} ($(length(input_ndarrays)) unique)")
    for (i, nd) in enumerate(input_ndarrays)
        println(io, "    ", rpad(string(i - 1), 4), _ndarray_debug_summary(nd))
    end
    isempty(actual_scalars) || field("scalars", join(repr.(actual_scalars), ", "))
    indexing = ndims(out_arrs[1]) in (2, 3) ? "cartesian" : "linear"
    field(
        "launch",
        "host thread budget=$threads, indexing=$indexing, num_outputs=$NOUT, " *
        "blocks=device(local tile), global_ndrange=$ndrange",
    )
    field("arg_map", string(argmap))
    print(String(take!(io)))
    return nothing
end

# Launch one kernel writing each segment into preallocated `out_arrs[i]`
# (dependency order; `out_arrs[end]` is the root).
function _fused_multi_launch!(policy::BroadcastOffsetPolicy, out_arrs::Tuple, seg_bcs::Tuple)
    isempty(first(out_arrs)) && return out_arrs
    NOUT = length(seg_bcs)
    runtime_args = Any[]
    static_args = Any[]
    ndarray_idx = Dict{UInt,Int}()
    segs = Any[]
    for seg_bc in seg_bcs
        push!(segs, _split_segment!(seg_bc, runtime_args, static_args, ndarray_idx))
    end
    segs = tuple(segs...)
    static_args = tuple(static_args...)

    spec = MultiBroadcastKernel(segs, static_args, Val(ndims(out_arrs[1])))
    plan = _broadcast_plan(spec, (out_arrs..., runtime_args...), policy)
    threads = _wide_kernel(plan).threads

    # arg_map: kernel args in order (outputs..., runtime_args...).
    argmap = Int32[Int32(i) for i in 0:(NOUT - 1)]
    input_ndarrays = NDArray[]
    ndinput_idx = Dict{UInt,Int}()
    actual_scalars = Any[]
    for arg in runtime_args
        if stores_cudevicearray(map_cuda_type(typeof(arg)))
            nda = get_ndarray(arg)
            j = get!(() -> (push!(input_ndarrays, nda); length(input_ndarrays) - 1),
                ndinput_idx, objectid(nda))
            push!(argmap, Int32(NOUT + j))
        else
            push!(argmap, Int32(-1 - length(actual_scalars)))
            push!(actual_scalars, arg)
        end
    end

    if BCAST_FUSION_DEBUG[]
        ndrange = ndims(out_arrs[1]) > 0 ? size(out_arrs[1]) : (1,)
        _describe_fused_multi(
            out_arrs, seg_bcs, input_ndarrays, actual_scalars, argmap, threads, ndrange
        )
    end

    _launch_broadcast(
        plan, tuple(input_ndarrays...), out_arrs,
        (Int32(length(argmap)), argmap..., actual_scalars...),
    )
    return out_arrs
end

# Allocate a typed tuple so callers retain each segment's concrete NDArray type.
function _alloc_segment_buffers(template::NDArray, seg_bcs::Tuple, dims)
    return _alloc_segment_buffers(template, seg_bcs, dims, ())
end

@inline _alloc_segment_buffers(template, ::Tuple{}, dims, bufs::Tuple) = bufs

@inline function _alloc_segment_buffers(template, seg_bcs::Tuple, dims, bufs::Tuple)
    flat = _broadcast_flatten(first(seg_bcs))
    buf = _undef_array(template, _segment_eltype(flat, bufs), dims)
    return _alloc_segment_buffers(template, Base.tail(seg_bcs), dims, (bufs..., buf))
end

# `seg_bcs[1:end-1]` are materialized producers (dependency order); `seg_bcs[end]`
# writes `dest`. Producer buffers are allocated (returned so callers bind names).
copyto_fused_multi!(dest, seg_bcs) = copyto_fused_multi!(FixedOffsets{Int64}(), dest, seg_bcs)

function copyto_fused_multi!(policy::BroadcastOffsetPolicy, dest::NDArray, seg_bcs::Tuple)
    if !_can_fuse_multi_segments(seg_bcs) || axes(dest) != axes(_first_ndarray(seg_bcs))
        return _materialize_segments(policy, seg_bcs, (), dest)
    end
    bufs = _alloc_segment_buffers(dest, seg_bcs[1:(end - 1)], size(dest))
    outs = (bufs..., dest)
    _fused_multi_launch!(policy, outs, seg_bcs)
    return outs
end

# Every segment gets a fresh buffer (all named results stay live). Returns the
# buffers in segment order so callers can bind each user name.
copyto_fused_multi_alloc!(seg_bcs) = copyto_fused_multi_alloc!(FixedOffsets{Int64}(), seg_bcs)

function copyto_fused_multi_alloc!(policy::BroadcastOffsetPolicy, seg_bcs::Tuple)
    _can_fuse_multi_segments(seg_bcs) || return _materialize_segments(policy, seg_bcs, ())
    tmpl = _first_ndarray(seg_bcs)
    outs = _alloc_segment_buffers(tmpl, seg_bcs, size(tmpl))
    _fused_multi_launch!(policy, outs, seg_bcs)
    return outs
end

# Chained fusion is only valid for equal-shaped NDArray leaves. This also
# keeps Base arrays, empty/0D arrays and incompatible broadcasts on their usual
# materialization path when the macro's soft-scope form preserves every result.
function _can_fuse_multi_segments(seg_bcs)
    _has_gpu_target() || return false
    shape = nothing
    for bc in seg_bcs, leaf in Base.Broadcast.flatten(bc).args
        if leaf isa NDArray
            1 <= ndims(leaf) <= 6 && !isempty(leaf) || return false
            isnothing(shape) && (shape = axes(leaf))
            axes(leaf) == shape || return false
        elseif !(leaf isa MatRef || leaf isa Number || leaf isa Base.RefValue)
            return false
        end
    end
    return !isnothing(shape)
end

_resolve_segment(x, outputs) = x
_resolve_segment(x::MatRef, outputs) = outputs[_matref_k(x)]
function _resolve_segment(bc::Base.Broadcast.Broadcasted, outputs)
    return Base.broadcasted(bc.f, map(x -> _resolve_segment(x, outputs), bc.args)...)
end

_materialize_segments(policy, ::Tuple{}, outputs, dest=nothing) = outputs
function _materialize_segments(policy, segs::Tuple, outputs, dest=nothing)
    bc = _resolve_segment(first(segs), outputs)
    result = if length(segs) == 1 && !isnothing(dest)
        _materialize_with_policy!(policy, dest, bc)
    else
        _materialize_with_policy(policy, bc)
    end
    return _materialize_segments(policy, Base.tail(segs), (outputs..., result), dest)
end

# Sibling fusion (`@accelerate aggressive=true`): independent updates
# `dests[i] .= bcs[i]` in one launch, so shared inputs are read once. Runs them
# in order instead when shapes differ, a segment would not fuse on its own, or
# an output overlaps another output or an input (Legion forbids that in a task).

copyto_fused_siblings!(dests, bcs) = copyto_fused_siblings!(FixedOffsets{Int64}(), dests, bcs)

function copyto_fused_siblings!(policy::BroadcastOffsetPolicy, dests::Tuple, bcs::Tuple)
    @static if FUSE_BROADCAST_EXPRS
        segs = _sibling_segments(dests, bcs)
        if !isnothing(segs)
            _fused_multi_launch!(policy, dests, segs)
            return dests
        end
    end
    for (dest, bc) in zip(dests, bcs)
        _materialize_with_policy!(policy, dest, bc)
    end
    return dests
end

_plan_leaf(::RuntimeBroadcastArg{J}, rt, st) where {J} = rt[J]
_plan_leaf(::StaticBroadcastArg{J}, rt, st) where {J} = st[J]

# Segments for one launch, or `nothing` to fall back. Mirrors `_copyto!` and
# `fuse_broadcast_tree!` so each segment computes what its own launch would.
function _sibling_segments(dests::Tuple, bcs::Tuple)
    all(d -> d isa NDArray, dests) && _has_gpu_target() || return nothing
    shape = axes(first(dests))
    inputs = NDArray[]
    insts = Any[]
    for (dest, bc) in zip(dests, bcs)
        axes(dest) == shape && !isempty(dest) || return nothing
        eltype(dest) <: BrokenBroadcast && return nothing
        bc = Base.Broadcast.instantiate(Base.Broadcast.Broadcasted(bc.f, bc.args, shape))
        _identity_broadcast_source(bc) === nothing || return nothing
        _should_attempt_broadcast_fusion(dest, bc) || return nothing
        _assert_fused_broadcast_promotion(dest, bc)
        for leaf in Base.Broadcast.flatten(bc).args
            leaf isa NDArray && push!(inputs, leaf)
        end
        push!(insts, bc)
    end
    for dest in dests   # vs every input and every earlier output
        any(x -> nda_overlaps(dest, x), inputs) && return nothing
        push!(inputs, dest)
    end
    return Tuple(
        map(insts) do bc
            flat = _broadcast_flatten(_fold_fused_scalar_broadcasts(bc))
            _assert_kernel_function_has_no_data(flat.f)
            rt, st, plan = split_broadcast_args_for_kernel(_unwrap_fusion_args(flat.args))
            rt = _align_fused_runtime_args(rt)
            return Base.Broadcast.Broadcasted(flat.f, map(p -> _plan_leaf(p, rt, st), plan))
        end,
    )
end
