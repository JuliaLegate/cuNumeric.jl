export NDArray
export WrappedNDArray

struct Slice
    has_start::Cint
    start::Int64
    has_stop::Cint
    stop::Int64
end

# All op/allocation submissions pass through here; flush queued frees first so they
# land in program order relative to operations rather than at arbitrary GC points.
macro task_scope(scope_name, body)
    TASK_SCOPE_NAMES || return quote
        drain_pending_frees!()
        $(esc(body))
    end
    return quote
        drain_pending_frees!()
        Legate.with_scope($(esc(scope_name))) do
            return $(esc(body))
        end
    end
end

# Opaque pointer
const NDArray_t = Ptr{Cvoid}
const CN_Store_t = Ptr{Cvoid}

# destroy
nda_destroy_array(ptr::NDArray_t) = ccall((:nda_destroy_array, libnda),
    Cvoid, (NDArray_t,), ptr)

nda_nbytes(ptr::NDArray_t) = ccall((:nda_nbytes, libnda),
    Int64, (NDArray_t,), ptr)

function get_julia_type(ptr::NDArray_t)
    type_code = ccall((:nda_array_type_code, libnda), Int32, (NDArray_t,), ptr)
    return Legate.code_type_map[type_code]
end

get_n_dim(ptr::NDArray_t) = Int(ccall((:nda_array_dim, libnda), Int32, (NDArray_t,), ptr))

abstract type AbstractNDArray{T,N} <: AbstractArray{T,N} end

@inline _struct_storage_type(::Type{T}) where {T} =
    isbitstype(T) && !(T <: SUPPORTED_TYPES) && !isprimitivetype(T) &&
    fieldcount(T) > 0 &&
    all(F -> F <: SUPPORTED_ARRAY_TYPES, fieldtypes(T))

# cuPyNumeric has no record-typed operations: struct stores are packed,
# unpacked, copied and compared by the fused GPU broadcast kernel.
# TODO CPU variants for struct pack/unpack so host transfer works without a GPU.
@inline _struct_kernel_available() = FUSE_BROADCAST_EXPRS && _has_gpu_target()

@inline function _assert_struct_kernel(op, ::Type{T}) where {T}
    _struct_kernel_available() || throw(
        ArgumentError(
            "$(op) of NDArrays with struct element type $(T) requires GPU broadcast " *
            "fusion (fusion enabled: $(FUSE_BROADCAST_EXPRS), GPU available: $(_has_gpu_target()))",
        ),
    )
    return nothing
end

# Runtime padding uses an abstract field to break the recursive storage definition.
abstract type AbstractPaddedStorage{T,N} end

@doc"""
The NDArray type represents a multi-dimensional array in cuNumeric; `NDArray{T,N} <: AbstractArray{T,N}`.
It is a wrapper around a Legate array and provides various methods for array manipulation and operations.
Finalizer calls `nda_destroy_array` to clean up the underlying Legate array when the NDArray is garbage collected.
"""
mutable struct NDArray{T,N,P} <: AbstractNDArray{T,N}
    ptr::NDArray_t
    nbytes::Int64
    padding::Union{Nothing,AbstractPaddedStorage{T,N}}
    parent::P

    function NDArray(ptr::NDArray_t, ::Type{T}, ::Val{N}) where {T,N}
        nbytes = cuNumeric.nda_nbytes(ptr)
        cuNumeric.register_alloc!(nbytes)
        handle = new{T,N,Nothing}(ptr, nbytes, nothing, nothing)
        finalizer(_finalize_ndarray!, handle)
        return handle
    end

    # Explicit parent inner constructor
    function NDArray(ptr::NDArray_t, ::Type{T}, ::Val{N}, parent::P) where {T,N,P}
        nbytes = cuNumeric.nda_nbytes(ptr)
        cuNumeric.register_alloc!(nbytes)
        handle = new{T,N,P}(ptr, nbytes, nothing, parent)
        finalizer(_finalize_ndarray!, handle)
        return handle
    end
end

struct PaddedStorage{T,N} <: AbstractPaddedStorage{T,N}
    backing::NDArray{T,N,Nothing}
    staging::Union{Nothing,NDArray{T,N,NDArray{T,N,Nothing}}}
    shape::NTuple{N,Int}
end

# Narrow the abstract field to its concrete storage type.
@inline _padding(arr::NDArray{T,N}) where {T,N} =
    arr.padding::Union{Nothing,PaddedStorage{T,N}}

function _finalize_padded_storage!(storage::PaddedStorage)
    !isnothing(storage.staging) && finalize(storage.staging)
    finalize(storage.backing)
    return nothing
end

function _destroy_padded_storage!(storage::PaddedStorage)
    !isnothing(storage.staging) && destroy!(storage.staging)
    destroy!(storage.backing)
    return nothing
end

# May run off the launch thread, so defer the Legate free to drain_pending_frees!.
# Accounting is atomic and safe to do here immediately.
function _finalize_ndarray!(arr::NDArray)
    ptr = arr.ptr
    arr.ptr = Ptr{Cvoid}(0)
    nbytes = arr.nbytes
    arr.nbytes = 0
    padding = _padding(arr)
    arr.padding = nothing

    if ptr != C_NULL
        nbytes > 0 && register_free!(nbytes)
        _enqueue_free!(ptr)
    end
    !isnothing(padding) && _finalize_padded_storage!(padding)
    return nothing
end

@inline _is_ndarray_slice(arr::NDArray) = arr.parent isa NDArray || !isnothing(_padding(arr))

"""
    destroy!(arr::NDArray)

Eagerly drop the underlying cuPyNumeric/Legate handle and update allocation
counters. Safe to call more than once.
"""
function destroy!(arr::NDArray)
    ptr = arr.ptr
    if ptr != C_NULL
        nbytes = arr.nbytes
        nda_destroy_array(ptr)
        arr.ptr = Ptr{Cvoid}(0)
        arr.nbytes = 0
        nbytes > 0 && register_free!(nbytes)
    end
    padding = _padding(arr)
    arr.padding = nothing
    !isnothing(padding) && _destroy_padded_storage!(padding)
    return arr
end

# this here is to avoid if else patterns
@inline _NDArray(ptr, T, v, ::Nothing) = NDArray(ptr, T, v)
@inline _NDArray(ptr, T, v, parent) = NDArray(ptr, T, v, parent)

# Dynamic fallback
function NDArray(ptr::NDArray_t; T=get_julia_type(ptr), N::Integer=get_n_dim(ptr), parent=nothing)
    return _NDArray(ptr, T, Val(N), parent)
end

_scope_op(kind, op_code) = string(kind, "#", Int32(op_code))

#! JUST USE FULL TO MAKE a 0D?
# $ cuNumeric.nda_full_array(UInt64[], 2.0f0)
# TODO DAVID TEST THIS HERE
# function NDArray(value::T) where {T <: SUPPORTED_TYPES}
#     type = Legate.to_legate_type(T)
#     ptr = ccall((:nda_from_scalar, libnda),
#         NDArray_t, (LegateInternal.LegateTypeAllocated, Ptr{Cvoid}),
#         type, Ref(value))
#     return NDArray(ptr, T = T, n_dim = 1)
# end

NDArray(value::T) where {T<:SUPPORTED_TYPES} = nda_full_array((), value)

# construction
# Internal outputs only: callers must overwrite every element before any read.
function nda_empty_array(dims::Dims{N}, ::Type{T}) where {T,N}
    shape = collect(UInt64, dims)
    if _struct_storage_type(T)
        fields = fieldtypes(T)
        codes = Int32[Int32(Legate.code(Legate.to_legate_type(F))) for F in fields]
        offsets = UInt32[UInt32(fieldoffset(T, i)) for i in eachindex(fields)]
        layout_matches = ccall((:nda_struct_layout_matches, libnda), Bool,
            (Int32, Ptr{Int32}, UInt32, Ptr{UInt32}),
            Int32(length(fields)), codes, UInt32(sizeof(T)), offsets)
        layout_matches || throw(
            ArgumentError(
                "Legate cannot store $T: its field offsets or size differ from Julia's layout"
            ),
        )
        ptr = @task_scope "empty_struct" begin
            ccall((:nda_empty_struct_array, libnda), NDArray_t,
                (Int32, Ptr{UInt64}, Int32, Ptr{Int32}, UInt32, Ptr{UInt32}),
                Int32(N), shape, Int32(length(fields)), codes, UInt32(sizeof(T)), offsets)
        end
        return NDArray(ptr, T, Val(N))
    end
    if isbitstype(T) && !isprimitivetype(T) && !(T <: SUPPORTED_TYPES)
        throw(
            ArgumentError(
                "Unsupported isbits element type $T: struct fields must be supported scalar types"
            ),
        )
    end
    legate_type = Legate.to_legate_type(T)
    ptr = @task_scope "empty" begin
        ccall((:nda_empty_array, libnda),
            NDArray_t, (Int32, Ptr{UInt64}, LegateInternal.LegateTypeAllocated),
            Int32(N), shape, legate_type)
    end
    return NDArray(ptr, T, Val(N))
end

function nda_zeros_array(dims::Dims{N}, ::Type{T}) where {T,N}
    shape = collect(UInt64, dims)
    legate_type = Legate.to_legate_type(T)
    ptr = @task_scope "zeros" begin
        ccall((:nda_zeros_array, libnda),
            NDArray_t, (Int32, Ptr{UInt64}, LegateInternal.LegateTypeAllocated),
            Int32(N), shape, legate_type)
    end
    return NDArray(ptr, T, Val(N))
end

function nda_full_array(dims::Dims{N}, value::T) where {T,N}
    shape = collect(UInt64, dims)
    type = Legate.to_legate_type(T)

    ptr = @task_scope "full" begin
        ccall((:nda_full_array, libnda),
            NDArray_t,
            (Int32, Ptr{UInt64}, LegateInternal.LegateTypeAllocated, Ptr{Cvoid}),
            Int32(N), shape, type, Ref(value))
    end

    return NDArray(ptr, T, Val(N))
end

# Legacy Float64-only CUPYNUMERIC_RAND wrappers; unused after BitGenerator.
# function nda_random(arr::NDArray, gen_code)
#     @task_scope "rand!" begin
#         ccall((:nda_random, libnda),
#             Cvoid, (NDArray_t, Int32),
#             arr.ptr, Int32(gen_code))
#     end
# end
#
# function nda_random_array(dims::Dims{N}) where {N}
#     shape = collect(UInt64, dims)
#     ptr = @task_scope "rand" begin
#         ccall((:nda_random_array, libnda),
#             NDArray_t, (Int32, Ptr{UInt64}),
#             Int32(N), shape)
#     end
#     return NDArray(ptr, Float64, Val(N)) #* T is always Float64 cause of cupynumeric
# end

# Pack an SVector as a Legate fixed-array scalar. Empty vectors pass a null ptr.
function _add_vector_scalar!(add!, task, ::SVector{0,T}) where {T}
    add!(task, Ptr{T}(C_NULL), Int32(0))
    return nothing
end
function _add_vector_scalar!(add!, task, v::SVector{N,T}) where {N,T}
    ref = Ref(v)
    GC.@preserve ref begin
        add!(task, Ptr{T}(Base.unsafe_convert(Ptr{SVector{N,T}}, ref)), Int32(N))
    end
    return nothing
end

# Match cupynumeric/_thunk/deferred.py::bitgenerator_distribution via Julia
# Legate tasking. Vector scalars still go through tiny C++ helpers because
# Legate.jl Scalar has no std::vector constructors.
function nda_bitgenerator_distribution!(
    arr::NDArray,
    handle::Int32,
    generator_type::UInt32,
    seed::UInt64,
    flags::UInt32,
    distribution::UInt32,
    strides::SVector{N,Int64},
    intparams::SVector{NI,Int64},
    floatparams::SVector{NF,Float32},
    doubleparams::SVector{ND,Float64},
) where {N,NI,NF,ND}
    isempty(arr) && return arr

    @task_scope "bitgenerator" begin
        rt = Legate.get_runtime()
        lib = cuNumeric.get_lib()
        task = LegateInternal.create_auto_task(rt, lib, cuNumeric.BITGENERATOR)

        st = cuNumeric.get_store(arr)
        LegateInternal.add_output(task, st)
        finalize(st)

        Legate.add_scalar(task, Legate.Scalar(Int32(cuNumeric.BITGENOP_DISTRIBUTION)))
        Legate.add_scalar(task, Legate.Scalar(handle))
        Legate.add_scalar(task, Legate.Scalar(generator_type))
        Legate.add_scalar(task, Legate.Scalar(seed))
        Legate.add_scalar(task, Legate.Scalar(flags))
        Legate.add_scalar(task, Legate.Scalar(distribution))

        _add_vector_scalar!(cuNumeric.add_vector_scalar_i64, task, strides)
        _add_vector_scalar!(cuNumeric.add_vector_scalar_i64, task, intparams)
        _add_vector_scalar!(cuNumeric.add_vector_scalar_f32, task, floatparams)
        _add_vector_scalar!(cuNumeric.add_vector_scalar_f64, task, doubleparams)

        LegateInternal.submit_auto_task(rt, task)
    end
    return arr
end

function nda_get_slice(arr::NDArray{T,N}, slices::Vector{Slice}) where {T,N}
    ptr = @task_scope "slice" begin
        ccall((:nda_get_slice, libnda),
            NDArray_t, (NDArray_t, Ptr{Slice}, Cint),
            arr.ptr, pointer(slices), length(slices))
    end
    ptr == C_NULL && throw(ArgumentError("NDArray slicing only supports ranks 1-3"))
    # Keep parent so callers can detect views (slices share the parent store).
    return NDArray(ptr, T, Val(N), arr)
end

@inline nda_overlaps(lhs::NDArray, rhs::NDArray) =
    ccall(
        (:nda_overlaps, libnda), Cuchar, (NDArray_t, NDArray_t), lhs.ptr, rhs.ptr
    ) != 0

# queries
nda_array_dim(arr::NDArray) = ccall((:nda_array_dim, libnda),
    Int32, (NDArray_t,), arr.ptr)
nda_array_size(arr::NDArray) = ccall((:nda_array_size, libnda),
    UInt64, (NDArray_t,), arr.ptr) # C API returns uint64_t, not an axis/count int32_t.
function nda_array_type_code(arr::NDArray)
    return ccall((:nda_array_type_code, libnda),
        Int32, (NDArray_t,), arr.ptr)
end

function nda_array_shape(arr::NDArray)
    d = Int(nda_array_dim(arr))
    buf = Vector{UInt64}(undef, d)
    ccall((:nda_array_shape, libnda),
        Cvoid, (NDArray_t, Ptr{UInt64}),
        arr.ptr, buf)
    return buf
end

# modify
function nda_reshape_array(arr::NDArray{T}, newdims::Dims{N}) where {T,N}
    newshape = collect(UInt64, newdims)
    ptr = @task_scope "reshape" begin
        ccall((:nda_reshape_array, libnda),
            NDArray_t, (NDArray_t, Int32, Ptr{UInt64}),
            arr.ptr, Int32(N), newshape)
    end
    return NDArray(ptr, T, Val(N))
end

function nda_astype(arr::NDArray{OLD_T,N}, ::Type{NEW_T}) where {OLD_T,NEW_T,N}
    type = Legate.to_legate_type(NEW_T)
    ptr = @task_scope "astype" begin
        ccall((:nda_astype, libnda),
            NDArray_t,
            (NDArray_t, LegateInternal.LegateTypeAllocated),
            arr.ptr, type)
    end
    return NDArray(ptr, NEW_T, Val(N))
end

function nda_fill_array(arr::NDArray{T}, value::T) where {T}
    type = Legate.to_legate_type(T)
    val = Ref(value)
    @task_scope "fill!" begin
        ccall((:nda_fill_array, libnda),
            Cvoid, (NDArray_t, LegateInternal.LegateTypeAllocated, Ptr{Cvoid}),
            arr.ptr, type, val)
    end
    return nothing
end

# Struct stores are filled from the value's bytes; Legate has their layout.
# TODO fill!, fill, and struct setindex! call Legate's issue_fill directly. Move
# them onto the fused broadcast kernel, as struct copies are, once runtime
# scalar arguments keep their own types instead of promoting to a common one.
function nda_fill_struct_array(arr::NDArray{T}, value::T) where {T}
    val = Ref(value)
    GC.@preserve val begin
        @task_scope "fill!" begin
            ccall((:nda_fill_struct_array, libnda),
                Cvoid, (NDArray_t, Ptr{Cvoid}, UInt64),
                arr.ptr, Base.unsafe_convert(Ptr{T}, val), UInt64(sizeof(T)))
        end
    end
    return nothing
end

# cuPyNumeric has no record kernels, so struct copies run the fused broadcast
# kernel, which already packs struct stores, slices, and views.
function _nda_assign_struct(arr::NDArray{T}, other::NDArray{T}) where {T}
    size(arr) == size(other) || throw(
        DimensionMismatch("cannot copy an array of size $(size(other)) into size $(size(arr))")
    )
    isempty(arr) && return nothing
    _assert_struct_kernel("Copying", T)
    if ndims(arr) == 0
        # The fused kernel needs a rank; a 0-d reshape views the same element.
        dest, src = nda_reshape_array(arr, (1,)), nda_reshape_array(other, (1,))
        try
            _nda_assign_struct(dest, src)
        finally
            destroy!(dest)
            destroy!(src)
        end
    else
        arr .= StructIdentity().(other)
    end
    return nothing
end

function nda_assign(arr::NDArray{T}, other::NDArray{T}) where {T}
    _struct_storage_type(T) && return _nda_assign_struct(arr, other)
    @task_scope "copyto!" begin
        ccall((:nda_assign, libnda),
            Cvoid, (NDArray_t, NDArray_t),
            arr.ptr, other.ptr)
    end
end

function nda_copy(arr::NDArray{T,N}) where {T,N}
    if _struct_storage_type(T)
        out = nda_empty_array(size(arr), T)
        _nda_assign_struct(out, arr)
        return out
    end
    ptr = @task_scope "copy" begin
        ccall((:nda_copy, libnda),
            NDArray_t, (NDArray_t,),
            arr.ptr)
    end
    return NDArray(ptr, T, Val(N))
end

# src will be unused after this
function nda_move(dst::NDArray{T,N}, src::NDArray{T,N}) where {T,N}
    @assert dst.nbytes == src.nbytes

    @task_scope "move!" begin
        ccall((:nda_move, libnda),
            Cvoid, (NDArray_t, NDArray_t),
            dst.ptr, src.ptr)
    end

    # src's allocation moved into dst; only its empty wrapper remains.
    src.nbytes = 0
    destroy!(src)
    register_free!(dst.nbytes)
    return dst
end

# operations
function nda_binary_op!(out::NDArray, op_code::BinaryOpCode, rhs1::NDArray, rhs2::NDArray)
    @task_scope _scope_op("binary", op_code) begin
        ccall((:nda_binary_op, libnda),
            Cvoid, (NDArray_t, BinaryOpCode, NDArray_t, NDArray_t),
            out.ptr, op_code, rhs1.ptr, rhs2.ptr)
    end
    return out
end

function nda_binary_reduction!(
    out::NDArray, op_code::BinaryOpCode, rhs1::NDArray, rhs2::NDArray
)
    @task_scope _scope_op("binary_red", op_code) begin
        ccall((:nda_binary_reduction, libnda),
            Cvoid, (NDArray_t, BinaryOpCode, NDArray_t, NDArray_t),
            out.ptr, op_code, rhs1.ptr, rhs2.ptr)
    end
    return out
end

function nda_unary_op!(out::NDArray, op_code::UnaryOpCode, input::NDArray)
    @task_scope _scope_op("unary", op_code) begin
        ccall((:nda_unary_op, libnda),
            Cvoid, (NDArray_t, UnaryOpCode, NDArray_t),
            out.ptr, op_code, input.ptr)
    end
    return out
end

function nda_unary_reduction(out::NDArray, op_code::UnaryRedCode, input::NDArray)
    @task_scope _scope_op("reduce", op_code) begin
        ccall((:nda_unary_reduction, libnda),
            Cvoid, (NDArray_t, UnaryRedCode, NDArray_t),
            out.ptr, op_code, input.ptr)
    end
    return out
end

function nda_unary_reduction_axes(
    op_code::UnaryRedCode, input::NDArray{T,N}, axes::Vector{Int32}, keepdims::Bool
) where {T,N}
    axes_c = collect(Int32, axes)
    ptr = @task_scope _scope_op("reduce_axes", op_code) begin
        ccall((:nda_unary_reduction_axes, libnda),
            NDArray_t, (UnaryRedCode, NDArray_t, Ptr{Int32}, Int32, Cint),
            op_code, input.ptr, axes_c, Int32(length(axes_c)), keepdims)
    end
    return NDArray(ptr)
end

function nda_array_equal(rhs1::NDArray{T,N}, rhs2::NDArray{T,N}) where {T,N}
    ptr = @task_scope "array_equal" begin
        ccall((:nda_array_equal, libnda),
            NDArray_t, (NDArray_t, NDArray_t),
            rhs1.ptr, rhs2.ptr)
    end
    return NDArray(ptr, Bool, Val(1))
end

# 2D -> 1D: extract the k-th diagonal. Backend only supports the 2D case
# (1D-construct and >2D both abort), so non-2D input is a MethodError.
function nda_diag(arr::NDArray{T,2}, k::Int32) where {T}
    ptr = @task_scope "diag" begin
        ccall((:nda_diag, libnda),
            NDArray_t, (NDArray_t, Int32),
            arr.ptr, k)
    end
    return NDArray(ptr, T, Val(1))
end

# unique always returns a flat 1D array of the input's element type
function nda_unique(arr::NDArray{T}) where {T}
    ptr = @task_scope "unique" begin
        ccall((:nda_unique, libnda),
            NDArray_t, (NDArray_t,),
            arr.ptr)
    end
    return NDArray(ptr, T, Val(1))
end

function nda_sort(arr::NDArray{T,N}, axis::Int32, stable::Bool) where {T,N}
    ptr = @task_scope "sort" begin
        ccall((:nda_sort, libnda),
            NDArray_t, (NDArray_t, Int32, Bool),
            arr.ptr, axis, stable)
    end
    return NDArray(ptr, T, Val(N))
end

function nda_sort_inplace(arr::NDArray, axis::Int32, stable::Bool)
    @task_scope "sort!" begin
        ccall((:nda_sort_inplace, libnda),
            Cvoid, (NDArray_t, Int32, Bool),
            arr.ptr, axis, stable)
    end
    return arr
end

function nda_argsort(arr::NDArray{<:Any,N}, axis::Int32, stable::Bool) where {N}
    ptr = @task_scope "argsort" begin
        ccall((:nda_argsort, libnda),
            NDArray_t, (NDArray_t, Int32, Bool),
            arr.ptr, axis, stable)
    end
    return NDArray(ptr, Int64, Val(N))
end

function nda_searchsorted(a::NDArray, v::NDArray{<:Any,N}, left::Bool) where {N}
    ptr = @task_scope "searchsorted" begin
        ccall((:nda_searchsorted, libnda),
            NDArray_t, (NDArray_t, NDArray_t, Bool),
            a.ptr, v.ptr, left)
    end
    return NDArray(ptr, Int64, Val(N))
end

function nda_ravel(arr::NDArray)
    ptr = @task_scope "ravel" begin
        ccall((:nda_ravel, libnda),
            NDArray_t, (NDArray_t,),
            arr.ptr)
    end
    return NDArray(ptr)
end

function nda_add(rhs1::NDArray, rhs2::NDArray, out::NDArray)
    @task_scope "add" begin
        ccall((:nda_add, libnda),
            Cvoid, (NDArray_t, NDArray_t, NDArray_t),
            rhs1.ptr, rhs2.ptr, out.ptr)
    end
    return out
end

function nda_multiply_scalar(rhs1::NDArray{T,N}, value::T) where {T,N}
    type = Legate.to_legate_type(T)

    ptr = @task_scope "multiply_scalar" begin
        ccall((:nda_multiply_scalar, libnda),
            NDArray_t, (NDArray_t, LegateInternal.LegateTypeAllocated, Ptr{Cvoid}),
            rhs1.ptr, type, Ref(value))
    end
    return NDArray(ptr, T, Val(N))
end

function nda_add_scalar(rhs1::NDArray{T,N}, value::T) where {T,N}
    type = Legate.to_legate_type(T)

    ptr = @task_scope "add_scalar" begin
        ccall((:nda_add_scalar, libnda),
            NDArray_t, (NDArray_t, LegateInternal.LegateTypeAllocated, Ptr{Cvoid}),
            rhs1.ptr, type, Ref(value))
    end
    return NDArray(ptr, T, Val(N))
end

function nda_three_dot_arg(rhs1::NDArray{T}, rhs2::NDArray{T}, out::NDArray{T}) where {T}
    @task_scope "matmul" begin
        ccall((:nda_three_dot_arg, libnda),
            Cvoid, (NDArray_t, NDArray_t, NDArray_t),
            rhs1.ptr, rhs2.ptr, out.ptr)
    end
    return out
end

function nda_dot(rhs1::NDArray, rhs2::NDArray)
    ptr = @task_scope "dot" begin
        ccall((:nda_dot, libnda),
            NDArray_t, (NDArray_t, NDArray_t),
            rhs1.ptr, rhs2.ptr)
    end
    return NDArray(ptr)
end

function nda_eye(rows::Int32, ::Type{T}) where {T}
    legate_type = Legate.to_legate_type(T)
    ptr = @task_scope "eye" begin
        ccall((:nda_eye, libnda),
            NDArray_t, (Int32, LegateInternal.LegateTypeAllocated),
            rows, legate_type)
    end
    return NDArray(ptr, T, Val(2))
end

function nda_trace(
    arr::NDArray, offset::Int32, a1::Int32, a2::Int32, ::Type{T}
) where {T}
    legate_type = Legate.to_legate_type(T)
    ptr = @task_scope "trace" begin
        ccall((:nda_trace, libnda),
            NDArray_t,
            (NDArray_t, Int32, Int32, Int32, LegateInternal.LegateTypeAllocated),
            arr.ptr, offset, a1, a2, legate_type)
    end
    return NDArray(ptr, T, Val(0))
end

# transpose reverses the axes: element type and rank are preserved
function nda_transpose(arr::NDArray{T,N}) where {T,N}
    ptr = @task_scope "transpose" begin
        ccall((:nda_transpose, libnda),
            NDArray_t, (NDArray_t,),
            arr.ptr)
    end
    return NDArray(ptr, T, Val(N))
end

# Arbitrary axis permutation; rank is preserved. `axes` are 0-based.
function nda_transpose_axes(arr::NDArray{T,N}, axes::Vector{Int32}) where {T,N}
    axes_c = collect(Int32, axes)
    ptr = @task_scope "permutedims" begin
        ccall((:nda_transpose_axes, libnda),
            NDArray_t, (NDArray_t, Ptr{Int32}, Int32),
            arr.ptr, axes_c, Int32(length(axes_c)))
    end
    return NDArray(ptr, T, Val(N))
end

# Rank-changing: drop size-1 axes. Empty `axes` drops every size-1 axis.
function nda_squeeze(arr::NDArray, axes::Vector{Int32})
    n = ndims(arr) - (isempty(axes) ? count(==(1), size(arr)) : length(axes))
    return nda_squeeze(arr, axes, Val(n))
end

function nda_squeeze(arr::NDArray{T}, axes::Vector{Int32}, ::Val{N}; parent=arr) where {T,N}
    axes_c = collect(Int32, axes)
    ptr = @task_scope "squeeze" begin
        ccall((:nda_squeeze, libnda),
            NDArray_t, (NDArray_t, Ptr{Int32}, Int32),
            arr.ptr, axes_c, Int32(length(axes_c)))
    end
    return NDArray(ptr, T, Val(N), parent)
end

function nda_diagonal(arr::NDArray, offset::Int32, axis1::Int32, axis2::Int32)
    ptr = @task_scope "diagonal" begin
        ccall((:nda_diagonal, libnda),
            NDArray_t, (NDArray_t, Int32, Int32, Int32),
            arr.ptr, offset, axis1, axis2)
    end
    return NDArray(ptr)
end

function nda_contract(
    out::NDArray,
    lhs_modes::Vector{UInt8},
    rhs1::NDArray,
    rhs1_modes::Vector{UInt8},
    rhs2::NDArray,
    rhs2_modes::Vector{UInt8},
    extent_keys::Vector{UInt8},
    extents::Vector{Int32},
)
    @task_scope "contract" begin
        ccall((:nda_contract, libnda),
            Cvoid,
            (
                NDArray_t, Ptr{UInt8}, Int32, NDArray_t, Ptr{UInt8}, Int32,
                NDArray_t, Ptr{UInt8}, Int32, Ptr{UInt8}, Ptr{Int32}, Int32,
            ),
            out.ptr, lhs_modes, Int32(length(lhs_modes)),
            rhs1.ptr, rhs1_modes, Int32(length(rhs1_modes)),
            rhs2.ptr, rhs2_modes, Int32(length(rhs2_modes)),
            extent_keys, extents, Int32(length(extents)))
    end
    return out
end

function nda_attach_external(arr::Array{T,N}; shape::Dims{N}=size(arr)) where {T,N}
    st = Legate.attach_external_row_major(arr; shape)
    # Use the CxxWrap method for type-safe interaction
    # This returns a raw pointer compatible with the NDArray constructor
    # `nda_store_to_ndarray` takes the store by value; drop the Julia-owned
    # LogicalStoreImpl so it does not pin alongside the NDArray until GC.
    nda_ptr = cuNumeric.nda_store_to_ndarray(st.handle)
    finalize(st.handle)
    return NDArray(nda_ptr, T, Val(N), arr)
end

# return underlying logical store to the NDArray obj
function get_store(arr::NDArray)
    # The raw CxxPtr does not root its owner. Keep it alive until the native
    # call returns an independently owned LogicalArray handle.
    GC.@preserve arr begin
        cxx_ptr = CxxWrap.CxxPtr{CN_NDArray}(arr.ptr)
        return _get_store(cxx_ptr)
    end
end

function get_ptr(arr::NDArray{T,N}) where {T,N}
    # `get_store` returns a Julia-owned LogicalArrayImplAllocated that shares the
    # store with the NDArray; finalize after use (same pin class as `_add_task_array!`).
    st_handle = get_store(arr) # LogicalArrayImplAllocated (returned by value)
    la = Legate.LogicalArray{T,N}(st_handle, size(arr))
    # Legate.get_ptr(::LogicalArray) leaves PhysicalArray/PhysicalStore handles
    # to GC. Their destructors can unmap regions, which must run on the runtime
    # thread, just like the logical handle below. Keep and release them here.
    physical = Legate.get_physical_array(la)
    data = LegateInternal.data(physical)
    ptr = Legate.get_ptr(data)
    finalize(data)
    finalize(physical)
    finalize(st_handle)
    return ptr
end

@doc"""
    to_cpp_index(idx::Dims{N}, ::Type{T}=UInt64) where {N}

**Internal API**

Converts a Julia 1-based index tuple `idx` to a zero-based C++ style index wrapped in `StdVector` of the specified integer type.

Each element of `idx` is decremented by 1 to adjust from Julia’s 1-based indexing to C++ 0-based indexing.
"""
function to_cpp_index(idx::Dims{N}, (::Type{T})=UInt64) where {N,T<:Integer}
    return StdVector(T.([e - 1 for e in idx]))
end

@doc"""
    to_cpp_index(d::Int64, ::Type{T}=UInt64)

**Internal API**

Converts a single Julia 1-based index `d` to a zero-based C++ style index wrapped in `StdVector`.
"""
to_cpp_index(d::Int64, (::Type{T})=UInt64) where {T} = StdVector(T.([d - 1]))

@doc"""
    LegateType(T::Type)

**Internal API**

Converts a Julia type `T` to the corresponding Legate type.
"""
LegateType(T::Type) = Legate.to_legate_type(T)

@doc"""
    slice(start::Union{Nothing,Integer}, stop::Union{Nothing,Integer})

**Internal API**

Constructs a `cuNumeric.Slice` object representing a slice with optional start and stop indices.

- If `start` or `stop` is `nothing`, the slice end is considered unbounded (`Slice::OPEN`).
- Otherwise, the slice is defined as `[start, stop]` interval (inclusive).
"""

function slice(start::Union{Nothing,Integer}, stop::Union{Nothing,Integer})
    return cuNumeric.Slice(
        isnothing(start) ? 0 : 1,
        isnothing(start) ? 0 : Int64(start),
        isnothing(stop) ? 0 : 1,
        isnothing(stop) ? 0 : Int64(stop),
    )
end

@doc"""
    slice_array(slices::Vararg{Tuple{Union{Int,Nothing},Union{Int,Nothing}},N}) where {N}

**Internal API**

Constructs a vector of `cuNumeric.Slice` objects from a variable number of `(start, stop)` tuples.

Each tuple corresponds to a dimension slice, using `slice` internally.
"""
function slice_array(slices::Vararg{Tuple{Union{Int,Nothing},Union{Int,Nothing}},N}) where {N}
    v = Vector{cuNumeric.Slice}(undef, N)
    for i in 1:N
        start, stop = slices[i]
        v[i] = slice(start, stop)
    end
    return v
end

@doc"""
    shape(arr::NDArray)

**Internal API**

Return the size of the given `NDArray`.
"""
function shape(arr::NDArray{<:Any,N}) where {N}
    # Rank is known from the type; avoid a rank query and temporary shape Vector.
    shp = Ref{NTuple{N,UInt64}}()
    ccall((:nda_array_shape, libnda),
        Cvoid, (NDArray_t, Ref{NTuple{N,UInt64}}), arr.ptr, shp)
    return map(Int, shp[])
end

@doc"""
    compare(x, y, max_diff)

**Internal API**

Compare two arrays `x` and `y` for approximate equality within a maximum difference `max_diff`.

Supports comparisons between:
- an `NDArray` and a Julia `AbstractArray`
- two `NDArray`s
- a Julia `AbstractArray` and an `NDArray`

Returns `true` if the arrays have the same shape and element type (for mixed types),
and all corresponding elements differ by no more than `max_diff`.

Emits warnings when array sizes or element types differ.

!!! warning

    This function uses scalar indexing and should not be used in production code. This is meant for testing.


# Notes
- This is an internal API used by higher-level approximate equality functions.
- Does not support relative tolerance (`rtol`).

# Behavior
- Checks size compatibility.
- Checks element type compatibility for `NDArray` vs Julia array.
- Iterates over elements using `CartesianIndices` to compare element-wise difference.
"""
function compare(
    julia_array::AbstractArray{T1,N}, arr::NDArray{T2,N}, atol::Real, rtol::Real
) where {T1,T2,N}
    if (shape(arr) != Base.size(julia_array))
        @warn "NDArray has shape $(shape(arr)) and Julia array has shape $(Base.size(julia_array))!\n"
        return false
    end

    for CI in CartesianIndices(julia_array)
        x = julia_array[CI]
        y = arr[Tuple(CI)...]
        if !isapprox(x, y; atol=atol, rtol=rtol)
            return false
        end
    end

    # successful completion
    return true
end

function compare(
    arr::NDArray{T2,N}, julia_array::AbstractArray{T1,N}, atol::Real, rtol::Real
) where {T1,T2,N}
    return compare(julia_array, arr, atol, rtol)
end

function compare(arr::NDArray{T,N}, arr2::NDArray{T,N}, atol::Real, rtol::Real) where {T,N}
    if (shape(arr) != shape(arr2))
        @warn "NDArray LHS has shape $(shape(arr)) and NDArray RHS has shape $(shape(arr2))!\n"
        return false
    end

    dims = shape(arr)
    for CI in CartesianIndices(dims)
        x = arr[Tuple(CI)...]
        y = arr2[Tuple(CI)...]
        if !isapprox(x, y; atol=atol, rtol=rtol)
            return false
        end
    end

    # successful completion
    return true
end

function nda_to_logical_store(arr::NDArray{T,N}) where {T,N}
    la_handle = cuNumeric.get_store(arr) # LogicalArrayImplAllocated (returned by value)
    st_handle = Legate.data(Legate.LogicalArray{T,N}(la_handle, size(arr)))
    # Drop temp LogicalArray owner after extracting the store.
    finalize(la_handle)
    return Legate.LogicalStore{T,N}(st_handle, size(arr))
end

function nda_to_logical_array(arr::NDArray{T,N}) where {T,N}
    st_handle = cuNumeric.get_store(arr)
    return Legate.LogicalArray{T,N}(st_handle, size(arr))
end
