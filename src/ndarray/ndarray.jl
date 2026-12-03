#= Copyright 2026 Northwestern University,
 *                   Carnegie Mellon University University
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Author(s): David Krasowska <krasow@u.northwestern.edu>
 *            Ethan Meitz <emeitz@andrew.cmu.edu>
 *            Nader Rahhal <naderrahhal2026@u.northwestern.edu>
=#

export squeeze

# See TODO.md (Base / LinearAlgebra sections) for AbstractArray and LA gaps.

@doc"""
    cuNumeric.transpose(arr::NDArray)

Return a new `NDArray` that is the transpose of the input `arr`.
"""
function transpose(arr::NDArray)
    return nda_transpose(arr)
end

"""
    Base.permutedims(arr::NDArray, perm)

Permute the dimensions of `arr` according to `perm`, a 1-based permutation of
`1:ndims(arr)`. Rank is preserved. See also [`transpose`](@ref).
"""
function Base.permutedims(arr::NDArray{T,N}, perm) where {T,N}
    length(perm) == N || throw(
        ArgumentError("permutation length $(length(perm)) does not match ndims = $N")
    )
    p = ntuple(i -> Int(perm[i]), Val(N))
    used = Base.falses(N)
    axes = Vector{Int32}(undef, N)
    for i in 1:N
        d = p[i]
        (1 <= d <= N) || throw(ArgumentError("permutation index $d is out of range for ndims = $N"))
        used[d] && throw(ArgumentError("permutation $perm is not a permutation of 1:$N"))
        used[d] = true
        axes[i] = Int32(d - 1)
    end
    return nda_transpose_axes(arr, axes)
end

Base.permutedims(arr::NDArray{<:Any,2}) = permutedims(arr, (2, 1))

"""
    squeeze(arr::NDArray)
    squeeze(arr::NDArray, dims)

Drop size-1 dimensions of `arr`. With no `dims`, every size-1 axis is removed.
With `dims` (a 1-based integer or collection), only those axes are removed and
each must have size 1.

See also `Base.dropdims`.
"""
function squeeze(arr::NDArray)
    any(==(1), size(arr)) || return arr
    return nda_squeeze(arr, Int32[])
end

function squeeze(arr::NDArray, dims)
    axes = _squeeze_axes(arr, dims)
    isempty(axes) && return arr
    return nda_squeeze(arr, axes)
end

function Base.dropdims(arr::NDArray; dims)
    return squeeze(arr, dims)
end

function _squeeze_axes(arr::NDArray, dims)
    nd = ndims(arr)
    axes = Int32[]
    seen = Set{Int}()
    for d in _as_dims(dims)
        ax = Int(d)
        (1 <= ax <= nd) ||
            throw(ArgumentError("dimension $ax is out of range for $(nd)-d array"))
        ax in seen && throw(ArgumentError("duplicate dimension $ax"))
        push!(seen, ax)
        size(arr, ax) == 1 || throw(
            DimensionMismatch(
                "cannot drop dimension $ax of size $(size(arr, ax)); expected size 1"
            ),
        )
        push!(axes, Int32(ax - 1))
    end
    return axes
end

_as_dims(d::Integer) = (Int(d),)
_as_dims(dims) = Tuple(Int(d) for d in dims)

@doc"""
    cuNumeric.ravel(arr::NDArray)

Return a flattened 1D view of the input `NDArray`.
"""
function ravel(arr::NDArray)
    return nda_ravel(arr)
end

@doc"""
    Base.copy(arr::NDArray)

Create and return a deep copy of the given `NDArray`.

# Examples
```@repl
a = cuNumeric.ones(2, 2)
b = copy(a)
b === a
b[1,1] == a[1,1]
```
"""
Base.copy(arr::NDArray) = nda_copy(arr)

@doc"""
    copyto!(arr::NDArray, other::NDArray)
    copyto!(arr::NDArray, other::Array)

Copy `other` into `arr` in Julia's column-major element order.
The arrays must have the same element type and number of elements; their shapes
may differ. Copying only a prefix of the destination is unsupported. A host copy returns
once the data is on the device, so `other` can be reused right away.

# Examples
```@repl
a = cuNumeric.zeros(2, 2)
b = cuNumeric.ones(2, 2)
copyto!(a, b);
copyto!(a, Float32[1 2; 3 4]);
```
"""
function Base.copyto!(dest::NDArray{T}, src::NDArray{T}) where {T}
    length(src) == length(dest) || throw(DimensionMismatch("source and destination lengths differ"))
    isempty(src) && return dest
    dest === src && return dest
    # Return dest directly so recursive shape helpers cannot widen its inferred type.
    if nda_overlaps(dest, src)
        _copyto_owned!(dest, copy(src))
    elseif size(dest) == size(src)
        nda_assign(dest, src)
    else
        _copyto_shape_mismatch!(dest, src)
    end
    return dest
end

# Copy from a non-overlapping temporary and release its handle, including on failure.
function _copyto_owned!(dest::NDArray, src::NDArray)
    try
        if size(dest) == size(src)
            nda_assign(dest, src)
        else
            _copyto_shape_mismatch!(dest, src)
        end
    finally
        destroy!(src)
    end
    return dest
end

# Called only after overlap handling, when the shapes differ.
function _copyto_shape_mismatch!(dest::NDArray, src::NDArray)
    if filter(!=(1), size(dest)) != filter(!=(1), size(src))
        return _copyto_owned!(dest, _copy_reshape(src, size(dest)))
    end
    # Singleton axes do not affect element order. Project them out of both
    # stores instead of imposing reshape restrictions on Legate partitions.
    squeezed_dest = nda_squeeze(dest, Int32[])
    try
        squeezed_src = nda_squeeze(src, Int32[])
        try
            nda_assign(squeezed_dest, squeezed_src)
        finally
            destroy!(squeezed_src)
        end
    finally
        destroy!(squeezed_dest)
    end
    return dest
end

# Reverse axes around the backend's C-order reshape to preserve Julia order.
# This is a copy helper, not a promise that a reshaped destination aliases storage.
function _copy_reshape(src::NDArray, dims::Dims)
    size(src) == dims && return src
    reversed = ndims(src) > 1 ? nda_transpose(src) : src
    try
        shaped = reshape(reversed, reverse(dims))
        length(dims) <= 1 && return shaped
        try
            return nda_transpose(shaped)
        finally
            destroy!(shaped)
        end
    finally
        reversed !== src && destroy!(reversed)
    end
end

function Base.copyto!(dest::NDArray{T}, src::Array{T}) where {T}
    length(src) == length(dest) || throw(DimensionMismatch("source and destination lengths differ"))
    isempty(src) && return dest
    attached = _nda_from_julia_array(src)
    try
        GC.@preserve src attached begin
            copyto!(dest, attached)
            issue_execution_fence(; block=true)
        end
    finally
        destroy!(attached)
    end
    return dest
end

# Borrow a host vector only until the copy completes; avoid the constructor's
# separate owned copy and fence. Struct packing keeps its existing path.
function Base.copyto!(dest::NDArray{T,1}, src::Vector{T}) where {T<:SUPPORTED_ARRAY_TYPES}
    size(dest) == size(src) || throw(DimensionMismatch("source and destination sizes differ"))
    isempty(src) && return dest
    GC.@preserve src begin
        attached = nda_attach_external(src)
        GC.@preserve attached dest begin
            copyto!(dest, attached)
            issue_execution_fence(; block=true)
        end
        destroy!(attached)
    end
    return dest
end

@doc"""
    as_type(arr::NDArray, t::Type{T}) where {T}

Convert the element type of `arr` to type `T`, returning a new `NDArray` with elements cast to `T`.

# Arguments
- `arr::NDArray`: Input array.
- `t::Type{T}`: Target element type.

# Returns
A new `NDArray` with the same shape as `arr` but with elements of type `T`.

# Examples
```@repl
arr = cuNumeric.rand(4, 5);
as_type(arr, Float32)
```
"""
as_type(arr::NDArray{S,N}, ::Type{T}) where {S,T,N} = nda_astype(arr, T)::NDArray{T,N}
as_type(arr::NDArray{T}, ::Type{T}) where {T} = arr

# Wrap a raw pointer into an AbstractArray view
function make_array(::Type{T}, ptr::Ptr{T}, shape::NTuple{N,Int}) where {T,N}
    return unsafe_wrap(Array{T,N}, ptr, shape; own=false)
end

# conversion from NDArray to Base Julia array
# get_ptr is a blocking call that grabs the physical store
# we have not tested across multiple processes or devices yet

# NDArray-specific overrides of Core's AbstractArray constructors (NDArray <:
# AbstractArray): exact `Array{T}` / `Array{T,N}` / `Array` signatures so we win
# over `Array{T,N}(::AbstractArray)` (which would scalar-index). Bulk path uses
# `_copy_to_julia_array`; 1-d has specialized same-type and converting paths.
struct StructConstructor{T} end
@inline (::StructConstructor{T})(fields...) where {T} = T(fields...)
@inline (::StructConstructor{T})(fields...) where {T<:NamedTuple} = T(fields)

struct StructField{I} end
@inline (::StructField{I})(value) where {I} = getfield(value, I)

struct StructIdentity end
@inline (::StructIdentity)(value) = value

function (::Type{Array{T}})(arr::NDArray{S,0}) where {T,S}
    out = Array{T,0}(undef)
    allowscalar() do
        return out[] = convert(T, arr[])
    end
    return out
end

function (::Type{Array{T}})(arr::NDArray{T,1}) where {T}
    # Legate.get_ptr requests a write accessor. A singleton can be backed by
    # a read-only future, so copy into attached host storage before mapping it.
    return _copy_to_julia_array(arr)
end

function (::Type{Array{T}})(arr::NDArray{S,1}) where {T,S}
    return copyto!(Vector{T}(undef, length(arr)), _copy_to_julia_array(arr))
end

# Copy logically into Julia's column-major storage.
# Legate may map an NDArray in C or Fortran order.
function _copy_to_julia_array(arr::NDArray{T,0}) where {T}
    _struct_storage_type(T) || return _copy_to_julia_array_impl(arr)
    # Struct fields are projected by the fused kernel, which needs a rank.
    vector = nda_reshape_array(arr, (1,))
    try
        return Base.reshape(_copy_to_julia_array(vector), ())
    finally
        destroy!(vector)
    end
end

_copy_to_julia_array(arr::NDArray) = _copy_to_julia_array_impl(arr)

function _copy_to_julia_array_impl(arr::NDArray{T,N}) where {T,N}
    if _struct_storage_type(T)
        out = Array{T}(undef, size(arr))
        isempty(out) && return out
        _assert_struct_kernel("Host transfer", T)
        fields = ntuple(fieldcount(T)) do i
            projected = StructField{i}().(arr)
            try
                Array(projected)
            finally
                destroy!(projected)
            end
        end
        for i in eachindex(out)
            out[i] = StructConstructor{T}()(ntuple(j -> fields[j][i], fieldcount(T))...)
        end
        return out
    end
    out = Array{T}(undef, size(arr))
    isempty(out) && return out
    store = Legate.attach_external_col_major(out)
    ptr = cuNumeric.nda_store_to_ndarray(store.handle)
    finalize(store.handle)
    attached = NDArray(ptr, T, Val(N), out)
    try
        copyto!(attached, arr)
        get_ptr(attached) # Block until the copy into `out` completes.
    finally
        destroy!(attached)
    end
    return out
end

function (::Type{Array{T}})(arr::NDArray{S,N}) where {T,S,N}
    out = _copy_to_julia_array(arr)
    return T === S ? out : copyto!(Array{T}(undef, size(arr)), out)
end

(::Type{Array{T,N}})(arr::NDArray{S,N}) where {T,S,N} = Array{T}(arr)

(::Type{Array})(arr::NDArray{T,N}) where {T,N} = Array{T}(arr)

# conversion from Base Julia array to NDArray
# Julia Arrays are column-major; Legate stores are row-major. For N>=2 we
# materialize a C-ordered buffer via permutedims, attach it with the original
# shape, and keep that buffer as `parent` for lifetime.
function _nda_from_julia_struct_array(arr::Array{T,N}) where {T,N}
    isempty(arr) && return _undef_array(T, size(arr))
    _assert_struct_kernel("Construction from a host Array", T)
    # `map` keeps Bool fields as Array{Bool}; broadcasting would build a BitArray.
    fields = ntuple(i -> NDArray(map(StructField{i}(), arr)), fieldcount(T))
    try
        return StructConstructor{T}().(fields...)
    finally
        foreach(destroy!, fields)
    end
end

# A 0-d store cannot run the fused kernel, but can be filled with its element.
function _nda_from_julia_struct_array(arr::Array{T,0}) where {T}
    out = _undef_array(T, ())
    nda_fill_struct_array(out, arr[])
    return out
end

function _nda_from_julia_array(arr::Array{T,0}) where {T}
    _struct_storage_type(T) && return _nda_from_julia_struct_array(arr)
    return cuNumeric.nda_attach_external(arr)
end

function _nda_from_julia_array(arr::Array{T,1}) where {T}
    _struct_storage_type(T) && return _nda_from_julia_struct_array(arr)
    # Prototype: the attachment borrows Julia memory only for this copy.
    # Preserve the source through completion, not just task submission.
    GC.@preserve arr begin
        attached = cuNumeric.nda_attach_external(arr)
        try
            out = copy(attached)
            GC.@preserve attached out begin
                issue_execution_fence(; block=true)
            end
            return out
        finally
            destroy!(attached)
        end
    end
end

function _nda_from_julia_array(arr::Array{T,N}) where {T,N}
    _struct_storage_type(T) && return _nda_from_julia_struct_array(arr)
    tmp = permutedims(arr, reverse(ntuple(identity, Val(N))))
    return cuNumeric.nda_attach_external(tmp; shape=size(arr))
end

function (::Type{<:NDArray{T}})(arr::Array{T,N}) where {T,N}
    return _nda_from_julia_array(arr)
end

function (::Type{<:NDArray{A}})(arr::Array{B,N}) where {A,B,N}
    # If types differ, cast in Julia first (creating a temp) then attach
    return _nda_from_julia_array(convert(Array{A}, arr))
end

function (::Type{<:NDArray})(arr::Array{T,N}) where {T,N}
    return _nda_from_julia_array(arr)
end

# Base.convert(::Type{<:NDArray{T}}, a::A) where {T, A} = NDArray(T(a))::NDArray{T}
# Base.convert(::Type{T}, a::T) where {T <: NDArray} = a

# #! NEED TO THROW ERROR ON PROMOTION TO DOUBLE PRECISION??
# #! ADD MECHANISM LIKE @allowscalar, @allowdouble ??
# Base.convert(::Type{NDArray{T}}, a::NDArray) where {T} = as_type(copy(a), T)
# Base.convert(::Type{NDArray{T,N}}, a::NDArray{<:Any,N}) where {T,N} = as_type(copy(a), T)

#### ARRAY/INDEXING INTERFACE ####
# https://docs.julialang.org/en/v1/manual/interfaces/#Indexing

@doc"""
    Base.eltype(arr::NDArray)

Returns the element type of the `NDArray`.
"""
Base.eltype(arr::NDArray{T}) where {T} = T

@doc"""
    dim(arr::NDArray)
    Base.ndims(arr::NDArray)

Return the number of dimensions of the `NDArray`.

# Examples
```@repl
arr = cuNumeric.rand(2, 3, 4);
dim(arr)
ndims(arr)
```
"""

dim(::NDArray{T,N}) where {T,N} = N::Int
Base.ndims(::NDArray{T,N}) where {T,N} = N::Int
@doc"""
    Base.size(arr::NDArray)
    Base.size(arr::NDArray, dim::Integer)

Return the size of the given `NDArray`.

- `Base.size(arr)` returns a tuple of dimensions of the array.
- `Base.size(arr, dim)` returns the size of the array along the specified dimension `dim`.

# Examples
```@repl
arr = cuNumeric.rand(3, 4, 5);
size(arr)
size(arr, 2)
```
"""
Base.size(arr::NDArray{<:Any,N}) where {N} = cuNumeric.shape(arr)
Base.size(arr::NDArray, dim::Integer) = dim <= ndims(arr) ? size(arr)[dim] : 1
Base.isempty(arr::NDArray) = any(==(0), size(arr))
Base.length(arr::NDArray) = prod(size(arr))

@doc"""
    Base.firstindex(arr::NDArray, dim::Integer)
    Base.lastindex(arr::NDArray, dim::Integer)
    Base.lastindex(arr::NDArray)

Provide the first and last valid indices along a given dimension `dim` for `NDArray`.

# Examples
```@repl
arr = cuNumeric.rand(4, 5);
firstindex(arr, 2)
lastindex(arr, 2)
lastindex(arr)
```
"""
Base.firstindex(arr::NDArray, dim::Integer) = 1
Base.lastindex(arr::NDArray, dim::Integer) = size(arr, dim)
Base.lastindex(arr::NDArray) = length(arr)
Base.IndexStyle(::Type{<:NDArray}) = IndexCartesian()

Base.axes(arr::NDArray) = Base.OneTo.(size(arr))
Base.view(arr::NDArray, inds...) = arr[inds...] # NDArray slices are views by default.

_view_slice(::Colon, n) = (0, n)
_view_slice(i::Integer, _) = _zero_based_index(i)
_view_slice(i::AbstractUnitRange{<:Integer}, _) = _zero_based_range(i)

function Base.view(
    arr::NDArray{T,N}, inds::Vararg{Union{Integer,AbstractUnitRange{<:Integer},Colon},N}
) where {T,N}
    @boundscheck checkbounds(arr, inds...)
    slices = map(_view_slice, inds, size(arr))
    sliced = nda_get_slice(arr, slice_array(slices...))
    rank = N - count(i -> i isa Integer, inds)
    return _view_dropdims(sliced, inds, Val(rank))
end

_view_dropdims(sliced::NDArray{T,N}, inds, ::Val{N}) where {T,N} = sliced

function _view_dropdims(sliced::NDArray, inds, rank::Val)
    try
        dropped = Int32[d - 1 for d in eachindex(inds) if inds[d] isa Integer]
        return nda_squeeze(sliced, dropped, rank; parent=sliced.parent)
    finally
        destroy!(sliced)
    end
end

# All-colon getindex copies, but view/dotview must retain the original store.
# A separate handle is required because @accelerate frees temporary views.
function Base.view(arr::NDArray{T,N}, ::Vararg{Colon,N}) where {T,N}
    return nda_get_slice(arr, slice_array((nothing, nothing)))
end
Base.view(arr::NDArray{T,0}) where {T} = nda_reshape_array(arr, ())

function Base.show(io::IO, arr::NDArray{T,0}) where {T}
    print(io, summary(arr), "(")
    @allowscalar show(io, arr[])
    return print(io, ")")
end

# Used by print(arr), println(arr), and nested displays
function Base.show(io::IO, arr::NDArray)
    return show(io, Array(arr))
end

# Used for full REPL display
function Base.show(io::IO, ::MIME"text/plain", arr::NDArray)
    summary(io, arr)

    isempty(arr) && return nothing

    println(io, ":")
    return Base.print_array(io, Array(arr))
end
#### ARRAY INDEXING AND SLICES ####

@doc"""
    arr[i, j]
    arr[i]
    arr[:, j]
    arr[i, :]
    arr[i:j, :]
    arr[:, k:l]
    arr[i:j, k:l]
    arr[:, :, ...]
    arr[...] = val
    arr[i, j] = rhs
    arr[i:j, k:l] = rhs

Overloads `Base.getindex` and `Base.setindex!` to support multidimensional indexing and slicing on `cuNumeric.NDArray`s.

Slicing supports combinations of `Integer`, `UnitRange`, and `Colon()` for selecting ranges of rows and columns.
Integer indices drop their dimensions; ranges and colons retain them.
Using one colon per dimension (`v[:]`, `A[:, :]`, etc.) returns an `NDArray`
copy. `view` and dotted assignment share the original storage instead.
Linear range/colon indexing of multidimensional arrays is unsupported; use one
index per dimension.

Assignment also supports:
- Writing NDArray slices to NDArray regions
- Broadcasting a scalar `val::Float32` or `Float64` into a slice

# Examples
```@repl
A = cuNumeric.fill(1.0, (3, 3));
A[1, 2]
A[1:2, 2:3] = cuNumeric.ones(2, 2);
A[:, 1] = 5.0;
Array(A)
```
 """
##### REGULAR ARRAY INDEXING ####
@inline function Base.getindex(
    arr::NDArray{T,N}, idxs::Vararg{Integer,N}
) where {T<:SUPPORTED_NUMERIC_TYPES,N}
    @boundscheck checkbounds(arr, idxs...)
    assertscalar("getindex")
    acc = NDArrayAccessor{T,N}()
    return read(acc, arr.ptr, to_cpp_index(Int.(idxs)))
end

function Base.getindex(arr::NDArray{T,0}) where {T<:SUPPORTED_NUMERIC_TYPES}
    assertscalar("getindex")
    acc = NDArrayAccessor{T,1}()
    zero_index = StdVector([UInt64(0)]) #! CAN I PREALLOCATE THIS SOMEHOW
    return read(acc, arr.ptr, zero_index)
end

@inline function Base.getindex(arr::NDArray{Bool,N}, idxs::Vararg{Integer,N}) where {N}
    @boundscheck checkbounds(arr, idxs...)
    assertscalar("getindex")
    acc = NDArrayAccessor{CxxWrap.CxxBool,N}()
    return read(acc, arr.ptr, to_cpp_index(Int.(idxs)))
end

function Base.getindex(arr::NDArray{Bool,0})
    assertscalar("getindex")
    acc = NDArrayAccessor{CxxWrap.CxxBool,1}()
    zero_index = StdVector([UInt64(0)]) #! CAN I PREALLOCATE THIS SOMEHOW
    return read(acc, arr.ptr, zero_index)
end

#! TODO SUPPORT CONVERSION OF VALUES
@inline function Base.setindex!(
    arr::NDArray{T,N}, value::T, idxs::Vararg{Integer,N}
) where {T,N}
    @boundscheck checkbounds(arr, idxs...)
    assertscalar("setindex!")
    return _setindex!(Val{N}(), arr, value, idxs...)
end

@inline function Base.setindex!(
    arr::NDArray{Complex{T},N}, value::T, idxs::Vararg{Integer,N}
) where {T,N}
    @boundscheck checkbounds(arr, idxs...)
    assertscalar("setindex!")
    return _setindex!(Val{N}(), arr, Complex{T}(value), idxs...)
end

@inline function Base.setindex!(
    arr::NDArray{T,N}, value, idxs::Vararg{Integer,N}
) where {T,N}
    @boundscheck checkbounds(arr, idxs...)
    assertscalar("setindex!")
    return _setindex!(Val{N}(), arr, convert(T, value), idxs...)
end

function _setindex!(::Val{0}, arr::NDArray{T,0}, value::T) where {T<:SUPPORTED_NUMERIC_TYPES}
    acc = NDArrayAccessor{T,1}()
    return write(acc, arr.ptr, StdVector(UInt64[0]), value)
end

function _setindex!(::Val{0}, arr::NDArray{Bool,0}, value::Bool)
    acc = NDArrayAccessor{CxxWrap.CxxBool,1}()
    return write(acc, arr.ptr, StdVector(UInt64[0]), value)
end

function _setindex!(
    ::Val{N}, arr::NDArray{T,N}, value::T, idxs::Vararg{Integer,N}
) where {T<:SUPPORTED_NUMERIC_TYPES,N}
    acc = NDArrayAccessor{T,N}()
    return write(acc, arr.ptr, to_cpp_index(Int.(idxs)), value)
end

function _setindex!(
    ::Val{N}, arr::NDArray{Bool,N}, value::Bool, idxs::Vararg{Integer,N}
) where {N}
    acc = NDArrayAccessor{CxxWrap.CxxBool,N}()
    return write(acc, arr.ptr, to_cpp_index(Int.(idxs)), value)
end

# Struct elements have no typed accessor; move one element through a slice.
@inline _struct_element_slice(arr::NDArray{T,N}, idxs::Vararg{Integer,N}) where {T,N} =
    nda_get_slice(arr, slice_array(map(_zero_based_index, idxs)...))

function Base.getindex(arr::NDArray{T,0}) where {T}
    _struct_storage_type(T) || throw(Base.CanonicalIndexError("getindex", typeof(arr)))
    assertscalar("getindex")
    return _copy_to_julia_array(arr)[]
end

@inline function Base.getindex(arr::NDArray{T,N}, idxs::Vararg{Integer,N}) where {T,N}
    _struct_storage_type(T) || throw(Base.CanonicalIndexError("getindex", typeof(arr)))
    @boundscheck checkbounds(arr, idxs...)
    assertscalar("getindex")
    element = _struct_element_slice(arr, idxs...)
    try
        return only(_copy_to_julia_array(element))
    finally
        destroy!(element)
    end
end

function _setindex!(::Val{N}, arr::NDArray{T,N}, value::T, idxs::Vararg{Integer,N}) where {T,N}
    _struct_storage_type(T) || throw(Base.CanonicalIndexError("setindex!", typeof(arr)))
    N == 0 && return nda_fill_struct_array(arr, value)
    element = _struct_element_slice(arr, idxs...)
    try
        return nda_fill_struct_array(element, value)
    finally
        destroy!(element)
    end
end

#### START OF SLICING ####
# LHS slices from `nda_get_slice` are invisible to `@accelerate`; destroy
# the view handle after submitting the assign so they cannot pile up under Julia
# GC (which sees each NDArray as ~pointer-sized).
function _setindex_slice!(lhs::NDArray{T}, rhs::NDArray, slices) where {T}
    s = nda_get_slice(lhs, slices)
    try
        # cuPyNumeric's assign broadcasts rhs to the slice shape; check first so a
        # mismatch raises DimensionMismatch as in Base instead of writing silently.
        Base.setindex_shape_check(rhs, size(s)...)
        src = checked_promote_arr(rhs, T)
        try
            copyto!(s, src)
        finally
            src === rhs || destroy!(src)
        end
    finally
        destroy!(s)
    end
    return nothing
end

@inline _zero_based_index(i::Integer) = (Int(i) - 1, Int(i))
@inline _zero_based_range(i::AbstractUnitRange{<:Integer}) = (Int(first(i)) - 1, Int(last(i)))

@inline function Base.setindex!(
    lhs::NDArray{T,2}, rhs::NDArray, ::Colon, j::Integer
) where {T}
    @boundscheck checkbounds(lhs, :, j)
    return _setindex_slice!(
        lhs, rhs, slice_array((0, size(lhs, 1)), _zero_based_index(j))
    )
end

@inline function Base.setindex!(
    lhs::NDArray{T,2}, rhs::NDArray, i::Integer, ::Colon
) where {T}
    @boundscheck checkbounds(lhs, i, :)
    return _setindex_slice!(lhs, rhs, slice_array(_zero_based_index(i)))
end

@inline function Base.setindex!(
    lhs::NDArray{T,2}, rhs::NDArray, i::AbstractUnitRange{<:Integer}, ::Colon
) where {T}
    @boundscheck checkbounds(lhs, i, :)
    return _setindex_slice!(
        lhs, rhs, slice_array(_zero_based_range(i), (0, size(lhs, 2)))
    )
end

@inline function Base.setindex!(
    lhs::NDArray{T,2}, rhs::NDArray, ::Colon, j::AbstractUnitRange{<:Integer}
) where {T}
    @boundscheck checkbounds(lhs, :, j)
    return _setindex_slice!(
        lhs, rhs, slice_array((0, size(lhs, 1)), _zero_based_range(j))
    )
end

@inline function Base.setindex!(
    lhs::NDArray{T,2},
    rhs::NDArray,
    i::AbstractUnitRange{<:Integer},
    j::Integer,
) where {T}
    @boundscheck checkbounds(lhs, i, j)
    return _setindex_slice!(
        lhs, rhs, slice_array(_zero_based_range(i), _zero_based_index(j))
    )
end

@inline function Base.setindex!(
    lhs::NDArray{T,2},
    rhs::NDArray,
    i::Integer,
    j::AbstractUnitRange{<:Integer},
) where {T}
    @boundscheck checkbounds(lhs, i, j)
    return _setindex_slice!(
        lhs, rhs, slice_array(_zero_based_index(i), _zero_based_range(j))
    )
end

@inline function Base.setindex!(
    lhs::NDArray{T,2},
    rhs::NDArray,
    i::AbstractUnitRange{<:Integer},
    j::AbstractUnitRange{<:Integer},
) where {T}
    @boundscheck checkbounds(lhs, i, j)
    return _setindex_slice!(
        lhs, rhs, slice_array(_zero_based_range(i), _zero_based_range(j))
    )
end

@inline function Base.setindex!(
    lhs::NDArray{T,1}, rhs::NDArray, i::AbstractUnitRange{<:Integer}
) where {T}
    @boundscheck checkbounds(lhs, i)
    return _setindex_slice!(lhs, rhs, slice_array(_zero_based_range(i)))
end

@inline function Base.getindex(arr::NDArray{T,2}, ::Colon, j::Integer) where {T}
    return view(arr, :, j)
end

@inline function Base.getindex(arr::NDArray{T,2}, i::Integer, ::Colon) where {T}
    return view(arr, i, :)
end

@inline function Base.getindex(
    arr::NDArray{T,2}, i::AbstractUnitRange{<:Integer}, ::Colon
) where {T}
    @boundscheck checkbounds(arr, i, :)
    return nda_get_slice(
        arr, slice_array(_zero_based_range(i), (0, size(arr, 2)))
    )
end

@inline function Base.getindex(
    arr::NDArray{T,2}, ::Colon, j::AbstractUnitRange{<:Integer}
) where {T}
    @boundscheck checkbounds(arr, :, j)
    return nda_get_slice(
        arr, slice_array((0, size(arr, 1)), _zero_based_range(j))
    )
end

@inline function Base.getindex(
    arr::NDArray{T,2}, i::AbstractUnitRange{<:Integer}, j::Integer
) where {T}
    return view(arr, i, j)
end

@inline function Base.getindex(
    arr::NDArray{T,2}, i::Integer, j::AbstractUnitRange{<:Integer}
) where {T}
    return view(arr, i, j)
end

@inline function Base.getindex(
    arr::NDArray{T,2},
    i::AbstractUnitRange{<:Integer},
    j::AbstractUnitRange{<:Integer},
) where {T}
    @boundscheck checkbounds(arr, i, j)
    return nda_get_slice(
        arr, slice_array(_zero_based_range(i), _zero_based_range(j))
    )
end

@inline function Base.getindex(
    arr::NDArray{T,1}, i::AbstractUnitRange{<:Integer}
) where {T}
    @boundscheck checkbounds(arr, i)
    return nda_get_slice(arr, slice_array(_zero_based_range(i)))
end

function Base.getindex(arr::NDArray, i::AbstractUnitRange{<:Integer})
    return throw(
        ArgumentError(
            "linear range indexing of multidimensional NDArrays is unsupported; " *
            "use one index per dimension",
        ),
    )
end

function Base.setindex!(arr::NDArray, rhs::NDArray, i::AbstractUnitRange{<:Integer})
    return throw(
        ArgumentError(
            "linear range assignment to multidimensional NDArrays is unsupported; " *
            "use one index per dimension",
        ),
    )
end

@inline function Base.getindex(
    arr::NDArray{T,N}, c::Vararg{Colon,N}
) where {T,N}
    return Base.copy(arr)
end

function Base.getindex(arr::NDArray, ::Vararg{Colon})
    return throw(
        ArgumentError(
            "linear colon indexing of multidimensional NDArrays is unsupported; " *
            "use one colon per dimension",
        ),
    )
end

@inline function Base.setindex!(
    arr::NDArray{T,N}, rhs::NDArray{T}, c::Vararg{Colon,N}
) where {T,N}
    Base.setindex_shape_check(rhs, size(arr)...)
    return Base.copyto!(arr, rhs)
end

function Base.setindex!(arr::NDArray{T}, rhs::NDArray{T}, ::Vararg{Colon}) where {T}
    return throw(
        ArgumentError(
            "linear colon assignment to multidimensional NDArrays is unsupported; " *
            "use one colon per dimension",
        ),
    )
end

@inline function Base.setindex!(
    arr::NDArray{T,2}, val::T, ::Colon, j::Integer
) where {T}
    @boundscheck checkbounds(arr, :, j)
    s = nda_get_slice(
        arr, slice_array((0, size(arr, 1)), _zero_based_index(j))
    )
    nda_fill_array(s, val)
    return destroy!(s)
end

@inline function Base.setindex!(
    arr::NDArray{T,2}, val::T, i::Integer, ::Colon
) where {T}
    @boundscheck checkbounds(arr, i, :)
    s = nda_get_slice(arr, slice_array(_zero_based_index(i)))
    nda_fill_array(s, val)
    return destroy!(s)
end

@inline function Base.fill!(arr::NDArray{T}, val::SUPPORTED_ARRAY_TYPES) where {T}
    nda_fill_array(arr, convert(T, val))
    return arr
end

function Base.fill!(arr::NDArray{T}, val) where {T}
    _struct_storage_type(T) || return invoke(fill!, Tuple{AbstractArray,Any}, arr, val)
    nda_fill_struct_array(arr, convert(T, val))
    return arr
end

#### INITIALIZATION OF NDARRAYS ####
@doc"""
    NDArray{T}(undef, dims::Int...)
    NDArray{T}(undef, dims::Dims)

Allocate an `NDArray{T}`. Storage is zero-initialized so it can be read immediately.
"""
NDArray{T}(::UndefInitializer, dims::Dims{N}) where {T<:SUPPORTED_ARRAY_TYPES,N} =
    nda_zeros_array(dims, T)
function NDArray{T}(::UndefInitializer, dims::Int...) where {T<:SUPPORTED_ARRAY_TYPES}
    return NDArray{T}(undef, dims)
end

@doc"""
    cuNumeric.fill(val::T, dims::Dims)
    cuNumeric.fill(val::T, dims::Int...)

Create an `NDArray` filled with the scalar value `val`, with the shape specified by `dims`.

# Examples
```@repl
cuNumeric.fill(7.5, (2, 3))
cuNumeric.fill(0, 4)
```
"""
function fill(val::T, dims::Dims) where {T<:SUPPORTED_TYPES}
    return nda_full_array(dims, val)
end

function fill(val::T, dims::Dims) where {T}
    _struct_storage_type(T) || throw(MethodError(fill, (val, dims)))
    return fill!(_undef_array(T, dims), val)
end

function fill(val::T, dims::Int...) where {T}
    return fill(val, dims)
end

function fill(val::T, dim::Int) where {T}
    return fill(val, (dim,))
end

@doc"""
    cuNumeric.trues(dims::Tuple, val)
    cuNumeric.trues(dim::Int, val)
    cuNumeric.trues(dims::Int...)

Create an `NDArray` filled with the true, with the shape specified by `dims`.

# Examples
```@repl
cuNumeric.trues(2, 3)
```
"""
trues(dim::Int) = cuNumeric.fill(true, dim)
trues(dims::Dims) = cuNumeric.fill(true, dims)
trues(dims::Int...) = cuNumeric.fill(true, dims)

@doc"""
    cuNumeric.falses(dims::Tuple, val)
    cuNumeric.falses(dim::Int, val)
    cuNumeric.falses(dims::Int...)

Create an `NDArray` filled with the false, with the shape specified by `dims`.

# Examples
```@repl
cuNumeric.falses(2, 3)
```
"""
falses(dims::Dims) = cuNumeric.fill(false, dims)
falses(dims::Int...) = cuNumeric.fill(false, dims)
falses(dim::Int) = cuNumeric.fill(false, dim)

@doc"""
    cuNumeric.zeros([T=Float32,] dims::Int...)
    cuNumeric.zeros([T=Float32,] dims::Tuple)

Create an NDArray with element type `T`, of all zeros with size specified by `dims`.
The default type is Float32 if not specified.

# Examples
```@repl
cuNumeric.zeros(2, 2)
cuNumeric.zeros(Float64, 3)
cuNumeric.zeros(Int32, (2,3))
```
"""
function zeros(::Type{T}, dims::Dims{N}) where {T<:SUPPORTED_TYPES,N}
    return nda_zeros_array(dims, T)
end

function zeros(::Type{T}, dims::Int...) where {T<:SUPPORTED_TYPES}
    return zeros(T, dims)
end

function zeros(dims::Dims)
    return zeros(DEFAULT_FLOAT, dims)
end

function zeros(dims::Int...)
    return zeros(DEFAULT_FLOAT, dims)
end

function zeros(::Type{T}) where {T}
    return nda_zeros_array((), T)
end

function zeros()
    return zeros(DEFAULT_FLOAT)
end

function zeros_like(arr::NDArray{T,N}) where {T,N}
    return zeros(T, Base.size(arr))
end

@doc"""
    cuNumeric.ones([T=Float32,] dims::Int...)
    cuNumeric.ones([T=Float32,] dims::Tuple)

Create an NDArray with element type `T`, of all zeros with size specified by `dims`.
The default type is Float32 if not specified.

# Examples
```@repl
cuNumeric.ones(2, 2)
cuNumeric.ones(Float32, 3)
cuNumeric.ones(Int32, (2, 3))
```
"""
function ones(::Type{T}, dims::Dims) where {T}
    return nda_full_array(dims, T(1))
end

function ones(::Type{T}, dims::Int...) where {T}
    return ones(T, dims)
end

function ones(dims::Dims{N}) where {N}
    return ones(DEFAULT_FLOAT, dims)
end

function ones(dims::Int...)
    return ones(DEFAULT_FLOAT, dims)
end

function ones(::Type{T}) where {T}
    return cuNumeric.fill(T(1), ())
end

function ones()
    return ones(DEFAULT_FLOAT)
end

#### OPERATIONS ####
@doc"""
    reshape(arr::NDArray, dims::Dims{N}; copy::Val{C}=Val(false)) where {N,C}
    reshape(arr::NDArray, dims::Int...; copy::Val{C}=Val(false)) where {C}

Return a new `NDArray` reshaped to the specified dimensions.

By default (`copy=Val(false)`) the result shares data with `arr`.
Pass `copy=Val(true)` to allocate a deep copy; the intermediate reshape
view is then destroyed eagerly. Use `Val` (not a runtime `Bool`) so the
return type stays concrete — a `Bool` branch widens inference.

# Examples
```@repl
arr = cuNumeric.ones(4, 3)
reshape(arr, (3, 4))
reshape(arr, 12)
reshape(arr, (3, 4); copy=Val(true))
```
"""

# `copy` is a type parameter via Val{C}, so the default path constant-folds
# and stays type-stable (needed by solve's 1D-rhs reshape).
function reshape(arr::NDArray{T}, i::Dims{N}; copy::Val{C}=Val(false)) where {T,N,C}
    _struct_storage_type(T) && return _reshape_struct(arr, i)
    reshaped = nda_reshape_array(arr, i)
    if C
        copied = Base.copy(reshaped)
        destroy!(reshaped)
        return copied
    end
    return reshaped
end

# cuPyNumeric copies non-view reshapes with a typed kernel that rejects records.
# Reshape each numeric field and rebuild, so struct reshapes always copy.
# TODO return a view when the reshape needs no copy, as numeric reshapes do.
function _reshape_struct(arr::NDArray{T}, dims::Dims) where {T}
    prod(dims) == length(arr) || throw(
        DimensionMismatch(
            "new dimensions $(dims) must be consistent with array length $(length(arr))"
        ),
    )
    isempty(arr) && return _undef_array(T, dims)
    _assert_struct_kernel("Reshaping", T)
    fields = ntuple(fieldcount(T)) do i
        projected = StructField{i}().(arr)
        try
            reshape(projected, dims; copy=Val(true))
        finally
            destroy!(projected)
        end
    end
    try
        return StructConstructor{T}().(fields...)
    finally
        foreach(destroy!, fields)
    end
end

function reshape(arr::NDArray, i::Int...; copy::Val{C}=Val(false)) where {C}
    return reshape(arr, i; copy=Val{C}())
end

# Ignore the scalar indexing here...
Base.only(x::NDArray{T,0}) where {T} = @allowscalar x[]

function Base.only(x::NDArray{T,N}) where {T,N}
    length(x) == 1 ||
        throw(ArgumentError("collection must contain exactly 1 element"))

    return @allowscalar x[firstindex(x)]
end

Base.fetch(x::NDArray) = only(x)

@doc"""
    ==(arr1::NDArray, arr2::NDArray)
    !=(arr1::NDArray, arr2::NDArray)

Element-wise equality reduced to a 0-d `NDArray{Bool}` (not a Julia `Bool`).
Same shape and values yields true; mismatched shape or rank yields false.
Mixed dtypes follow Julia `==` (promote, then compare). Use `fetch` or `A[]`
(with `allowscalar`) for a host value. Broadcast `.==` / `.!=` stay elementwise.

# Examples
```@repl
a = cuNumeric.ones(2, 2)
b = cuNumeric.ones(2, 2)
a == b
c = cuNumeric.zeros(2, 2)
a == c
```
"""
function Base.:(==)(a::NDArray, b::NDArray)
    size(a) == size(b) || return cnscalar(NDArray(false))
    if _struct_storage_type(eltype(a)) || _struct_storage_type(eltype(b))
        return _struct_array_equal(a, b)
    end
    return cnscalar(_array_equal_impl(a, b))
end

struct StructEqual end
@inline (::StructEqual)(x, y) = x == y

# cuPyNumeric cannot compare records. Evaluate the element type's own `==`
# in the fused kernel so user-defined equality and NaN semantics match Base.
function _struct_array_equal(a::NDArray, b::NDArray)
    isempty(a) && return cnscalar(NDArray(true))
    _assert_struct_kernel("Comparison", _struct_storage_type(eltype(a)) ? eltype(a) : eltype(b))
    if ndims(a) == 0
        return cnscalar(NDArray(_copy_to_julia_array(a) == _copy_to_julia_array(b)))
    end
    equal = StructEqual().(a, b)
    try
        return all(equal)
    finally
        destroy!(equal)
    end
end

function _array_equal_impl(a::NDArray{T}, b::NDArray{T}) where {T}
    out = _undef_array(Bool, ())
    return nda_binary_reduction!(out, cuNumeric.EQUAL, a, b)
end

function _array_equal_impl(a::NDArray{A}, b::NDArray{B}) where {A,B}
    T = promote_type(A, B)
    return _array_equal_promoted(a, b, T)
end

function _array_equal_promoted(a::NDArray{T}, b::NDArray{T}, ::Type{T}) where {T}
    return _array_equal_impl(a, b)
end
function _array_equal_promoted(a::NDArray, b::NDArray{T}, ::Type{T}) where {T}
    p1 = unchecked_promote_arr(a, T)
    result = _array_equal_impl(p1, b)
    destroy!(p1)
    return result
end
function _array_equal_promoted(a::NDArray{T}, b::NDArray, ::Type{T}) where {T}
    p2 = unchecked_promote_arr(b, T)
    result = _array_equal_impl(a, p2)
    destroy!(p2)
    return result
end
function _array_equal_promoted(a::NDArray, b::NDArray, ::Type{T}) where {T}
    p1 = unchecked_promote_arr(a, T)
    p2 = unchecked_promote_arr(b, T)
    result = _array_equal_impl(p1, p2)
    destroy!(p1)
    destroy!(p2)
    return result
end

@doc"""
    ==(arr::NDArray, julia_arr::Array)
    ==(julia_arr::Array, arr::NDArray)

Compare an `NDArray` and a Julia `Array` for element-wise equality.

Returns `true` if both arrays have the same shape and all corresponding elements are equal.
Returns `false` otherwise (including if sizes differ, with a warning).

!!! warning

    This function uses scalar indexing and should not be used in production code. This is meant for testing.


# Examples
```@repl
arr = cuNumeric.ones(2, 2)
julia_arr = ones(2, 2)
arr == julia_arr
julia_arr == arr
julia_arr2 = zeros(2, 2)
arr == julia_arr2
```
"""
function Base.:(==)(arr::NDArray, julia_arr::Array)
    return julia_arr == Array(arr)
end

Base.:(==)(julia_arr::Array, arr::NDArray) = (arr == julia_arr)

@doc"""
    isapprox(arr1::NDArray, arr2::NDArray; atol=0, rtol=0)
    isapprox(arr::NDArray, julia_array::AbstractArray; atol=0, rtol=0)
    isapprox(julia_array::AbstractArray, arr::NDArray; atol=0, rtol=0)

Approximate equality comparison between two `NDArray`s or between an `NDArray` and a Julia `AbstractArray`.

Returns `true` if the arrays have the same shape and all corresponding elements are approximately equal
within the given absolute tolerance `atol` and relative tolerance `rtol`.

The second and third methods handle comparisons between `NDArray` and Julia arrays by forwarding to
a common comparison function.

!!! warning

    This function uses scalar indexing and should not be used in production code. This is meant for testing.


# Examples
```@repl
arr1 = cuNumeric.ones(2, 2)
arr2 = cuNumeric.ones(2, 2)
julia_arr = ones(2, 2)
isapprox(arr1, arr2)
isapprox(arr1, julia_arr)
isapprox(julia_arr, arr2)
```
"""
function Base.isapprox(julia_array::AbstractArray{T}, arr::NDArray{T}; atol=0, rtol=0) where {T}
    #! REPLCE THIS WITH BIN_OP isapprox
    return compare(julia_array, arr, _maybe_fetch(atol), _maybe_fetch(rtol))
end

function Base.isapprox(arr::NDArray{T}, julia_array::AbstractArray{T}; atol=0, rtol=0) where {T}
    return compare(julia_array, arr, _maybe_fetch(atol), _maybe_fetch(rtol))
end

function Base.isapprox(arr::NDArray{T}, arr2::NDArray{T}; atol=0, rtol=0) where {T}
    return compare(arr, arr2, _maybe_fetch(atol), _maybe_fetch(rtol))
end

# HDF5 signature. A leftover empty/truncated file from a crashed write has no
# header, and opening it in a Legate HDF5 task aborts the runtime.
const _HDF5_MAGIC = UInt8[0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a]

function _hdf5_check_dataset(dataset::AbstractString)
    return isempty(dataset) && throw(ArgumentError("HDF5 dataset name must be non-empty"))
end

function _is_hdf5_file(path::AbstractString)
    isfile(path) || return false
    filesize(path) < length(_HDF5_MAGIC) && return false
    return open(path, "r") do io
        return read(io, length(_HDF5_MAGIC)) == _HDF5_MAGIC
    end
end

# A truncated leftover `.h5` is not a valid file and makes HDF5CombineVDS abort.
# Leave a real HDF5 file in place so Legate can truncate it. Do not touch
# `*_legate_vds`: that directory holds the payload of a VDS write, and we
# cannot tell a stale sidecar from one a later read still needs.
function _prepare_h5write(path::AbstractString, dataset::AbstractString)
    _hdf5_check_dataset(dataset)
    isdir(path) && throw(ArgumentError("h5write path must be a file, got directory $path"))
    parent = dirname(path)
    if !isempty(parent) && parent != "." && !isdir(parent)
        throw(ArgumentError("h5write parent directory does not exist: $parent"))
    end
    if ispath(path) && !_is_hdf5_file(path)
        rm(path; force=true)
    end
    return nothing
end

function _prepare_h5read(path::AbstractString, dataset::AbstractString)
    _hdf5_check_dataset(dataset)
    isdir(path) && throw(ArgumentError("h5read path must be a file, got directory $path"))
    isfile(path) || throw(ArgumentError("HDF5 file does not exist: $path"))
    _is_hdf5_file(path) || throw(ArgumentError("not an HDF5 file: $path"))
    return nothing
end

"""
    h5write(path::String, dataset::String, arr::NDArray)

Write an `NDArray` directly to an HDF5 dataset without a host copy or dimension flip.

A leftover empty or truncated `.h5` from a crashed write is removed first.
A valid HDF5 file is left in place so Legate can overwrite it. The
`*_legate_vds` sidecar is not touched: it holds the payload of a VDS write.

# Arguments
- `path`: Path to the HDF5 file.
- `dataset`: Name of the dataset to write.
- `arr`: The array to write.
"""
function h5write(path::String, dataset::String, arr::NDArray{T,N}) where {T,N}
    _prepare_h5write(path, dataset)
    st_handle = get_store(arr)
    # NDArrays are row-major, so this writes straight through (no dim flip, no warning).
    la = Legate.LogicalArray{T,N}(st_handle, size(arr))
    return Legate.h5write(path, dataset, la)
end

"""
    h5read(path::String, dataset::String; layout::Symbol=:row) -> NDArray

Read a dataset from an HDF5 file into an `NDArray`.

# Arguments
- `path`: Path to the HDF5 file.
- `dataset`: Name of the dataset to read.

# Keywords
- `layout`: On-disk memory order, either `:row` (default) or `:col`.
"""
function h5read(path::String, dataset::String; kwargs...)
    _prepare_h5read(path, dataset)
    la = Legate.h5read(path, dataset; kwargs...)
    T = eltype(la)
    N = Int(Legate.dim(la))
    st = LegateInternal.data(la.handle)  # call data on the raw impl
    ptr = nda_store_to_ndarray(st)  # pass directly
    arr = NDArray(ptr, T, Val(N), nothing)
    return la.order === :col && N > 1 ? transpose(arr) : arr
end
