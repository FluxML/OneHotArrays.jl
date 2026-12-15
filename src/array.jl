"""
    OneHotArray{T, N, M, I} <: AbstractArray{Bool, M}
    OneHotArray(indices, L)

A one-hot `M`-dimensional array with `L` labels (i.e. `size(A, 1) == L` and `sum(A, dims=1) == 1`)
stored as a compact `N == M-1`-dimensional array of indices.

Typically constructed by [`onehot`](@ref) and [`onehotbatch`](@ref).
Parameter `I` is the type of the underlying storage, and `T` its eltype.
"""
struct OneHotArray{T, N, var"N+1", I<:Union{T, AbstractArray{T, N}}} <: AbstractArray{Bool, var"N+1"}
  indices::I
  nlabels::Int
end
OneHotArray{T, N, I}(indices, L::Int) where {T, N, I} = OneHotArray{T, N, N+1, I}(indices, L)
OneHotArray(indices::T, L::Int) where {T<:Integer} = OneHotArray{T, 0, 1, T}(indices, L)
OneHotArray(indices::I, L::Int) where {T, N, I<:AbstractArray{T, N}} = OneHotArray{T, N, N+1, I}(indices, L)

_indices(x::OneHotArray) = x.indices
_indices(x::Base.ReshapedArray{<:Any, <:Any, <:OneHotArray}) =
  reshape(parent(x).indices, x.dims[2:end])

"""
    OneHotVector{T} = OneHotArray{T, 0, 1, T}
    OneHotVector(indices, L)

A one-hot vector with `L` labels (i.e. `length(A) == L` and `count(A) == 1`) typically constructed by [`onehot`](@ref).
Stored efficiently as a single index of type `T`, usually `UInt32`.
"""
const OneHotVector{T} = OneHotArray{T, 0, 1, T}
OneHotVector(idx, L) = OneHotArray(idx, L)

"""
    OneHotMatrix{T, I} = OneHotArray{T, 1, 2, I}
    OneHotMatrix(indices, L)

A one-hot matrix (with `L` labels) typically constructed using [`onehotbatch`](@ref).
Stored efficiently as a vector of indices with type `I` and eltype `T`.
"""
const OneHotMatrix{T, I} = OneHotArray{T, 1, 2, I}
OneHotMatrix(indices, L) = OneHotArray(indices, L)

"""
    OneHotLike{T, N, M, I}

Either a [`OneHotArray{T, N, M, I}`](@ref OneHotArray) or a `reshape` of one,
a `Base.ReshapedArray{Bool, M}` whose parent stores indices of type `I`.

A reshape that keeps the first dimension, `size(x, 1) == L`, is still one-hot,
and functions such as `*` and [`onecold`](@ref) work on its indices directly.
"""
const OneHotLike{T, N, var"N+1", I} =
  Union{OneHotArray{T, N, var"N+1", I},
        Base.ReshapedArray{Bool, var"N+1", <:OneHotArray{T, <:Any, <:Any, I}}}

const GPUOneHotArray = OneHotArray{<:Any, <:Any, <:Any, <:AnyGPUArray}
const GPUOneHotLike = Union{GPUOneHotArray, Base.ReshapedArray{Bool, <:Any, <:GPUOneHotArray}}

_isonehot(x::OneHotArray) = true
_isonehot(x::Base.ReshapedArray{<:Any, <:Any, <:OneHotArray}) = (size(x, 1) == parent(x).nlabels)

_check_nlabels(L, xs::OneHotLike...) = all(size.(xs, 1) .== L)

_nlabels(x::OneHotArray) = size(x, 1)
function _nlabels(x::OneHotLike, xs::OneHotLike...)
  L = size(x, 1)
  _check_nlabels(L, xs...) ||
    throw(DimensionMismatch("The number of labels are not the same for all one-hot arrays."))

  return L
end

Base.size(x::OneHotArray) = (x.nlabels, size(x.indices)...)

function Base.getindex(x::OneHotArray{<:Any, N}, i::Int, I::Vararg{Int, N}) where N
  @boundscheck (1 <= i <= x.nlabels) || throw(BoundsError(x, (i, I...)))
  return x.indices[I...] == i
end
function Base.getindex(x::OneHotArray{<:Any, N}, i::Int, I::Vararg{Any, N}) where N
  @boundscheck (1 <= i <= x.nlabels) || throw(BoundsError(x, (i, I...)))
  return x.indices[I...] .== i
end
function Base.getindex(x::OneHotArray{<:Any, N}, ::Colon, I::Vararg{Any, N}) where N
  return OneHotArray(x.indices[I...], x.nlabels)
end
Base.getindex(x::OneHotArray, ::Colon) = vec(_dense(x))
Base.getindex(x::OneHotArray{<:Any, N}, ::Colon, ::Vararg{Colon, N}) where N = x

Base.view(x::OneHotArray{<:Any, N, <:Any, <:AbstractArray}, ::Colon, I::Vararg{Any, N}) where N =
  OneHotArray(view(x.indices, I...), x.nlabels)

# A dense array on the same device, for the generic fallbacks, which would index a GPU array
# element by element.
_dense(x::OneHotLike, ::Type{T} = Bool) where T = T.(x)
_dense(x::Adjoint, ::Type{T} = Bool) where T = adjoint(_dense(parent(x), T))
_dense(x::Transpose, ::Type{T} = Bool) where T = transpose(_dense(parent(x), T))

for eq in (:(==), :isequal)
  @eval function Base.$eq(x::OneHotLike, y::OneHotLike)
    size(x) == size(y) || return false
    _isonehot(x) && _isonehot(y) && _comparable(_indices(x), _indices(y)) &&
      return $eq(_indices(x), _indices(y))
    return $eq(_dense(x), _dense(y))
  end
end
# a view such as view(x, :, 1) stores a 0-dimensional array, a OneHotVector an integer
_comparable(i, j) = (i isa Integer) == (j isa Integer)

Base.mapreduce(f, op, x::GPUOneHotLike; kw...) = mapreduce(f, op, _dense(x); kw...)
Base.count(f, x::GPUOneHotLike; kw...) = count(f, _dense(x); kw...)

function Base.findall(x::GPUOneHotLike)
  # Reshaping preserves linear positions, even if it changes the label dimension.
  a = parent(x)
  indices = vec(_indices(a))
  eltype(indices) <: Integer || return findall(_dense(x))
  L = size(a, 1)
  positions = broadcast(indices, eachindex(indices)) do i, j
    # A stored index outside the label range matches no row.
    1 <= i <= L ? (j - 1) * L + Int(i) : 0
  end
  # keys gives integers for vectors and Cartesian indices for higher ranks.
  return getindex.(Ref(keys(x)), filter(!iszero, positions))
end

Base.similar(x::OneHotArray{<:Any,<:Any,<:Any,<:AbstractArray}, ::Type{T}, size::Base.Dims) where T =
  similar(x.indices, T, size)

function Base.copyto!(dst::DenseArray{T,N}, src::OneHotArray{<:Any,<:Any,N,<:AbstractArray}) where {T,N}
  size(dst) == size(src) || return invoke(copyto!, Tuple{typeof(dst), AbstractArray{Bool,N}}, dst, src)
  dst .= reshape(src.indices, 1, size(src.indices)...) .== (1:src.nlabels)
  return dst
end
function Base.copyto!(dst::DenseArray{T,N}, src::Base.ReshapedArray{Bool,N,<:GPUOneHotArray}) where {T,N}
  size(dst) == size(src) || return invoke(copyto!, Tuple{typeof(dst), AbstractArray{Bool,N}}, dst, src)
  dst .= Bool.(src)
  return dst
end
function Base.copyto!(dst::Array{T,N}, src::OneHotArray{<:Any,<:Any,N,<:AnyGPUArray}) where {T,N}
  copyto!(dst, adapt(Array, src))
end
function Base.copyto!(dst::Array{T,N}, src::Base.ReshapedArray{Bool,N,<:GPUOneHotArray}) where {T,N}
  copyto!(dst, adapt(Array, src))
end
# Julia 1.13's `collect` calls `copyto_unaliased!`, bypassing the methods above
Base.collect(x::OneHotArray{<:Any,<:Any,<:Any,<:AbstractArray}) = copyto!(Array{Bool}(undef, size(x)), x)
Base.collect(x::Base.ReshapedArray{Bool,<:Any,<:GPUOneHotArray}) = copyto!(Array{Bool}(undef, size(x)), x)

function Base.showarg(io::IO, x::OneHotArray, toplevel)
  print(io, ndims(x) == 1 ? "OneHotVector(" : ndims(x) == 2 ? "OneHotMatrix(" : "OneHotArray(")
  Base.showarg(io, x.indices, false)
  print(io, ')')
  toplevel && print(io, " with eltype Bool")
  return nothing
end

# this is from /LinearAlgebra/src/diagonal.jl, official way to print the dots:
function Base.replace_in_print_matrix(x::OneHotLike, i::Integer, j::Integer, s::AbstractString)
  x[i,j] ? s : _isonehot(x) ? Base.replace_with_centered_mark(s) : s
end

# copy CuArray versions back before trying to print them:
for fun in (:show, :print_array)  # print_array is used by 3-arg show
  @eval begin
    Base.$fun(io::IO, X::GPUOneHotLike) = Base.$fun(io, adapt(Array, X))
    Base.$fun(io::IO, X::LinearAlgebra.AdjOrTrans{Bool, <:GPUOneHotLike}) = Base.$fun(io, adapt(Array, X))
  end
end

_notall_onehot(x::OneHotArray, xs::OneHotArray...) = false
_notall_onehot(x::OneHotLike, xs::OneHotLike...) = any(x -> !_isonehot(x), (x, xs...))

function Base._cat(dims::Int, x::OneHotLike{<:Any, <:Any, N}, xs::OneHotLike...) where N
  if isone(dims) || _notall_onehot(x, xs...)
    # return cat(map(x -> convert(_onehot_bool_type(x), x), (x, xs...))...; dims = dims)
    return invoke(Base._cat, Tuple{Int, Vararg{AbstractArray{Bool}}}, dims, x, xs...)
  else
    L = _nlabels(x, xs...)
    return OneHotArray(cat(_indices(x), _indices.(xs)...; dims = dims - 1), L)
  end
end
function Base._cat(::Val{dims}, x::OneHotLike{<:Any, <:Any, N}, xs::OneHotLike...) where {N,dims}
  if !(dims isa Integer) || isone(dims) || _notall_onehot(x, xs...)
    # return cat(map(x -> convert(_onehot_bool_type(x), x), (x, xs...))...; dims = dims)
    return invoke(Base._cat, Tuple{Val{dims}, Vararg{AbstractArray{Bool}}}, Val(dims), x, xs...)
  else
    L = _nlabels(x, xs...)
    return OneHotArray(cat(_indices(x), _indices.(xs)...; dims = Val(dims - 1)), L)
  end
end

Base.hcat(x::OneHotLike, xs::OneHotLike...) = cat(x, xs...; dims = Val(2))

# optimized concatenation for matrices and vectors of same parameters
Base.hcat(x::OneHotMatrix, xs::OneHotMatrix...) =
  OneHotMatrix(vcat(_indices(x), _indices.(xs)...), _nlabels(x, xs...))
Base.hcat(x::OneHotVector, xs::OneHotVector...) =
  OneHotMatrix(UInt32[_indices(x), _indices.(xs)...], _nlabels(x, xs...))

function Base.stack(xs::AbstractArray{<:OneHotArray}; dims = :)
  dims isa Colon || return invoke(stack, Tuple{Any}, xs; dims)
  n = _nlabels(first(xs))
  all(x -> _nlabels(x)==n, xs) || throw(DimensionMismatch("The number of labels are not the same for all one-hot arrays."))
  OneHotArray(stack(_indices, xs), n)
end

Base.reduce(::typeof(hcat), xs::AbstractVector{<:OneHotArray{<:Any, 0, 1}}) = stack(xs)
function Base.reduce(::typeof(hcat), xs::AbstractVector{<:OneHotMatrix})
  n = _nlabels(first(xs))
  all(x -> _nlabels(x)==n, xs) || throw(DimensionMismatch("The number of labels are not the same for all one-hot arrays."))
  OneHotArray(reduce(vcat, _indices.(xs)), n)
end

function Adapt.adapt_structure(T, x::OneHotArray)
  indices = adapt(T, _indices(x))
  # e.g. adapt(Array{Float32}, x) converts the indices to Float32
  eltype(indices) <: Integer || (indices = convert(AbstractArray{eltype(x.indices)}, indices))
  return OneHotArray(indices, x.nlabels)
end

function Base.BroadcastStyle(::Type{<:OneHotArray{<:Any, <:Any, var"N+1", T}}) where {var"N+1", T <: AnyGPUArray}
  # We want CuArrayStyle{N+1}(). There's an AbstractGPUArrayStyle but it doesn't do what we need.
  S = Base.BroadcastStyle(T)
  typeof(S)(Val{var"N+1"}())
end
function Base.BroadcastStyle(::Type{<:Base.ReshapedArray{Bool, M, <:OneHotArray{<:Any, <:Any, <:Any, T}}}) where {M, T <: AnyGPUArray}
  S = Base.BroadcastStyle(T)
  typeof(S)(Val{M}())
end

Base.map(f, x::OneHotLike) = Base.broadcast(f, x)

function Base.argmax(x::OneHotLike; dims = Colon())
  if ndims(x) > 1 && _isonehot(x) && dims == 1
    i = _indices(x)
    return reshape(CartesianIndex.(i, CartesianIndices(i)), 1, size(i)...)
  end
  return _argmax(x, dims)
end
_argmax(x, dims) = invoke(argmax, Tuple{AbstractArray}, x; dims = dims)
_argmax(x::GPUOneHotLike, dims) = argmax(_dense(x); dims = dims)
