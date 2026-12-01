_check_mul_size(A, B) = size(A, 2) == size(B, 1) ||
  throw(DimensionMismatch("Matrix column must correspond with OneHot size: $(size(A, 2)) != $(size(B, 1))"))

# A * B for one-hot B selects columns of A
function _mul_onehot(A, B)
  _isonehot(B) || return _mul_fallback(A, B)
  _check_mul_size(A, B)
  return _select_columns(A, _indices(B))
end
_select_columns(A, i::Integer) = A[:, i]
_select_columns(A, i::AbstractArray) = NNlib.gather(A, i)

_mul_fallback(A, B::AbstractVector) = invoke(*, Tuple{AbstractMatrix, AbstractVector}, A, B)
_mul_fallback(A, B::AbstractMatrix) = invoke(*, Tuple{AbstractMatrix, AbstractMatrix}, A, B)

Base.:(*)(A::AbstractMatrix, B::OneHotLike) = _mul_onehot(A, B)
# resolve ambiguities with LinearAlgebra
Base.:(*)(A::Diagonal, b::OneHotLike{<:Any, <:Any, 1}) = _mul_onehot(A, b)
Base.:(*)(A::LinearAlgebra.AbstractTriangular, b::OneHotLike{<:Any, <:Any, 1}) = _mul_onehot(A, b)

# u' * b with a one-hot vector b is a dot product
function _dot_onehot(u, b)
  _isonehot(b) || return u * _dense(b)
  _check_mul_size(u, b)
  return u[only(_indices(b))]
end
Base.:(*)(u::LinearAlgebra.AdjOrTransAbsVec, b::OneHotLike{<:Any, <:Any, 1}) = _dot_onehot(u, b)
Base.:(*)(u::Adjoint{<:Number, <:AbstractVector}, b::OneHotLike{<:Any, <:Any, 1}) = _dot_onehot(u, b)
Base.:(*)(u::Transpose{Bool, <:AbstractVector}, b::OneHotLike{<:Any, <:Any, 1}) = _dot_onehot(u, b)

for (wrapper, wrap) in [(:Adjoint, :adjoint), (:Transpose, :transpose)]
  @eval begin
    function Base.:*(A::$wrapper{<:Any, <:AbstractMatrix{T}}, b::OneHotVector) where T
      size(A, 2) == length(b) ||
          throw(DimensionMismatch("Matrix column must correspond with OneHot size: $(size(A, 2)) != $(length(b))"))

      return A[:, onecold(b)]
    end

    # u' * B is a row vector, as in LinearAlgebra
    function Base.:*(u::$wrapper{<:Any, <:AbstractVector}, B::OneHotLike{<:Any, <:Any, 2})
      _isonehot(B) || return u * _dense(B)
      _check_mul_size(u, B)
      return $wrap(NNlib.gather(parent(u), _indices(B)))
    end

    LinearAlgebra.mul!(Y::AbstractMatrix, A::AbstractMatrix, B::$wrapper{Bool, <:OneHotLike{<:Any, <:Any, 2}}) =
      _mul_adjoint_onehot!(Y, A, B)
    # resolve an ambiguity with LinearAlgebra on Julia 1.10
    LinearAlgebra.mul!(Y::AbstractMatrix, A::LinearAlgebra.AbstractTriangular, B::$wrapper{Bool, <:OneHotLike{<:Any, <:Any, 2}}) =
      _mul_adjoint_onehot!(Y, A, B)
  end
end

# note that the fill! is the same thing done by NNlib.scatter so it is not more expensive
function _mul_adjoint_onehot!(Y, A, B)
  _isonehot(parent(B)) || return _mul_fallback!(Y, A, B)
  if size(A,2) ≠ size(B,1)
    throw(DimensionMismatch("Matrix column must correspond with the OneHot Size $(size(A,2)) ≠ $(size(B,1))"))
  end
  if !(size(Y,1) == size(A,1) && size(Y,2) == size(B,2))
    throw(DimensionMismatch("Invalid output matrix size for multiplication of matrix sizes $(size(A)) and $(size(B))"))
  end
  fill!(Y, zero(eltype(Y)))
  return NNlib.scatter!(+, Y, A, _indices(parent(B)))
end

LinearAlgebra.mul!(Y::AbstractVecOrMat, A::AbstractMatrix, B::OneHotLike) = _mul_onehot!(Y, A, B)
# resolve ambiguities with LinearAlgebra on Julia 1.10
LinearAlgebra.mul!(Y::AbstractMatrix, A::LinearAlgebra.AbstractTriangular, B::OneHotLike{<:Any, <:Any, 2}) =
  _mul_onehot!(Y, A, B)
LinearAlgebra.mul!(Y::AbstractVecOrMat, A::LinearAlgebra.AbstractTriangular, B::OneHotLike{<:Any, <:Any, 1}) =
  _mul_onehot!(Y, A, B)

function _mul_onehot!(Y, A, B)
  _isonehot(B) || return _mul_fallback!(Y, A, B)
  if size(A,2) ≠ size(B,1)
    throw(DimensionMismatch("Matrix column must correspond with the OneHot Size $(size(A,2)) ≠ $(size(B,1))"))
  end
  if !(size(Y,1) == size(A,1) && size(Y,2) == size(B,2))
    throw(DimensionMismatch("Invalid output matrix size for multiplication of matrix sizes $(size(A)) and $(size(B))"))
  end
  idxs =  _indices(B)
  if idxs isa Integer  # occurs whe B is AbstractVector
    copyto!(Y, view(A, :, idxs))
  else
    NNlib.gather!(Y, A, idxs)
  end
end

# when B is not one-hot, e.g. reshape(B, 2L, :)
_mul_fallback!(Y, A, B) = invoke(mul!, Tuple{AbstractArray, AbstractMatrix, AbstractVecOrMat}, Y, A, B)
_mul_fallback!(Y, A, B::Union{GPUOneHotLike, LinearAlgebra.AdjOrTrans{Bool, <:GPUOneHotLike}}) = mul!(Y, A, _dense(B, eltype(Y)))
