
# Tests from Flux, probably not the optimal testset organisation!
# (When CUDA is not available, these are run with JLArrays)

@testset "CUDA" begin
  x = randn(5, 5)
  cx = cu(x)
  @test cx isa CuArray

  @test_skip onecold(cu([1.0, 2.0, 3.0])) == 3  # passes with CuArray with Julia 1.6, but fails with JLArray

  x = onehotbatch([1, 2, 3], 1:3)
  cx = cu(x)
  @test cx isa OneHotMatrix && cx.indices isa CuArray
  @test (cx .+ 1) isa CuArray

  xs = rand(5, 5)
  ys = onehotbatch(1:5,1:5)
  @test collect(cu(xs) .+ cu(ys)) ≈ collect(xs .+ ys)
end

@testset "gpu indexing" begin
  x = onehotbatch([1, 2, 3, 2], 1:3)
  cx = cu(x)

  # These worked on OneHotArrays v0.2.7
  @test cx[:, 1:2] isa OneHotMatrix
  @test cx[:, 1:2].indices isa CuArray

  @test @allowscalar cx[:,1] isa OneHotVector  # column, needs @allowscalar on v0.2.7
  @test @allowscalar cx[:,1].indices isa Integer
  @test collect(@allowscalar cx[:,end]) == [0,1,0]

  @test cx[2,:] isa CuArray{Bool}  # row, is not onehot!
  @test sum(cx[2,:]) == 2
  @test collect(cx[2,:]) == x[2,:]

  # These were broken on OneHotArrays v0.2.7
  @test @allowscalar cx[2,2] == x[2,2]
  @test collect(cx) == collect(x)
  @test Matrix(cx) == Matrix(x) == collect(x)
  @test Array{Float32}(cx) == Array{Float32}(x) == collect(x)
  @test convert(AbstractArray{Float32}, cx) isa CuArray{Float32}
  @test collect(convert(AbstractArray{Float32}, cx)) == collect(x)
end

@testset "onehot gpu" begin
  y = onehotbatch(ones(3), 1:2) |> cu;
  @test (repr("text/plain", y); true)

  #NOTE: this would require something that can compute gradient... we don't have that here?
  #@test gradient(A -> sum(A * y), gA)[1] isa CuArray
end

@testset "LinearAlgebra" begin
  y = onehotbatch(ones(3), 1:2) |> cu;
  gA = rand(3, 2) |> cu;

  # some specialized implementations call only mul! and not *, so we must ensure this works
  @test LinearAlgebra.mul!(similar(gA, 3, 3), gA, y) ≈ gA*y
  @test LinearAlgebra.mul!(similar(gA, 3, 1), gA, onehot(1, 1:2)) ≈ gA*onehot(1, 1:2)

  @test_throws DimensionMismatch LinearAlgebra.mul!(similar(gA, 3, 4), gA, y)

  gB = rand(3, 3) |> cu
  @test_throws DimensionMismatch LinearAlgebra.mul!(similar(gB, 3, 3), gB, y)

  y = reshape(y, 3, 2)  # not one-hot
  gA = rand(2, 3) |> cu
  @test LinearAlgebra.mul!(similar(gA, 2, 2), gA, y) ≈ gA*y

  A = cu([1 3 5; 2 4 6; 3 6 9])
  b3_dense = cu(Array(OneHotMatrix([1, 1, 2], 4)))
  b3 = OneHotMatrix(cu([1, 1, 2]), 4)

  d1 = fill(NaN, 3, 4) |> cu
  @test mul!(d1, A, b3') == A * b3_dense'
  @test mul!(d1, A, transpose(b3)) == A * transpose(b3_dense)
end

@testset "onehotbatch(::CuArray, ::UnitRange)" begin
  y1 = onehotbatch([1, 3, 0, 2], 0:9) |> cu
  y2 = onehotbatch([1, 3, 0, 2] |> cu, 0:9)
  @test y1.indices == y2.indices
  @test y1 == y2  # issue 28
  @test isequal(y1, y2)
  @test y1 != onehotbatch([1, 3, 0, 1] |> cu, 0:9)

  if !CUDA.functional()
    # Here CUDA gives an error which @test_throws does not notice,
    # although with JLArrays @test_throws it's fine.
    @test_throws Exception onehotbatch([1, 3, 0, 2] |> cu, 1:10)
    @test_throws Exception onehotbatch([1, 3, 0, 2] |> cu, -2:2)
  end
end

@testset "onecold gpu" begin
  y = onehotbatch(ones(3), 1:10) |> cu;
  l = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']
  @test onecold(y) isa CuArray
  @test onecold(y) == cu([1, 1, 1])  # == doesn't work across devices
  @test y[3,:] isa CuArray
  @test y[3,:] == cu([0, 0, 0])  # == doesn't work across devices
  @test onecold(y, l) == ['a', 'a', 'a']
end

@testset "onehot forward map to broadcast" begin
  oa = OneHotArray(rand(1:10, 5, 5), 10) |> cu
  @test all(map(identity, oa) .== oa)
  @test all(map(x -> 2 * x, oa) .== 2 .* oa)
end

@testset "show gpu" begin
  x = onehotbatch([1, 2, 3], 1:3)
  cx = cu(x)
  # 3-arg show
  @test contains(repr("text/plain", cx), "1  ⋅  ⋅")
  @test contains(repr("text/plain", cx), string(typeof(cx.indices)))
  # 2-arg show, https://github.com/FluxML/Flux.jl/issues/1905
  @test repr(cx) == "Bool[1 0 0; 0 1 0; 0 0 1]"
end

@testset "reductions gpu" begin
  x = onehotbatch([1, 2, 3, 2], 1:3)
  cx = cu(x)
  @test sum(cx) == 4
  @test collect(sum(cx; dims = 2)) == sum(x; dims = 2)
  @test count(cx) == 4
  @test cx[:] isa CuArray{Bool}
  @test collect(cx[:]) == x[:]
  @test collect(argmax(cx; dims = 2)) == argmax(x; dims = 2)
end

@testset "findall gpu" begin
  x = cu(onehotbatch([3, 1, 3, 2], 1:3))
  for y in (x, view(x, :, 2), view(x, :, 1:2:4), reshape(x, 3, 2, 2),
            reshape(x, 2, 6), vec(x), cu(OneHotArray(Int[], 3)),
            cu(OneHotArray([0, 3, 4, 1], 3)), cu(OneHotArray(Float32[1, 2.5], 3)))
    expected = findall(collect(y))
    actual = findall(y)
    @test actual isa CuArray
    @test eltype(actual) == eltype(expected)
    @test collect(actual) == expected
  end
end

@testset "views gpu" begin  # issue 40
  x = onehotbatch([1, 2, 3, 2], 1:3)
  cx = cu(x)
  v = view(cx, :, 2:3)
  @test v isa OneHotMatrix
  @test v == cx[:, 2:3]
  @test collect(v) == x[:, 2:3]
  gA = cu(rand(Float32, 2, 3))
  @test collect(gA * v) ≈ collect(gA) * x[:, 2:3]
  @test contains(repr("text/plain", v), "1  ⋅")
  @test (repr(eachslice(cx; dims = 2)); true)  # issue 28
end

@testset "reshaped gpu" begin
  x = onehotbatch([1 2 3 2; 3 3 1 2], 1:3)  # 3×2×4
  cx = cu(x)

  # still one-hot, issue 31
  r = reshape(cx, 3, :)
  gA = cu(rand(Float32, 2, 8))
  @test collect(gA * r') ≈ collect(gA) * collect(r)'
  @test collect(mul!(similar(gA, 2, 3), gA, r')) ≈ collect(gA) * collect(r)'
  gW = cu(rand(Float32, 2, 3))
  g = gradient(W -> sum(W * r), gW)[1]
  @test g isa CuArray
  @test collect(g) ≈ gradient(W -> sum(W * reshape(x, 3, :)), collect(gW))[1]

  # not one-hot, issue 48
  n = reshape(cx, 6, :)
  gB = cu(rand(Float32, 2, 6))
  @test collect(gB * n) ≈ collect(gB) * collect(n)
  @test collect(mul!(similar(gB, 2, 4), gB, n)) ≈ collect(gB) * collect(n)
  gC = cu(rand(Float32, 2, 4))
  @test collect(gC * n') ≈ collect(gC) * collect(n)'
  @test collect(onecold(n)) == onecold(reshape(x, 6, :))

  for (y, yc) in ((r, reshape(x, 3, :)), (n, reshape(x, 6, :)))
    @test collect(y) == Array(y) == collect(yc)
    @test copy(y) isa CuArray{Bool}
    @test collect(Float32.(y)) == Float32.(collect(yc))
    @test convert(AbstractArray{Float32}, y) isa CuArray{Float32}
    @test y == reshape(cu(x), size(y))
    @test (repr("text/plain", y); true)
  end
end
