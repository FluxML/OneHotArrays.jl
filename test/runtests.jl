using OneHotArrays
using Test, LinearAlgebra
using Adapt: adapt
using Compat: stack
using Aqua

@testset "Aqua" begin
  Aqua.test_all(OneHotArrays; ambiguities = false, persistent_tasks = false)
  # Only against Base and our dependencies: e.g. StaticArrays, loaded by NNlib's dependencies,
  # defines StaticMatrix * AbstractVector.
  owners = (OneHotArrays, Base, Core, LinearAlgebra, OneHotArrays.Adapt,
            OneHotArrays.ChainRulesCore, OneHotArrays.GPUArraysCore, OneHotArrays.NNlib)
  ambs = filter(Test.detect_ambiguities(OneHotArrays)) do (m1, m2)
    Base.moduleroot(m1.module) in owners && Base.moduleroot(m2.module) in owners
  end
  @test isempty(ambs)
end

@testset "OneHotArray" begin
  include("array.jl")
end

@testset "Constructors" begin
  include("onehot.jl")
end

@testset "Linear Algebra" begin
  include("linalg.jl")
end

using Zygote
import CUDA
if CUDA.functional()
  using CUDA  # exports CuArray, etc
  CUDA.allowscalar(false)
  using CUDA: @allowscalar
  @info "starting CUDA tests"
else
  @info "CUDA not functional, testing with JLArrays instead"
  using JLArrays  # fake GPU array, for testing
  JLArrays.allowscalar(false)
  using JLArrays: @allowscalar
  cu = jl
  CuArray{T,N} = JLArray{T,N}
end

@testset "GPUArrays" begin
  include("gpu.jl")
end
