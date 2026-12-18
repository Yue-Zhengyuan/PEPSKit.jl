using Test
using CUDA, AMDGPU

@isdefined(TestSuite) || include("../testsuite/TestSuite.jl")
using .TestSuite

is_buildkite = get(ENV, "BUILDKITE", "false") == "true"

if !is_buildkite
    TestSuite.utility_diff_maps(Vector)
end

CUDA.functional() && TestSuite.utility_diff_maps(CuArray)
AMDGPU.functional() && TestSuite.utility_diff_maps(ROCArray)
