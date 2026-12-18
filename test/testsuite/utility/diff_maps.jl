using Test
using ChainRulesTestUtils
using Adapt, TensorKit, Zygote
using PEPSKit: dtmap, sdiag_pow

function utility_diff_maps(AT)
    return @testset "Differentiable maps ($AT)" begin
        if AT === Vector
            test_rrule(dtmap, x -> x^3, randn(5, 5); check_inferred = false)
        end

        @testset "Diagonal powers ($T)" for T in (Float32, ComplexF32, Float64, ComplexF64)
            d = T[1.0e-16, 0.25, 4]
            s = adapt(AT, DiagonalTensorMap(d, ComplexSpace(3)))
            for p in (0.5, -0.5)
                powered = sdiag_pow(s, p)
                gradient = only(Zygote.gradient(X -> real(sum(sdiag_pow(X, p).data)), s))
                @test storagetype(powered) === storagetype(gradient) === storagetype(s)
                @test TensorMap(powered) ≈ sdiag_pow(TensorMap(s), p)
                # Only negative powers discard small modes, including in the pullback.
                expected = p .* d .^ (p - 1)
                p < 0 && (expected[1] = 0)
                @test all(isapprox.(gradient.data, adapt(AT, expected)))
            end
        end
    end
end
