"""
    sdiag_pow(s, p::Real; tol=eps(real(scalartype(s)))^(3 / 4))

Raise the diagonal of `s` to power `p` with PEPSKit's relative cutoff for negative powers.
For a dense input, only the diagonal contributes to the value and the derivative.
"""
function sdiag_pow(s::DiagonalTensorMap, p::Real; tol::Real = eps(real(scalartype(s)))^(3 / 4))
    return power(s, p; rtol = tol)
end
function sdiag_pow(s::AbstractTensorMap{T, S, 1, 1}, p::Real; kwargs...) where {T, S}
    return TensorMap(sdiag_pow(DiagonalTensorMap(s), p; kwargs...))
end

"""Square root at a diagonal primal, allowing full matrix variations."""
squareroot(t::AbstractTensorMap) = sdiag_pow(t, 0.5)

"""Fourth root at a diagonal primal, allowing full matrix variations."""
fourthroot(t::AbstractTensorMap) = sdiag_pow(t, 0.25)

"""Apply the full matrix power pullback and project to the input tensor space."""
function _root_pullback(Δ, t, C, p)
    Δt = zerovector(t, promote_type(scalartype(Δ), scalartype(C)))
    MatrixAlgebraKit.power_pullback!(Δt, DiagonalTensorMap(t), DiagonalTensorMap(C), Δ, p)
    return ProjectTo(t)(Δt)
end

function ChainRulesCore.rrule(
        f::Union{typeof(squareroot), typeof(fourthroot)}, t::AbstractTensorMap{T, S, 1, 1}
    ) where {T, S}
    C = f(t)
    p = f === squareroot ? 0.5 : 0.25
    function root_pullback(ΔC)
        Δ = unthunk(ΔC)
        return NoTangent(), Δ isa AbstractZero ? Δ : _root_pullback(Δ, t, C, p)
    end
    return C, root_pullback
end

"""
    absorb_s(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)
    absorb_s!(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)

Given SVD result `U`, `S` and `V`, absorb singular values `S` into `U` and `V` by:
```
    U -> U * sqrt(S), V -> sqrt(S) * V
```
The in-place version `absorb_s!` overwrites `U` and `V`.
"""
function absorb_s(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)
    @assert !isdual(space(S, 1))
    sqrt_S = sdiag_pow(S, 0.5)
    return U * sqrt_S, sqrt_S * V
end
function absorb_s!(U::AbstractTensorMap, S::DiagonalTensorMap, V::AbstractTensorMap)
    @assert !isdual(space(S, 1))
    sqrt_S = sdiag_pow(S, 0.5)
    return rmul!(U, sqrt_S), lmul!(sqrt_S, V)
end

# avoids a conversion to a dense TensorMap by flip
function _fliptwist_s!(s::DiagonalTensorMap)
    for (f₁, f₂) in fusiontrees(s)
        data = s[f₁, f₂]
        _, θ = only(flip((f₁, f₂), (1, 2)))
        θ *= twist(f₁.uncoupled[1])
        scale!(data, θ)
    end
    return DiagonalTensorMap(s.data, flip(s.domain))
end

# Check whether diagonals contain degenerate values up to absolute or relative tolerance
function is_degenerate_spectrum(
        S; atol::Real = 0, rtol::Real = atol > 0 ? 0 : sqrt(eps(scalartype(S)))
    )
    approx = (x, y) -> isapprox(real(x), real(y); atol, rtol)
    # we need to distinguish vectors in the subspace
    # to avoid symmetry breaking rotations. vectors in
    # different blocks are safe.
    for (_, b) in blocks(S)
        s = diagview(b)
        n = length(s)
        n < 2 && continue
        left = view(s, 1:(n - 1))
        right = view(s, 2:n)
        mapreduce(approx, |, left, right; init = false) && return true
    end
    return false
end

# There are no rrules for rotl90 and rotr90 in ChainRules.jl
function ChainRulesCore.rrule(::typeof(rotl90), a::AbstractMatrix)
    function rotl90_pullback(x)
        if !iszero(x)
            x = if x isa Tangent
                ChainRulesCore.construct(typeof(a), ChainRulesCore.backing(x))
            else
                x
            end
            x = rotr90(x)
        end

        return NoTangent(), x
    end
    return rotl90(a), rotl90_pullback
end

function ChainRulesCore.rrule(::typeof(rotr90), a::AbstractMatrix)
    function rotr90_pullback(x)
        if !iszero(x)
            x = if x isa Tangent
                ChainRulesCore.construct(typeof(a), ChainRulesCore.backing(x))
            else
                x
            end
            x = rotl90(x)
        end

        return NoTangent(), x
    end
    return rotr90(a), rotr90_pullback
end

"""
    _iszero_tangent(Δ) -> Bool

Whether `Δ` is the cotangent of an input that did not contribute to the output.
"""
_iszero_tangent(Δ) = Δ isa Union{Nothing, AbstractZero}
"""
    _entry_tangent(Δs, i...)

The unthunked cotangent of entry `i` of `Δs`, or `nothing` if it is zero.
"""
function _entry_tangent(Δs, i...)
    return _iszero_tangent(Δs) || _iszero_tangent(Δs[i...]) ? nothing : unthunk(Δs[i...])
end

# TODO: link to Zygote.showgrad once they update documenter.jl
"""
    @showtypeofgrad(x)

Macro utility to show to type of the gradient that is about to accumulate for `x`.

See also `Zygote.@showgrad`.
"""
macro showtypeofgrad(x)
    return :(
        Zygote.hook($(esc(x))) do x̄
            println($"∂($x) = ", repr(typeof(x̄)))
            x̄
        end
    )
end

"""
Randomly take the dual of `ElementarySpace`s in `Vs` with propability `p`
"""
function random_dual!(Vs::AbstractMatrix{E}; p = 0.7) where {E <: ElementarySpace}
    for (i, V) in enumerate(Vs)
        (rand() < p) && (Vs[i] = V')
    end
    return Vs
end
