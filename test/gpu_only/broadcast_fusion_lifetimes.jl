using cuNumeric, Test

_lifetime_affine(x, y, scale) = scale * x + y
_lifetime_second(x, y, shift) = x - y + shift

# Return only outputs, host expectations and weak references. Neither the
# broadcast expressions nor the input wrappers should survive this call.
@noinline function _submit_lifetime_broadcast(policy, dims, siblings)
    host_parent = reshape(Float32.(1:prod(dims .+ 2)), dims .+ 2)
    parent = NDArray(host_parent)
    indices = ntuple(d -> 2:(dims[d] + 1), length(dims))
    # Native slices currently support ranks 1-3. Use dense inputs above that.
    a = length(dims) <= 3 ? view(parent, indices...) : NDArray(host_parent[indices...])
    b = cuNumeric.fill(0.5f0, dims)
    d = similar(a)
    bc = Base.broadcasted(_lifetime_affine, a, b, 1.25f0)
    expected = _lifetime_affine.(host_parent[indices...], 0.5f0, 1.25f0)
    refs = (WeakRef(parent), WeakRef(a), WeakRef(b))
    if siblings
        e = similar(a)
        second = Base.broadcasted(_lifetime_second, a, b, 2.0f0)
        cuNumeric.copyto_fused_siblings!(policy, (d, e), (bc, second))
        expected2 = _lifetime_second.(host_parent[indices...], 0.5f0, 2.0f0)
        return (d, e), (expected, expected2), refs
    end
    cuNumeric.fuse_broadcast_tree!(policy, d, bc)
    return (d,), (expected,), refs
end

@testset "Submitted broadcasts own their arguments after Julia GC" begin
    for dims in ((37, 43), (3, 5, 7), (3, 2, 5, 7), (3, 2, 3, 2, 5, 7)),
        policy in (cuNumeric.FixedOffsets{Int32}(), cuNumeric.FixedOffsets{Int64}(),
            cuNumeric.AdaptiveOffsets()), siblings in (false, true)

        outputs, expected, refs = _submit_lifetime_broadcast(policy, dims, siblings)
        try
            # Collect inputs and drain their native handles before the explicit
            # completion fence. Submitted tasks must retain their own copies.
            GC.gc(true)
            cuNumeric.drain_pending_frees!()
            @test all(ref -> ref.value === nothing, refs)
            cuNumeric.issue_execution_fence(; block=true)
            for (output, answer) in zip(outputs, expected)
                @test Array(output) ≈ answer
            end
        finally
            foreach(cuNumeric.destroy!, outputs)
        end
    end
end
