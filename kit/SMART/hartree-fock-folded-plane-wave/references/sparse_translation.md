# Sparse Translation Backend

Use this reference when optimizing the dense template interaction contractions.
Do not remove or replace the dense functions; keep them as the reference
implementation for small-system validation.

## Dense Reference

The template Fock contraction is

```python
fock = -norm * np.einsum(
    "kpQ,Qam,pmn,Qnb->kab",
    vq_tensor,
    Tdag,
    density,
    translations,
    optimize=True,
)
```

This is the clearest expression of

```text
H_F(k) = -norm sum_{p,Q} V(p-k+Q) T_Q^dagger rho(p) T_Q
```

and should remain the reference path.

## Sparse Equivalence

For the template translation convention,

```text
(T_Q)_{out,in} = delta_{G_out,G_in+Q}
```

each column of `T_Q` has at most one nonzero entry. Store the nonzero map as

```python
inn, out = nonzero_indices_with_TQ_out_in_equal_1
```

Then

```text
(T_Q^dagger rho(p) T_Q)_{inn_a,inn_b}
  = rho(p)_{out_a,out_b}
```

where `out_a` is the shifted partner of `inn_a`. The sparse Fock contraction is

```python
shifted_density = density[:, out[:, None], out[None, :]]
contribution = np.einsum("kp,pab->kab", vq_tensor[:, :, iq], shifted_density)
fock[:, inn[:, None], inn[None, :]] -= norm * contribution
```

The Hartree term

```text
H_H = norm sum_Q V(Q) n_Q T_Q^dagger
```

is filled by

```python
h0[inn, out] += norm * vq_hartree[iq] * n_q[iq]
```

because `T_Q^dagger[in,out] = 1`.

## Required Validation

Before using the sparse path for a new adapter or after changing basis
conventions, compare against the dense path on a small system:

```python
err = dense_sparse_interaction_error(rho, basis, vq_hartree, vq_tensor, norm)
assert err["hartree_max_abs_diff"] < 1e-12
assert err["fock_max_abs_diff"] < 1e-12
assert err["nq_max_abs_diff"] < 1e-12
```

The sparse path is not a new formula and must not change results except for
floating-point ordering at roundoff level.

## Benchmarking

Benchmark the contraction separately from `rho` and `vq_tensor` construction:

1. Precompute `density`, `vq_hartree`, and `vq_tensor`.
2. Warm up each backend once.
3. Time repeated calls and report median/min/max.
4. Use a timeout or small basis for the dense backend; dense contractions can be
   impractical beyond small smoke tests.

Report `num_k`, `num_G`, `num_Q`, backend, median time, and max dense-sparse
difference.
