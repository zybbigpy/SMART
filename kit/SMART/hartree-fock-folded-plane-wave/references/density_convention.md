# Density Convention

This skill uses exactly one density-matrix convention, inherited from
`hartree-fock-kp`.

## Definition

For the full plane-wave basis `|G_i, mu>`, flatten the basis index as `m`.
The density matrix is

```text
rho_mn(k) = < c_n^\dagger(k) c_m(k) >
```

The first index is the annihilated/output basis component. The second index is
the created/input basis component.

## Eigenvector Construction

`np.linalg.eigh(H)` returns eigenvectors as columns. If
`U[:, alpha]` is eigenstate `alpha`, build density only as

```python
rho_k = U @ np.diag(occ_k) @ U.conj().T
```

Equivalently,

```text
rho_mn(k) = sum_alpha occ_alpha(k) U_{m alpha}(k) U^*_{n alpha}(k)
```

Do not add alternate density constructors to this skill.

## Required Checks

For every adapter and imported wavefunction:

```python
assert np.allclose(U.conj().T @ U, np.eye(U.shape[1]))
assert np.allclose(rho, rho.conj().T)
```

Run the `U.conj().T @ U` check immediately after every `np.linalg.eigh` call,
before constructing `rho`. If it fails, stop and treat the current
NumPy/LAPACK environment as unusable for HF density construction.

For occupied eigenvectors:

```python
assert np.allclose(rho @ U[:, alpha], U[:, alpha])
```

For empty eigenvectors:

```python
assert np.allclose(rho @ U[:, alpha], 0)
```

Hermiticity alone is not enough; the eigenvector projector check is mandatory.

## Trace Contractions

Use

```text
N = sum_k Tr rho(k)
<O> = sum_k Tr[rho(k) O(k)]
E_one = sum_k Tr[rho(k) H0(k)]
```

In NumPy, the stack contraction is

```python
np.einsum("kmn,knm->", rho, operator)
```

Any formula from notes or external code must be rewritten into this convention
before it enters solver code, tests, or reusable references.
