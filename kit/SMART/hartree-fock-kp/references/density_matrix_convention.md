# Density Matrix Convention

This skill standardizes the density matrix convention so adapters and solvers do not silently disagree.

## Definition

For a fixed momentum `k`, let the single-particle basis operators be

```text
c_m(k), c_m^\dagger(k)
```

where `m` is the model-basis index: spin, valley, orbital, layer, sublattice, or any adapter-defined label.

The density matrix is

```text
rho_{mn}(k) = < c_n^\dagger(k) c_m(k) >
```

In words: the first matrix index is the annihilated/output basis component, and the second matrix index is the created/input basis component.

## Eigenvector Construction

`np.linalg.eigh(H)` returns eigenvectors as columns:

```text
H(k) u_alpha(k) = epsilon_alpha(k) u_alpha(k)
```

with component `u_{m alpha}`. The density matrix is built as

```text
rho_{mn}(k) = sum_alpha f_alpha(k) u_{m alpha}(k) u^*_{n alpha}(k)
```

In NumPy:

```python
rho_k = evecs_k @ np.diag(occupations_k) @ evecs_k.conj().T
```

Do not use `evecs.conj() @ occ @ evecs.T`; that is the opposite index convention for this skill.

Before using eigenvectors to build densities or form factors, verify their normalization:

```text
U(k)^dagger U(k) = I
```

Perform this check immediately after every `np.linalg.eigh` call. If it fails,
stop before constructing `rho`; this indicates an unusable NumPy/LAPACK
environment for HF density construction, not a valid alternate convention.

For imported wavefunctions or generalized eigenproblems with a non-orthogonal basis, state and check the overlap convention:

```text
U(k)^dagger S(k) U(k) = I
```

## Consequences

Electron number:

```text
N = sum_k Tr rho(k)
```

One-body observable:

```text
<O> = sum_k Tr[rho(k) O(k)]
```

For Hermitian `O`, this is real up to numerical noise.

Simple plane-wave exchange used by the template:

```text
H_F(k)_{mn} = - sum_{k'} w_{k'} V(k' - k) rho_{mn}(k')
```

This matches the template contraction with the weight already included in `vq`:

```python
fock = -np.einsum("kp,pmn->kmn", vq, density)
```

Note the output subscripts `kmn`: with `density[p, m, n] = rho_mn(p)`, this places
`-sum_p V rho_mn(p)` at Fock element `[m, n]`. Using `knm` stores the transpose
(=conjugate) of the Fock matrix and is wrong for complex `H0` or complex orders.

## Actual and Reference Densities

This file defines the actual single-particle density:

```text
rho_actual(k) = U(k) occ(k) U(k)^dagger
```

Many continuum HF calculations instead use a relative density in some interaction terms:

```text
delta_rho(k) = rho_actual(k) - rho_ref(k)
```

Do not infer this silently. Read `reference_density.md` and document whether Fock, Hartree, filling, and observables use `rho_actual` or `delta_rho`.

## How to Detect a Convention Mismatch

Check these before porting another code:

- Does the code build `rho` as `U occ U^dagger`? If yes, it matches this skill.
- Does it build `rho` as `U.conj() occ U.T` or use `states.conj() @ occ @ states.T`? If yes, inspect carefully; it is likely the transposed convention.
- Does the Fock contraction use `rho_{mn}` or `rho_{nm}`?
- Does the observable code use `Tr[rho O]`, `Tr[O rho]`, or explicit index sums?
- For one fully occupied eigenvector `u`, does `rho @ u = u`? This should hold in this skill.

If importing data from another convention, convert with

```python
rho_skill = rho_other.T
```

or, for Hermitian density matrices, equivalently `rho_other.conj()`, but prefer the transpose statement because it makes the index conversion explicit.
