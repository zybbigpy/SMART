# Full Plane-Wave HF Note Formula Map

Use this file when translating the local note `apssamp (1).tex` into code.
The note is not bundled with this skill; the formulas below are already
rewritten into this skill's convention and do not require it.

## Density Convention

```text
rho_mn(k) = < c_n^\dagger(k) c_m(k) >
rho(k) = U(k) occ(k) U(k)^\dagger
```

Every formula from the note must be written in this convention before coding an
`einsum`. Do not preserve alternate density-order formulas in this skill.

## Plane-Wave Translation Matrix

The note defines

```text
T(Q)_ij = delta_{G_i, G_j + Q}
T(Q)^T = T(-Q)
```

This matches the template convention:

```text
(T_Q)_{out,in} = delta_{G_out, G_in + Q}
```

For the standard density,

```text
n_Q = sum_k Tr[rho(k) T_Q]
    = sum_{k,G} < c^\dagger_{G+Q}(k) c_G(k) >
```

With the plane-wave field convention `psi(r)=sum_G c_G exp(i(k+G).r)`,
this `n_Q` multiplies `exp(-i Q.r)` in the real-space density.

The template implements this as `density_fourier_components(density, basis)`.

## Full Plane-Wave HF

In the standard convention, use

```text
H_H = norm * sum_Q V(Q) n_Q T_Q^\dagger
H_F(k) = -norm * sum_{p,Q} V(p-k+Q) T_Q^\dagger rho(p) T_Q
```

When checking against handwritten component formulas, always translate the
operator expectation into `rho_mn = <c_n^\dagger c_m>` first.

## Seed Patterns

For a symmetric or Fermi-liquid-like seed, start from the noninteracting density.
If that density is diagonal in G, the Hartree contribution should vanish when
the model declares `V(q=0)=0` or an equivalent neutral-background subtraction.

For a density-wave or Wigner-crystal-like seed, add small Hermitian off-diagonal
G-sector components on the chosen reciprocal-vector shell. Keep this as a seed
only: rebuild the final physical density from the final mean-field Hamiltonian
before ranking energies.

## Scope

This skill is for full plane-wave HF. Keep reduced-basis machinery out of this
skill unless it is explicitly renamed or split.
