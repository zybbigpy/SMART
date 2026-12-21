# Hartree, Fock, Weights, and Energy

Use this file before changing interaction contractions.

## Symbols

```text
k, p    folded mini-BZ momenta
G       reciprocal lattice vectors from the retained G-list
Q       transfer vectors; exact truncated-basis HF needs all distinct G_i - G_j
T_Q     plane-wave translation matrix
Gamma   density vertex, equal to T_Q only when the internal charge vertex is identity
rho     standard density, rho = U occ U^\dagger
V(q)    Coulomb or screened interaction
```

## Weight Convention

For bare Fourier interaction `v(q)`, use `v(q)/A_total` in a bare momentum
sum, with `A_total = Nk * A_uc`. The templates instead use the equivalent
`V(q) = v(q)/A_uc` in the formulas below and apply the `1/Nk` average once.

## Q Set

The exact Hartree/Fock contraction in the truncated basis needs every
`Q = G_i - G_j`: Hartree couples `G_i` to `G_j` through `n_Q`, and Fock needs
`rho_{G+Q,G'+Q}` for every such `Q`. The template default
(`g_difference_vectors`, used when `q_vectors=None`) is this full set, closed
under `Q -> -Q`. Restricting `Q` to the retained G-list itself drops part of
the Coulomb vertex; it is an approximation that must be declared and checked
for cutoff convergence, not boundary loss.

## Hartree Term

With `T_Q` defined as `G -> G+Q` and identity internal charge vertex:

```text
n_Q = sum_p Tr[rho(p) T_Q]
H_H = norm * sum_Q V(Q) n_Q T_Q^\dagger
```

For a uniform folded mesh, `norm = 1 / num_k` in the template average convention.
The component `n_Q` equals `sum_{p,G} <c^\dagger_{G+Q}(p) c_G(p)>`
when evaluated with `rho_mn=<c_n^\dagger c_m>`.
With `psi(r)=sum_G c_G exp(i(k+G).r)`, this is the coefficient multiplying
`exp(-i Q.r)` in the real-space density.

When migrating this formula into `projected-hf`, remove this external `norm`
from the interaction arrays and let the projected solver apply `1/Nk` exactly
once to `KH rho` and `KF rho`.

## Fock Term

The standard-convention full plane-wave exchange used by the templates is

```text
H_F(k) = - norm * sum_{p,Q} V(k_p - k_k + Q) T_Q^\dagger rho(p) T_Q
```

The template contraction is

```python
fock = -norm * np.einsum(
    "kpQ,Qam,pmn,Qnb->kab",
    vq_tensor,
    Tdag,
    rho,
    T,
    optimize=True,
)
```

where `rho[p,m,n] = <c_n^\dagger(p)c_m(p)>` and the output is
`fock[k,a,b]`.

This expression assumes `rho` is `U occ U^\dagger`. Rewrite source formulas into this convention before coding the contraction.

The exchange index order is the common failure point. In the full plane-wave
standard convention above, the exchange structure is represented by
`T_Q^\dagger rho(p) T_Q`; do not transpose `rho` again.

For larger plane-wave bases, the dense translation matrices may be too slow for
production runs. Keep the dense contraction above as the canonical reference and
use the sparse equivalent in `references/sparse_translation.md` only after
checking dense-vs-sparse max differences on a small system.

## q = 0 Handling

The template model uses one scalar `q0_value` for every `V(q)` with `|q| = 0`.
It enters in two physically different places:

- Hartree `Q = 0`: `norm * V(0) * N * I`, a constant shift. `q0_value = 0` is
  the neutralizing-background choice and removes it.
- Fock `p = k, Q = 0`: the exchange self-term `-norm * V(0) * rho(k)`. With
  `q0_value = 0` the corresponding exchange contribution is dropped. For an
  integrable continuum singularity this is a quadrature approximation;
  assess its error by mesh refinement or a separately derived cell average.

A nonzero `q0_value` changes both terms at once. If the exchange singularity
needs a correction (e.g. an averaged `V` over the mini-BZ cell around `q = 0`),
implement it separately from the Hartree background and report both choices.

## Returned Hamiltonians and Energies

The solver records each iteration's energy using the input density and fields
built from that same density. Mixing an output density with input fields is
not an evaluation of the HF functional.

In the returned result, `hmf_used` generated the saved physical `density`,
`eigenvalues`, `occupations`, and `chemical_potential`. `hmf` is rebuilt from
that physical density and supplies the reported Hartree/Fock energy. These
Hamiltonians can differ for an unconverged state; keep both when reconstructing
saved evidence. The template runner saves both, together with the actual Q set.

## Sublattice, Orbital, or Layer Vertices

If the internal index has a nontrivial charge-density vertex, do not use the
template `T_Q` directly. Replace it by `Gamma(k,p,Q)` or `Gamma(q,Q)`:

```text
H_F(k) = - norm * sum_{p,Q} V(p-k+Q) Gamma(p-k+Q,Q)^\dagger rho(p) Gamma(p-k+Q,Q)
```

and

```text
n_Q = sum_p Tr[rho(p) Gamma(Q,Q)]
H_H = norm * sum_Q V(Q) n_Q Gamma(Q,Q)^\dagger
```

For sublattice positions `tau_mu`, `Gamma` often contains diagonal phase factors
`exp(-i q dot tau_mu)`. For multilayers, `V` may be an internal-index matrix.
Document these choices in the model adapter and validate the `Q=0` vertex before
using the energy.

## Energy

Use the standard trace contraction:

```text
E = outer_weight * sum_k Tr[rho(k) (H0(k) + 1/2 H_int(k))]
```

For energy per particle, divide by the stated electron number after applying the chosen outer normalization. Always report whether the scalar is a finite-system total, average per k point, energy density, or energy per particle.

After SCF convergence, diagonalize the final mean-field Hamiltonian, refill the final physical density, rebuild `H_int` from that density, and recompute the ranking energy. Do not rank by a mixed or seeded density.

For a full plane-wave calculation, an energy density may be reported as

```text
E_area = (1 / (N_k Omega)) sum_k Tr[rho(k) (H0(k) + 1/2 H_H(k) + 1/2 H_F(k))]
```

where `Omega` is the real-space supercell area. If the Coulomb prefactor already
contains `1/Omega` or `1/S`, state that placement and do not apply it a second time.
