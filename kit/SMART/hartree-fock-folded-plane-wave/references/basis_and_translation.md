# Folded Basis and Translation Matrices

Use this file when defining a full plane-wave basis in a folded mini Brillouin zone.

## Basis Order

Use a flattened basis

```text
|a> = |G_i, mu>
a = i * internal_dim + mu
```

where `G_i` is a reciprocal lattice vector retained by the cutoff and `mu` is the internal index such as spin, layer, valley, orbital, or sublattice.

Record:

```text
num_k
num_G
internal_dim
dim = num_G * internal_dim
G-list construction and cutoff
kmesh primitive steps
```

## Hexagonal G-List Primitive Convention

`hex_g_list(shell, g1, g2)` uses axial coefficients
`G=m g1+n g2` with shell condition
`max(|m|, |n|, |m+n|) <= shell`. This convention assumes `g1,g2` are the
60-degree primitive pair whose first shell is

```text
{+/-g1, +/-g2, +/-(g1-g2)}
```

If the reciprocal vectors come from triangular direct primitives
`a1=(1,0)`, `a2=(1/2,sqrt(3)/2)`, then `reciprocal_lattice_2d(a1,a2)`
returns a 120-degree pair `b1,b2`. Use

```text
g1 = b1
g2 = -b2
```

before calling `hex_g_list`, or call
`triangular_reciprocal_shell(shell, a1, a2)`.

## Folded Hamiltonian

For a block-diagonal kinetic term,

```text
H0(k)_{(G_i,mu),(G_j,nu)} = delta_ij h0(k + G_i)_{mu,nu}
```

External moire potentials or static single-particle couplings belong in the model adapter and must state whether they are part of `H0` or only used as a seed order.

## Translation Matrix Convention

Define `T_Q` by

```text
(T_Q)_{out,in} = delta_{G_out, G_in + Q} delta_{mu_out,mu_in}
```

Equivalently, `T_Q |G,mu> = |G+Q,mu>` when `G+Q` is inside the truncated G-list, and zero otherwise.

The matrix element is sparse in principle. The templates store dense matrices for clarity and small smoke tests; optimize only after the formulas are validated.

## Internal Vertex Assumption

The template translation matrix uses the identity in internal space. It is
correct for a full plane-wave model only when the density operator is flavor
blind in the internal indices:

```text
Gamma_Q = T_Q = shift_G(Q) tensor I_internal
```

This covers spin, valley labels that do not affect charge density, and continuum
pseudospin/sublattice components treated as fields at the same real-space
position.

If the internal index includes real orbital, layer, or sublattice positions,
replace `T_Q` by the model's density vertex:

```text
Gamma_q,Q[(G_i,mu),(G_j,nu)]
  = delta_{G_i,G_j+Q} M_{mu,nu}(q)
```

For localized sublattice orbitals, a common diagonal approximation is
`M_{mu,nu}(q)=delta_{mu,nu} exp(-i q dot tau_mu)`, with the sign fixed by the
chosen Fourier convention. Layered systems may also require interaction
matrices such as `V_{mu,nu}(q)` rather than a scalar `V(q)`. The template
`vq_hartree` and `vq_tensor` are scalar (real) arrays, so a matrix-valued `V`
needs a code extension of the Hartree and Fock contractions.

## Boundary Loss

Finite G cutoffs mean `T_Q` is not unitary for most `Q`: shifted vectors can leave the retained G-list. This is normal, but the report should state the cutoff and validation should include G-cutoff sensitivity.

The `Q` set is a separate choice. The exact Hartree/Fock contraction within
the truncated basis needs every difference `Q = G_i - G_j` (19 for a 7-vector
hexagonal shell, 61 for 19 vectors); this is the template default. Restricting
`Q` to the retained G-list drops part of the Coulomb vertex. It is an
approximation, not boundary loss, and must be declared if used.

## Useful Identities

With the density convention `rho = U occ U^\dagger`:

```text
n_Q = sum_k Tr[rho(k) T_Q]
```

In NumPy:

```python
n_q = np.einsum("kab,Qba->Q", rho, translations)
```

where `translations[Q]` stores `T_Q`.

With the plane-wave field convention
`psi(r)=sum_G c_G exp(i(k+G).r)`, this `n_Q` is the coefficient of
`exp(-i Q.r)` in the real-space density:

```text
n(r) = sum_Q n_Q exp(-i Q.r)
```

For a single occupied state `( |0> + exp(i phi)|Q> ) / sqrt(2)`, the template
must give `n_Q = exp(-i phi)/2` and `n_-Q = exp(i phi)/2`.
