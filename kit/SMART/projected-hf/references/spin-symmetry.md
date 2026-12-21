# Spin, Symmetry, and Sectorization

## Distinguish three concepts

1. An internal basis label identifies how arrays are organized.
2. A symmetry maps valid states to energetically equivalent states.
3. A sector restriction forbids selected coherences in the variational density matrix.

These concepts are not interchangeable.

## Full internal-space default

Store one density matrix

```text
rho[k,active,active]
```

where `active` includes every retained spin, valley, orbital, Kramers, and band label. This permits spontaneous coherence between labels.

Use a block-diagonal density only when the user explicitly selects a restricted ansatz or when the problem definition makes inter-block coherence impossible. Record the restriction in output metadata.

## Graphene without spin-orbit coupling

For a spin-independent one-body Hamiltonian and density-density interaction, physical spin has global SU(2):

```text
[h0,Sx] = [h0,Sy] = [h0,Sz] = 0.
```

A full solver must allow `rho_up,down` coherences. A representation with separate `rho_up` and `rho_down` is a collinear `Sz` ansatz. It is often sufficient for a uniform ferromagnet because a global SU(2) rotation can align its moment with `z`, but it excludes noncollinear order, spin spirals, and general spin-flavor entanglement.

For graphene adapters:

- default to full spin space;
- offer a clearly named `collinear_spin=True` optimization;
- register projected `Sx`, `Sy`, and `Sz` operators;
- report the vector `(Sx,Sy,Sz)` and its magnitude;
- validate invariance of the total energy under a random global spin rotation.

## BHZ-type models

The minimal BHZ model commonly has two time-reversed blocks,

```text
H(k) = h(k) direct_sum h^*(-k).
```

This does not imply global spin SU(2). In an axial approximation, a block or `Sz` label may be conserved, producing a U(1)-like structure. Arbitrary rotations between the blocks generally change the one-body energy.

For BHZ adapters:

- keep the full projected active space by default;
- treat physical spin as a projected observable operator;
- represent time reversal as an antiunitary action with a momentum map;
- use a block-diagonal ansatz only when explicitly requested;
- remove the sector optimization when Rashba, bulk-inversion-asymmetry, or other block-mixing terms are present;
- do not test SU(2) invariance; test the declared time-reversal relation instead.

Kramers degeneracy is not permission to handle the two partners as independent exchange species. Build the interaction from microscopic density vertices and wavefunctions; physical-spin selection rules then enter through the form factors.

## Seeded versus enforced symmetry

Differentiate:

```text
symmetry-respecting seed
symmetry-monitored free iteration
symmetry-enforced iteration
block-restricted ansatz
```

A symmetric seed may converge to a broken-symmetry state if numerical noise or an explicit perturbation leaves the symmetric subspace. An enforced iteration projects every update back into a chosen symmetry subspace and cannot discover states outside it.

Do not label an enforced solution as the unrestricted ground state.

## Antiunitary actions

For an antiunitary action `T = U K` with momentum map `k -> T(k)`, transform a density as

```text
rho_T[k] = U[k] rho[T(k)]^* U[k]^dagger.
```

Antiunitary symmetry does not define an independent occupation sector. Use it for seeds, constraints, and diagnostics.
