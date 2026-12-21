# HF Energy Functional and Normalization

Use this reference before ranking Hartree-Fock solutions, drawing phase boundaries from energy comparisons, or reporting representative points. A code must state which energy-like quantity it computes. Do not assume that a field named `energy` means energy per particle.

## Baseline Zero-Temperature HF Energy

For a mean-field Hamiltonian

```text
H_MF(k) = H0(k) + H_int(k)
```

a common self-consistent HF energy density is

```text
E_density = sum_k w_k Tr[ rho_int(k) ( H0(k) + 1/2 H_int(k) ) ]
```

where:

- `w_k` is the k-space integration weight, e.g. `Delta k_mesh/(2 pi)^2 = 1/S` for genuine 2D meshes.
- `rho_int` is the density declared to enter the interaction energy. It may be `rho_actual` or `delta_rho = rho_actual - rho_ref`; this must match `reference_density.md`.
- The factor `1/2` on `H_int` avoids double-counting two-body mean-field interactions.

If the Fock/Hartree interaction tensor already includes the mesh weight, e.g. `V_eff(k,k') = w_{k'} V(k'-k)`, do not multiply that interaction sum by `w_{k'}` again. The outer energy sum over `k` still needs its declared normalization unless the reported quantity is explicitly a finite-system total energy rather than an energy density.

For relative-density continuum calculations, a normal-ordered form may instead use

```text
E_density = sum_k w_k Tr[ delta_rho(k) ( H0(k) + 1/2 H_int[delta_rho](k) ) ]
```

This is an energy per area relative to the reference state, not an energy per particle.

## Energy Density vs Energy Per Particle

Energy density:

```text
E_density = E / S
units: energy / area
```

Energy per particle:

```text
E_per_particle = E / N
```

These are not interchangeable. In 2D continuum notation, if

```text
w_k = 1/S
```

then `sum_k w_k Tr[...]` is naturally an energy density. To convert to energy per particle, divide by a clearly defined density, such as total particle density or exciton density:

```text
E_per_particle = E_density / n
```

State which `n` is used. For electron-hole bilayers, possible choices include actual particle density, relative/exciton density, or a fixed target density; they can differ.

## Finite Temperature and Chemical Potential

At finite temperature, distinguish:

```text
internal energy density
free-energy density = E_density - T S_entropy_density
grand-potential density = free-energy density - mu * n
```

At fixed particle number N and positive temperature, converge and rank by
Helmholtz free energy F. A grand-canonical adapter instead needs Omega and a
fixed-mu filling policy; the bundled solver implements fixed N.

The template now saves E/N, S/(k_B N), TS/N, and F/N separately. The eigenvalues
`f_kn` of the actual density give

```text
S/k_B = -sum_kn [f_kn log(f_kn) + (1-f_kn) log(1-f_kn)]
TS = (k_B T) * (S/k_B)
F = E - TS
```

Use `0 log 0 = 0`; no extra spin/valley multiplicity is added when those states
are already in the basis. Entropy and E are evaluated on the same iterate.
Entropy uses actual rho even when E uses a normal-ordered reference subtraction.
Nonphysical density eigenvalues are rejected at positive T, with clipping only
for numerical roundoff. At T=0 the iteration entropy is unevaluated (`None`),
TS=0 and F=E; the final physical state's entropy is still reported, including
fractional degenerate occupations. Finite-T seeds perturb the Hamiltonian and
are refilled, rather than adding an unphysical perturbation directly to rho.

`energy_delta` tracks changes in F/N at positive T (E/N at zero T), while
`internal_energy_delta` and `free_energy_delta` are recorded explicitly.
The metadata declares the convergence/ranking quantity. Existing
`energy_per_particle` and `entropy_term_included: false` describe internal
energy, which remains the functional for `dE = Tr[h_MF d rho]` checks.

For explicit uniform weight w=1/S, E_density=w*E, TS_density=w*TS,
F_density=w*F, and particle_density=w*N. All per-particle quantities divide
by the same actual N. Optional Hartree hooks must include their integration
measure once, just as the Fock interaction does.

At thermal self-consistency, an independent spectrum formula is

```text
F = -kBT sum_kn log(1 + exp(-(epsilon_kn-mu)/kBT)) + mu*N + C
C = E_HF - sum_kn f_kn*epsilon_kn
```

Use `logaddexp(0, -(epsilon-mu)/kBT)` for numerical stability. C includes the
interaction double-counting and reference convention. The trace is over
fermionic many-body occupations, not a trace of exp(-beta*h) in the one-particle
basis. With ordinary unsubtracted HF, C=-Tr(Sigma*rho)/2. The formula agrees
with E-TS when the occupations, spectrum and density represent the same
thermal state; a rebuilt Hamiltonian need not generate a mixed intermediate
density. Use E[rho]-TS[rho] for such iterates.

## Final Density for Ranking

Rank only energies computed from the final physical density for the final mean-field Hamiltonian. After the self-consistency loop stops, diagonalize the final `H_MF`, refill to the declared electron number or chemical-potential rule, rebuild the actual density, and recompute the declared energy functional with that density.

Do not rank solutions using a seeded density, a mixed density from the iteration history, or a symmetry/order-projected diagnostic density unless the report explicitly states that this is a diagnostic scalar rather than the HF ranking energy. If a projected density is intended to be physical, it must preserve the declared electron number before it enters Fock, filling, or energy.

## Returned Hamiltonians

In the template result, `hmf_used` is the Hamiltonian that generated the
returned physical density, eigenvalues, and chemical potential. `hmf` is
rebuilt from that density for the energy calculation. Away from a fixed point
these can differ; preserve both when writing scientific state artifacts.
The small JSON example runner writes summary scalars and metadata, so an
adapter must additionally save these arrays for state reconstruction.

## Required Report Fields

Every HF report or structured result used for energy comparison should state:

```text
energy_quantity: energy_density | energy_per_particle | free_energy_density | grand_potential_density
energy_formula
energy_units
density_used_in_energy: actual | delta | other
reference_density_subtracted: yes | no
double_counting_factor: usually 1/2 on H_int
normalization: sum weight, 1/S, particle number N, density n, or other
weight_placement: explicit_in_sum | absorbed_in_interaction_tensor | other
absorbed_weight_prefactor: e.g. U0, vq, none
chemical_potential_term_included: yes | no
entropy_term_included: yes | no
```

When ranking seeds, write the ranking key explicitly, e.g.

```text
ranked_by: HF energy density relative to filled-hole reference
```

## Common Pitfalls

- Ranking one run by energy density and another by energy per particle.
- Using `rho_actual` in Fock but `delta_rho` in the energy without documenting the reference subtraction.
- Multiplying by the k-space mesh weight twice: once inside `vq` and again in the Fock sum.
- Forgetting the `1/2` double-counting factor on the interaction part.
- Calling a finite-temperature internal energy the free energy.
- Reporting an energy-like scalar without units or normalization.
- Ranking a converged solution by a mixed, seeded, or diagnostic/projected density instead of the final physical density.
