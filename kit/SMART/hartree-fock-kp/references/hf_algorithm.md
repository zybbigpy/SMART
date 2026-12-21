# Hartree-Fock Algorithm

This skill targets momentum-space Hartree-Fock for multiband k.p models.

## Baseline Mean-Field Form

The first generic implementation supports

```text
H_MF(k) = H0(k) + H_F(k)
H_F(k)_{mn} = - sum_{k'} w_{k'} V(k' - k) rho(k')_{mn}
```

Equivalently, the k-space weight may be absorbed into the interaction tensor:

```text
V_eff(k,k') = w_{k'} V(k'-k)
H_F(k)_{mn} = - sum_{k'} V_eff(k,k') rho(k')_{mn}
```

Some graphene plane-wave codes use this absorbed-weight convention by putting `1/S = Delta k_mesh/(2 pi)^2` into the Coulomb prefactor or `vq` tensor, then using a bare sum over `k'`. Preserve that convention or convert it to explicit weights, but do not apply both. For projected-band calculations, add form factors later:

```text
F_{ma}(k,k') = <u_m(k)|u_a(k')>            (form factor, projected-band overlap)
H_F(k)_{mn}  = - sum_{k',a,b} w_{k'} V(k'-k) F_{ma}(k,k') rho_ab(k') F^*_{nb}(k,k')
             = - sum_{k'} w_{k'} V(k'-k) [ F(k,k') rho(k') F(k,k')^dagger ]_{mn}
```

The last factor is `F^*_{nb}` (i.e. `(F^dagger)_{bn}`), not `F^*_{bn}`; the latter is an
index-transposed form that is not even Hermitian for complex Bloch vectors.

Here `rho` must be the density declared for the interaction term. Some models use `rho_actual`; others use `delta_rho = rho_actual - rho_ref`. Read `reference_density.md` before implementing Fock or Hartree terms for continuum models with filled reference seas.

## Density Matrix Convention

This skill uses the convention documented in `density_matrix_convention.md`:

```text
rho_{mn}(k) = < c_n^\dagger(k) c_m(k) >
            = sum_alpha occ_alpha(k) u_{m alpha}(k) u^*_{n alpha}(k)
```

Here `u[:, alpha]` is the eigenvector column returned by `np.linalg.eigh`. In NumPy:

```python
rho_k = evecs_k @ diag(occ_k) @ evecs_k.conj().T
```

With this convention, expectation values are computed as

```text
<O> = sum_k Tr[rho(k) O(k)]
```

and the simple exchange contraction is

```text
H_F(k)_{mn} = - sum_{k'} w_{k'} V(k'-k) rho_{mn}(k')
```

If `vq[k,k']` already includes `w_{k'}`, the equivalent contraction is `-sum_{k'} vq[k,k'] rho_{mn}(k')`.

If a source code defines `rho_{mn} = <c_m^\dagger c_n>` instead, it is the transpose/conjugate convention. Do not mix these conventions without explicitly converting.

## Occupation Modes

Use global degenerate filling when zero-temperature bands have degeneracies near the Fermi level:

1. Diagonalize all `H_MF(k)`.
2. Check eigenvector normalization before constructing density matrices.
3. Sort all eigenvalues globally.
4. Fully occupy states below the Fermi window.
5. Fractionally occupy states inside the degeneracy window so the total electron number is exact.

Use finite-temperature Fermi occupation for smoother convergence or scans. Keep the temperature small relative to the physical gaps being studied.
For legacy-compatible runs with energies in eV, use
`k_B T = 0.0259 eV * T / 300 K`, matching `projected-hf`.

## Self-Consistency Loop

1. Start from the noninteracting density at target filling.
2. Seed a candidate order. At finite temperature the template perturbs the initial Hamiltonian and refills it, keeping the initial density physical for entropy evaluation.
3. Compute Fock matrix.
4. Diagonalize `H0 + Fock`.
5. Check eigenvector normalization and build a new actual density matrix at the target electron number.
6. Convert to relative density if the adapter declares a reference density for Fock, Hartree, or charge terms.
7. Mix: `rho = mixing * rho_new + (1 - mixing) * rho_old`. With `acceleration = "anderson"` the template instead
   extrapolates the mean-field Hamiltonian from the last `history` iterates (Anderson/Pulay mixing, with `mixing` as
   its damping) and rebuilds the density from it, so every density stays physical, also at positive temperature.
8. Optionally enforce declared symmetries.
9. Stop when the declared energy change and unmixed density residual pass. At positive temperature the template uses changes in Helmholtz free energy F, while recording E separately.

After the loop, rebuild the final physical density from the final mean-field
Hamiltonian, recompute the interaction from that density, and recompute the
reported energy and observables. Do not report a mixed iteration density as the
final HF state.

## Energy Functional

Before using energy differences to compare seeds or draw phase boundaries, define the energy functional and normalization. Read `energy_functional.md`.

For a simple zero-temperature HF calculation, a typical energy density is

```text
E_density = sum_k w_k Tr[ rho_int(k) (H0(k) + 1/2 H_int(k)) ]
```

where `rho_int` is the actual or relative density declared for the interaction terms. For genuine 2D meshes, `w_k = Delta k_mesh/(2 pi)^2 = 1/S`, so this expression is an energy per area. It is not an energy per particle unless it is divided by a specified density or particle number.

At fixed particle number and finite temperature, the template tracks
`F = E - TS` for convergence. Its `energy_per_particle` remains E/N; the
additional `free_energy_per_particle` is F/N. Use E in mean-field derivative
checks and F to rank states at the same N and T. See `energy_functional.md`
for entropy, normalization, and the partition-function cross-check.

## Numerical Guidance

- Start with small meshes for debugging, then increase `nk` or cutoff.
- Try several mixing values. Strong interactions often need smaller mixing.
- When linear mixing does not reach both tolerances within the iteration budget, set `acceleration: "anderson"`
  with `mixing: 1.0` before spending more iterations: it typically needs about half as many. It switches on only
  after the residual has fallen three times in a row, because a start near a symmetric saddle point first has to
  move away from it. Acceleration finds a stationary point of the HF map, which need not be the lowest state reachable from the seed. Keep every declared start and rank the converged states by energy.
- Compare multiple seeds at identical parameters.
- Treat q=0 Coulomb carefully. For neutralized continuum calculations, set q=0 to zero or subtract the reference Hartree contribution.
- For radial s-wave reductions, define the radial integration measure and angular-averaged interaction normalization explicitly.
- Store raw observables separately from smoothed display arrays used for plotting phase diagrams.
- Store every run as structured JSON: parameters, mesh, filling, convergence, energy, chemical potential, order observables, and warnings.
