# Validation Checklist

Run these checks for every new model adapter and whenever a phase boundary looks suspicious.

`python scripts/smoke_test_templates.py` also runs the weight/free-energy
regressions in `scripts/test_weights_and_thermodynamics.py`: analytic k-cell
measures, continuum refinement, explicit/absorbed equivalence, invalid weight
placement, entropy endpoints and basis covariance, analytic and interacting
partition-function identities, E-versus-F stopping, and thermal limits.

## Matrix Checks

- `H0(k)` is Hermitian for representative and random k-points.
- Seed orders and observables have shape `(dim, dim)`.
- Hermitian observables satisfy `O == O.conj().T`.
- Density matrices satisfy `rho(k) == rho(k).conj().T`.
- Density matrices use `rho = U occ U^dagger`, i.e. `rho_{mn}=<c_n^\dagger c_m>`.
- Eigenvectors from diagonalization satisfy `U^dagger U = I`.
- `np.linalg.eigh` itself passes a small Hermitian-matrix sanity check for
  normalized eigenvectors in the active Python environment.
- Imported wavefunctions or generalized eigenvectors satisfy the declared normalization, e.g. `U^dagger S U = I`.
- For a filled eigenstate `u_alpha`, verify `rho_actual @ u_alpha == u_alpha` and empty states give zero.
- In the noninteracting limit, verify that the one-body energy contraction for the declared density convention equals the sum of occupied eigenvalues. For example, with `rho = U occ U^dagger`, check `sum_k Tr[H0(k) rho(k)] == sum_occ epsilon`; with the transposed density convention, use the matching transposed contraction.

## Filling Checks

- `sum_k Tr rho_actual(k)` equals the target electron number within tolerance.
- If a reference density is used, `sum_k Tr delta_rho(k)` equals the intended doping, exciton density, or relative charge.
- The CNP electron count matches the intended band filling.
- Fractional occupations appear only in the declared degeneracy window.
- The report states whether Fock, Hartree, filling, and observables use actual or relative density.
- After any symmetry, flavor, order, or diagnostic projection, recheck `sum_k Tr rho(k)`. If the projection does not preserve the target electron number, do not feed that projected density into Fock, filling, or the ranking energy.

## Self-Consistency Checks

- Energy changes decrease or plateau within tolerance.
- Density change is small at convergence.
- After convergence, rebuild the physical density from the final `H_MF` and recompute the reported energy. The final ranking energy should not come from a mixed or seeded iteration density.
- Results are stable under smaller mixing.
- The same state is recovered from several nearby seed amplitudes, unless competing metastable states are expected.

## Symmetry Checks

- If a symmetry is declared, write its covariance relation before coding the projector or constraint. For unitary spatial symmetries this may be `H(g k) = U_g H(k) U_g^dagger`; for antiunitary symmetries such as time reversal it should include complex conjugation, e.g. `H(g k) = U_T H(k)^* U_T^dagger`, with the model-specific momentum map `g`.
- Verify the declared covariance relation numerically on representative and random k-points before using the symmetry operator to constrain densities, seeds, or observables.
- Check that the constructed symmetry operator has the expected group property, such as `U_g^n = I` for a unitary rotation or `T^2 = +/-1` for time reversal, up to allowed phases and basis conventions. Record the maximum covariance error.
- Verify the kmesh is closed under the symmetry.
- Verify symmetrized density satisfies the same relation.
- Do not enforce symmetries that are broken by external fields, strain, displacement field, or the chosen k.p model.

## Mesh Checks

- Repeat a representative point with a finer mesh or larger cutoff.
- For anisotropic models, check that the mesh covers the full low-energy pocket.
- Monitor sensitivity of order magnitudes and energy differences, not just convergence flags.
- For radial s-wave meshes, check radial quadrature weights and angular-averaged interaction normalization.
- For `min_k` observables, compare raw grid minima with an interpolated value; keep smoothed display data separate from raw results.

## Plot and Report Checks

- Phase boundaries are computed from raw order parameters, energy comparisons, or diagnostic indicators, not from smoothed display arrays unless explicitly stated.
- Colorbar limits, clipping, interpolation, and smoothing are documented.
- Representative band panels list parameter values, temperatures, and whether the solution is forced normal or symmetry constrained.
- Reports include basis, density reference, kmesh measure, filling rule, convergence, validation, and output file descriptions.
