---
name: projected-hf
description: Build, adapt, validate, and analyze projected Hartree-Fock calculations using complete explicit Hartree and Fock kernels accelerated by JAX, with fixed tensor conventions, full internal-space density matrices, initial projectors, self-consistent solvers, and observables including topology. Use when Codex needs to create or review a projected-HF implementation, migrate a continuum or tight-binding model into a shared HF core, diagnose Hartree/Fock index or normalization errors, distinguish spin SU(2) symmetry from Kramers or conserved-block structure, or run the bundled JAX implementation.
---

# Projected Hartree-Fock

Use the bundled `scripts/projected_hf` package as the reference implementation. Treat its conventions as an API contract, not as suggestions.

**2D interaction weight.** Each Hartree and Fock sum uses `V(q)/A_total`, with
`A_total = Nk * A_uc` (total full-BZ points × real-space cell area).
For bare Fourier `V(q)`, pass `unit_cell_area=A_uc` to `canonical_coupling_tables`.
It divides by `A_uc` and the solver supplies `1/Nk`. Omit the argument for per-cell
couplings. Before SCF, check both fields separately against `sum(...)/A_total` at non-unit area.

## Shared workflow entry points

When this skill is used through the collection workflow, read
[the shared workflow contract](../WORKFLOW.md). Generate task-local
`hf_smoke.py` and `hf_run.py` using `HF_WORKFLOW.py init`; keep model and
solver code in the adapter and its dependencies.

- Run `hf_smoke.py` as a standalone tool call. Its `smoke_report.json`
  contains quantitative implementation checks and the current source/configuration
  fingerprint. Map applicable validation requirements to executable checks;
  a bundled example or successful import alone does not validate the new model.
- Run `hf_run.py` as a separate tool call. The PreToolUse hook checks the
  passing smoke report for the current revision and refuses production when
  it is absent, failed, or stale. The entry script repeats this gate even when
  native hooks are unavailable.
- During SCF, evaluate and save both the absolute successive energy change
  and the unmixed density-matrix residual at every iteration. Declare separate
  tolerances, the energy units/normalization, and the thermodynamic quantity
  (HF energy at zero temperature; the appropriate free energy or grand potential
  otherwise). Configure or extend the task solver to check both criteria;
  retain both histories even when a bundled solver defaults to density alone.
  Claim strict SCF convergence only when both original tolerances pass. If the
  declared iteration budget ends first, preserve and report both residuals.
- Keep the runner attached until every declared seed/parameter job finishes,
  including cluster jobs. Reopen saved states and independently verify both
  final residuals and the physical checks before completing `run_report.json`.
- A start that does not reach both tolerances within the declared iteration
  budget is kept and reported as not converged. Never refine it beyond the
  budget or relax a tolerance for it. Workflow acceptance requires a complete
  record, at least one converged start, and all required checks passing on
  the converged starts. Only converged starts are ranked; when an unconverged
  start lies at or below the lowest converged energy, the ground state is
  unresolved and must be reported so. Keep density reconstruction, particle
  number, Hermiticity, coverage, and artifact checks mandatory. Report
  `energy_converged`, `density_converged`, and `strict_converged`.
- On failure, append evidence, hypothesis, repair, and a discriminating test
  to `memory.md`; preserve attempts, rerun smoke tests after source changes,
  and then rerun production. Apply the user-supplied postprocessor only to
  current accepted evidence, with the tested scope stated.
- Use project-relative paths and the active Python environment. The adapter
  may submit jobs and wait/collect them on a cluster; job submission or an
  arbitrary file write is not a completed HF calculation.

This staged scientific update retains the collection's schema-3 workflow.
Follow `WORKFLOW.md` for its actual gates and repair policy; this skill does
not install schema-4 trusted checks or machine-enforced retry budgets.

Separate algebra, convention, and small-reference checks before production
from final-state, convergence, seed/mesh coverage, and reporting checks after
production. Keep the scientific requirements below intact.

## Shared HF Conventions

This skill shares conventions with `hartree-fock-kp` and
`hartree-fock-folded-plane-wave`:

- Store `rho[k,a,b] = <c^dagger[k,b] c[k,a]> = U occ U^dagger`.
- After every `np.linalg.eigh`, require `U^dagger U = I` before building a
  density matrix. A failed check is an environment/LAPACK blocker, not a
  Hartree-Fock convention choice.
- Store `KF` as a positive exchange kernel and apply the Fock minus sign only
  through `Sigma = SigmaH - SigmaF`; direct self-energy skills write the same
  physics with an explicit negative Fock matrix.
- Record the cell area, units, and placement of any absorbed factor in adapter metadata.
- For legacy-compatible finite-temperature runs with energies in eV, use
  `k_B T = 0.0259 eV * T / 300 K`.
- Rank or report energies only after rebuilding the final physical density from
  the final mean-field Hamiltonian and recomputing the declared energy.
- Both solvers record internal E, TS, and Helmholtz F separately and use
  F for positive-temperature convergence and energy-based mixing at fixed N.
  Use E for mean-field derivative checks; use `thermodynamic_components(rho)`
  for F of the same actual density. Custom occupation policies must declare
  `thermal_energy = k_B T`. See `references/conventions.md` for normalization.

## Workflow

1. Read `references/conventions.md` before editing interaction or solver code.
2. Identify the microscopic basis, active basis, momentum mesh, density vertices, interaction channels, normalization, and reference density. Encode them in `projected_hf.adapter.AdapterResult` with complete `AdapterMetadata`.
3. When a validated legacy implementation exists, write its Hartree and Fock self-energy contractions explicitly and prepare a small random-Hermitian-density regression against them.
4. Read `references/spin-symmetry.md` before splitting spin, valley, Kramers, or other labels into blocks.
5. Verify that JAX imports in the execution environment. Build and materialize the complete derivative-ready `KH` and `KF` arrays with `projected_hf.interaction`; the builder uses JIT-compiled `jax.numpy.einsum` with the canonical equations.
6. Confirm both kernels have shape `[Nk,Nk,Na,Na,Na,Na]`, include every declared density vertex `Q`, and are saved or retained before SCF. Validate Hermiticity, energy derivatives, and basis covariance. For a legacy migration, run `projected_hf.legacy_check` now and require elementwise Hartree/Fock agreement before self-consistency; treat any mismatch as a blocking adapter failure.
7. Construct initial densities with `projected_hf.initial_projectors`; distinguish a symmetric seed from a symmetry enforced at every iteration.
8. Solve with `projected_hf.solver_fast.SingleContractionSolver`, the default solver: a drop-in subclass of `projected_hf.solver.ProjectedHFSolver` that performs one mean-field contraction per SCF iteration instead of two and reports identical results (see `references/Solver_Optimization.md`). Select occupation, mixing, and convergence policies explicitly. Use `projected_hf.occupations.FermiDirac.kelvin` or `projected_hf.initial_projectors.finite_temperature_density` for finite-temperature density matrices; both follow the legacy convention `k_B T = 0.0259 eV * T/300 K` when energies are in eV. Only use `projected_hf.mixing.DIISMixing` when requested, use linear mixing as the default mixing scheme.
9. Measure generic quantities and registered operators with `projected_hf.observables`. Use `projected_hf.topology` only after defining the occupied subspace and boundary sewing matrices.
10. Save reproducible outputs with `projected_hf.results.save_hf_run`, including metadata, history, observables, density, and HF bands.
11. Run `python scripts/run_validation.py` after modifying the bundled code or adapting a new model.

## Non-negotiable rules

- Store `rho[k,a,b] = <c^dagger[k,b] c[k,a]>`; construct it as `U @ diag(f) @ U.conj().T`.
- Combine all active internal labels into `a,b`. Do not hard-code spin in the solver.
- Materialize the full six-index `KH[k,p,a,b,c,d]` and `KF[k,p,a,b,c,d]` before self-consistency. A projected-HF calculation in this skill is not complete until both kernels exist.
- Use JAX for the kernel-building einsums and the repeated kernel-density contraction. JIT-compile the canonical equations with `jax.jit` and use `jax.numpy.einsum`; NumPy is limited to input validation, independent reference checks, serialization, and host-side orchestration.
- Do not replace the complete kernels with on-the-fly self-energy actions, low-rank factorizations, transfer blocks, `Q` truncations, or any representation that avoids constructing the declared `KH/KF`. Building Hartree and Fock sequentially and storing complete arrays on disk are allowed because they do not change the mathematical kernel.
- Keep `KH` and `KF` free of `1/Nk`; apply momentum normalization exactly once in the solver.
- Pair `coupling_exchange[Q,k,p]` with `X[k,p,Q]=<psi[k]|Gamma[Q]|psi[p]>`. For plane waves `exp(i(k+G).r)` and `trans[Q,j,i]=1` when `G_j=G_i+Q`, use `V(k-p+Q)` and `canonical_coupling_tables`. Validate imported tables with `verify_exchange_orientation` using explicit momenta, Q vectors, and the declared interaction, or an independent reference for other conventions. A larger exchange-energy score is not a correctness test. See `references/interaction-builder.md`.
- Do not run self-consistency from an imported legacy interaction until `compare_self_energy` matches Hartree and Fock elementwise on a small test density. If only Fock fails, run `diagnose_exchange_momentum_orientation` before changing vertices, cutoffs, folding, or normalization.
- Default to the full internal density matrix. Treat block diagonalization as an explicit ansatz restriction unless coherence is forbidden by the problem definition.
- Do not infer spin SU(2) from a two-block Hamiltonian or Kramers degeneracy.
- Report whether symmetry was seeded, monitored, or enforced.
- Define whether a topological invariant belongs to a selected band, an isolated occupied bundle, or another explicitly chosen subspace. Do not assign an occupied-state Chern number to a metal with fractional occupations.

## Resource routing

- Read `references/conventions.md` for indices, Fourier signs, energy normalization, kernels, and reference density.
- Read `references/interaction-builder.md` when adding vertices, layer-resolved interactions, or model-specific form factors.
- Read `references/spin-symmetry.md` for graphene SU(2), BHZ/Kramers blocks, sectorization, and constrained ansatzes.
- Read `references/model-adapters.md` when mapping TBG, multilayer graphene, BHZ, or another model into the core.
- Read `references/validation.md` when testing a new adapter or investigating numerical disagreement.
- Read `references/failure_recovery.md` when a numerical or convention check fails.
- Read `references/Solver_Optimization.md` for the default single-contraction solver `projected_hf.solver_fast.SingleContractionSolver` and its mixing scope, including `AndersonMixing` for starts that do not converge within the iteration budget under linear mixing.
- Use `projected_hf.legacy_check` when importing a legacy `UH/UF`-style tensor adapter or otherwise comparing against an independently validated implementation; it automates the Hartree/Fock self-energy comparison and specifically flags a `coupling_exchange` momentum-axis (`k,p`) orientation mismatch, a failure mode that Hermiticity and pair-symmetry checks cannot detect on their own.

## Bundled code

Add `<skill-dir>/scripts` to `PYTHONPATH`, or run scripts from the skill directory:

```bash
export PYTHONPATH="/path/to/projected-hf/scripts:$PYTHONPATH"
python /path/to/projected-hf/scripts/run_validation.py
```

JAX is a required runtime dependency. The bundled implementation casts interaction inputs to `complex64`, builds the complete Hartree and Fock kernels sequentially with JIT-compiled `jax.numpy.einsum`, and uses the same backend for `K rho` during every SCF step. Activate an environment that can import JAX, such as `conda activate base`, before running validation or a calculation.

The `O(Nk^2 Nactive^4)` storage is part of this skill's explicit-kernel contract. If a requested mesh does not fit, report the kernel-size estimate and obtain a larger-memory allocation; do not silently change the HF equations or storage representation.
