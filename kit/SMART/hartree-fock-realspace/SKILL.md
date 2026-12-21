---
name: hartree-fock-realspace
description: Build, adapt, debug, and validate real-space or periodic-supercell Hartree-Fock calculations for spinful lattice models with hopping, onsite Hubbard U, and nonlocal density-density interactions V. Use for finite clusters, magnetic or charge textures, complex bond exchange, and supercell phase diagrams; the bundled solver implements normal, number-conserving HF at fixed particle number.
---

# Hartree-Fock Real-Space Skill

## Overview

Use this skill to turn a lattice Hamiltonian into a reproducible real-space or
periodic-supercell HF calculation. Keep the solver generic; put geometry,
hopping, interactions, filling, symmetries, and observables in a model adapter.
Use `scripts/realspace_hf` as the reference implementation, as `projected-hf`
uses its bundled package. The modified-Lieb calculation is a separate benchmark,
not a source of default parameters or phase labels for other models.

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

Separate algebra, convention, and small-reference checks before production
from final-state, convergence, seed/mesh coverage, and reporting checks after
production. Keep the scientific requirements below intact.

## Shared HF Conventions

This skill shares conventions with `hartree-fock-kp`,
`hartree-fock-folded-plane-wave`, and `projected-hf`:

- Store `rho[k,a,b] = <c_b^dagger(k) c_a(k)> = U occ U^dagger`, with
  eigenvectors as columns. Check `U^dagger U = I` and `H U = U epsilon` before
  constructing densities; a failed eigensystem check is a numerical blocker.
- Keep the Fock minus sign explicit. The onsite potential is
  `U_i [(Tr D_i) I - D_i]`; nonlocal exchange is `-V_ij D_ij` with the declared
  Bloch phase. Projected-HF expresses the same sign as `SigmaH - SigmaF`.
- The bundled real-space U and V are lattice matrix elements in energy units.
  Apply only the uniform `1/Nk` Bloch average. A bare 2D continuum Fourier
  interaction instead carries `1/A_total = 1/(Nk * A_uc)` in a full-BZ sum.
  Filling and energies refer to one supercell; divide by
  `cells_per_supercell` only when reporting per primitive cell.
- The native `temperature` input is the energy `k_B T`, in the units of `h0`.
  For compatibility with sibling legacy runs in eV, convert kelvin using
  `k_B T = 0.0259 eV * T_K / 300 K`; do not pass kelvin directly.
- Rank only physical output densities reconstructed from their generating
  Hamiltonian, with independently recomputed energy and self-consistency checks.
  At fixed particle number and finite temperature, rank Helmholtz free energy.

## Core Workflow

1. **Identify the basis and model contract.**
   - Use site-major spin ordering `a = 2*i + spin`; retain full complex spin
     blocks. Declare positions, cell vectors, units, hopping signs, boundary
     conditions, filling, temperature, magnetic cell, and integration mesh.
   - Specify onsite U and every nonlocal V pair orbit. Do not silently remove
     nonlocal exchange, impose a range, or add a reference-density subtraction.
   - Distinguish a finite cluster/torus from an infinite periodic texture.
     Read [model adapters](references/model_adapter.md).

2. **Build and validate the model adapter.**
   - Provide `HFModel(h0, kpoints, positions, onsite_u, bonds, ...)`.
     Read [conventions](references/conventions.md) before editing density,
     Fourier phases, or interaction code.
   - Supply exactly one of `(i,j,R)` and its reverse `(j,i,-R)`, never both.
     Convert integer cell offsets to Cartesian translations before constructing bonds.
   - Check Hermiticity, noninteracting spectra, global filling, and a nonzero-V
     example. Compare optimized paths with the generic core on complex densities.

3. **Choose the variational and numerical policy.**
   - Separate seeded orders from constraints enforced throughout SCF. Use
     unrestricted spin unless the task specifies a restriction; verify every
     enforced constraint in the saved physical state.
   - Declare residual norms/tolerances, energy or observable precision, iteration
     and repair limits, and required seed/mesh/cell coverage.
   - Start with linear mixing. Read [SCF and competing orders](references/scf_and_orders.md)
     before changing filling, mixing, or convergence policy.

4. **Solve and finalize each required start.**
   - Include a symmetric start and physically distinct orders; use random vector
     starts and bidirectional continuation where competing textures matter.
   - Fill globally across k points. Save the Hamiltonian that generated the
     eigensystem, its physical density, rebuilt fields/Hamiltonian, and history.
   - Compute the direct Wick energy from that density. Do not combine an
     input-field band sum with an output-field double-counting correction.

5. **Validate before ranking or reporting.**
   - Run [validation](references/validation.md): filling law and chemical potential,
     occupation bounds, Hermiticity, eigensystem, field/density reconstruction,
     energy, entropy/free energy, constraints, and the unmixed SCF residual.
   - A small mixed update is not an SCF residual. Structural failures require
     repair; unmet numerical policy or incomplete competition requires review.
   - On failure, preserve the attempt, read its `recovery_context.md`, diagnose
     the relevant equation or input, and revalidate a new attempt within the
     declared repair budget. The native runner requires no sibling recovery tool.

6. **Classify and compare final physical states.**
   - Use final charge, spin vectors, bond fields, structure factors, gaps, and
     verified symmetries. Seed names are provenance, not phase labels.
   - Compare the same Hamiltonian, filling, temperature, and normalization.
     Retain unresolved lower-energy candidates and failed required starts.
   - Check order-cell size separately from k-mesh density. A passing single
     start does not establish a phase diagram or a global ground state.

7. **Save evidence and report the tested scope.**
   - Preserve configuration, source identifiers, raw arrays, energies, history,
     validation, and failed attempts. Read [reporting](references/reporting.md).
   - Keep display interpolation separate from raw labels and show unresolved
     points. State the tested seed, symmetry, cell, and integration scope.

## References

- [Conventions and U+V equations](references/conventions.md): density indices,
  Fourier signs, pair counting, functional derivative, and energy normalization.
- [Model adapter](references/model_adapter.md): Python API, JSON inputs, geometry,
  finite clusters versus periodic textures, and supported physical scope.
- [SCF and competing orders](references/scf_and_orders.md): occupation, mixing,
  residual interpretation, seed/cell coverage, and phase classification.
- [Validation](references/validation.md): independent checks, diagnostic routing,
  native statuses, and scientific acceptance.
- [Reporting](references/reporting.md): saved artifacts and limits of conclusions.

## Bundled Code and Templates

- `scripts/realspace_hf/`: reference U+V engine and public Python API.
- `scripts/run_model.py`: spin-independent JSON hopping adapter, runner, and
  saved-run validator. Full spin-mixing `h0` is supported through the Python API.
- `assets/extended_hubbard_dimer.json`: runnable finite-cluster U+V example.
- `assets/templates/model_adapter.py`: periodic two-site-chain Python adapter
  demonstrating Cartesian bond translations and the full-spin API.
- `scripts/run_validation.py`: independent small-system checks for the core.
- `scripts/smoke_test_templates.py`: analytic and physical checks of the adapter.

From the skill directory, with Python 3.10+ and NumPy installed:

```bash
python -B scripts/run_validation.py
python -B scripts/smoke_test_templates.py
python -B scripts/run_model.py assets/extended_hubbard_dimer.json --output my_run
python -B scripts/run_model.py assets/extended_hubbard_dimer.json --output my_run --validate-only
```

Use a new output directory for each calculation. Native outputs are `run.json`,
`arrays.npz`, `validation.json`, and `recovery_context.md`; their meaning and CLI
exit codes are documented in [validation](references/validation.md#native-statuses-and-exit-codes).
The Python adapter is a starting example, not an alternative solver or production
artifact writer. Normal HF excludes anomalous pairing and general Hund/pair-hopping
terms; nonuniform k weights and grand-canonical filling need explicit extensions.
