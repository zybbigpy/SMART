# Validation

## Core checks before production

Run `python scripts/run_validation.py` after modifying the core. Require independent tests of:

- Noninteracting filling and one-body trace against occupied eigenvalue sums, including degenerate/fractional filling.
- Onsite U against an explicit two-spin Wick contraction, including transverse spin and spin rotation.
- Nonzero intersite V against a direct finite-system contraction, including exchange and a complex spin off-diagonal bond.
- Directional finite differences of the direct energy against `<Tr(H_MF delta rho)>_k`, with complex Hermitian perturbations and an intercell bond.
- Reverse-bond and duplicate handling, self-image bonds, and gauge covariance.
- Physical SCF output and agreement with any optimized reference path.

A V=0 modified-Lieb calculation does not validate V. A test reproducing the implementation's own loops is not an independent oracle. Reject missing/NaN evidence rather than treating it as a pass.

## Per-run evidence

Save quantitative values, tolerances, and outcomes for these named checks so an agent or hook can route failures:

| Check | Evidence | Relevant section |
|---|---|---|
| `finite_values` | all input/output arrays, energies, residuals finite | model_adapter.md, SCF policy |
| `hermiticity` | h0, generating H, rebuilt H, rho defects | conventions.md: Density, Mean-field derivative |
| `eigenvectors` | U†U-I and H U-U epsilon defects | conventions.md: Density and basis |
| `particle_number` | weighted trace versus target | scf_and_orders.md: Occupation |
| `occupations` | f and eigenvalues of rho in [0,1], rebuilt-rho agreement | scf_and_orders.md: Occupation |
| `occupation_consistency` | saved f matches canonical filling of the generating spectrum at declared N, temperature and degeneracy policy | scf_and_orders.md: Occupation |
| `chemical_potential_consistency` | saved mu reproduces finite-temperature occupations, or lies in the zero-temperature filling interval within the declared tolerance | conventions.md: Energy consistency |
| `symmetry_constraints` | h0, physical rho, and saved input/output fields satisfy the declared collinear or nonmagnetic restriction | scf_and_orders.md: Occupation |
| `numerical_policy` | saved SCF settings have valid finite values, ranges, and iteration counts; checked before evaluating the state | scf_and_orders.md: Convergence policy |
| `entropy_consistency` | saved entropy recomputed from occupations | conventions.md: Energy consistency |
| `energy_consistency` | all direct Wick energy components; same-density half-trace identity; F=E-TS | conventions.md: Energy consistency |
| `required_evidence` | all needed arrays and records exist with correct shapes | reporting.md |
| `density_reconstruction` | saved rho equals the occupied eigenvector contraction | conventions.md: Density and basis |
| `field_consistency` | saved local/bond fields match independent contraction of rho | conventions.md: True-position Fourier gauge |
| `hamiltonian_consistency` | generating and rebuilt Hamiltonians match their respective saved fields | conventions.md: Mean-field derivative |
| `residual_consistency` | recorded residual matches an independently recomputed SCF map | scf_and_orders.md: Convergence policy |
| `scf_convergence` | unmixed residual, energy/observable stability, policy | scf_and_orders.md: Convergence policy |
| `interaction_derivative` | finite-difference derivative mismatch | conventions.md: Pair enumeration and Mean-field derivative |
| `symmetry` | declared covariance, including U/V | model_adapter.md: Adapter validation |
| `coverage` | required seeds, cells, mesh checks and unresolved competitors | scf_and_orders.md: Seed and cell coverage |

`validate_result` checks a single state's algebra and numerical policy. The
`interaction_derivative`, spatial `symmetry`, and `coverage` rows require
separate core/adapter tests or a model-specific scan validator. The bundled
runner does not execute them for every run. `numerical_policy` and
`required_evidence` appear as failure checks when their prerequisites are
invalid, rather than as separate passing entries in a complete report.
The CLI additionally rejects changed configuration, solver settings, filling,
constraints, source files, or array hashes as `artifact_freshness` failures.

Tolerances depend on precision, problem scale, matrix dimension, and scientific target. Store them with units/norm definitions. Algebraic checks should normally be near floating-point accuracy for small double-precision tests; the SCF acceptance criterion is a separate policy. Do not identify a preconfigured default tolerance as a universal physical law.

## Native statuses and exit codes

Use `validation.json`, not `SCFResult.converged` alone, to assess a saved run.

| CLI exit | Validation status | Meaning |
|---|---|---|
| 0 | `pass` | Single-state physical checks and declared numerical policy passed. |
| 2 | `fail` | Invalid input, missing evidence, structural inconsistency, or refused reuse of an existing run directory. |
| 3 | `needs_review` | Physical checks passed but the declared SCF policy was not met. |
| 4 | `stale` | Saved arrays, source, or input contract differ from the recorded run. |

The solver's `converged`/`unconverged` status describes its stopping policy.
The validator recomputes the physical checks and residual instead of trusting
that flag. An explicit `ValidationPolicy.scf_tolerance` can differ from the
solver's target; record its scientific rationale and report both thresholds.

`--validate-only` rechecks existing numerical evidence without rerunning SCF or
altering `run.json`/`arrays.npz`; it refreshes the validation and diagnostic
reports. A refused rerun writes `attempt_error.json` and preserves a previously
completed validation. Preserve stale/failed attempts and use a new directory
for a repaired calculation.

## Acceptance

The following uppercase labels are scientific assessment labels, not additional
native CLI statuses. A scan or report may use them to combine single-state
checks with model-specific coverage evidence.

ACCEPTED means the required checks passed **within the stated scope**. A structural identity failure is REPAIR_REQUIRED. Algebraically valid output with an unmet numerical policy or incomplete competition is NEEDS_REVIEW. Exhausted repairs or missing essential evidence are WITHHELD. Use NOT_RUN for absent calculations and STALE when the configuration/code/arrays changed after validation. Record any assessed acceptance separately from strict fixed-point convergence.

Small direct-energy differences require tighter comparison evidence than widely separated states. An insulating solution can be insensitive to a coarser mesh while a metallic competitor is not. Revalidate energies and labels on the final mesh. Never replace failed points with nearest-neighbor phase labels to make a complete-looking diagram.
