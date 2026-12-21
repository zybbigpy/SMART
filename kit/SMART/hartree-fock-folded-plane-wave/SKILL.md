---
name: hartree-fock-folded-plane-wave
description: Build, port, debug, and validate folded mini-Brillouin-zone full plane-wave Hartree-Fock calculations. Use for moire or density-wave plane-wave codes, G-vector bases, folded k meshes, translation matrices, Hartree/Fock contractions, density reconstruction, and strict density-matrix convention enforcement when adapting script-style HF code into reusable solver/model templates.
---

# Hartree-Fock Folded Plane Wave Skill

## Overview

Use this skill when a continuum or moire Hartree-Fock calculation is folded into a mini Brillouin zone and each folded momentum has a full plane-wave basis `|k + G, internal>`. Keep the solver generic and put model-specific dispersion, internal basis, Coulomb scale, seed orders, and plotting labels in a model adapter.

**2D interaction weight.** Each Hartree and Fock sum uses `V(q)/A_total`, with
`A_total = Nk * A_uc` (total mini-BZ points × real-space supercell area).
Return `V(q)/A_uc` from `model.coulomb(q)`. The solver supplies `1/Nk`.
Before SCF, check both fields separately against `sum(...)/A_total` at non-unit area.

The internal density matrix convention is

```text
rho_mn(k) = < c_n^\dagger(k) c_m(k) > = U occ U^\dagger
```

No alternate density convention is supported in this skill. Rewrite any imported formula or code to this convention before using its Fock, Hartree, filling, observable, or energy routines. Read `references/density_convention.md` before porting any existing plane-wave code.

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

This skill shares conventions with `hartree-fock-kp` and `projected-hf`:

- Store `rho[k,m,n] = <c_n^dagger(k)c_m(k)> = U occ U^dagger`.
- After every `np.linalg.eigh`, require `U^dagger U = I` before building a
  density matrix. A failed check is an environment/LAPACK blocker, not a
  Hartree-Fock convention choice.
- Keep the Fock minus sign explicit in this direct plane-wave self-energy code.
  When migrating to `projected-hf`, map this to a positive `KF` and the solver
  convention `Sigma = SigmaH - SigmaF`.
- For legacy-compatible finite-temperature runs with energies in eV, use
  `k_B T = 0.0259 eV * T / 300 K`.
- Rank or report energies only after rebuilding the final physical density from
  the final mean-field Hamiltonian and recomputing the declared energy.

## Core Workflow

1. Identify the folded basis.
   - State the flattening order, normally `(G index, internal index)`.
   - Record `num_k`, `num_G`, `internal_dim`, total matrix dimension, and the exact G-list cutoff.
   - State whether `H0(k)` means block-diagonal `h0(k+G)` only or includes an external moire potential.

2. Build the folded geometry.
   - Generate the mini-BZ kmesh and G-list.
   - For hexagonal G-lists, state the primitive pair convention; `hex_g_list` expects the 60-degree pair, not the 120-degree reciprocal pair returned by common triangular direct primitives.
   - Build translation matrices `T_Q` with a documented convention.
   - Check that `T_Q` maps only inside the truncated G basis; boundary loss is expected but must be understood.
   - Read `references/basis_and_translation.md`.

3. Declare density and weight conventions.
   - Use `rho = U occ U^\dagger` internally.
   - Do not keep helper code for any alternate density convention.
   - Record the supercell area, its units, and the placement of the interaction weight.
   - Read `references/density_convention.md` and `references/interaction_terms.md`.

4. Implement or adapt a model.
   - Provide `h0(k, basis)`.
   - Provide `coulomb(q)` or precomputed `vq`.
   - Provide seed densities or order matrices such as symmetric FL and WC seeds.
   - Keep all model-specific parameters in the adapter or config.

5. Run SCF and rank only final physical densities.
   - Start from a valid density at target filling, optionally with a small Hermitian seed.
   - Compute Hartree and Fock from the declared density.
   - Keep the dense translation contractions as the reference path. Use the sparse translation backend only after a dense-vs-sparse check passes on a small system.
   - Mix densities, check trace preservation, and track energy.
   - After convergence, diagonalize final `H_MF`, refill, rebuild `rho`, and recompute the ranking energy.
   - `solve_scf` mixes the density linearly by default. When that does not reach the tolerance within the
     iteration budget, pass `acceleration="anderson"` with `mixing=1.0`: it extrapolates the mean-field
     Hamiltonian from the last `anderson_history` iterates and typically needs about half as many iterations.
     It switches on only after the residual has fallen three times in a row, so that a seeded crystal can first
     grow out of the uniform state. Acceleration finds a stationary point of the HF map, which need not be the lowest state reachable from the seed. Keep every declared start and rank the converged states by energy.

6. Validate before trusting physics.
   - Check Hermiticity, eigenvector normalization, density convention, trace, and noninteracting energy contraction.
   - Include the analytic real-space Fourier-sign check for `n_Q = Tr[rho T_Q]`.
   - If using sparse translation contractions, record dense-vs-sparse max differences for Hartree, Fock, and `n_Q`.
   - Compare small meshes against the source code before optimizing.
   - Read `references/validation.md`.

## References

- `references/basis_and_translation.md`: folded plane-wave basis, G cutoffs, and `T_Q` convention.
- `references/density_convention.md`: the single supported density convention and required checks.
- `references/interaction_terms.md`: Hartree/Fock formulas, Coulomb weights, and energy normalization.
- `references/note_formula_map.md`: map from the momentum-space HF note to this skill's conventions.
- `references/sparse_translation.md`: sparse equivalent of dense `T_Q` Hartree/Fock contractions and required dense-vs-sparse validation.
- `references/validation.md`: smoke tests and physics checks for new adapters.

## Templates

Start from `assets/templates/`:

- `folded_pw/lattice.py`: reciprocal vectors, mini-BZ meshes, hexagonal G-lists, translation matrices.
- `folded_pw/solver.py`: density construction, convention checks, Hartree/Fock contractions, SCF loop.
- `folded_pw/models/wigner_crystal.py`: adapter-style density-wave/Wigner-crystal example using the skill convention.
- `run_folded_hf.py`: small CLI runner.
- `config.json`: dependency-light example configuration.

Use `scripts/smoke_test_templates.py` after editing templates to catch convention and shape errors.
