---
name: hartree-fock-kp
description: Use this skill when building, adapting, debugging, or running Hartree-Fock calculations for continuum or k.p multiband models, including rhombohedral graphene, BHZ, WTe2, spin-orbit coupled systems, and other momentum-space mean-field models.
---

# Hartree-Fock k.p Skill

Use this skill to turn a model-specific k.p Hamiltonian into a reproducible momentum-space Hartree-Fock calculation. Prefer an adapter-driven design: keep the HF solver generic and put basis conventions, parameters, symmetries, order parameters, and plotting labels in the model adapter.

**2D interaction weight.** Use bare Fourier `V(q)/A_total` in each Hartree and Fock sum.
On a uniform full BZ, `A_total = Nk * A_uc` (total k points × real-space cell area).
On a cutoff patch, use `1/A_total = ΔA_k/(2π)²` from the parent mesh spacing.
Use radial quadrature for radial reductions. Smoke-test the absolute field scale.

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

This skill shares conventions with `hartree-fock-folded-plane-wave` and
`projected-hf`:

- Store `rho[k,m,n] = <c_n^dagger(k)c_m(k)> = U occ U^dagger`.
- After every `np.linalg.eigh`, require `U^dagger U = I` before building a
  density matrix. A failed check is an environment/LAPACK blocker, not a
  Hartree-Fock convention choice.
- Keep the Fock minus sign explicit in direct self-energy code. When migrating
  to `projected-hf`, map this to a positive `KF` and the solver convention
  `Sigma = SigmaH - SigmaF`.
- If a legacy `vq` already contains `1/A_total`, use a bare momentum sum.
- The template requires uniform `kmesh_weights(params)`, or an explicit
  `interaction.weight_absorbed: true` with no weight hook. Nonuniform meshes
  require a weighted-filling extension. See `references/two_dimensional_kmesh.md`.
- For legacy-compatible finite-temperature runs with energies in eV, use
  `k_B T = 0.0259 eV * T / 300 K`.
- Rank or report energies only after rebuilding the final physical density from
  the final mean-field Hamiltonian and recomputing the declared energy.
- At positive temperature and fixed N, the template converges and ranks by
  F=E-TS, saves E and TS separately, and uses E for variational-derivative checks.
  Entropy is computed from the actual density. Read `references/energy_functional.md`.

## Core Workflow

1. Identify the model basis and write it down before coding.
   - Basis order must match every Hamiltonian, order matrix, observable, and symmetry operator.
   - Record dimensions and sector slices such as spin, valley, orbital, layer, or sublattice.
   - If single-particle wavefunctions are imported or constructed outside `np.linalg.eigh`, state their normalization convention and overlap matrix.

2. Build or update a `KPModel` adapter.
   - Implement `h0(k, params)`.
   - Implement `kmesh(params)`.
   - Document the kmesh measure. For genuine two-dimensional meshes, read `references/two_dimensional_kmesh.md`. For radial s-wave reductions, read `references/radial_swave_reduction.md`.
   - State where the k-space integration weight enters: explicitly in Fock/Hartree/energy sums, or absorbed into the interaction tensor or Coulomb prefactor. Do not multiply the mesh weight twice.
   - Implement `cnp_electrons(num_k, params)` or a model-specific filling conversion.
   - Declare the density reference: actual density, reference density, and which density enters Fock, Hartree, filling, and observables. Read `references/reference_density.md`.
   - Register observables and seed orders as Hermitian matrices.
   - Add symmetry hooks only when the model and kmesh actually support them; any constructed symmetry operator must be numerically checked against its declared Hamiltonian covariance relation before it is used to constrain densities or orders.

3. Use the generic HF solver.
   - Construct `H0(k)`.
   - Check eigenvector or imported-wavefunction normalization before building density matrices or form factors.
   - Compute a noninteracting reference density at CNP if needed.
   - Choose a target electron number or chemical-potential rule.
   - Add small seed orders, iterate Fock self-consistency, mix density matrices, and track energy.
   - For any reported or ranked converged solution, rebuild the final physical density from the final mean-field Hamiltonian and recompute the declared energy functional; do not rank using seeded, mixed, or diagnostic/projected densities.
   - Declare the energy functional and normalization before ranking solutions. Read `references/energy_functional.md`.
   - Preserve the density-matrix convention in `references/density_matrix_convention.md`.

4. Compare competing seeds.
   - Run at least the symmetric seed and the physically motivated broken-symmetry seeds.
   - Rank converged solutions by the declared HF energy functional: energy density, energy per particle, free-energy density, or grand potential. Do not silently mix these conventions.
   - Report convergence, chemical potential, electron number, and observable magnitudes.
   - If a start does not converge within the iteration budget under linear mixing, use the template's
     `acceleration: "anderson"` option (see `references/hf_algorithm.md`) rather than more iterations.
   - Keep raw numerical observables separate from display-only smoothed or interpolated plotting arrays.

5. Validate before trusting physics.
   - Check Hermiticity, trace, occupations, convergence, symmetry constraints, and sensitivity to mesh/mixing.
   - For valley or flavor-coherent states, explicitly record whether the interaction argument is `V(k-k')` or `V(k-k' + (eta_a-eta_b)K)` for off-diagonal density blocks; in single-patch deviation-momentum models the default is `V(k-k')`.
   - For every constructed symmetry operator, verify the appropriate covariance relation on representative k-points before enforcing it.
   - In the noninteracting limit, verify that the occupied-eigenvalue sum matches the one-body energy contraction for the declared density convention.
   - After any symmetry or order projection, verify that the electron trace is preserved before using the projected density in Fock, filling, or energy.
   - Read `references/validation.md` when adding a new model or debugging a surprising phase.
   - For phase diagrams and band plots, read `references/plotting_and_reporting.md`.

## When Refactoring Existing Graphene Code

Keep these pieces as generic solver logic:
- diagonalization and density matrix construction
- global degenerate filling near the Fermi level
- screened Coulomb tensor `V(k-k')`, including the declared k-space integration weight convention
- Fock contraction
- self-consistency loop, mixing, convergence, output records

For single-patch valley k.p models where all valleys share one deviation-momentum mesh, treat valley as an internal flavor in interaction contractions unless the problem explicitly declares separate absolute-momentum patches or intervalley large-q scattering. Do not add `(eta_a - eta_b)K` to `V(k-k')` for valley-off-diagonal density blocks by default; IVC blocks such as `rho_{K,K'}(k)` live on the same saved `k` mesh.

Move these pieces into the graphene adapter:
- `8*N` dimension assumptions
- `[K up, Kp up, K down, Kp down]` basis order
- `vp`, `sp`, `ivc-*`, `svp-*` order matrices
- C3 operators and C3 k-point maps
- graphene-specific kmesh, filling conversion, and sector electron counts

Legacy graphene plane-wave codes may absorb the mesh weight into the Coulomb prefactor. For example, a finite-area implementation can define `S * Delta k_mesh = (2 pi)^2`, set `U0 proportional to 1/S`, build `vq[k,p] = V(k_p-k_k)/S`, and then use a bare `sum_p` in the Fock contraction. When porting such code, either preserve this absorbed-weight `vq` convention or convert to an explicit `w_p V(q)` convention; record the choice and avoid applying both.

## References

- For adapter details, read `references/model_adapter.md`.
- For HF equations and numerical choices, read `references/hf_algorithm.md`.
- For HF energy functionals, double-counting factors, and energy normalization, read `references/energy_functional.md`.
- For density matrix index conventions, read `references/density_matrix_convention.md` before changing solver or adapter code.
- For actual/reference/relative density choices, read `references/reference_density.md`.
- For genuine two-dimensional square or hexagonal meshes, radial cutoffs, and the relation between mesh cell area and system area, read `references/two_dimensional_kmesh.md`.
- For radial s-wave kmesh and angular-averaged interactions, read `references/radial_swave_reduction.md`.
- For order parameters and observables, read `references/observables_and_orders.md`.
- For phase-diagram plotting, representative bands, and report outputs, read `references/plotting_and_reporting.md`.
- For validation checks, read `references/validation.md`.

## Templates

Start from `assets/templates/`:
- `hf_solver.py`: generic HF engine
- `run_hf.py`: CLI runner
- `config.json`: dependency-free example configuration
- `config.yaml`: optional YAML example configuration
- `models/graphene.py`: graphene-style adapter skeleton
- `models/bhz.py`: working BHZ adapter
- `models/wte2.py`: WTe2 adapter skeleton for low-symmetry spin-orbit models
