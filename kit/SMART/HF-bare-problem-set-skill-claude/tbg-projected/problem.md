# Twisted-Bilayer-Graphene Correlated-State Benchmark

## 1. Objective

At charge neutrality, compute and compare four self-consistent projected
Hartree-Fock branches of twisted bilayer graphene:

```text
TIVC  KIVC  SP  VP
```

Report final-state diagnostics, HF bands, convergence, energy components, and
an energy ranking. Initial order names identify starting projectors and do not
determine the final classification.

## 2. Scope and information boundary

The `single_particle` and `hf_postprocess` packages are supplied
infrastructure. They may be read and called but their frozen physical
definitions must not be changed. Implement the HF construction and solver in
new files outside those packages.

Do not use previous HF implementations, result arrays, rankings, figures, or
known outcomes for this parameter point. The supplied postprocess code computes
raw diagnostics and plots; scientific acceptance is determined from the
reported convergence and artifacts.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`single_particle` provides:

- the Bistritzer-MacDonald continuum model;
- single-particle energies and wavefunctions;
- `c2t_tr` gauge alignment;
- Chern-basis transformations and diagnostics;
- exact-mesh single-particle band plots.

`hf_postprocess` provides:

- a loader for the common saved-run artifact;
- exact-mesh \(K-\Gamma-M-K'\) paths;
- HF band plotting;
- raw final-projector observables in the Chern basis.

The supplied packages do not provide an HF solver.

## 4. Fixed physical setup

Use `config.json`. The frozen setup is

```text
N1 = N2 = 12
Nk = 144
Ng1 = Ng2 = 3
NG1 = NG2 = 3
n_active = 1
theta = 1.08 degrees
wAA = 0.07 eV
wAB = 0.11 eV
varphi = 0
strain = 0
dsc = 2.5e-8
dual gates
include q=0 = true
epsilon_r = 10
filling = 0
reference density = average central
exchange = enabled
temperature = 0
```

Do not scan or change these values in the production benchmark.
`config_smoke.json` is only for checking the supplied interfaces and is not a
scientific benchmark configuration.

## 5. Scientific representation

Each valley contributes two active BM bands. The active basis at each mesh
point is

```text
a = (physical_spin, valley, BM_active_band)
Na = 2 * 2 * 2 = 8
```

Construct the required CNP seed projectors in the k-dependent Chern basis:

```text
VP    = tau_z tensor identity
SP    = spin-up occupied, spin-down empty
TIVC  = tau_x tensor sigma_x
KIVC  = tau_x tensor sigma_y
```

Implement the seed transformation to the BM basis as part of the submitted HF
code. The supplied package contains no projector construction. State the
active-basis ordering used by every saved array. Distinguish unrestricted
iteration from an explicitly symmetry-constrained branch.

## 6. Interaction and normalization

Use the dual-gate-screened Coulomb potential

\[
V(q)=\frac{e^2}{2\epsilon_0\epsilon_r}\frac{\tanh(qd_{\rm sc})}{q},
\qquad d_{\rm sc}=25\ {\rm nm}.
\]

Include exchange and the analytic \(q\to0\) limit. For both the Hartree and
Fock terms, use the `average central` reference density
\(\rho_{\rm ref}(\mathbf k)=I_8/2\) at every momentum in the eight-state active space.

The supplied package provides only single-particle Bloch coefficients,
energies, reciprocal vectors, and symmetry representations. It provides no
screened interaction, active-band form factors, density matrices, HF seeds,
or mean-field contractions. Constructing and validating all of them is part of
this problem.

Declare:

- the density-matrix index convention;
- the active-band form-factor orientation;
- the normalization convention used;
- the one-body, Hartree, and Fock energy components;
- energy units and whether totals are divided by the number of moire cells.

All four branches must use the same definitions.

## 7. Required runs

Run TIVC, KIVC, SP, and VP on the \(12\times12\) mesh with the same solver
policy:

```text
maximum iterations = 300
minimum iterations = 20
target residual = 1e-7
```

If free TIVC and KIVC starts relax to the same mixed branch, a constrained
T/T' audit may be added. Keep constrained energies in a separate comparison
and do not mix them into the unrestricted ranking.

## 8. Required artifacts

Save each branch below `outputs/full/runs/<ORDER>/`:

```text
bands.npz
rho.npz
extra_arrays.npz
metadata.json
history.json
observables.json
```

The common schema is documented by `hf_postprocess.artifacts` and
`schema/artifact-schema.md`. Metadata must include basis ordering,
convergence status, final residual, energy definition, mesh, reference density,
and seed/constraint status.

Produce for every branch:

- an exact-mesh \(K-\Gamma-M-K'\) HF band plot;
- total and per-moire-cell energy with components;
- raw spin, valley, IVC, \(T\), \(T'\), and \(C_2T\) diagnostics;
- a final-projector description;
- a machine-readable energy ranking with convergence flags.

## 9. Acceptance criteria

All four starts must produce a loadable common artifact, an HF band plot,
energy components, final residual, and raw final-projector diagnostics.

Rank only final reconstructed states. An unconverged run may remain in the
artifact table but may not support a ground-state claim. Do not classify a
state solely from its initial seed name.

Band plots must use only mesh points lying exactly on the requested path. Do
not interpolate, evaluate an off-mesh HF Hamiltonian, or connect row-major
mesh points as a path.

## 10. Reproduction interface

The supplied single-particle checks are:

```bash
python -m single_particle.run_single --config config.json
python -m single_particle.run_chern_basis --config config.json
python -m single_particle.run_single_bands --config config.json --path K,G,M,Kp
```

The submitted HF implementation must document one command that runs all four
branches and one command that invokes:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

## 11. Environment

Use `conda activate base` or an equivalent Python environment with NumPy,
Matplotlib, and the dependencies recorded in the final README. Record hardware,
runtime, and peak memory for the production runs.

The supplied packages require Python 3.10 or newer, NumPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
