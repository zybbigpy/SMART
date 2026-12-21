# Rhombohedral Five-Layer Graphene Electron-Crystal Benchmark

## 1. Objective

At one electron per emergent triangular cell, search for the lowest-energy
converged projected-HF state of five-layer ABC graphene and determine its
charge order and occupied-bundle Chern number. Compare nine random
spin-valley-polarized starts and one translation-symmetric polarized
Fermi-liquid start.

## 2. Scope and information boundary

The `single_particle` and `hf_postprocess` packages are supplied
infrastructure. They may be inspected and called, but their frozen
single-particle model, basis ordering, and observable definitions must not be
changed. Implement the HF interaction projection, seeds, solver, artifact
writer, and seed comparison in new files.

Do not use previous HF implementations, saved densities, energy rankings,
figures, or known successful seeds.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`single_particle` provides:

- the fixed zero-pressure five-layer tight-binding model and hopping table;
- folded conduction-band energies and microscopic wavefunctions;
- active and microscopic basis metadata;
- mini-BZ geometry and reciprocal boundary sewing.

`hf_postprocess` provides:

- the common saved-run loader;
- exact-mesh \(\Gamma-K-M-\Gamma\) band plotting;
- real-space and layer-resolved occupied density;
- raw polarization, density-modulation, Wilson-loop, and Chern diagnostics.

No HF solver or projected interaction kernel is supplied.

## 4. Fixed physical setup

Use `config.json` and the frozen parameters

```text
five ABC graphene layers
pressure P = 0
displacement U = 0.035 eV
single-particle moire potential = 0
density n = 0.01 nm^-2
filling nu = 1
triangular emergent lattice
temperature = 0
```

The emergent cell has

\[
A_{\rm cell}=100\ {\rm nm^2},\qquad
L_s=\sqrt{\frac{2}{\sqrt3n}}=10.7457\ {\rm nm}.
\]

Use

\[
\mathbf a_1=L_s(1,0),\qquad
\mathbf a_2=L_s(1/2,\sqrt3/2),
\]

and a fixed \(6\times6\) mini-BZ mesh:

```text
Nk = 36
Ne = 36
```

`config_smoke.json` is only for public supplied-interface tests.

## 5. Scientific representation

Retain both valleys, both physical spins, and the lowest three folded
conduction bands:

```text
a = (valley, physical_spin, projected_conduction_band)
Na = 2 * 2 * 3 = 12
```

For both the folded wavefunctions and the density transfers, use the 19 vectors
\(\mathbf G=m\mathbf b_1+n\mathbf b_2\) with \(\max(|m|,|n|,|m-n|)\le 2\).
The reciprocal primitive vectors enclose \(120^\circ\).

```text
Npw = NQ = 19
```

The reciprocal-vector label is microscopic and must not be added to the active
HF index. Valence bands are frozen and the interaction is normal ordered
relative to charge neutrality. The supplied cache includes the exact
physical-spin degeneracy of the spin-independent one-body model.

## 6. Interaction and normalization

Use the long-range layer-resolved Coulomb potential. For \(q>0\),

\[
V_{ll'}(q)=\frac{e^2}{2\epsilon_0\epsilon_rq}F_{ll'}(q),
\]

\[
F_{ll'}(q)=
\begin{cases}
\tanh(qd_{\rm gate}),&l=l',\\
\exp[-q|l-l'|d_0],&l\ne l'.
\end{cases}
\]

Use

```text
epsilon_r = 5
d_gate = 10 nm
d0 = 0.331868 nm
V_ll'(q=0) = 0
```

Use one density channel per layer. Exclude Hubbard, Hund, spin-orbit, RPA, and
phenomenological exchange-enhancement terms. Declare density, form-factor,
momentum-transfer, normalization, and energy conventions.

## 7. Required runs

Construct nine random spin-valley-polarized Slater projectors and one
spin-valley-polarized translation-symmetric Fermi-liquid start. Use the same
occupation and convergence policy for all ten runs, with at most 50 iterations
per start in the production comparison.

For every run, save convergence history and reconstruct final observables from
the final physical density. Select the minimum only among converged runs.

## 8. Required artifacts

Save each start below `outputs/full/runs/<seed-label>/` using

```text
bands.npz
rho.npz
extra_arrays.npz
metadata.json
history.json
observables.json
```

The common schema is documented by `hf_postprocess.artifacts` and
`schema/artifact-schema.md`. Save a combined seed table containing
convergence, energy components, direct and indirect gaps, spin and valley
polarization, density modulation, and topology status.

For each converged insulating state, produce:

- exact-mesh \(\Gamma-K-M-\Gamma\) HF bands;
- total and layer-resolved occupied density in the triangular cell;
- occupied-bundle Wilson-loop phases in both reciprocal directions;
- Chern diagnostics using the supplied microscopic boundary sewing.

## 9. Acceptance criteria

Report convergence for all ten starts. At one electron per emergent cell,
rank distinct converged states by the same HF energy per cell. Compare with
the polarized Fermi liquid if its final density is uniform and converged.
Mark energy differences within numerical uncertainty as unresolved.

Classify the lowest-energy state or tied states from the indirect gap, density
modulation, and spin and valley polarizations. Report the occupied-bundle
Chern number from the supplied boundary sewing only when the occupied
subspace is isolated and has constant rank across the mesh.

## 10. Reproduction interface

Generate or inspect the supplied single-particle cache with

```bash
python -m single_particle.run_single --config config.json
```

The submitted implementation must document one command for all ten HF starts
and one command that invokes

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

## 11. Environment

Use `conda activate base` or an equivalent environment with NumPy and
Matplotlib. Record additional dependencies, hardware, runtime, and peak memory
for the \(6\times6\), \(N_a=12\) production calculation.

The supplied packages require Python 3.10 or newer, NumPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
