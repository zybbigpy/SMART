# Lambda-Jellium Anomalous-Hall-Crystal Benchmark

## 1. Objective

At one electron per emergent triangular cell, search for the lowest-energy
converged projected-HF state of the lambda-jellium model at the fixed point
\($r_s=6$\), \($\lambda=1$\) and determine whether it satisfies the
anomalous-Hall-crystal criteria. Compare three prescribed trial orders: a
translation-symmetric Fermi-liquid start, a pseudospin-unpolarized
Wigner-crystal start, and a pseudospin-polarized Wigner-crystal start.
Trial-order names identify starting densities and do not determine the final
classification. Produce band dispersion, real-space density, and the
Wilson spectrum using the supplied `hf_postprocess` package.

## 2. Scope and information boundary

The `single_particle` and `hf_postprocess` packages are supplied
infrastructure. They may be inspected and called, but their frozen
single-particle model, basis ordering, and observable definitions must not be
changed. Implement the HF interaction projection, the three trial densities,
the self-consistent solver, the artifact writer, and the trial comparison in
new files.

Do not use previous HF implementations, saved densities, energy rankings,
figures, or known outcomes for this parameter point.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`single_particle` provides:

- the fixed lambda-jellium lower-band model: exact spinors, folded
  dispersion, and Berry curvature;
- the emergent triangular-lattice geometry and mini-BZ mesh;
- active and microscopic basis metadata;
- microscopic Bloch columns and reciprocal boundary sewing, exported to a
  cache.

`hf_postprocess` provides:

- the common saved-run loader;
- exact-mesh \($\Gamma-K-M-\Gamma$\) band plotting;
- real-space occupied density with the Wigner-Seitz cells overlaid;
- occupied-bundle Wilson-loop plotting and Chern winding with the supplied
  microscopic boundary sewing.

No HF solver, projected interaction kernel, or trial-density builder is
supplied.

## 4. Fixed physical setup

Use `config.json` and the frozen parameters

```text
r_s = 6
lambda = 1
Delta -> infinity (exact lower-band projection)
one electron per emergent cell, filling nu = 1
triangular emergent lattice
temperature = 0
```

Work in jellium units: lengths in \($a=1/\sqrt{\pi\rho}$\) and energies in
Rydberg, so the electron density is \($\rho=1/\pi$\) and \($k_F=2$\). The
emergent cell has
$$
A_{\rm cell}=\pi,\qquad
L=\sqrt{\frac{2\pi}{\sqrt3}},
$$
with

$$
\mathbf a_1=L\,(1/2,\,-\sqrt3/2),\qquad
\mathbf a_2=L\,(1/2,\,\sqrt3/2),
$$

$$
\mathbf G_1=\frac{2\pi}{L}\,(1,\,-1/\sqrt3),\qquad
\mathbf G_2=\frac{2\pi}{L}\,(1,\,1/\sqrt3),
$$

and a fixed \(6\times6\) mini-BZ mesh:

```text
Nk = 36
Ne = 36
```

`config_smoke.json` is only for public supplied-interface tests.

## 5. Scientific representation

The one-body model at momentum \($\mathbf q$\) is the two-band continuum
Hamiltonian
$$
h(\mathbf q)=\Delta
\begin{pmatrix}\lambda^2q^2 & -\lambda\bar q\\ -\lambda q & 1\end{pmatrix}
+\frac{q^2}{r_s^2}\,\mathbb 1_2,
\qquad q=q_x+iq_y,
$$
whose lower band is exactly flat in the \(\Delta\)-part, with spinor

$$
\phi_{\mathbf q}=\frac{(1,\ \lambda q)^T}{\sqrt{1+\lambda^2|q|^2}},
\qquad
\Omega(\mathbf q)=\frac{2\lambda^2}{(1+\lambda^2q^2)^2},
$$
energy \(q^2/r_s^2\), and \($\Delta\to\infty$\) retains only this band. The
two-component spinor space is the pseudospin; \($\sigma_z$\) is diagonal in it.

Retain the lower band at the 19 shortest reciprocal vectors, the central
vector plus the closed shells \($|G|/|G_1|\in\{1,\sqrt3,2\}$\):

```text
a = lower band at k + G_a,  Na = 19
```

The microscopic basis is \($\mu=(\mathbf G,\text{spinor})$\), G-major, with
\($N_\mu=2\times19=38$\). The reciprocal-vector label is microscopic and must
not be added to the active HF index. The projected kinetic Hamiltonian is
diagonal,
$$
h^0_{ab}(\mathbf k)=\delta_{ab}\,\frac{|\mathbf k+\mathbf G_a|^2}{r_s^2}.
$$
Store the density as

$$
\rho_{ab}(\mathbf k)=\langle c^\dagger_{\mathbf k b}c_{\mathbf k a}\rangle .
$$
Use the full 19-dimensional active density matrix at every \(\mathbf k\).
Symmetries may be seeded but must not be enforced during iteration; report
whether each symmetry was seeded or monitored.

## 6. Interaction and normalization

In jellium units, the single-channel Coulomb potential is

$$
V(q)=\frac{4\pi}{r_s\,q}\ \ (\text{Ry},\ \text{lengths in }a),
\qquad V(q=0)=0 .
$$
The zero-momentum component is removed by the uniform neutralizing
background; the density-independent Ewald/Madelung constant is not included,
so only energy differences at fixed \($r_s$\) are meaningful. Density transfers
\($\mathbf Q$\) run over the complete difference set \($\{\mathbf G_a-\mathbf
G_b\}$\) of the 19-vector basis, and the interaction is projected with the
exact lower-band spinors. Exclude any other interaction term.

Report energies per emergent cell as \($E=E_0+E_H+E_F$\). Declare the density,
form-factor orientation, momentum-transfer, and normalization conventions.

## 7. Required runs

Construct three pure-state Slater trial densities at one electron per
emergent cell (\(N=N_k\)):

1. `fermi_liquid`: a translation-symmetric Fermi-liquid start that occupies
   the lowest Fermi sea of the folded dispersion under a spatially uniform
   pseudospin bias; it carries no superlattice charge modulation.
2. `wigner_crystal`: a pseudospin-unpolarized Wigner-crystal start whose
   charge modulation is locked to the emergent triangular lattice by a
   \($C_3$\)-symmetric first-shell superlattice pattern acting as the identity
   in pseudospin space.
3. `pseudospin_polarized_wigner_crystal`: a pseudospin-polarized
   Wigner-crystal start built from the same \($C_3$\)-symmetric first-shell
   superlattice pattern coupled to the pseudospin polarization
   \($\sigma_z$\).

Any bias used to prepare a start must be discarded before self-consistency,
and its construction (including strengths) must be documented. Use the same
occupation and convergence policy for all three runs, with at most 500
iterations per start in the production comparison.

For every run, save convergence history and reconstruct final observables
from the final physical density rebuilt from the final mean-field
eigensystem. Select the minimum only among converged runs.

## 8. Required artifacts

Save each start below `outputs/full/runs/<trial-label>/` using

```text
bands.npz
rho.npz
extra_arrays.npz
metadata.json
history.json
observables.json
```

The common schema is documented by `hf_postprocess.artifacts` and
`schema/artifact-schema.md`. Save a combined trial table containing
convergence, energy components, direct and indirect gaps, pseudospin
polarization, first-shell density modulation, and topology status.

For the lowest-energy converged state, produce:

- exact-mesh \($\Gamma-K-M-\Gamma$\) HF bands;
- real-space occupied density over the central Wigner-Seitz cell and its six
  neighbors;
- occupied-bundle Wilson-loop phases of loops along \(\mathbf G_2\),
  resolved against the transverse momentum over the closed interval
  \($[0,|\mathbf G_1|]$\), with the Chern winding computed through the
  supplied microscopic boundary sewing and recorded in `observables.json`.

## 9. Acceptance criteria

Report convergence for all three starts. At one electron per emergent cell,
rank distinct converged states by the same HF energy per cell. Count final
states related by a rigid translation as equivalent. Compare with the Fermi
liquid if its final density is uniform and converged. Mark energy differences
within numerical uncertainty as unresolved.

Classify the lowest-energy state or tied states from the indirect gap,
first-shell density amplitudes, their threefold rotation symmetry, and
pseudospin polarization. For an isolated occupied subspace of constant rank,
determine its Chern number from the Wilson-loop winding with the supplied
boundary sewing.

## 10. Reproduction interface

Generate or inspect the supplied single-particle cache with

```bash
python -m single_particle.run_single --config config.json
```

The submitted implementation must document one command for all three HF
starts and one command that invokes

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

## 11. Environment

Use `conda activate base` or an equivalent environment with NumPy and
Matplotlib. Record additional dependencies, hardware, runtime, and peak
memory for the \(6\times6\), \(N_a=19\) production calculation.

The supplied packages require Python 3.10 or newer, NumPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
