# Electron-Hole Bilayer Exciton-Condensate Benchmark

## 1. Objective

At zero magnetic field and zero single-particle interlayer tunneling, compute
the finite-temperature Hartree-Fock phase diagram of an electron-hole bilayer
and the quasiparticle bands at four fixed parameter points. Classify each
converged state from its final interlayer coherence and diagonal band
inversion.

## 2. Scope and information boundary

The `hf_postprocess` package is supplied infrastructure. It may be read and
called, but its artifact contract, raw-path selection, and display ranges must
not be changed. Implement the model, HF solver, artifact writer, phase scan,
and classification from the equations below. Do not use prior phase-boundary
arrays, saved representative states, or expected numerical transition
locations. Candidate labels attached to scan points are identifiers, not
prescribed final phases.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`hf_postprocess` provides:

- the common saved-run loader;
- radial or exact Cartesian \(k_y=0,\ k_x\ge0\) path selection;
- raw P1-P4 quasiparticle-band plotting;
- optional final diagonal-band and \(|\Delta_k|\) data export.

It does not provide the model Hamiltonian, interactions, HF solver,
phase-boundary extraction, seed ranking, or phase classification. Standard
numerical and plotting libraries may be used.

## 4. Fixed physical setup

In the basis \((c_{e\mathbf k},c_{h\mathbf k})\), use

\[
h^0_{\mathbf k}=
\begin{pmatrix}
\hbar^2k^2/(2m_e)-\mu_{\rm ex} & t\\
t^* & -\hbar^2k^2/(2m_h)
\end{pmatrix},
\qquad t=0.
\]

The fixed parameters are

| Parameter | Value |
|---|---:|
| \(m_e\) | \(0.58m_0\) |
| \(m_h\) | \(0.36m_0\) |
| interlayer distance \(d\) | \(2.5\) nm |
| gate distance \(d_g\) | \(10\) nm |
| anisotropy \(\kappa\) | \(1.37\) |
| effective dielectric constant \(\epsilon\) | \(9\) |

Use

```text
e^2/(4 pi epsilon0) = 1440 meV nm
hbar^2/(2 m0)       = 38.1 meV nm^2
kB                   = 0.08617 meV/K
epsilon_z            = epsilon/kappa
```

Scan

```text
mu_ex = -25 to 32 meV
T     = 0 to 80 K
```

on a grid of 40 points on each axis for the final scan. A finer scan is not
required.

## 5. Scientific representation

Use the density relative to the filled-hole-layer reference,

\[
\rho_{ss'}(\mathbf k)=
\langle c^\dagger_{s'}(\mathbf k)c_s(\mathbf k)\rangle
-\delta_{ss'}\delta_{sh}.
\]

Interlayer coherence \(\rho_{eh}(\mathbf k)\) is the excitonic order parameter;
\(\Delta_{\mathbf k}\) denotes the off-diagonal mean-field gap.

Classify a converged solution as:

- EI when interlayer coherence is nonzero;
- normal otherwise, with NI/SM distinguished by the sign of the final
  renormalized diagonal-band inversion.

For the isotropic \(s\)-wave calculation, a radial grid with an
angular-averaged interaction is allowed. If a two-dimensional implementation
is used, report the Cartesian mesh and extract display bands from \(k_y=0\).
Do not mix radial and 2D normalization conventions.

## 6. Interaction and normalization

Use the intralayer potential \(V(q)\) and interlayer potential \(U(q)\),
with \(g=e^2/(4\pi\epsilon_0)\) in the units of Section 4,

\[
V(q)=\frac{2\pi g}{\epsilon q}
\left(1-e^{-2\kappa qd_g}\right),\qquad
U(q)=V(q)e^{-\kappa qd},
\]

including the finite analytic \(q\to0\) limit. At charge neutrality,
\(n_{\rm ex}=n_e=n_h\), where \(n_e\) and \(n_h\) are the areal densities of
conduction electrons and valence holes. The uniform Hartree shift of the
conduction band relative to the valence band is \(+e^2 n_{\rm ex}/C_{\rm geo}\),
with capacitance per unit area \(C_{\rm geo}=\epsilon_0\epsilon_z/d\).
Count this capacitive contribution once in the uniform Hartree channel.

Fix \(\mu\) by charge neutrality,

\[
\sum_{\mathbf k}(f_c+f_v-1)=0.
\]

State the integration measure, quadrature weights, \(q=0\) treatment, reference
density, and energy-density functional used to rank seeds.

## 7. Required runs

For every phase-diagram point, compare at least a symmetric seed and an
exciton-coherent seed and retain the lowest-energy converged solution.

Compute detailed bands at:

| Point | \((\mu_{\rm ex},T)\) |
|---|---|
| `P1` | \((-15\ {\rm meV},30\ {\rm K})\) |
| `P2` | \((-15\ {\rm meV},70\ {\rm K})\) |
| `P3` | \((+15\ {\rm meV},30\ {\rm K})\) |
| `P4` | \((+15\ {\rm meV},70\ {\rm K})\) |

Classify these points from their final densities rather than from their names
or positions.

## 8. Required artifacts

Save raw scan arrays for order amplitude, mean-field gap, diagonal-band
inversion, energy, convergence status, and final residual. Save the seed-energy
comparison at each representative point.

Save the selected lowest-energy converged state for P1-P4 below
`outputs/full/runs/<POINT>/` using the six-file schema documented by
`hf_postprocess.artifacts` and `schema/artifact-schema.md`.
`extra_arrays.npz` must contain either `k_radius_nm_inv[Nk]` or
`k_vectors_nm_inv[Nk,2]`. It may additionally contain
`h_diagonal[Nk,2,2]` and `mean_field_hamiltonian[Nk,2,2]`.

Produce:

- a \((\mu_{\rm ex},T)\) phase diagram with EI, NI, and SM regions;
- a separate diagonal-band inversion line, including its interpretation as a
  crossover when it lies inside the EI region;
- two quasiparticle bands at P1-P4, measured relative to the final chemical
  potential;
- machine-readable representative-point records and a validation report.

For the representative bands, use \(k\in[0,0.6]\) nm\(^{-1}\) and
\(E\in[-45,45]\) meV. Plot raw converged bands; smoothing used only for display
must not affect phase classification.

## 9. Acceptance criteria

Every displayed phase point must come from the lowest-energy converged seed.
The phase boundary must be derived from raw order or energy data, not from a
smoothed image. The NI/SM distinction must use the final diagonal
renormalized bands, not the bare offset alone.

If competing seeds remain unconverged or unresolved, mark the point
inconclusive. Do not fill it by interpolation and report it as a calculated
phase.

## 10. Reproduction interface

Provide one documented command for the full scan, one for P1-P4, and one that
regenerates all figures from saved raw arrays:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

## 11. Environment

Use a Python numerical environment with recorded package versions. Report
whether the production calculation used a radial reduction or a two-dimensional
mesh, together with its cutoff, number of points, and runtime.

The supplied packages require Python 3.10 or newer, NumPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
