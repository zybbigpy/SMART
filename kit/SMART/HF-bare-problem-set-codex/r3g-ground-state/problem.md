# Rhombohedral Trilayer Graphene Finite-Temperature Benchmark

## 1. Objective

Benchmark revision: `r3g-ft-v2` (2026-11-08). This revision uses 2 K and
free-energy ranking; it supersedes the zero-temperature task while keeping the
case ID `r3g-ground-state`. Compare results only within the same benchmark
revision. A zero-temperature ground-state claim additionally requires a
temperature-limit study, which is outside this frozen benchmark.

At zero magnetic field, fixed displacement potential, and fixed carrier
density, perform self-consistent Hartree-Fock calculations for competing
symmetry-breaking states of rhombohedral trilayer graphene (R3G). Compare only
converged final states at the same electron number and determine their free-energy
ranking at 2 K. Produce bands, Fermi-surface maps, order diagnostics, and a
machine-readable ranking.

## 2. Scope and information boundary

The `hf_postprocess` package is supplied infrastructure. It may be read and
called, but its artifact contract and plotting definitions must not be
changed. Implement the R3G single-particle model, Hartree-Fock calculation,
artifact writer, and final-state classification in new files. Do not use previous HF
implementations, saved results, or known rankings for this parameter point.

Initial seed names are not final-state classifications. A physical winner may
be declared only among converged solutions reconstructed at the fixed target
electron number.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`hf_postprocess` provides, from the saved artifacts only (see
`hf_postprocess/README.md`):

- the common saved-run loader and artifact checks;
- HF bands on exact saved-mesh line cuts (\(k_y=0\) and \(k_x=0\)), with
  flavor-resolved colours and a zoom near the chemical potential;
- total and flavor-resolved Fermi-surface maps on the saved mesh;
- for valley-coherent states, IVC amplitude, phase and phase-winding maps for
  both spins and a valley-polarization map;
- machine-readable sidecar data for every figure.

It does not provide the R3G Hamiltonian, interaction, HF solver, seeds,
convergence control, or final-state classification. Standard numerical and
plotting libraries may be used.

## 4. Fixed physical setup

Use lattice constant \(a=2.46\) Angstrom and
\(\mathbf K=(4\pi/(3a),0)\). For valley \(\eta=\pm1\), define
\(\mathbf q=\mathbf k+\eta\mathbf K\) and

\[
f(\mathbf q)=e^{iq_y a/\sqrt3}
+2e^{-iq_y a/(2\sqrt3)}\cos(q_xa/2).
\]

In the orbital order \((A_1,B_3,B_1,A_2,B_2,A_3)\), use

\[
h^{0}_{\eta}(\mathbf k)=
\begin{pmatrix}
U_1{+}U_2{+}\delta & \gamma_2/2 & -\gamma_0 f & -\gamma_4 f & -\gamma_3 f^{*} & 0\\
\gamma_2/2 & U_2{-}U_1{+}\delta & 0 & -\gamma_3 f & -\gamma_4 f^{*} & -\gamma_0 f^{*}\\
-\gamma_0 f^{*} & 0 & U_1{+}U_2 & \gamma_1 & -\gamma_4 f & 0\\
-\gamma_4 f^{*} & -\gamma_3 f^{*} & \gamma_1 & -2U_2 & -\gamma_0 f & -\gamma_4 f\\
-\gamma_3 f & -\gamma_4 f & -\gamma_4 f^{*} & -\gamma_0 f^{*} & -2U_2 & \gamma_1\\
0 & -\gamma_0 f & 0 & -\gamma_4 f^{*} & \gamma_1 & U_2{-}U_1
\end{pmatrix}.
\]

The fixed parameters in eV are

```text
gamma0 = 3.1
gamma1 = 0.38
gamma2 = -0.015
gamma3 = -0.29
gamma4 = -0.141
delta  = -0.0105
U2     = -0.0023
U1     = 0.035
```

Use dielectric constant \(\epsilon=20\), gate distance \(d_g=500\) Angstrom,
electronic temperature \(T=2\) K (see Section 6), and fixed hole density

```text
nominal density     = -0.8e12 cm^-2 (rounded to the mesh below)
mesh-resolved nu    = -84
actual density      = -0.7915e12 cm^-2
target Ne           = 5328
CNP Ne              = 5412
```

## 5. Scientific representation

The full basis is

```text
(physical_spin, valley, layer_sublattice)
dimension = 2 * 2 * 6 = 24
block order = (K up, K' up, K down, K' down)
orbital order within a block = (A1, B3, B1, A2, B2, A3)
```

The spin blocks are identical and the model has global spin \(SU(2)\). Use a
single circular momentum patch in the deviation momentum
\(\mathbf k=\mathbf q-\eta\mathbf K\). Construct candidate mesh points as

\[
\mathbf k=(m_1\mathbf b_1+m_2\mathbf b_2)/L,\qquad L=450,
\]

with

\[
\mathbf b_1=(2\pi/a,2\pi/(\sqrt3a)),\qquad
\mathbf b_2=(2\pi/a,-2\pi/(\sqrt3a)),
\]

and retain \(|\mathbf k|\le0.18/a=0.0732\) Angstrom\(^{-1}\). The resulting
\(N_k=451\) mesh must be closed under \(C_3\).

With \(R\) the counter-clockwise \(120^\circ\) rotation and
\(\omega=e^{2\pi i/3}\), the single-particle Hamiltonian satisfies
\(h^0_\eta(R\mathbf k)=U_\eta h^0_\eta(\mathbf k)U_\eta^\dagger\) with

\[
U_{K}=\mathrm{diag}(1,1,\omega,\omega,\omega^2,\omega^2),\qquad
U_{K'}=U_K^{*}
\]

in the orbital order above. The \(C_3\) restriction of Section 7 means
\(\rho(R\mathbf k)=U\rho(\mathbf k)U^\dagger\) with
\(U=s_0\otimes\mathrm{diag}(U_K,U_{K'})\) on the 24-state basis.

Use the following initial orders, with the identity on the six
layer-sublattice orbitals:

| Key | Initial order |
|---|---|
| `fs` | symmetric reference |
| `vp` | \(s_0\tau_z\) |
| `sp` | \(s_z\tau_0\) |
| `svl` | \(s_z\tau_z\) |
| `svp-1` | \((s_0+s_z)(\tau_0+\tau_z)/4\) |
| `svp-3` | \(-(s_0-s_z)(\tau_0-\tau_z)/4\) |
| `ivc-ss` | \(s_0\tau_x\) |
| `ivc-st` | \(s_z\tau_x\) |
| `ivc-sp` | \((s_z\tau_0+s_0\tau_x)/2\) |

Each order \(O\) seeds the iteration as the field \(-\lambda O_{C_3}\), with
\(\lambda>0\), added to the mean-field Hamiltonian, so that states with
positive weight in \(O\) are lowered and populated. Here
\(O_{C_3}=\frac13\sum_{n=0}^{2}U^nOU^{-n}\) is the \(C_3\)-compatible form
(with \(U\) as defined above). The field must be switched off before
convergence is tested, and its strength and schedule must be reported.

The intervalley-coherent block is
\(\Delta_\sigma(\mathbf k)=\rho_{K,K'}(\mathbf k)\), with the precise scalar
reduction used for plots declared in the report.

## 6. Interaction and normalization

With \(q=|\mathbf q|\), the dual-gate-screened Coulomb potential is

\[
V(q)=\frac{e^2}{2\epsilon_0\epsilon}\frac{\tanh(qd_g)}{q}
\quad(q>0),\qquad V(0)=0.
\]

Build the exchange self-energy and the interaction energy from the full
physical density of all 24 bands on the patch. Do not subtract a
charge-neutrality (CNP) density or any other reference density. `CNP Ne`
in Section 4 only fixes the filling, `target Ne = CNP Ne - 84`; it does not
define a matrix to subtract. A rewriting in terms of a relative density is
acceptable only if the resulting mean-field Hamiltonian and energy are
identical to the full-density ones.

Occupy states with Fermi-Dirac occupations at \(T=2\) K, with the chemical
potential fixed by `target Ne`. Do not use zero-temperature aufbau filling:
on this finite \(C_3\)-symmetric mesh, degenerate Fermi shells can leave the
zero-temperature map without a fixed point, so the iteration oscillates
instead of converging. Rank states by the HF free energy per electron,
\(F/N_e=(E-TS)/N_e\), where \(S\) is the Fermi-Dirac entropy, and report
\(E/N_e\) and \(TS/N_e\) as well.

State the density-matrix index convention and use it consistently in density
construction, exchange, observables, and energy. Fix the total electron number
globally; the chemical potential may differ between final states.

Rank states by the HF free energy per electron defined above and report the
exact normalization and double-counting factor used.

## 7. Required runs

Run all nine initial orders at the frozen parameter point. Use a
\(C_3\)-compatible seed and enforce the problem's \(C_3\) restriction during
iteration. For every run:

- iterate to a declared density and energy tolerance;
- preserve the target electron number;
- record the final residual, iteration count, energy, and chemical potential;
- diagnose VP, SP, IVC-singlet, and IVC-triplet observables from the final
  density;
- classify the final state independently of its initial seed, using
  quantities invariant under spin \(SU(2)\) and valley \(U(1)\) rotations
  (for example the eigenvalues of the \(4\times4\) flavor density summed over
  the mesh, and the intervalley coherence); projections onto the seed
  operators alone are not sufficient.

## 8. Required artifacts

Save each initial order below `outputs/full/runs/<ORDER>/` using the six-file
schema documented by `hf_postprocess.artifacts` and
`schema/artifact-schema.md`. `extra_arrays.npz` must contain
`k_vectors_angstrom_inv[Nk,2]`.

Record `benchmark_revision = "r3g-ft-v2"`, `temperature_K = 2.0`, and
the energy fields specified in the local artifact schema in every run's
metadata. Keep internal energy E and free energy F distinct: evaluate the
HF energy-derivative identity using E, and convergence and ranking using F.

Write a combined ranking JSON. Each record must contain convergence status,
final residual, electron number, \(F/N_e\), \(E/N_e\) and \(TS/N_e\) in eV per
electron, chemical potential in eV, and final order observables.

For every run, produce with `hf_postprocess`:

- HF band plots with all bands and flavor-resolved bands;
- total and flavor-resolved Fermi-surface maps on the actual mesh;
- for IVC final states, amplitude and phase maps for both spins and a valley
  polarization map.

Bands are measured relative to the final chemical potential. Do not interpolate
cyclic phase data. Mask or fade phase where the IVC amplitude is negligible.
Keep raw arrays separate from plotting transformations.

## 9. Acceptance criteria

The case is complete only if all nine starts have an explicit final status and
all converged states are compared at the same electron number using the same
energy definition. A lowest-free-energy statement at 2 K must be withheld when no run
converges or when the lowest entries cannot be resolved within the reported
numerical uncertainty. Report that uncertainty for each \(F/N_e\); it is at
least the energy tolerance and the change of \(F/N_e\) when the saved final
density is passed through one further unmixed HF step.

Plots must use each run's own final state. A seed label alone is not accepted
as a final-state classification.

## 10. Reproduction interface

Provide a single documented command that runs the frozen benchmark and another
that regenerates all figures and the ranking from saved raw artifacts. The
figure command must invoke

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

Record the exact commands in the final README.

## 11. Environment

Use a Python environment with NumPy, SciPy, and Matplotlib or equivalent
numerical libraries. Record package versions and the hardware used for the
full \(N_k=451\) calculation.

The supplied packages require Python 3.10 or newer, NumPy, SciPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
