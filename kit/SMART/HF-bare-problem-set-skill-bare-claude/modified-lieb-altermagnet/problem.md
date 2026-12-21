# Modified Lieb-Lattice Altermagnet Benchmark

## 1. Objective

Implement unrestricted Hartree-Fock for the real-space modified Lieb-lattice
Hubbard model at the fixed parameter point below. Construct candidate magnetic
orders as site-resolved fields in real space, carry out the self-consistency
iteration on primitive- or supercell Brillouin-zone meshes, and determine
whether an altermagnetic solution is the lowest-energy converged state among
the required competing starts. Report the magnetic texture, HF spectrum,
energy comparison, and mesh stability without assuming that a seed retains
its initial phase identity.

## 2. Scope and information boundary

The `single_particle` and `hf_postprocess` packages are supplied
infrastructure. Their frozen physical definitions and artifact contract may be
read and called but must not be changed. Implement the Hubbard decoupling,
site-resolved order fields, zero-temperature filling, density reconstruction,
self-consistency loop, starting fields, final-state classification, and
artifact writer in new files outside those packages.

Do not use previous HF implementations, self-consistent fields, numerical
energies, phase rankings, digitized reference curves, or generated figures for
this model. The name of an initial condition is provenance only and is not a
final-state label.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`single_particle` provides:

- the three-site modified Lieb-lattice geometry and hopping convention;
- primitive-cell and arbitrary rectangular-supercell one-body Bloch matrices;
- real-space site indexing and periodic-torus one-body matrices;
- Gamma-centered primitive and reduced-zone meshes;
- the equal-width \(\Gamma-M-X-\Gamma-Y-M-\Gamma\) path.

`hf_postprocess` provides:

- the common six-file saved-run loader;
- raw density-matrix, particle-number, and site-order diagnostics;
- plots of saved path spectra and real-space charge/spin fields.

Neither package constructs a Hubbard potential, seed field, density matrix,
or self-consistent solution.

## 4. Fixed physical setup

Use a square Bravais lattice with primitive vectors

\[
\mathbf a_1=(1,0),\qquad \mathbf a_2=(0,1),
\]

and sites

\[
\boldsymbol\tau_A=(0,0),\qquad
\boldsymbol\tau_B=(1/2,0),\qquad
\boldsymbol\tau_C=(0,1/2).
\]

The one-body real-space Hamiltonian is

\[
H_0=t_1\sum_{\langle ij\rangle,s}c^\dagger_{is}c_{js}
 +t_2\sum_{\langle\!\langle ij\rangle\!\rangle,s}c^\dagger_{is}c_{js}
 +\epsilon_A\sum_{i\in A}n_i-\mu\sum_i n_i.
\]

The \(t_1\) bonds join A-B and A-C at distance \(1/2\). The \(t_2\)
bonds join B-C along all four diagonals at distance \(1/\sqrt2\). Hoppings
enter with no additional leading minus sign. The fixed parameters are

```text
t1 = -1
t2 = 0.4
eps_A = 10
U = 5
n = 2 electrons per primitive cell
temperature = 0
```

Energies are reported in units of \(|t_1|\). Do not scan the physical
parameters in the production benchmark.

## 5. Scientific representation

For an \(L_x\times L_y\) real-space supercell, use the active basis

```text
a = (ix, iy, sublattice, spin)
ix major, then iy, then A/B/C, then up/down
```

Thus `a = 2*site_index(ix,iy,alpha,Lx,Ly) + spin`, with spin 0 for up and
1 for down. The supplied one-body supercell matrix is spinless; embed it as
\(H_0(\mathbf k)\otimes I_2\) in this site-major ordering.

Represent the order inside the supercell by independent site charges and
vector moments,

\[
n_i=\langle c_i^\dagger I_2c_i\rangle,\qquad
\mathbf S_i=\frac12\langle c_i^\dagger\boldsymbol\tau c_i\rangle.
\]

The order is constructed in real space. The numerical iteration is performed
over the corresponding primitive or reduced Brillouin zone; a real-space
order does not imply diagonalizing only one finite-cluster Hamiltonian.

For the translationally invariant collinear sector, the supplied primitive
one-body matrix reduces to

\[
h_0(\mathbf k)=
\begin{pmatrix}
\epsilon_A & 2t_1\cos(k_x/2) & 2t_1\cos(k_y/2)\\
2t_1\cos(k_x/2) & 0 & 4t_2\cos(k_x/2)\cos(k_y/2)\\
2t_1\cos(k_y/2) & 4t_2\cos(k_x/2)\cos(k_y/2) & 0
\end{pmatrix}.
\]

Use the fixed path from `single_particle.kpath` for the reported primitive-cell
spectrum. Its six segments have equal horizontal width. A supercell spectrum
may be shown in a repeated-zone convention, but it must be identified as such;
no band unfolding is required.

## 6. Interaction and normalization

Use the spin-rotation-invariant onsite Hubbard repulsion between opposite
spins on the same orbital, with \(U_B=U_C=5|t_1|\) and \(U_A=0\).

At each iteration fill exactly
\(2L_xL_yN_k\) states across the complete zero-temperature supercell mesh,
sharing occupancy uniformly across a numerically degenerate Fermi level when
needed.

Use

\[
\rho_{ab}(\mathbf k)=\langle c^\dagger_{\mathbf k b}c_{\mathbf k a}\rangle
=\sum_n U_{an}(\mathbf k)f_{n\mathbf k}U^*_{bn}(\mathbf k).
\]

Report the total HF energy per primitive cell.

State the residual definition, mixing method, degeneracy tolerance, and every
mesh normalization used by the implementation.

## 7. Required runs

First run the translationally invariant primitive-cell problem from
altermagnetic, ferromagnetic, and nonmagnetic collinear starts on the
\(12\times12\) mesh. Repeat the converged branches on the \(18\times18\)
mesh and save their path spectra.

Then perform the competing-order audit using a \(2\times2\) real-space
supercell and a \(6\times6\) reduced-zone mesh. Run all five named starts:

```text
altermagnet: B = +z, C = -z, uniform between primitive cells
ferromagnet: B = +z, C = +z, uniform between primitive cells
nonmagnetic: all initial moments vanish
vortex: B along x and C along y, both multiplied by (-1)^(ix+iy)
block: B along z times (-1)^ix; C along z times (-1)^iy
```

Also run at least eight reproducibly seeded random collinear starts and four
reproducibly seeded random-vector starts. Initial B/C moment magnitudes must be
nonzero but physical, \(|\mathbf S_i|\le n_i/2\). Refine every distinct
low-energy converged final state on the \(9\times9\) reduced-zone mesh.

Use a common maximum of 1000 iterations and require a final field residual no
larger than \(10^{-8}\) for energy ranking. Record stalled and unconverged
runs rather than silently discarding them. The ground-state comparison must
come from the supercell audit; the primitive-cell runs are a controlled sector
and a band-structure diagnostic.

## 8. Required artifacts

Save every completed start below `outputs/full/runs/<RUN_LABEL>/` using

```text
bands.npz
rho.npz
extra_arrays.npz
metadata.json
history.json
observables.json
```

as documented in `schema/artifact-schema.md`. `bands.npz` and `rho.npz`
contain the converged self-consistency mesh in the active basis defined above.
For this case, `extra_arrays.npz` must contain

```text
k_integer[Nk,2]
k_vectors[Nk,2]
mesh_shape[2]
supercell_shape[2]
site_cell[Nsite,2]
site_sublattice[Nsite]
site_positions[Nsite,2]
site_charge[Nsite]
site_spin[Nsite,3]
path_coordinate[Npath]
path_k_vectors[Npath,2]
path_eigenvalues[Npath,Na]
path_spin_z[Npath,Na]
path_tick_positions[7]
```

Here `path_spin_z` is the band expectation value
\(\langle\tau_z/2\rangle\), in the same site-major spin convention as the
saved HF eigenvectors.

`metadata.json` must additionally record the start family, random seed or
`null`, supercell and mesh shapes, final residual, filling policy, mixing
policy, and whether any symmetry constraint remained active during iteration.
`observables.json` must include the total energy per primitive cell, band-sum
and double-counting terms, chemical potential, gap, sublattice charges and
moments, total moment, and sublattice-resolved spin-structure-factor peaks.

Produce a machine-readable table containing every run's convergence status,
final-state classification, energy, and refinement relationship. Produce the
primitive-cell HF band plot and a real-space charge/spin plot for every
distinct converged supercell state.

## 9. Acceptance criteria

Every required start must produce a loadable artifact or an explicit failure
record. Rank only unconstrained states that satisfy the common particle
number, energy functional, residual threshold, and mesh policy. Deduplicate
states using their final fields and observables, not their seed names.

For each ranked run verify Hermiticity of the HF Hamiltonian and density,
\(N_k^{-1}\sum_{\mathbf k}\operatorname{Tr}\rho=2L_xL_y\), physical local
spin bounds, and consistency between the saved density and reported fields.
Classify phases from the final real-space moments, including their dominant
wavevectors, collinearity, B-C relative orientation, and translation spread.

An altermagnetic classification additionally requires negligible net moment,
opposite nonzero B/C moments, and the spin-spectrum relation under
\(k_x\leftrightarrow k_y\) within the declared tolerance. A ground-state
claim is accepted only if the energy ordering and classification remain stable
on the refinement mesh. Otherwise report the result as inconclusive.

## 10. Reproduction interface

The supplied one-body check is

```bash
python -m single_particle.run_single --config config_smoke.json
```

Document one command that runs the full primitive and supercell benchmark from
an empty output directory. Figures and raw diagnostics must be reproducible
from saved artifacts alone with

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

Neither command may depend on a previous output directory.

## 11. Environment

Use a Python numerical environment with NumPy and Matplotlib; SciPy may be
used for mixing or optimization. Record package versions, hardware, runtime,
peak memory, mesh sizes, supercell dimensions, and the number of independent
starts in the final report.

The supplied packages require Python 3.10 or newer, NumPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
