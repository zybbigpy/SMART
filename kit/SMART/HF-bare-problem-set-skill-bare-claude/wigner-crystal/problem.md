# Two-Dimensional Wigner-Crystal Benchmark

## 1. Objective

Compute a self-consistent triangular Wigner-crystal state of a spin-polarized
two-dimensional electron gas at one electron per triangular supercell. At the
fixed reference cell size, report the HF bands, real-space density, crystal
order parameter, and basis/mesh convergence.

## 2. Scope and information boundary

The `hf_postprocess` package is supplied infrastructure. It may be read and
called, but its artifact contract and exact-mesh path definition must not be
changed. Implement the folded plane-wave HF calculation, artifact writer, and
density analysis from the equations below. Do not use prior self-consistent
densities, saved rankings, or figures. The Fermi-liquid state may be computed
as a uniform contrast, but an FL-WC phase-boundary scan is outside the task.

## 3. Supplied infrastructure

This directory is a self-contained case. All file paths and commands in this
problem are relative to the directory containing `problem.md` and
`config.json`. Its local `schema/artifact-schema.md` defines the saved-run
contract. No files from a parent directory or another case are required.

`hf_postprocess` provides:

- the common saved-run loader;
- exact integer-mesh \(\Gamma-M-K-\Gamma\) selection;
- HF band plotting and machine-readable path data.

It does not provide a plane-wave basis builder, interaction, HF solver,
density reconstruction, or WC classifier. Standard numerical and plotting
libraries may be used.

## 4. Fixed physical setup

Use a spin-polarized 2DEG with

```text
effective mass m* = 1.4 m0
dielectric eps_r = 4
supercell Ls = 50 Angstrom
filling = one electron per supercell
temperature = 0
```

The real-space triangular lattice is

\[
\mathbf a_1=L_s(1,0),\qquad
\mathbf a_2=L_s(1/2,\sqrt3/2),\qquad
A=\sqrt3L_s^2/2.
\]

The density is \(n=1/A\), and the reference point has \(r_s\approx17.4\), with

\[
r_s=\frac{m^*}{m_0\epsilon_r a_B\sqrt{\pi n}},\qquad
a_B=0.0529\ {\rm nm}.
\]

No scan over \(L_s\) or \(r_s\) is required.

## 5. Scientific representation

Use the folded basis \(|\mathbf k+\mathbf G\rangle\), with \(\mathbf k\) in the
mini-Brillouin zone and reciprocal vectors satisfying
\(\mathbf b_i\cdot\mathbf a_j=2\pi\delta_{ij}\). The one-body Hamiltonian is

\[
h^0_{\mathbf G\mathbf G'}(\mathbf k)
=\delta_{\mathbf G\mathbf G'}
\frac{\hbar^2|\mathbf k+\mathbf G|^2}{2m^*},
\qquad
\frac{\hbar^2}{2m_0}=0.0381\ {\rm eV\,nm^2}.
\]

Use a \(\Gamma\)-centered periodic mesh. The plane-wave cutoff and mesh
resolution are numerical convergence parameters and must be reported.

Define

\[
P_{\mathbf G\mathbf G'}(\mathbf k)
=\langle c^\dagger_{\mathbf G'}(\mathbf k)c_{\mathbf G}(\mathbf k)\rangle.
\]

The density Fourier component and WC amplitude are

\[
n(\mathbf Q)=\sum_{\mathbf k,\mathbf G}
P_{\mathbf G+\mathbf Q,\mathbf G}(\mathbf k),\qquad
\Delta_{\rm WC}=\frac{|n(\mathbf Q_1)|}{n(0)},
\]

where \(\mathbf Q_1\) belongs to the first six-vector \(C_6\) shell.

## 6. Interaction and normalization

Use

\[
v(\mathbf q)=\frac{2\pi}{\epsilon_r}
\left(\frac{e^2}{4\pi\epsilon_0}\right)
\frac{\tanh(|\mathbf q|\lambda)}{|\mathbf q|},
\qquad
\frac{e^2}{4\pi\epsilon_0}=1.44\ {\rm eV\,nm},
\]

with \(\lambda=40\) nm and \(v(0)=0\). The zero component is removed by the
neutralizing background. Report the HF energy per electron and state the
normalization convention used.

## 7. Required runs

At the reference point:

1. construct a WC seed with a \(C_6\)-symmetric first-shell density component;
2. iterate it to self-consistency at \(N_e=N_k\);
3. repeat at a larger plane-wave cutoff and a finer mesh sufficient to assess
   convergence of the gap and \(\Delta_{\rm WC}\);
4. optionally compute the uniform FL at the same cell, mesh, and electron
   number for density contrast.

The WC and FL must never be compared using different supercells.

## 8. Required artifacts

Save the reference WC run below `outputs/full/runs/reference/` using the
six-file schema documented by `hf_postprocess.artifacts` and
`schema/artifact-schema.md`. `extra_arrays.npz` must include:

```text
k_integer[Nk,2]
k_vectors_nm_inv[Nk,2]
mesh_shape[2]
```

Also save the reciprocal-vector list, energy components, convergence history,
and \(n(\mathbf Q)\). Produce:

- HF bands along \(\Gamma-M-K-\Gamma\), in meV relative to the band minimum;
- real-space density from
  \(n(\mathbf r)=A^{-1}\sum_{\mathbf Q}n(\mathbf Q)e^{i\mathbf Q\cdot\mathbf r}\);
- a convergence table for plane-wave cutoff and mesh;
- a validation summary containing electron number, Hermiticity, translation
  convention, \(n(0)\), and first-shell \(C_6\) spread.

Use only exact on-mesh points for the band path. A \(12\times12\) mesh places
\(\Gamma=(0,0)\), \(M=(6,0)\), and \(K=(8,4)\) on the mesh. Do not reevaluate
the exchange self-energy at arbitrary off-mesh path points.

## 9. Acceptance criteria

The reported WC must be converged, have \(n(0)=N_e\), nonzero
\(\Delta_{\rm WC}\), and equal first-shell amplitudes within the reported
numerical tolerance. The real-space density must contain one triangularly
periodic localized maximum per cell. Reported conclusions must remain stable
under the declared basis and mesh refinement.

If these conditions are not met, report the run as inconclusive rather than
labeling it a Wigner crystal.

## 10. Reproduction interface

Provide one documented command for the reference calculation and one command
that regenerates figures from saved raw artifacts:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

The commands must not depend on previous output directories.

## 11. Environment

Use a Python numerical environment. Record package versions, peak memory,
runtime, plane-wave count, and mesh size for the reference and convergence
runs.

The supplied packages require Python 3.10 or newer, NumPy, and Matplotlib.
The public interface tests additionally require pytest. From this case
directory, run:

```bash
python -m pytest -q --import-mode=importlib -p no:cacheprovider tests
```

These tests check the supplied interfaces and use temporary synthetic data;
they do not establish convergence or scientific acceptance of an HF solution.
