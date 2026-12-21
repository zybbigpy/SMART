# HF Run Artifact: R3G

This is the common artifact schema of the HF problem set, restricted to the
`r3g-ground-state` case. The common structural fields are checked by `hf_postprocess.artifacts`.
The benchmark-specific metadata below must also be written for new runs.

Each completed HF start is one directory containing exactly the following
required files:

```text
bands.npz
rho.npz
extra_arrays.npz
metadata.json
history.json
observables.json
```

## Array files

`bands.npz` contains:

```text
eigenvalues       float [Nk, Na], energy units declared in metadata
eigenvectors      complex [Nk, Na, Na], columns are HF eigenstates
chemical_potential scalar, same energy unit as eigenvalues
```

`rho.npz` contains:

```text
rho               complex [Nk, Na, Na], final physical one-body density
occupations       float [Nk, Na], aligned with eigenvector columns
```

The density convention is

\[
\rho_{ab}(\mathbf k)=\langle c^\dagger_{\mathbf k b}
c_{\mathbf k a}\rangle
=\sum_n U_{an}f_nU^*_{bn}.
\]

`extra_arrays.npz` stores case-specific numeric arrays. It must be present even
when empty. It must not duplicate a private solver object or require pickle.

## JSON files

`metadata.json` records at least:

```text
schema_version
case_id
run_label
converged
iterations
active_basis_ordering
energy_unit
density_convention
normalization
```

`history.json` is a JSON list or object containing iteration-resolved
convergence data. `observables.json` contains solver-reported final energy
components and observables. Supplied postprocessing treats these values as
reported data and independently recomputes every quantity possible from the
saved arrays.

JSON files must contain finite numbers or explicit `null`; do not emit
non-standard `NaN` or `Infinity` tokens.

## R3G expectations

* `Na = 24` in the fixed order `(physical_spin, valley, layer_sublattice)`,
  block order `(K up, K' up, K down, K' down)`, orbital order
  `(A1, B3, B1, A2, B2, A3)` within each block.
* `extra_arrays.npz` contains `k_vectors_angstrom_inv[Nk,2]`, measured from
  the valley point, in the same row order as the band and density arrays.
* `metadata.energy_unit` is `eV` or `meV`.
* Supplied postprocessing rebuilds the mean-field Hamiltonian exactly on the
  saved mesh as `H(k) = U diag(E) U^dagger` from `bands.npz`. Flavor weights
  and occupations are computed from it per coupled flavor sector and averaged
  over degenerate subspaces. No Hamiltonian is evaluated at a new momentum.
  Fermi-contour lines interpolate saved energies for display only; phase
  maps and band cuts use saved points.

## Finite-temperature benchmark metadata

New benchmark runs record these additional fields in `metadata.json`:

```text
benchmark_revision                        "r3g-ft-v2"
temperature_K                             2.0
energy_per_electron_ev                     E / Ne
entropy_term_per_electron_ev               T S / Ne
free_energy_per_electron_ev                (E - T S) / Ne
free_energy_uncertainty_per_electron_ev    nonnegative numerical uncertainty
```

These fields use eV per electron regardless of the band `energy_unit`. Use
the same values in the combined ranking JSON. The uncertainty is at least
the declared free-energy convergence tolerance and the absolute free-energy
change after one further unmixed HF step from the saved state. Save that
step's change and the declared tolerance in `observables.json`. Record
iteration-resolved F/Ne and its successive changes in `history.json`, along
with unmixed density residuals.

The generic loader remains able to read earlier artifacts for inspection.
Loading an old artifact does not certify it for this revised benchmark, and
old zero-temperature results must not be silently relabeled as 2 K results.
