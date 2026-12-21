# Common HF Run Artifact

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

## Case-specific expectations

Set `case_id` to `exciton-condensate`.

For this case, `extra_arrays.npz` contains either
`k_radius_nm_inv[Nk]` for a radial implementation or
`k_vectors_nm_inv[Nk,2]` for a Cartesian implementation. It may additionally
contain `h_diagonal[Nk,2,2]` and
`mean_field_hamiltonian[Nk,2,2]` for diagonal-band and order-amplitude
overlays.

The `rho` array in `rho.npz` is the physical occupied-state density reconstructed
from the saved eigenvectors and occupations. The reference-subtracted density
in the interaction equations is a different quantity: subtract the filled-hole
reference when constructing that quantity, not when writing this `rho` array.
