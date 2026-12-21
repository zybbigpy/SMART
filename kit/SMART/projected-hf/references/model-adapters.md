# Model Adapter Guide

## Adapter output

Produce an `AdapterResult` from `projected_hf.adapter`:

```python
from projected_hf.adapter import AdapterMetadata, AdapterResult

metadata = AdapterMetadata(
    model_name="my_model",
    basis_ordering={
        "microscopic": "mu=(plane_wave_G, layer, sublattice, physical_spin)",
        "active": "a=(valley, active_band, physical_spin)",
    },
    kmesh_shape=(n1, n2),
    kmesh_ordering="row-major: k_index=i*n2+j",
    active_labels=active_labels,
    microscopic_labels=microscopic_labels,
    fourier_convention="declare rho_q and Fourier sign here",
    translation_convention="trans[Q,j,i]=1 when G_j=G_i+Q",
    interaction_normalization="KH/KF contain no 1/Nk; solver applies 1/Nk",
    energy_unit="eV",
    rho_reference_definition="none, neutrality subtraction, or filled inert bands",
    symmetry_restrictions="none, collinear spin, fixed valley, TR enforced, etc.",
    seed_type="random, Pauli, valley-spin, IVC, symmetry-constrained, etc.",
)

adapter = AdapterResult(
    h0=h0,                         # [Nk,Na,Na]
    psi=psi,                       # [Nk,Nmicro,Na]
    vertices=vertices,             # [Nchannel,Nq,Nmicro,Nmicro]
    coupling_direct=coupling_direct,
    coupling_exchange=coupling_exchange,
    rho_reference=rho_reference,
    metadata=metadata,
)
```

Then call `adapter.as_hf_problem(occupation_policy)`. If the adapter supplies
vertices and couplings, this call first builds the complete explicit `KH` and
`KF` through the JAX canonical builder. Keep model names and order labels in
metadata, outside the numerical core.

Every adapter must declare the fields in `REQUIRED_ADAPTER_METADATA`. Use
strings such as `"none"` when a concept is absent; do not leave required fields
empty.

## Run artifact schema

After solving, save the run with:

```python
from projected_hf.results import save_hf_run

save_hf_run(
    result,
    "results/my_model_run",
    metadata={"run_label": "seed_sx_alpha_0.5"},
    observables={"gap": gap, "chern": chern},
    arrays={"h0": h0},
)
```

This writes:

```text
rho.npz          rho and occupations
bands.npz        HF eigenvalues, eigenvectors, chemical potential
metadata.json    schema version, diagnostics, run metadata
history.json     iteration-by-iteration convergence history
observables.json scalar or structured measured observables
extra_arrays.npz optional adapter-specific arrays
```

Use this layout for comparing skill runs with legacy code. It records the
definition of the run before comparing energies, gaps, Chern numbers, or bands.

## TBG continuum models

Typical microscopic ordering is

```text
mu = (plane_wave_G, layer, sublattice, physical_spin)
a  = (valley, active_band, physical_spin)
```

If physical spin is not included in the continuum eigensystem, tensor the spin identity into `h0`, `psi`, and vertices before solving in full-spin mode.

Record:

- BM coefficient ordering;
- valley momentum convention;
- gauge alignment and C2T/TR sewing matrices;
- active-band ordering;
- screened interaction Fourier convention;
- whether a finite valley boost relabels momentum;
- reference-density prescription.

A BM basis written as `exp(i(k+G).r)` in both valleys (K' generated from K by
time reversal keeps this form) carries the exchange transfer `k - p + Q`, so
`coupling_exchange[Q,k,p] = V(|k - p + Q|)` (`conventions.md`, section 5);
build it with `canonical_coupling_tables` rather than by hand. Use a
`Q` window that contains `-Q` for every `Q`, or the Hartree kernel is not
Hermitian. Add an adapter C3 covariance check with the declared momentum map
and sewing matrices. Symmetry can expose physical errors that pass the
Hermiticity and energy-derivative identities.

Chern-basis unitaries from `eigh` of the projected sublattice operator carry an
arbitrary phase at every k, and a C2T gauge fixes BM bands only up to a sign.
Before seeding intervalley-coherent states, fix the gauge so that spinless time
reversal acts as `tau_x K` in the Chern basis (`U_K'(-k) = U_K(k)^*`) with consistent local
phases and boundary sewing; a nonzero-Chern band need not admit a globally
smooth periodic gauge, and check the seed: TIVC (`tau_x sigma_x`) must preserve `T`, KIVC
(`tau_x sigma_y`) must preserve `T' = tau_z T`. With K' built by time reversal,
`T[rho](k) = (tau_x rho(-k) tau_x)^*` in the BM band basis. Report the `T` and `T'`
breaking norms of every final state and classify by them, not by the seed name.

Do not copy a legacy mesh-size factor into `KH/KF`. Convert legacy tensors to the canonical no-`1/Nk` kernel convention and regression-test energies.

## Multilayer graphene under pressure

Typical microscopic ordering is

```text
mu = (plane_wave_G, layer, sublattice, physical_spin)
a  = (valley, active_band, physical_spin).
```

Use one density channel per layer when the Coulomb kernel depends on layer separation:

```text
Gamma[layer,Q] = trans_G[Q] tensor |layer><layer| tensor identity_sublattice_spin.
```

Put intralayer and interlayer potentials in `V[Q,layer1,layer2]`. Treat quarter-, half-, and other metal labels as initial sector occupations or classification results, not solver modes.

## BHZ with a C4 potential

Reshape the current flattened basis as

```text
mu = (plane_wave_G, BHZ_component)
```

and the retained central bands as one active index `a`. Use

```text
trans_full[Q] = trans_G[Q] tensor identity_BHZ_component.
```

Keep both time-reversed BHZ blocks inside the same active density matrix. The sixteen Pauli-product guesses are instances of `from_seed_operator`; they are not separate solver implementations.

If the Coulomb interaction is scalar, use `build_density_density`. If orbital-dependent interactions are later introduced, promote the relevant microscopic projectors to channel vertices.

## Legacy tensor adapter

When importing existing `UH/UF` arrays:

1. Write the legacy self-energy contraction explicitly.
2. Generate a small random Hermitian density.
3. Compute the legacy self-energy.
4. Transpose or reshape the tensor into canonical `K[k,p,a,b,c,d]` form.
5. Compare canonical and legacy self-energies elementwise.
6. Compare Hartree, Fock, and total energies separately.
7. Run the finite-difference energy-gradient test.

Never infer a transpose solely from dimension sizes when several axes have the same length.

Use `projected_hf.legacy_check.compare_self_energy` to automate steps 4-6: pass
the canonical `kernels`, a test density in the canonical convention, an
optional `rho_transform` when the legacy code's rho index order differs (see
`references/conventions.md`, section 9), and callables that compute the legacy code's own
`SigmaH`/`SigmaF` from a density in its own convention. It reports the max
elementwise error for each self-energy.

If Hartree matches but Fock does not (or vice versa), suspect the
`coupling_exchange` momentum-axis order specifically:
`build_from_vertices` defines `X[k,p,q,A,a,d]=<psi[k,a]|Gamma[A,q]|psi[p,d]>`
(bra at `k`, ket at `p`), so `coupling_exchange[q,k,p,A,B]` must pair with that
same order. A legacy exchange form factor built with the bra at `p` and the
ket at `k` (the opposite order -- check whether the legacy code's own formula
conjugates the wavefunction at the *first* or the *second* momentum argument)
needs its coupling table transposed on the momentum axes,
`coupling_exchange.transpose(0, 2, 1, 3, 4)`, before being handed to
`build_from_vertices`. A kernel built from the wrong orientation is still
Hermitian, still pair-symmetric, and still passes the energy-derivative test
-- those checks are invariant under swapping a kernel's two momentum axes, so
none of them catch this. Use
`projected_hf.legacy_check.diagnose_exchange_momentum_orientation` to try both
orientations against the legacy Fock self-energy and report which one
matches; if neither matches within tolerance, the bug is elsewhere (wrong
vertex, wrong channel coupling, wrong active-basis ordering), not the
momentum axes.

For the common extended-zone legacy convention

```text
L_old[k,p,Q] = <psi[p]|Gamma[Q]|psi[k]>
V_old[Q,k,p] = V(p-k+Q),
```

the corresponding table for the canonical builder is

```text
X[k,p,Q] = <psi[k]|Gamma[Q]|psi[p]>
V_canonical[Q,k,p] = V_old[Q,p,k] = V(k-p+Q).
```

The table transpose is the authoritative operation; do not guess a sign
change when a model has a different Fourier or `Q` convention. Reproduce the
legacy Hartree and Fock self-energies elementwise on a small random Hermitian
density before running even one self-consistency iteration. A failed legacy
comparison is a blocking adapter error, not evidence for changing the plane-
wave cutoff, reciprocal sewing, or solver.
