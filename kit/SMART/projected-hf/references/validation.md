# Validation Protocol

Run the bundled checks:

```bash
python scripts/run_validation.py
```

For every new model adapter, add the following tests on the smallest useful mesh.

The bundled command also runs `scripts/test_thermodynamics.py` for both solver
paths: analytic free energies, partition-function agreement with double counting
and reference subtraction, entropy on the actual mixed density, F-based mixing
and stopping, separate E derivatives, zero-T limits, invalid thermal inputs,
and thermodynamic artifact round-trips.

## Adapter and artifact tests

- Build the model through `AdapterResult`; do not pass loose arrays directly to the solver in tests.
- Verify `AdapterMetadata` declares the active basis, microscopic basis, k mesh, Fourier convention, interaction normalization, reference density, symmetry restrictions, and seed type.
- Verify missing required metadata fields raise a clear error.
- Save a completed run with `save_hf_run` and verify `rho.npz`, `bands.npz`, `metadata.json`, `history.json`, and `observables.json` exist.
- Load the saved artifact and compare stored arrays with the in-memory result.

## Algebraic tests

- Verify JAX imports and that kernel metadata records
  `backend="jax.numpy.einsum"` and
  `interaction_storage="complete_explicit_dense_kernels"`.
- On a small random problem, compare JAX-built `KH`, JAX-built `KF`, and
  the JAX `K rho` contraction with independent NumPy einsums of the same
  canonical equations. For the required complex64 backend, start with
  `rtol=atol=2e-5` and report the measured maximum error.
- Assert that both kernels have the complete
  `[Nk,Nk,Na,Na,Na,Na]` shape and that metadata confirms all declared Q
  values were included before any SCF test.
- Verify `psi[k]^dagger psi[k] = identity`.
- Verify `np.linalg.eigh` passes a small Hermitian-matrix sanity check for
  normalized eigenvectors in the active Python environment.
- Verify `h0[k] = h0[k]^dagger`.
- Verify the declared translation convention on several explicit reciprocal vectors.
- For canonical plane-wave tables, compare actual entries against the declared
  `V(k-p+Q)` using `verify_exchange_orientation` with explicit momenta, Q order,
  interaction, and q=0 prescription. Record its returned evidence in adapter
  metadata. Builders do not infer orientation from overlap or energy scores.
  For other Fourier conventions use an independently derived reference.
- Verify pair-exchange symmetry without complex conjugation.
- Verify kernel Hermiticity under simultaneous reversal of both matrix-index pairs.
- Verify random Hermitian densities produce Hermitian Hartree and Fock self-energies.
- Verify the finite-difference energy derivative equals the effective Hamiltonian contraction.
- Verify a random active-band gauge rotation leaves physical energy unchanged.
- When importing a legacy tensor adapter, additionally run
  `projected_hf.legacy_check.compare_self_energy` (and, if only Fock
  disagrees, `diagnose_exchange_momentum_orientation`) against the legacy
  code's own self-energy. Hermiticity, pair-symmetry, and the energy-gradient
  test above are all invariant under swapping a kernel's momentum axes, so
  none of them catch a `coupling_exchange` built with `(k,p)` in the wrong
  order; only a comparison against an independent reference does.
- Treat the legacy Hartree/Fock self-energy comparison as a pre-SCF hard gate.
  Do not accept matching spectra, smooth bands, Hermiticity, pair symmetry, or
  an energy-gradient test as substitutes. Require elementwise agreement for
  the same random Hermitian density after applying the declared density-
  convention transform.

## Precision

Both solver paths diagonalize a `complex128` effective Hamiltonian, including
when h0 is float32 or complex64. The regression suite checks zero and finite
temperatures, eigenvector normalization, the eigenvalue equation, filling,
and agreement of both paths. Deliberately misnormalized vectors must still
fail the unchanged `1e-10` normalization gate.

The bundled builder and `contract_kernel` cast interaction arrays and `rho` to
`complex64` explicitly (`interaction._validated_inputs`, `conventions.contract_kernel`).
Single-precision roundoff can limit energy differences: a reference
plane-wave test with `|E_F| ~ 0.2` per cell measured an error of `3e-8`.
Measure the numerical uncertainty for the actual model and withhold rankings
that it cannot resolve; this example is not a universal error bound. Do not
claim convergence below a demonstrated numerical precision floor. Setting `jax_enable_x64` alone does not
change this, because the casts are hard-coded; a double-precision path requires
changing those two casts to `complex128` (with `jax.config.update("jax_enable_x64", True)`)
and must be recorded in the run metadata as a departure from the project backend.

Use precision-aware tolerances in adapter checks and record the measured
errors. The installed shared workflow is still schema 3; it does not provide
`workflow/trusted.py`, `precision`, or `trusted_tolerances` enforcement.
Density reconstruction may remain double precision even when the interaction
kernel is complex64; assess those errors separately.

## Solver tests

- Set `V=0` and recover the global Aufbau projector and spectrum.
- Verify total particle number after every raw diagonalization.
- Verify zero-temperature integer Aufbau densities are idempotent. With the
  explicit `ZeroTemperature(..., degeneracy_tolerance=...)` shell-averaging
  option, verify equal shell occupations and total filling instead. The default
  keeps integer filling; the tolerance is an absolute energy in model units.
- Verify finite-temperature occupations lie in `[0,1]` and sum to the target.
  Use internal E for derivative checks and add explicit E, TS, F histories
  for finite-temperature convergence and ranking; see `conventions.md`.
- Verify finite-temperature density matrices use the canonical `rho = U f_T U^dagger` orientation and average exactly degenerate shells instead of arbitrary sorting.
- Verify convergence is not declared from energy alone when the density residual remains large.
- Verify the solver's *default* `ConvergencePolicy` (no explicit tolerance override) actually reaches its own tolerance on a non-trivial (random multi-channel, non-identity, non-scalar) kernel. The complex64 JAX backend has a per-iteration self-energy noise floor (measured around 1e-8 to 1e-9 on random test problems); default tolerances tighter than that floor make a genuinely converged problem oscillate forever and report `converged=False`. The trivial `scalar_kernels()`-style identity/scalar test inputs are exactly float32-representable and will not expose this -- use a random kernel for this specific check.
- Verify the final reported eigensystem is built from the final mixed density.
- If using `DIISMixing`, verify it reaches the same fixed point as plain linear mixing on a small reference problem, in materially fewer iterations, and that calling `solve()` twice with the same mixing instance gives identical results (`reset()` must clear stale history between runs). At strong coupling with multiple self-consistent solutions, different mixing schemes may legitimately converge to different (still idempotent, still Hermitian, still correct-particle-number) stationary points -- that is expected multi-solution HF behavior, not a mixing bug.

## Symmetry tests

- For spin-SU(2) graphene, apply a random global spin rotation and verify equal total energies.
- For a collinear restriction, verify metadata states that transverse spin coherence was excluded.
- For BHZ, verify the declared antiunitary time-reversal transformation rather than SU(2).
- For enforced symmetries, measure the symmetry-breaking norm after every projection.

## Topology tests

- Verify boundary sewing matrices use the same microscopic basis ordering as the wavefunctions.
- Verify a trivial constant subspace has zero Chern number.
- Verify the Chern sign on a known-sign model. `projected_hf.topology.chern_number` uses the
  Fukui-Hatsugai-Suzuki plaquette sum `C = (1/2pi) sum arg det(Ux Uy Ux^dagger Uy^dagger)`,
  which is opposite in sign to `(1/2pi) int curl(i<u|grad_k u>)`. Reference: the lower band of
  QWZ `sin kx sx + sin ky sy + (1 + cos kx + cos ky) sz` gives `C = +1` (Berry-curvature integral
  `-1`). State this convention when comparing with legacy Chern numbers, and build columns from
  the eigenvectors that define `rho = U f U^dagger`: eigenvectors of `rho^T` (a transposed legacy
  projector) or complex-conjugated columns flip the sign.
- Verify Chern and Wilson results are invariant under random unitary rotations within the selected occupied subspace.
- Refuse an occupied-bundle invariant when the chosen subspace changes dimension across the mesh.
- Label selected-band topology separately from topology of the many-electron occupied bundle.

## Regression tests

For TBG, pressure graphene, and BHZ, preserve a small reference case containing:

```text
one-body spectrum
Hartree self-energy for a fixed density
Fock self-energy for the same density
energy components
one or two iteration steps
final particle number
```

Compare arrays, not only plotted bands or rounded Chern labels.
