# Projected-HF Conventions

## Contents

1. Spaces and indices
2. Density matrix
3. Interaction kernels
4. Mean field and energy
5. Momentum and Fourier conventions
6. Normalization and units
7. Reference density
8. Required metadata
9. Legacy (transposed) convention

## 1. Spaces and indices

Use these symbols consistently:

- `k,p`: points on the finite periodic momentum mesh, each in `[0,Nk)`.
- `mu,nu`: microscopic basis indices. A microscopic index may combine plane wave, layer, sublattice, orbital, and physical spin.
- `a,b,c,d`: active-space indices. Combine every retained internal degree of freedom into this index.
- `Q`: reciprocal-vector or density-vertex transfer index.
- `A,B`: interaction-channel indices, such as layer-resolved densities.

Store active Bloch columns as

```text
psi[k,mu,a] = <mu|psi[k,a]>
```

with

```text
psi[k].conj().T @ psi[k] = identity
```

within numerical tolerance.

After every `np.linalg.eigh` call used to construct active or HF eigenvectors,
verify `U^dagger U = I` before building `rho`. If this check fails, stop and
treat the current NumPy/LAPACK environment as unusable for HF density
construction.

Do not assume that `a` factorizes globally into spin, valley, and band. Such a factorization can fail in spin-orbit-coupled projected bands.

## 2. Density matrix

Use exactly

```text
rho[k,a,b] = <c^dagger[k,b] c[k,a]>
```

For eigenvector columns `U[k,a,n]` and occupations `f[k,n]`, construct

```python
rho = einsum("kan,kn,kbn->kab", U, f, U.conj())
```

Consequences:

```text
rho = rho^dagger
Tr(rho) = particle number on the full k mesh
rho^2 = rho at zero temperature for an unmixed Slater projector
```

For a one-body operator

```text
H0 = sum[k,a,b] c^dagger[k,a] h0[k,a,b] c[k,b]
```

the expectation value is

```text
sum[k] Tr(h0[k] rho[k])
= sum[k,a,b] h0[k,a,b] rho[k,b,a].
```

Never silently transpose an imported density. Write an adapter and test the one-body trace.

## 3. Interaction kernels

Store both kernels as

```text
KH[k,p,a,b,c,d]
KF[k,p,a,b,c,d]
```

in a derivative-ready convention. Define their action by

```text
SigmaH[k,a,b] = (1/Nk) sum[p,c,d] KH[k,p,a,b,c,d] rho[p,d,c]
SigmaF[k,a,b] = (1/Nk) sum[p,c,d] KF[k,p,a,b,c,d] rho[p,d,c].
```

The physical mean field is

```text
Sigma = SigmaH - SigmaF.
```

`KF` stores a positive exchange kernel. Do not bury the minus sign in `KF`.

For a quadratic energy functional, require exchange symmetry between the two
density-matrix pairs without complex conjugation:

```text
K[k,p,a,b,c,d] = K[p,k,c,d,a,b].
```

Require Hermiticity under reversal of the matrix indices inside both pairs:

```text
K[k,p,a,b,c,d] = K[k,p,b,a,d,c]^*.
```

The solver may hermitize the final effective Hamiltonian to remove roundoff, but a large pre-hermitization error is a failed adapter.

The complete kernel shape is a required representation, not merely notation.
Materialize both six-index arrays before SCF and include every Q declared by the
adapter. Build them with JIT-compiled `jax.numpy.einsum`, and perform their
repeated action on `rho` with the same JAX contraction:

```python
sigma = jnp.einsum("kpabcd,pdc->kab", kernel, rho, optimize=True)
```

Building `KH` and `KF` sequentially or saving complete arrays to disk is
allowed. Replacing either array by an on-demand self-energy calculation,
factorized action, or reduced Q set violates this convention.

## 4. Mean field and energy

Define

```text
hHF[k] = h0[k] + SigmaH[k] - SigmaF[k].
```

Report energies per momentum cell, equivalently per moire cell under the standard finite-mesh normalization:

```text
E0 = (1/Nk) sum[k] Tr(h0[k] rho[k])
EH = (1/2Nk) sum[k] Tr(SigmaH[k] delta_rho[k])
EF = -(1/2Nk) sum[k] Tr(SigmaF[k] delta_rho[k])
Etotal = E0 + EH + EF.
```

Because each self-energy already contains one `1/Nk`, interaction energies contain the double momentum average.

The energy directional derivative must satisfy

```text
dE[rho + epsilon D]/d epsilon at zero
= (1/Nk) sum[k] Tr(hHF[k] D[k])
```

when no reference-density-dependent constant or constraint term is omitted. Use this identity as the primary index and normalization test.

At finite temperature, distinguish the internal HF energy E above from
`F = E - T S`, with
`S/k_B = -(1/Nk) sum_kn [f_kn log(f_kn) + (1-f_kn) log(1-f_kn)]`
for per-cell normalization. Use E for the directional-derivative identity.
At fixed particle number and temperature use F for convergence and ranking,
and save E, TS, and F separately. The bundled `energy_components` and
`HFIteration.energy_total` continue to report E. Both solvers now also record
`entropy_over_kb`, `entropy_term = TS`, and `free_energy = E-TS` per momentum
cell. `HFIteration.energy_change` is |delta F| at positive T (|delta E| at T=0);
`internal_energy_change` retains |delta E|. `HFResult.thermodynamics` holds the
final values and is written to the run's metadata artifact.

Use `solver.thermodynamic_components(rho)` to recompute E, TS and F from the
same actual density. Entropy uses eigenvalues of rho, never rho-rho_reference
and never occupations belonging to a different rebuilt Hamiltonian. The
helper uses 0 log 0=0 and rejects nonphysical eigenvalues, allowing roundoff
clipping only. It adds no spin/valley factors beyond the explicit basis.
At zero temperature the iteration entropy is unevaluated (`None`) and F=E;
the final entropy is evaluated when the returned density is physical.

`HFProblem.thermal_energy` is k_B T in the units of h0. It is inferred from
`FermiDirac.temperature * FermiDirac.boltzmann` or from `ZeroTemperature`.
A custom occupation policy must explicitly supply this value (also supported
by `adapter.as_hf_problem`). An explicit value must agree with a built-in
occupation policy. Kelvin/eV runs retain the declared legacy Boltzmann factor.

Energy-based mixing uses F at positive T. `EnergyGridMixing` can minimize F;
`QuadraticOptimalMixing` is rejected because entropy makes F nonquadratic.
For DIIS, its energy guard receives F and rejects nonphysical candidates;
if a mixing policy returns a nonphysical density, thermal evaluation fails.
Use physical seeds and convex linear mixing as the default.

At thermal self-consistency, cross-check against the spectrum formula

```text
F = -(kBT/Nk) sum_kn logaddexp(0, -(epsilon_kn-mu)/kBT) + mu*N/Nk + C
C = E_HF - (1/Nk) sum_kn f_kn*epsilon_kn
```

Here C includes interaction double counting and any reference convention.
This is the fermionic many-body partition sum, not Tr exp(-beta*h) in the
one-particle space. E-TS and the spectrum expression agree for the same
thermal state. Away from self-consistency use E[rho]-TS[rho] on the actual
iterate. If a driver replaces the returned mixed density by a reconstructed
physical output density, recompute both E and S for that new density before
ranking. Fixed-mu grand-canonical calculations require an explicit extension
using Omega=F-mu*N/Nk; the built-in occupation policies fix N.

## 5. Momentum and Fourier conventions

Before building an interaction, record:

```text
rho_q definition
Fourier-transform sign
k-mesh ordering
periodic folding rule
reciprocal-vector ordering
exchange transfer q = k - p + Q (canonical X[k,p,Q]) or its declared alternative
```

Do not infer the momentum-axis orientation of an interaction table from the
written transfer alone. The canonical builder fixes

```text
X[k,p,Q,A,a,d] = <psi[k,a]|Gamma[A,Q]|psi[p,d]>
```

and `coupling_exchange[Q,k,p,A,B]` must be the table paired with that exact
bra-at-`k`, ket-at-`p` ordering. A legacy derivation may use the opposite
form factor even when it writes the same symbols `k,p,Q`; adapt the table
before calling the builder. See `references/model-adapters.md` for the
explicit reverse-bra mapping and required regression test.

The bundled density-density convenience builder uses a complete microscopic translation matrix. Adopt

```text
trans[Q,j,i] = 1 when G_j = G_i + Q.
```

If translation acts only on plane waves, form

```text
trans_full = trans_G tensor identity_internal
```

in the exact microscopic basis ordering used by `psi`.

With this `trans` and Bloch states `sum_G c_k(G) exp(i(k+G).r)`,
`X[k,p,Q] = sum_G psi*[k](G+Q) psi[p](G)` carries transfer `k-p+Q`.
Build this table with `canonical_coupling_tables`. For an imported table,
`verify_exchange_orientation` compares its entries directly with `V(k-p+Q)`
using explicit `kpoints`, `q_vectors`, and the declared interaction and q=0
prescription. It raises `ExchangeOrientationError` on a mismatch, including
for signed or complex channel tables. Store its returned evidence in adapter
metadata when using this check.

A basis written as `exp(i(k-G).r)`, or the opposite translation, requires its
own derivation and independent reference. General kernel builders accept raw
arrays and cannot infer the physical momentum orientation. They do not apply
a filled-band exchange-score test: even a valid repulsive decreasing
interaction can score higher with the wrong table in a projected subspace.
The dense Wick regression checks the kernels against an independently built
microscopic interaction and rejects the reversed table for that model.
Include a C3 covariance test when the model has this symmetry and the mesh
and basis support its declared action.

Momentum folding and the lookup of the declared transfer, such as
`V(k-p+Q)` for a derivation already written in the canonical form-factor
orientation, belong in the model adapter. The general solver never
reconstructs momentum transfer or its sign from array positions.

## 6. Normalization and units

Require:

- `h0`, `KH`, and `KF` to use one energy unit.
- `KH` and `KF` not to contain `1/Nk`.
- The solver to apply `1/Nk` exactly once to each mean field.
- Reported energies to be per cell by default.
- Finite-temperature helpers with energies in eV to use the legacy-compatible
  convention `k_B T = 0.0259 eV * T / 300 K`.

Continuum interaction tables frequently contain area, mesh-size, dielectric, or cell-volume factors. Convert those factors in the adapter and record them in kernel metadata. Never compensate for a mismatch by adding an undocumented `Nk` factor.

## 7. Reference density

If a neutralizing background or subtraction scheme is used, define

```text
delta_rho = rho - rho_reference.
```

Use `delta_rho` in Hartree and Fock contractions. Use the physical `rho` in the one-body energy. Report the energy functional used; constants independent of `rho` may be omitted, but the energy derivative must still reproduce the implemented mean field.

Do not call a density `rho0` without specifying whether it is:

- an initial guess;
- a filled inert-band reference;
- a charge-neutrality subtraction;
- a symmetry-averaged background.

Use distinct names for these roles.

## 8. Required metadata

Record at least:

```text
rho convention
active-basis ordering and labels
microscopic-basis ordering and labels
k-mesh ordering and shape
Fourier convention
translation convention
interaction normalization
energy unit
reference-density definition
occupation policy
mixing policy
convergence policy
seed type
seeded symmetries
enforced symmetries or sector restrictions
```

Model adapters should encode the model-side subset of this record with
`projected_hf.adapter.AdapterMetadata`. Solvers and run artifacts then add the
occupation, mixing, convergence, diagnostics, and observable records.

## 9. Legacy (transposed) convention

Some legacy projected-HF codes and notes store the projector
`P_legacy[k,m,n] = <d^dagger[k,m] d[k,n]>`, which is `rho^T` in this skill's
convention. Convert exactly once, at the adapter boundary:

```text
P_legacy = swapaxes(rho, -1, -2)
```

Pass this as `rho_transform` to `projected_hf.legacy_check`. Do not transpose
the self-energy: a mean-field matrix `h[m,n]` multiplies `d^dagger[m] d[n]` in
both conventions, and `dE/dP_legacy[m,n] = dE/drho[n,m] = h[m,n]`, so the legacy
`Sigma` is compared with the canonical `Sigma` directly. Transposing both
`rho` and `Sigma`, or neither, is an error that Hermiticity checks cannot detect.

For an exchange form factor with the bra and ket momenta reversed,
`L_old[k,p,Q] = <psi[p]|Gamma[Q]|psi[k]>` paired with `V_old[Q,k,p] = V(p-k+Q)`,
the canonical table is `V_can[Q,k,p] = V_old[Q,p,k]` (see
`references/model-adapters.md`). Keep `KH` and `KF` separate. Do not merge them
into one antisymmetrized vertex with relabeled indices.

`projected_hf.topology.chern_number` uses the FHS sign, which is opposite to
`(1/2pi) int curl(i<u|grad u>)`; eigenvectors of `P_legacy` flip the sign (see
`references/validation.md`, Topology tests).
