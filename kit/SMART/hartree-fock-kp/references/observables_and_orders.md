# Observables and Order Parameters

Order parameters and observables are matrices in the model basis. The solver measures them by

```text
O = sum_k Tr[rho(k) O_mat] / normalization
```

This assumes the density convention `rho_{mn}=<c_n^\dagger c_m>`. If importing observables from a code that measures `Tr[O rho]`, check that the source code uses the same density convention; cyclicity of trace hides the issue for scalar one-body expectation values, but the Fock contraction and matrix updates can still differ by transpose/conjugation.

Use Hermitian matrices for real observables. For complex coherence, report both the complex value and magnitude when useful.

Set `HFConfig.observable_normalization` explicitly for a scan: `electrons`
(default, target actual electron count), `doping` (`abs(filling)`, undefined
at zero filling), or `none`. The solver now uses the same declared convention
at every point instead of switching automatically between doping and total
electrons. The choice and denominator are saved in result metadata.

## Construction Rules

- Define Pauli matrices once in the adapter.
- Use Kronecker products only when the basis is explicitly a tensor-product basis.
- If the basis is not a clean tensor product, build projectors by index.
- Check every order matrix with `O == O.conj().T`.
- Normalize order magnitudes consistently across scans.

## Graphene-Like Orders

For a spin x valley x internal basis:

- Valley polarization: `s0 kron tau_z kron internal_0`
- Spin polarization: `s_z kron tau_0 kron internal_0`
- Spin-valley locking: `s_z kron tau_z kron internal_0`
- IVC singlet: `s0 kron tau_x kron internal_0`
- IVC triplet: `s_z kron tau_x kron internal_0`

The graphene adapter should also provide sector electron counts such as `K up`, `Kp up`, `K down`, `Kp down`.

## BHZ Orders

For basis `[E up, H up, E down, H down]`:

- Orbital polarization: `s0 kron sigma_z`
- Spin polarization: `s_z kron sigma_0`
- Spin-orbital polarization: `s_z kron sigma_z`
- QAH-like mass candidate: choose a model-specific TR-breaking matrix and document it.

## WTe2 Orders

For WTe2, do not assume graphene or BHZ labels. Define orders from the chosen basis:

- spin polarization along allowed axes
- orbital polarization between dominant orbitals
- layer or edge-sector polarization if the model basis contains those labels
- inversion-breaking or time-reversal-breaking masses from the k.p Hamiltonian literature
