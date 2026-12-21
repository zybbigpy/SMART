# Model Adapter Contract

A model adapter is the only place where model-specific physics should live. The solver should not know whether the basis is graphene spin-valley-layer-sublattice, BHZ orbital-spin, or WTe2 orbital-spin.

## Required Fields and Methods

```python
class KPModel:
    name: str
    dim: int
    basis: list[str]

    def h0(self, k: np.ndarray, params: dict) -> np.ndarray:
        ...

    def kmesh(self, params: dict) -> np.ndarray:
        ...

    def kmesh_weights(self, params: dict) -> np.ndarray:
        # Positive uniform weights w_k = Delta k_mesh/(2 pi)^2 = 1/S.
        # Omit only for a declared absorbed-weight interaction.
        ...

    def cnp_electrons(self, num_k: int, params: dict) -> int:
        ...

    def seed_orders(self, params: dict) -> dict[str, np.ndarray]:
        ...

    def observables(self, params: dict) -> dict[str, np.ndarray]:
        ...
```

## Optional Hooks

```python
def filling_to_electrons(self, filling, num_k, params) -> int:
    ...

def enforce_density_symmetry(self, density, kmesh, params):
    ...

def sector_slices(self, params) -> dict[str, slice]:
    ...

def interaction(self, q, params) -> float:
    ...

def reference_density(self, kmesh, params):
    ...

def density_usage(self, params) -> dict:
    ...

def hartree(self, rho_int, kmesh, params) -> np.ndarray:
    # (num_k, dim, dim), linear self-adjoint Hartree map on rho_int.
    # Include its integration weight exactly once inside this adapter hook.
    ...

def kmesh_metadata(self, params) -> dict:
    ...
```

## Basis Rules

- `h0(k)` must return a `(dim, dim)` Hermitian matrix in the adapter basis.
- Imported or analytic single-particle wavefunctions must state their normalization; non-orthogonal bases must provide the overlap matrix used for normalization.
- Every order and observable must be `(dim, dim)` and Hermitian unless it is intentionally complex and the measurement uses magnitude.
- Sector slices must refer to contiguous basis ranges only. If sectors are interleaved, provide projectors instead of slices.
- If symmetries are enforced, the kmesh must be closed under those symmetry operations.
- The adapter must document whether Fock, Hartree, filling, and observables use actual density or density relative to `reference_density`.
- The template honours `density_usage` for Fock, filling, and observables. Its optional `hartree` hook uses the same interaction density as Fock. See `reference_density.md` for the supported subset and the associated energy functional; different Hartree/Fock reference choices require an extension.
- The template builds `vq[k,p] = w_p V(p-k)` using `kmesh_weights(params)`. If the interaction already contains the weight, omit that hook (or set it to `None`) and explicitly set `interaction.weight_absorbed: true`. Missing and double-declared weight placement are errors.
- The bundled solver supports uniform positive weights and finite-box state counting. Nonuniform/radial quadratures need a consistent weighted filling/energy extension and are rejected by this solver. The low-level `make_vq_tensor` can still construct a nonuniformly weighted interaction for such an extension.
- For genuine 2D continuum meshes, the adapter should document `dk1`, `dk2`, k-cell area, system area `S`, integration weight, cutoff shape, and cutoff radius or bounds. Read `two_dimensional_kmesh.md`.

## Model-Specific Examples

Graphene:
- Basis can be `[K up layer/sublattice, Kp up layer/sublattice, K down layer/sublattice, Kp down layer/sublattice]`.
- C3 enforcement and valley/spin/IVC orders belong in the adapter.

BHZ:
- Basis can be `[E up, H up, E down, H down]`.
- Natural observables include spin polarization, orbital polarization, and time-reversal-breaking mass.

WTe2:
- Basis depends on the chosen k.p model. Write the exact orbital labels from the paper or fitting code.
- Use rectangular or elliptical kmesh when the dispersion is strongly anisotropic.
- Do not add C3 projection unless the model actually has C3.

Exciton bilayer:
- Basis can be `(electron layer, hole layer)`.
- Use a filled-hole reference density when the problem defines density relative to the filled valence/hole layer.
- For rotationally invariant s-wave pairing, use `radial_swave_reduction.md` to define the radial kmesh and angular-averaged interaction.
