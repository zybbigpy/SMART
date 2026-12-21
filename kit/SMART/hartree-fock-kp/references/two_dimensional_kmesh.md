# Two-Dimensional k Meshes

Use this reference whenever a calculation is required to use a genuine two-dimensional momentum mesh. A 2D calculation means the self-consistency loop is run on explicit `(kx, ky)` points, not on a radial grid with angular-averaged interactions.

## Continuum Measure and System Area

For a two-dimensional continuum model,

```text
int d^2k/(2 pi)^2 f(k)  ->  sum_k w_k f(k)
```

Define the k-space mesh by two primitive spacing vectors `dk1` and `dk2`. The single-cell k-space area is

```text
Delta k_mesh = |dk1 x dk2|
```

The corresponding finite real-space system area is fixed by

```text
S * Delta k_mesh = (2 pi)^2
```

so

```text
w_k = Delta k_mesh/(2 pi)^2 = 1/S
```

Use this same weight in Fock/Hartree sums. Do not mix an explicit `1/S` convention with a separate `dk^2/(2 pi)^2` convention unless they are shown to be identical through the equation above.

## Where the Weight Enters

Choose one convention and document it.

Explicit-weight convention:

```text
H_F(k_i) = - sum_j w_j V(k_j-k_i) rho(k_j)
E_density = sum_i w_i Tr[ rho(k_i) (H0(k_i) + 1/2 H_int(k_i)) ]
```

For a uniform finite-area mesh, `w_j = 1/S`.

Absorbed-weight convention:

```text
V_eff(k_i,k_j) = w_j V(k_j-k_i)
H_F(k_i) = - sum_j V_eff(k_i,k_j) rho(k_j)
```

This is the pattern used by some graphene plane-wave codes: define the finite real-space area `S` from `S * Delta k_mesh = (2 pi)^2`, put the factor `1/S` into the Coulomb prefactor or `vq` tensor, and then use a bare `sum_j` in the Fock contraction. For example, if `U0` contains `1/S` and `vq[i,j] = U0 * tanh(|q| d)/|q|`, then `vq` already represents `w_j V(q)` for a uniform mesh.

Do not multiply by both `V_eff` and a separate `w_j`. Conversely, if `vq` stores the physical bare interaction `V(q)` only, the Fock and energy sums must carry explicit weights.

The bundled adapters now expose `kmesh_weights(params)` and `run_hf` applies
these weights once inside `vq`. An adapter with an already weighted interaction
must omit that hook and declare `interaction.weight_absorbed: true`.
The solver supports uniform weights: `N = sum_kn f_kn`, `n = w*N`, and
`E_density = w*E_total`, so the outer weight cancels in `E_density/n = E_total/N`.
The same relation holds for entropy and free energy. With absorbed weights and
no explicit area, per-area outputs are unavailable (`None`), not inferred.

The supplied endpoint grids use a uniform rectangle rule with spacing
`dk = 2*cutoff/(nk-1)` (and `dkx*dky` for WTe2). Boundary cells and the graphene
disk mask have finite-mesh error; verify refinement rather than treating their
finite-grid area as an exact integral over the cutoff region. The bundled SCF
solver rejects nonuniform weights because its filling counts unweighted states.

## Default Mesh Families

### Square Mesh

Use a square mesh when the model, comparison code, or requested numerical experiment naturally uses Cartesian axes:

```text
dk1 = (Delta k, 0)
dk2 = (0, Delta k)
Delta k_mesh = Delta k^2
S = (2 pi)^2 / Delta k^2
```

Mesh points are integer combinations of `dk1` and `dk2`.

### Hexagonal Mesh

Use a hexagonal, equivalently triangular-lattice, mesh when angular sampling matters for an isotropic or C3/C6-symmetric continuum problem:

```text
dk1 = Delta k * (1, 0)
dk2 = Delta k * (1/2, sqrt(3)/2)
Delta k_mesh = (sqrt(3)/2) * Delta k^2
S = (2 pi)^2 / Delta k_mesh
```

This mesh often gives smoother angular sampling of rings, pockets, and excitonic gaps at similar point count.

## Cutoff Convention

For isotropic continuum models, the physical cutoff should be radial by default:

```text
|k| <= k_cut
```

Do not use a square cutoff such as `|kx| <= kmax` and `|ky| <= kmax` as the default physical cutoff. A square cutoff is allowed only when the model or task explicitly asks for it, or when the anisotropy makes a rectangular cutoff physically meaningful. Report the cutoff shape either way.

When a dense band-only calculation is needed, it is acceptable to use a smaller cutoff than a full phase-diagram calculation, provided the report states the cutoff and verifies that the plotted momentum window is adequately sampled.

## Required Metadata

Every 2D HF run should save or report:

```text
mesh_type: square | hexagonal
dk1, dk2
Delta k_mesh
S = (2 pi)^2 / Delta k_mesh
integration_weight = Delta k_mesh / (2 pi)^2 = 1/S
weight_placement = explicit_in_sum | absorbed_in_interaction_tensor
if absorbed: name the prefactor/tensor that contains 1/S, e.g. U0 or vq
cutoff_shape: radial | square | rectangular | model-specific
cutoff_radius or cutoff_bounds
num_k_total
```

For representative band plots, also report:

```text
band_cut
display_k_range
num_points_in_display_range
```

For a 2D isotropic problem, the standard band cut is usually `ky = 0, kx >= 0`, displayed as `k`.

## Validation Checks

- Check that `sum_k w_k` equals the intended k-space area divided by `(2 pi)^2` to within discretization error.
- Check sensitivity to `Delta k_mesh` and `k_cut`, especially for order magnitudes and small energy differences between competing seeds.
- Check that the plotted momentum range has enough points to resolve the displayed band structure. If it does not, reduce `Delta k` or use a smaller band-only cutoff.
- If symmetries are enforced, verify that the chosen 2D mesh and radial cutoff are closed under those symmetry operations.
