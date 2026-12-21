# Model adapter

## Required inputs

The generic interface takes `h0[k,2*Ns,2*Ns]`, `kpoints[k,d]`, `positions[Ns,d]`, a scalar or site array `onsite_u`, and a list of `InteractionBond(i,j,R,value)` objects. `R` is a Cartesian supercell translation, not an unconverted integer offset. The optional number of primitive cells per supercell controls reporting normalization. Inspect the bundled public API before constructing calls; keep the adapter independent of the solver loop.

Pass `lattice_vectors` for periodic models: only then are bond (and JSON hopping)
R vectors checked to be integer supercell translations. Without it, nonzero R
vectors produce a `UserWarning`; no translation check can be inferred from a
successful construction.

Model Hermiticity tolerances must be finite and positive. A non-finite threshold
must never disable input checks. The Python API accepts a full spinful `h0`;
the JSON runner below constructs spin-independent hopping.

Record the lattice vectors, position units, spin ordering, hopping signs, and whether the hopping builder adds its Hermitian reverse. Expand user-provided U/V into these arrays or bond orbits. A user-supplied function V(r), table of V_ij, or finite-range shell rule must retain its range, image convention, and symmetry. Save the expanded list as evidence; the solver must not invent an interaction strength.

An absent V list means V=0 only when that agrees with the user's specified model. A scalar onsite U is not a replacement for nonlocal V. Terms coupling two different orbitals at the same coordinate are allowed as V when their site/orbital indices differ. Onsite self interaction is handled by U, not duplicated in the V list.

## Python API and adapter template

Add this skill's `scripts` directory to the import path before importing
`realspace_hf`. A model adapter supplies data; it does not implement another SCF
loop. The public interface is:

| Object or function | Contract |
|---|---|
| `HFModel` | `h0[Nk,2*Ns,2*Ns]`, `kpoints[Nk,d]`, `positions[Ns,d]`, U and a bond list; all k points have equal weight. |
| `InteractionBond(i,j,R,value)` | One unordered periodic V pair orbit; `R[d]` is a Cartesian supercell translation. |
| `HFFields` | `local[Ns,2,2]` and `bonds[Nb,2,2]` in the documented density convention. |
| `fields_from_charge_spin(model,n,S)` | Seed fields from `n[Ns]`, `S[Ns,3]`; bond fields initially zero. |
| `SCFSettings` | Iteration/mixing policy, degeneracy tolerance, and `temperature=k_B T`. |
| `solve(model,N,...)` | Fixed number N per supercell; accepts `initial_fields` **or** `initial_density[Nk,2*Ns,2*Ns]`. |
| `validate_result(model,result,policy)` | Recomputes physical checks and the unmixed residual; returns a report dictionary. |

Start from [the Python adapter](../assets/templates/model_adapter.py). It uses
two sites at `0,a`, cell length `2*a`, two distinct hopping amplitudes, and
intracell/intercell V bonds. Its `cells_per_supercell=1` counts the declared
two-site unit cell. Thus its reported per-cell energy is per two-site cell,
not per site. The default seed is staggered along z but no spin constraint is
enforced. The core retains the complete spin matrix throughout.

Run the example from the skill directory:

```bash
python -B assets/templates/model_adapter.py
python -B scripts/smoke_test_templates.py
```

For a new Python adapter, construct a full spinful `h0` directly, or use
`embed_spin(h_spinless)` and add the model's spin terms. After constructing
`model` and optional `seed_fields`, the solver calls are:

```python
from realspace_hf import SCFSettings, ValidationPolicy, solve, validate_result

settings = SCFSettings(max_iterations=1000, target_residual=1e-9,
                       mixing="linear", beta=0.3, temperature=0.0)
result = solve(model, electrons_per_supercell=2.0,
               initial_fields=seed_fields, settings=settings, constraint=None)
report = validate_result(model, result, ValidationPolicy(physical_tolerance=1e-9))
# Inspect report before ranking. This one start does not establish a phase.
```

The number and settings here are example choices, not defaults for a new
physical problem. The template prints a demonstration summary; it does not
save a production run. Use the JSON runner for its supported hopping input, or
implement an explicit writer for a custom Python adapter that preserves all
[required artifacts](reporting.md#required-artifacts) and fingerprints the
adapter itself. Reusing the JSON runner's fingerprint alone would not track an
external Python adapter.

The bundled model supports normal, number-conserving density-density HF.
Anomalous pairing, general Hund/pair-hopping interactions, grand-canonical
filling, and nonuniform k-point quadrature require explicit extensions to both
the solver and validation. Spin-orbit/spin-mixing one-body terms are supported
by the full-spin Python API; they do not imply spin-rotation symmetry.

## Boundary conditions and geometry

- Finite open cluster: one k point at zero, explicit h0 and intersite interactions; no boundary images.
- Finite periodic torus: one k point at zero with the whole torus represented as sites, and an explicit physical pair/image convention. Distinct primitive bonds that alias on a small torus need deliberate counting.
- Infinite lattice with a periodic texture: a magnetic supercell, Cartesian intercell bonds, and a uniform mesh of its reduced Brillouin zone. The order cell and integration mesh are independent convergence parameters.

A 2x2 texture with a dense k mesh does not explore all textures of a 12x12 finite torus. Enlarging the mesh improves integration, not the allowed ordering wave vectors. Compare energies per primitive cell, and preserve equivalent physical k sampling when testing changes in order cell.

Long-range Coulomb interactions may need a neutralizing background, a q=0 prescription, or converged periodic-image sums. The core implements the explicitly enumerated interaction list. Add background or Ewald terms to both the energy and its derivative before claiming that model is implemented; do not silently subtract charge or replace n with a reference density.

## Adapter validation

Compare h0 to an independent formula or small direct real-space matrix. Test a complex bond and a nonzero translation. Check that primitive-cell and folded-supercell noninteracting spectra agree at matching momenta. For any optimized onsite-only adapter, compare its fields, Hamiltonian, density, and direct energy to the generic code on a random complex spin density. Re-run those comparisons after optimizing.

If exploiting a spatial symmetry, verify the hopping, interactions, boundary conditions, k mesh, and external potentials transform covariantly. A symmetry of h0 alone may be broken by a user-specified V list. A symmetry used to label an output is not automatically a constraint authorized during iteration.

## JSON runner

`scripts/run_model.py` builds a spin-independent hopping model from explicit `positions`, `kpoints`, `site_energies`, and `hoppings`. A hopping entry has `i`, `j`, Cartesian `R`, and `value`; complex amplitudes use `[real, imaginary]`. Each pair is added with its Hermitian reverse. Put zero-displacement diagonal terms in `site_energies`. `interactions` contains once-counted `{i,j,R,value}` V entries. Supply `onsite_u` as a scalar or site array, `electrons_per_supercell`, optional `lattice_vectors` and `cells_per_supercell`, `solver` settings, and optional `initial_fields` with `charge` and three-component `spin`. The example in `assets/extended_hubbard_dimer.json` demonstrates the complete format.

The runner's seeds initially have zero V bond fields; this is only an initialization, and exchange is rebuilt from the physical density at every iteration. The Python API additionally accepts arbitrary initial density matrices or bond fields. For scan generation, build several explicit seeds and validate each saved result before ranking.

The `solver.temperature` field is `k_B T` in the same energy units as hopping,
U, and V. It is not in kelvin. For energies in eV, the shared legacy conversion
is `solver.temperature = 0.0259 * T_K / 300`.
