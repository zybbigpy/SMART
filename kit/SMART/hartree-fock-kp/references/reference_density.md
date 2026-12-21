# Reference Density and Normal Ordering

HF calculations must state which density is used in each term. Do not hide this choice inside solver code.

## Density Types

Use these names consistently:

```text
rho_actual(k) = < c^\dagger(k) c(k) >
rho_ref(k)    = model-defined neutral, filled, or CNP reference density
delta_rho(k)  = rho_actual(k) - rho_ref(k)
```

`rho_actual` follows the index convention in `density_matrix_convention.md`.

## Adapter Contract

Adapters should declare:

```python
def reference_density(self, kmesh, params):
    ...

def density_usage(self, params):
    return {
        "fock": "actual" | "delta",
        "hartree": "actual" | "delta" | "charge",
        "filling": "actual",
        "observables": "actual" | "delta" | {"name": "actual" | "delta"},
    }
```

The exact API can vary by codebase, but the report must say which density enters Fock, Hartree, filling, and observables.

The bundled template implements the following subset:

- `fock`: `actual` (default) or `delta`.
- `hartree`: defaults to the Fock choice. The optional
  `hartree(rho_int, kmesh, params)` hook must use that same choice.
- `filling`: always `actual`.
- `observables`: one `actual` (default) or `delta` choice for all observables.

A delta choice requires a finite Hermitian `reference_density` of the same
shape as `h0`. Charge-only Hartree, different Hartree/Fock reference choices,
and per-observable density dictionaries require explicit extensions; they
are not silently interpreted by the template.

For `fock: delta`, the template uses the normal-ordered internal energy
`sum_k Tr[delta_rho (H0 + H_int[delta_rho]/2)] / N_target`. For `actual`, replace
`delta_rho` by `rho_actual`. The relative expression sets the reference energy
to zero; use it only when that is the model's declared normal-ordering
convention and `H0` includes the intended reference one-body terms. Optional
Hartree contributions must be linear self-adjoint maps under the declared
trace measure for the one-half interaction energy to have the correct
functional derivative. Other functionals require an extension.

Filling always counts actual electrons. The result metadata records density
choices, the energy formula, and whether a Hartree hook is present. The
`energy_per_particle` remains internal energy; it contains no entropy term.
The solver separately reports `entropy_term_per_particle = TS/N` and
`free_energy_per_particle = (E-TS)/N`. Entropy is always computed from the
actual density, never from `delta_rho`. Reference subtraction can shift the
internal-energy zero but does not turn negative eigenvalues of `delta_rho`
into fermion occupation probabilities.

## When to Use a Reference

Use a reference density when the interaction is normal-ordered relative to a background or when a filled sea should not be counted as physical charge:

- continuum k.p models with filled valence bands
- graphene-like calculations relative to CNP
- electron-hole bilayers referenced to a filled hole layer
- calculations where the fitted single-particle Hamiltonian already includes a reference self-energy

Do not automatically subtract a reference in finite lattice HF or other models where the Hamiltonian is explicitly written for the actual density.

## Exciton Bilayer Pattern

For the electron-hole basis `(e, h)` used in many exciton-condensate models,

```text
rho_actual = U occ U^dagger
rho_ref    = |h><h|
delta_rho  = rho_actual - rho_ref
```

Then `delta_rho_ee` is the electron/exciton density and `delta_rho_hh` is the deviation from a filled hole layer. Capacitor Hartree terms usually use this relative charge density.

## Cutoff and Double Counting

If a continuum model has a large filled sea, using `rho_actual` in Fock can introduce cutoff-dependent self-energies. If the single-particle k.p Hamiltonian is fitted to an already-renormalized band structure, adding the reference sea exchange again may double count it. In those cases use `delta_rho` or subtract the reference Fock contribution explicitly.

## Validation

- Check `sum_k Tr rho_actual(k)` against the target electron number.
- Check `sum_k Tr delta_rho(k)` against doping, exciton density, or charge-neutrality expectations.
- Evaluate the reference state alone and confirm the HF correction is zero, a known constant, or the intended reference self-energy.
- Test cutoff sensitivity with and without reference subtraction.
