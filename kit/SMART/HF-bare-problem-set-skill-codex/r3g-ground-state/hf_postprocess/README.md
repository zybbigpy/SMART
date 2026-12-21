# R3G postprocessing

This supplied package plots, from the common six-file run artifact only:

1. HF bands on exact saved-mesh line cuts (`*_hf_bands.png`);
2. total and flavor-resolved Fermi surfaces on the saved mesh (`*_hf_fermi.png`);
3. for valley-coherent states, IVC amplitude, phase and phase-winding maps plus
   valley-polarization maps (`*_hf_ivc.png`, only when IVC is present).

It never evaluates a model Hamiltonian at new momenta or recomputes an HF
step. Fermi-contour lines interpolate saved energies for display only; band
cuts and phase maps use saved mesh points. The mean-field Hamiltonian is rebuilt exactly on the
saved mesh as `H(k) = U diag(E) U^dagger` from `bands.npz`.

`extra_arrays.npz` must contain:

```text
k_vectors_angstrom_inv  [Nk,2]   (measured from the valley point)
```

Run from the case directory:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

Optional flags: `--labels <seed ...>`, `--only bands fermi ivc`, and
`--output <dir>` (overrides `paths.postprocess`).

## Bands

* `H(k)` is split into the flavor sectors it actually couples
  (`max_k ||H_ff'|| > sector_tolerance_mev`). Each sector is diagonalized on its
  own, so bands of decoupled flavors cross instead of being joined by
  sorted-eigenvalue kinks.
* Line colour is the flavor weight blended continuously, averaged over each
  exactly degenerate subspace (individual degenerate eigenvectors are gauge
  dependent; their average is not). A valley-coherent band shows a mixed colour.
* Rows are exact line cuts through the valley point (`line_angles_deg`,
  default ky=0 and kx=0; C3 does not map a direction onto its negative).
* The right column zooms on the chemical potential. The marker face opacity
  is the occupation `<v|rho|v>`: filled = occupied, open = empty.

## Fermi surface

At zero or low temperature the saved occupations are 0 or 1 almost
everywhere, so a weight such as `1-|2f-1|` vanishes and must not be used as a
Fermi-surface indicator. Instead:

* left: the carrier density per saved k point `Tr rho(k) - n_ref`
  (`reference_filling_per_k`, default 12 = charge neutrality). The boundary of
  the coloured region is the Fermi surface. Saved partially occupied states,
  `partial_occupation_floor < f < 1 - partial_occupation_floor` (degenerate
  shells pinned at mu, or thermal smearing at T > 0), are marked with crosses.
* a pocket whose band extremum is pinned at mu without crossing it has no
  level set `E_n(k) = mu`; its partially occupied points are marked with open
  circles in the flavor panel and listed under `pinned_pockets` in the summary.
* right: carriers per flavor. A valley-coherent sector is shown by its sector
  trace, because its flavor-diagonal traces are split evenly. The four
  sub-dots inside a mesh cell are display offsets only.
* both: the level sets `E_n(k) = mu` of every sector band. These contour lines
  are linear interpolation of on-mesh band energies and are only a guide to
  the eye. The raw contour vertices are saved in `data/*_fermi.npz`.

## IVC and phase winding

For a valley-off-diagonal pair (f in K, g in K') the plotted object is the
saved density block

```text
Delta_ab(k) = rho_{(f,a),(g,b)}(k) = <c^dagger_{g b}(k) c_{f a}(k)>
```

in the fixed orbital basis. Orbitals are labelled in storage order
(A1, B3, B1, A2, B2, A3); `ivc.orbital_labels` in `config.json` overrides the
names. Its phase has no band-gauge
ambiguity, but the global valley-U(1) phase is arbitrary, so only phase
differences, windings and vortices are physical. Each row is one channel, and
both spin-diagonal channels are always shown. The columns are:

1. `||Delta(k)||_F`;
2. the phase of the dominant element (largest `sum_k |Delta_ab|^2`), coloured
   cyclically, faded by amplitude and masked below `relative_phase_floor` of
   its maximum, with arrows of direction `arg Delta`;
3. the same map for the element with the largest nonzero winding;
4. the unwrapped phase along a saved-mesh ring for up to three elements, with
   their winding numbers W;
5. the valley polarization `n_K - n_K'` of that spin.

The winding is checked three independent ways, all reported in
`postprocess_summary.json`:

* **Ring winding:** the sum of wrapped phase steps counter-clockwise around
  annuli `|k| ~ r`. A ring is rejected if it dips below the floor or if any
  step exceeds 108 deg, which means the mesh does not resolve the phase.
* **C3 charge:** `Delta_ab(Rk) = lambda Delta_ab(k)`, with `R` a +120 deg
  rotation of the saved mesh. `|lambda| = 1` for a C3-symmetric state, and
  `arg lambda = 2 pi m / 3` requires `W = m (mod 3)`. `|lambda| < 1` flags
  broken C3.
* **Plaquette vortices:** the integer circulation of each saved-mesh triangle
  whose three corners are above the floor, drawn as +/- markers.

## Optional config keys (defaults in parentheses)

```text
band_plot.line_angles_deg            ([0, 90])
band_plot.zoom_window_mev            ([-20, 20])
band_plot.sector_tolerance_mev       (1e-3)
band_plot.degeneracy_tolerance_mev   (1e-6)
fermi_surface.reference_filling_per_k (12)
fermi_surface.carrier_floor          (1e-3)
fermi_surface.partial_occupation_floor (0.01)
fermi_surface.contours               (true)
fermi_surface.half_extent_angstrom_inv (auto)
ivc.detection_floor                  (1e-4, on max_k ||Delta||_F)
ivc.relative_phase_floor             (0.05)
ivc.orbital_labels                   (["A_1","B_3","B_1","A_2","B_2","A_3"])
```

In-panel keys stay at fixed corners. If a key would cover data, the k-space
view (both Fermi-surface panels, or all IVC map panels together) is first
shifted down and then widened, with markers rescaled, until it does not; the
final view is recorded as `plot_half_extent_angstrom_inv` and
`plot_centre_ky_angstrom_inv` in the summary.

Every figure has a machine-readable sidecar in `data/`. The six-file run
artifact is specified in `schema/artifact-schema.md` relative to the case
directory. Revision `r3g-ft-v2` uses 2 K and free-energy ranking; retain the
benchmark revision and thermodynamic metadata with every run.
