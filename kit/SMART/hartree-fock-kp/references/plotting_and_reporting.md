# Plotting and Reporting

Use this reference when producing phase diagrams, band plots, scan summaries, or final reports from HF calculations.

## Raw Data vs Display Data

Always save raw numerical arrays. If plots use interpolation, smoothing, clipping, or style-specific transformations, save or describe them as display data.

Recommended names:

```text
raw_gap
gap_interpolated
gap_display
order_parameter_raw
phase_boundary_raw
```

Do not use smoothed display arrays to define phase boundaries unless the task explicitly requests it. Phase boundaries should usually come from raw order parameters, symmetry indicators, or energy comparisons.

## Phase Diagrams

For each phase diagram, state:

- axis variables, ranges, and grid sizes
- color quantity and units
- colorbar limits and clipping
- whether the color map is raw, interpolated, or smoothed
- boundary criteria and thresholds
- whether each boundary is a true phase transition or a crossover/diagnostic line

For gap color maps, keep raw grid minima available. In regimes where `min_k` jumps between neighboring k points, optionally use an interpolated gap or light smoothing for display, but document it.

## Representative Bands

For band panels, report:

- model point labels, parameter values, and temperatures
- whether the solution is unconstrained, symmetry-enforced, or forced normal
- chemical potential convention, e.g. bands plotted relative to `mu`
- whether dashed or dotted curves are diagonal bands, normal-state bands, or reference bands
- whether the plotted bands come from the same self-consistent solution as the phase diagram or a separately recomputed representative point

If normal-state comparison bands are plotted, explicitly state whether coherence/order parameters were forced to zero.

## Plot Style

Match task-provided figure styles when requested, including:

- panel layout and labels
- axis limits and ticks
- colorbar range
- line colors and linestyles
- marker positions and labels for representative points

Avoid changing physical conclusions to improve visual smoothness. Visual smoothing must be labeled as such in the report or figure metadata.

## Output Files

Write reproducible outputs:

```text
scan.npz or scan3.npz      raw scan arrays and grids
representative_points.json scalar observables and convergence data
validation.json           Hermiticity, filling, normalization, and mesh checks
phase_diagram.png         phase diagram
representative_bands.png  band panels
final_report.md           concise method, conventions, results, and caveats
```

For each run, include enough metadata to reproduce it: model parameters, kmesh convention, density reference convention, filling rule, interaction parameters, convergence settings, and plotting transformations.
If energies are used to rank seeds or label phases, include the energy functional and normalization. Do not report a bare `energy` scalar without stating whether it is an energy density, energy per particle, free-energy density, or grand-potential density.

## Reports

A final report should include:

- basis and density-matrix convention
- kmesh convention and integration measure
- actual/reference/relative density usage
- energy functional, units, normalization, and double-counting convention
- interaction and Hartree conventions
- scan ranges and mesh sizes
- convergence rate and largest residual
- phase-boundary criteria
- representative-point observables
- validation summary
- notes on raw data vs display data
