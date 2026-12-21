# SCF and competing orders

## Occupation and final density

Fill across all k points at the specified total electron number per supercell; do not impose the same integer occupied-band count at each k in a metal. At zero temperature, share fractional occupation across a genuinely degenerate Fermi-level group if needed to preserve the declared ensemble. Fractional eigenvalues between 0 and 1 are admissible; idempotency is not a universal acceptance condition. Finite-temperature filling requires a solved chemical potential and a saved temperature convention.

Separate field mixing, density mixing, and physical output. Mixed fields can accelerate the map, but the reported density must be reconstructed from an actual Hermitian Hamiltonian with the occupation policy. Store its generating Hamiltonian, recomputed interaction fields, direct energy, and consistency residual.

For a collinear constraint, the one-body Hamiltonian and saved density must have
no transverse spin blocks. A nonmagnetic constraint also requires equal up/down
blocks. Verify the saved input/output fields obey the same restriction; a label
in metadata or a projected residual alone does not establish compliance.

## Convergence policy

Specify the norm and normalization of the **unmixed** fixed-point residual. Also track energy changes, charge/moment/bond changes, and the commutator if useful. A tiny damped update can conceal a large fixed-point residual. Near degeneracies, first-order boundaries, Goldstone directions, and soft modes, residuals and the precision of observables can have different scales.

In the bundled core the residual is the maximum absolute change in active local
charges, all three spin components, and real/imaginary V bond components under
one unmixed SCF map. Active local sites have nonzero U or touch a nonzero V
bond. It is a field residual, not a Frobenius norm of the full k-space density.
The final `result.residual` applies that map to the physical output fields;
the last history entry measures the map from the last input fields. These
two residuals need not be identical. For a constrained run, the map is projected
into the declared sector and the validator separately checks physical-state
compliance with that constraint.

`SCFSettings.target_residual` controls stopping. Optional `energy_tolerance`
also requires the last free-energy change to pass. `ValidationPolicy` normally
uses the solver's target, or an explicitly justified `scf_tolerance`; the
bundled validator does not automatically infer acceptance from observable
stability or relax a tolerance when iterations are exhausted.

Use a strict residual criterion for cases where it is appropriate. If it stalls, assess the saved evidence against the declared scientific precision: tighter calculations or different mixing, stability of energies and observables over a window, mesh/cell sensitivity, and the energy separation of competing candidates. Any alternative acceptance policy must be stated and justified. Otherwise label the result NEEDS_REVIEW or WITHHELD. A smaller mixing parameter alone is not evidence of self-consistency. A converged HF iteration need not lower energy at every step, and convergence alone does not prove a local or global minimum.

Linear mixing is a transparent baseline. Adaptive damping or an explicitly configured acceleration scheme may be appropriate; preserve the same equations and verify the result after changing the numerical method. Recovery does not authorize adding temperature, changing filling, forcing spin collinearity, suppressing V exchange, or changing a physical parameter to obtain a pass.

## Seed and cell coverage

Use named physically plausible starts together with random starts appropriate to the task. Include random vector spins when noncollinear order is allowed. Repeat near close energy competitions; scan continuation in both directions can expose metastability. Record deterministic random seeds.

Treat translation, spin, and charge patterns as variational variables inside the declared magnetic cell. Increasing integration mesh cannot discover a longer-period texture. For a phase diagram, check enlarged cells at representative phases, disputed regions, and boundaries. Missing or failed required starts and lower-energy unresolved candidates prevent a complete phase ranking. Preserve their evidence instead of excluding them from the report.

## Classification

Classify final states using charge and spin fields, complex bond fields if V is present, Fourier structure factors, moment Gram matrices, total/staggered magnetization, and gaps. A state initialized as a vortex may converge to an altermagnet or a noncoplanar state. Thresholds separating phases and distinguishing a metal from a finite-mesh small gap must be stated.

For coplanarity use the rank/singular values of the spin-vector matrix relative to moment scale. For uniform reduction check charges and bond fields as well as spins. Degeneracy under a global spin rotation does not establish a lattice symmetry.

An altermagnetic label needs compensated collinear magnetic order, appropriate spin splitting, and a verified spatial operation exchanging opposite-spin sublattices that preserves the model. Equality of globally sorted spin spectra is insufficient. Test the momentum covariance with the actual sublattice/gauge transformation. Zero net moment alone describes many other antiferromagnets.

Finite perturbations that relax to a lower energy demonstrate an unstable or suboptimal candidate, but a finite kick alone is not a local Hessian test. Passing a set of kicks is evidence limited to those probes, not proof of global minimality. Report the lowest state found within the tested variational sector.
