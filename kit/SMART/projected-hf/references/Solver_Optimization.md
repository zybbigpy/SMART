# Solver Optimization

`scripts/projected_hf/solver_fast.py` provides `SingleContractionSolver`, the
skill's default solver: a drop-in subclass of `ProjectedHFSolver` whose
`solve` performs one mean-field contraction per SCF iteration instead of the
stock two (`N + 1` contractions for `N` iterations instead of `2N + 1`), with
identical reported results.

Both solvers promote h0 and the contracted self-energy to `complex128` when
forming the effective Hamiltonian for diagonalization. This gives float64
eigenvalues and complex128 eigenvectors even for float32/complex64 inputs,
so the existing `1e-10` eigenvector-normalization check remains appropriate.
Stored h0, kernels, and the JAX contraction backend are unchanged; this does
not recover precision already lost in a single-precision interaction.

## Mixing scope

The restructured loop is correct for every mixing policy: whatever `mix`
returns becomes the next iterate, and the solver carries that density's
contracted field forward instead of recomputing it. The one-contraction
saving applies fully only to policies that ignore the `energy` callback
(`LinearMixing`, `NoMixing`). Energy-seeking policies (`EnergyGridMixing`,
`QuadraticOptimalMixing`, `DIISMixing` with its energy guard) contract extra
mean fields inside `mix`, so part of the saving is lost. Reported results are
identical to the stock solver in every case.

`AndersonMixing` is the damped sibling of `DIISMixing`: it combines the damped
outputs `old_i + beta * e_i` rather than the inputs alone, ignores the `energy`
callback, and so keeps the full one-contraction saving. On gapped problems it
reaches a given density residual in about half the iterations of undamped
linear mixing, which matters when the problem fixes the iteration budget. Use
`AndersonMixing()` (history 6, `beta=1.0`) as the first choice when
`LinearMixing` does not converge within the budget. It extrapolates only after
the residual has fallen three times in a row, because a start near a symmetric
saddle point first has to move away from it. Its iterate is Hermitian with the
correct trace but not idempotent, so at positive temperature, where the entropy
is evaluated on the mixed density, use a convex policy instead.
Acceleration finds a stationary point of the HF map, which need not be the lowest state reachable from the seed. Keep every declared start and rank the converged states by energy.

At positive temperature the objective passed to mixing is Helmholtz F,
while the recorded `energy_total` remains internal E. Entropy is evaluated
on the mixed density itself. `QuadraticOptimalMixing` is restricted to zero
temperature because F is not quadratic; use `EnergyGridMixing` for a thermal
line search. Both solver paths share these thermodynamic rules and histories.

## Loading the module

With `scripts/` on `sys.path` (the standard setup for every driver), the
module imports normally:

```python
from projected_hf.solver_fast import SingleContractionSolver
```

The file is a side-by-side companion to `solver.py`, never a rename target.
It imports the shared dataclasses from `projected_hf.solver`, so copying it
over `solver.py` self-imports a partially initialized module and makes the
whole `projected_hf` package unimportable.

## Usage

`SingleContractionSolver` is a constructor-level drop-in for
`ProjectedHFSolver`:

```python
from projected_hf import AndersonMixing, LinearMixing, ZeroTemperature
from projected_hf.convergence import ConvergencePolicy
from projected_hf.solver_fast import SingleContractionSolver

problem = adapter.as_hf_problem(ZeroTemperature(nk * nk))
solver = SingleContractionSolver(
    problem,
    mixing=LinearMixing(0.4),  # or AndersonMixing() when this does not converge within the budget
    convergence=ConvergencePolicy(density_tolerance=5e-6, energy_tolerance=5e-8),
)
result = solver.solve(rho0)
```

`solve_with_final_physical_energy` (a driver in the original `LJmodel/hf.py`
project) is not bundled with this skill. To report a final physical energy,
rebuild the density from `result.eigenvectors` and `result.occupations` with
`projected_hf.initial_projectors.density_from_eigensystem`, then recompute
`solver.energy_components(rho_final)`.
At positive temperature use `solver.thermodynamic_components(rho_final)` and
rank its `free_energy`. Reconstructing rho requires recomputing its entropy;
do not reuse the entropy of the previous mixed density.
