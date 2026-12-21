"""Single-contraction-per-iteration variant of the projected Hartree-Fock solver.

``ProjectedHFSolver.solve`` (solver.py) contracts the interaction kernels
twice per SCF iteration: ``diagonalize(rho)`` calls ``mean_field(rho)`` to
build the effective Hamiltonian, and ``energy_components(rho_new)`` calls
``mean_field(rho_new)`` to price the mixed density.  Under linear mixing the
first call is redundant -- the density entering iteration i+1 is exactly the
``rho_new`` whose mean field was already contracted at the end of iteration i.

``SingleContractionSolver`` restructures the loop to carry
``(sigma, sigma_h, sigma_f)`` forward: each iteration calls ``mean_field``
exactly once, on the freshly mixed density, and the final reporting
diagonalization reuses the carried field as well.  N iterations therefore cost
N + 1 mean-field contractions instead of the stock 2N + 1.  Every quantity
(h_eff, eigensystem, occupations, residual, energies, history records,
diagnostics, metadata) is evaluated on the same arrays as in the stock
solver, so the reported numbers are unchanged.

The one-call guarantee holds for mixing policies that ignore the ``energy``
callback (``LinearMixing``, ``NoMixing``).  Energy-seeking policies
(``EnergyGridMixing``, ``QuadraticOptimalMixing``, ``DIISMixing`` with its
energy guard) still trigger additional contractions inside ``mix``, exactly
as they do with the stock solver.

Nothing else changes: kernels stay wherever the problem put them, the stock
``contract_kernel`` path is untouched, and no results are memoized.  This file
is a side-by-side companion to solver.py, never a rename target: it imports
the shared dataclasses from ``projected_hf.solver``, so copying it over
solver.py would self-import a partially initialized module and break the
package.  With ``scripts/`` on ``sys.path`` it imports normally::

    from projected_hf.solver_fast import SingleContractionSolver

    solver = SingleContractionSolver(problem, mixing=LinearMixing(0.4))
"""

from __future__ import annotations

import numpy as np

from projected_hf.convergence import ConvergenceMetrics
from projected_hf.conventions import (
    hermiticity_error,
    validate_eigh_eigenvectors,
    validate_problem_shapes,
)
from projected_hf.initial_projectors import density_from_eigensystem
from projected_hf.observables import (
    commutator_norm,
    density_diagnostics,
    energy_components,
    spectral_gap,
)
from projected_hf.occupations import OccupationResult, ZeroTemperature
from projected_hf.solver import HFIteration, HFResult, ProjectedHFSolver
from projected_hf.thermodynamics import entropy_over_kb


Array = np.ndarray


class SingleContractionSolver(ProjectedHFSolver):
    """ProjectedHFSolver whose ``solve`` contracts the kernels once per iteration.

    Identical equations, kernels, mixing, and reported values; only the SCF
    loop is restructured so the mean field of the freshly mixed density is
    carried into the next iteration's diagonalization instead of being
    recomputed there.

    Subclass extension points are ``mean_field``, ``interaction_density``, and
    ``diagonalize_from_field`` -- the restructured ``solve`` dispatches through
    those.  Unlike the stock solver it does not route the loop through
    ``diagonalize`` (that would re-contract the carried field) or the
    ``energy_components`` method (the recorded energies are assembled from the
    carried sigma_h/sigma_f), so overrides of those two only affect the
    ``energy`` callback handed to the mixing policy.
    """

    def diagonalize_from_field(
        self, sigma: Array
    ) -> tuple[Array, Array, OccupationResult, Array, Array]:
        """The eigensystem step of ``diagonalize`` for an already-contracted field."""

        # Match the stock solver's double-precision eigensystem, while the
        # carried self-energy and interaction kernels retain their precision.
        h_eff = np.asarray(self.problem.h0, dtype=np.complex128) + np.asarray(sigma, dtype=np.complex128)
        h_eff = 0.5 * (h_eff + np.swapaxes(h_eff.conj(), -1, -2))
        eigenvalues, eigenvectors = np.linalg.eigh(h_eff)
        validate_eigh_eigenvectors(eigenvectors, label="np.linalg.eigh(h_eff)")
        occupation = self.problem.occupation_policy(eigenvalues)
        raw = density_from_eigensystem(eigenvectors, occupation.occupations)
        return eigenvalues, eigenvectors, occupation, raw, h_eff

    def diagonalize(self, rho: Array) -> tuple[Array, Array, OccupationResult, Array, Array]:
        sigma, _, _ = self.mean_field(rho)
        return self.diagonalize_from_field(sigma)

    def solve(self, rho_initial: Array, *, verbose: bool = False) -> HFResult:
        rho = np.asarray(rho_initial, dtype=complex).copy()
        validate_problem_shapes(self.problem.h0, self.problem.kernels, rho)
        self.mixing.reset()
        history: list[HFIteration] = []
        previous_energy: float | None = None
        previous_internal: float | None = None
        energies = None
        converged = False
        if self.problem.thermal_energy > 0:
            entropy_over_kb(rho)

        # Contract the seed density once; every pass below contracts only the
        # freshly mixed density and carries its field into the next pass.
        sigma, sigma_h, sigma_f = self.mean_field(rho)

        for iteration in range(self.convergence.maximum_iterations):
            eigenvalues, eigenvectors, occupation, raw, h_eff = self.diagonalize_from_field(sigma)
            residual = float(np.linalg.norm(raw - rho) / self.nk)
            rho_new, alpha = self.mixing.mix(
                rho,
                raw,
                energy=self.scf_objective,
            )
            # The single mean_field call of this iteration: rho_new's field
            # prices the mixed density now and, since rho_new becomes the next
            # iterate, diagonalizes it on the next pass.
            sigma, sigma_h, sigma_f = self.mean_field(rho_new)
            energies = energy_components(
                self.problem.h0,
                rho_new,
                sigma_h,
                sigma_f,
                interaction_density=self.interaction_density(rho_new),
            )
            thermo = self.thermodynamic_components(rho_new, energies)
            delta_energy = float("inf") if previous_energy is None else abs(thermo["free_energy"] - previous_energy)
            # SCF residual [h_eff[rho], rho] on the input density that built h_eff.
            # (h_eff commutes with its own unmixed output `raw` by construction.)
            comm = commutator_norm(h_eff, rho)
            metrics = ConvergenceMetrics(iteration, residual, delta_energy, comm)
            record = HFIteration(
                iteration=iteration,
                energy_total=energies["total"],
                energy_one_body=energies["one_body"],
                energy_hartree=energies["hartree"],
                energy_fock=energies["fock"],
                energy_change=delta_energy,
                density_residual=residual,
                commutator_norm=comm,
                alpha=alpha,
                chemical_potential=occupation.chemical_potential,
                entropy_over_kb=thermo["entropy_over_kb"],
                entropy_term=thermo["entropy_term"],
                free_energy=thermo["free_energy"],
                internal_energy_change=float("inf") if previous_internal is None else abs(energies["total"] - previous_internal),
            )
            history.append(record)
            if verbose:
                print(
                    f"{iteration:4d} E={record.energy_total:+.12e} "
                    f"F={record.free_energy:+.12e} dF={record.energy_change:.3e} R={residual:.3e} "
                    f"C={comm:.3e} alpha={alpha:.3f}"
                )
            rho = rho_new
            previous_energy = thermo["free_energy"]
            previous_internal = energies["total"]
            if self.convergence.converged(metrics):
                converged = True
                break

        # Report an eigensystem consistent with the final mixed density's field.
        # sigma already holds mean_field(rho) -- carried from the last pass, or
        # from the seed contraction when the loop did not run -- so the final
        # diagonalization needs no new contraction either.
        eigenvalues, eigenvectors, occupation, raw, h_eff = self.diagonalize_from_field(sigma)
        diagnostics = density_diagnostics(rho)
        diagnostics.update(
            {
                "final_density_residual": float(np.linalg.norm(raw - rho) / self.nk),
                "final_commutator_norm": commutator_norm(h_eff, rho),
                "hamiltonian_hermiticity_error": hermiticity_error(h_eff),
            }
        )
        n_particles = getattr(self.problem.occupation_policy, "n_particles", None)
        if isinstance(self.problem.occupation_policy, ZeroTemperature) and n_particles is not None:
            diagnostics["spectral_gap"] = spectral_gap(eigenvalues, int(n_particles))
        metadata = {
            **self.problem.metadata,
            "rho_convention": "rho[k,a,b]=<c^dagger[k,b] c[k,a]>",
            "energy_units": "per momentum cell",
            "full_internal_density_matrix": True,
            **self.thermodynamic_metadata(),
        }
        if energies is None:
            energies = energy_components(self.problem.h0, rho, sigma_h, sigma_f,
                                        interaction_density=self.interaction_density(rho))
        return HFResult(
            rho=rho,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            occupations=occupation.occupations,
            chemical_potential=occupation.chemical_potential,
            converged=converged,
            history=history,
            diagnostics=diagnostics,
            metadata=metadata,
            thermodynamics=self.thermodynamic_components(rho, energies, include_entropy=True),
        )
