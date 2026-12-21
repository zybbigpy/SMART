"""Full-internal-space self-consistent projected Hartree-Fock solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .conventions import (
    InteractionKernels,
    contract_kernel,
    hermiticity_error,
    validate_eigh_eigenvectors,
    validate_problem_shapes,
)
from .convergence import ConvergenceMetrics, ConvergencePolicy
from .initial_projectors import density_from_eigensystem
from .mixing import LinearMixing, MixingPolicy, QuadraticOptimalMixing
from .observables import commutator_norm, density_diagnostics, energy_components, spectral_gap
from .occupations import FermiDirac, OccupationResult, ZeroTemperature
from .thermodynamics import NonphysicalDensityError, entropy_over_kb


Array = np.ndarray


@dataclass(frozen=True)
class HFProblem:
    h0: Array
    kernels: InteractionKernels
    occupation_policy: Any
    rho_reference: Array | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    thermal_energy: float | None = None  # k_B T, in h0 units; needed for custom policies.

    def __post_init__(self) -> None:
        h0 = np.asarray(self.h0)
        validate_problem_shapes(h0, self.kernels)
        if hermiticity_error(h0) > 1e-10:
            raise ValueError("h0 must be Hermitian")
        if self.rho_reference is not None:
            validate_problem_shapes(h0, self.kernels, np.asarray(self.rho_reference))
        policy = self.occupation_policy
        if isinstance(policy, FermiDirac):
            if not np.isfinite(policy.boltzmann) or policy.boltzmann <= 0 or not np.isfinite(policy.temperature) or policy.temperature < 0:
                raise ValueError("FermiDirac requires finite temperature >= 0 and boltzmann > 0")
            inferred = float(policy.boltzmann * policy.temperature)
        elif isinstance(policy, ZeroTemperature):
            inferred = 0.0
        else:
            if self.thermal_energy is None:
                raise ValueError("Custom occupation policies must declare thermal_energy=k_B*T in h0 units")
            inferred = float(self.thermal_energy)
        kt = inferred if self.thermal_energy is None else float(self.thermal_energy)
        if not np.isfinite(kt) or kt < 0 or not np.isclose(kt, inferred, rtol=1e-12, atol=0):
            raise ValueError("thermal_energy must be finite, nonnegative, and match the occupation policy")
        object.__setattr__(self, "thermal_energy", kt)


@dataclass
class HFIteration:
    iteration: int
    energy_total: float
    energy_one_body: float
    energy_hartree: float
    energy_fock: float
    energy_change: float
    density_residual: float
    commutator_norm: float
    alpha: float
    chemical_potential: float
    entropy_over_kb: float | None = None
    entropy_term: float | None = None
    free_energy: float | None = None
    internal_energy_change: float = float("inf")


@dataclass
class HFResult:
    rho: Array
    eigenvalues: Array
    eigenvectors: Array
    occupations: Array
    chemical_potential: float
    converged: bool
    history: list[HFIteration]
    diagnostics: dict[str, float]
    metadata: dict[str, Any]
    thermodynamics: dict[str, float | None] = field(default_factory=dict)


class ProjectedHFSolver:
    def __init__(
        self,
        problem: HFProblem,
        *,
        mixing: MixingPolicy | None = None,
        convergence: ConvergencePolicy | None = None,
    ) -> None:
        self.problem = problem
        self.mixing = LinearMixing(0.5) if mixing is None else mixing
        self.convergence = ConvergencePolicy() if convergence is None else convergence
        if problem.thermal_energy > 0 and isinstance(self.mixing, QuadraticOptimalMixing):
            raise ValueError("F is not quadratic in rho; use EnergyGridMixing or convex linear mixing at finite temperature")

    @property
    def nk(self) -> int:
        return int(self.problem.h0.shape[0])

    def interaction_density(self, rho: Array) -> Array:
        if self.problem.rho_reference is None:
            return np.asarray(rho)
        return np.asarray(rho) - np.asarray(self.problem.rho_reference)

    def mean_field(self, rho: Array) -> tuple[Array, Array, Array]:
        delta = self.interaction_density(rho)
        kh = self.problem.kernels.kh
        kf = self.problem.kernels.kf
        sigma_h = contract_kernel(kh, delta) / self.nk
        sigma_f = contract_kernel(kf, delta) / self.nk
        return sigma_h - sigma_f, sigma_h, sigma_f

    def energy_components(self, rho: Array) -> dict[str, float]:
        """Internal energy E only; its derivative is h_eff, even at finite T."""
        _, sigma_h, sigma_f = self.mean_field(rho)
        return energy_components(
            self.problem.h0,
            rho,
            sigma_h,
            sigma_f,
            interaction_density=self.interaction_density(rho),
        )

    def thermodynamic_components(
        self, rho: Array, energies: dict[str, float] | None = None, *, include_entropy: bool = False,
    ) -> dict[str, float | None]:
        """E, S/k_B, TS and F of the same rho, all per momentum cell."""
        kt = self.problem.thermal_energy
        entropy = None
        if kt > 0 or include_entropy:
            try:
                entropy = entropy_over_kb(rho)
            except NonphysicalDensityError:
                if kt > 0:
                    raise
                # Zero-T extrapolated iterates need not be physical; F=E still.
        energy = self.energy_components(rho)["total"] if energies is None else energies["total"]
        ts = kt * entropy if kt > 0 else 0.0
        return {"internal_energy": energy, "entropy_over_kb": entropy,
                "entropy_term": ts, "free_energy": energy - ts}

    def scf_objective(self, rho: Array) -> float:
        """Use F for thermal energy-based mixing; reject unphysical candidates."""
        try:
            return self.thermodynamic_components(rho)["free_energy"]
        except NonphysicalDensityError:
            return float("inf")

    def thermodynamic_metadata(self) -> dict[str, Any]:
        return {"thermal_energy": self.problem.thermal_energy,
                "thermodynamic_normalization": "per momentum cell (1/Nk)",
                "ranking_quantity": "free_energy" if self.problem.thermal_energy > 0 else "internal_energy",
                "energy_change_quantity": "free_energy" if self.problem.thermal_energy > 0 else "internal_energy",
                "entropy_density_source": "eigenvalues of returned/iterated actual rho",
                "energy_total_quantity": "internal_energy"}

    def diagonalize(self, rho: Array) -> tuple[Array, Array, OccupationResult, Array, Array]:
        sigma, _, _ = self.mean_field(rho)
        # Keep eigensystems compatible with the strict 1e-10 normalization
        # check even when h0 and the contracted field are single precision.
        h_eff = np.asarray(self.problem.h0, dtype=np.complex128) + np.asarray(sigma, dtype=np.complex128)
        h_eff = 0.5 * (h_eff + np.swapaxes(h_eff.conj(), -1, -2))
        eigenvalues, eigenvectors = np.linalg.eigh(h_eff)
        validate_eigh_eigenvectors(eigenvectors, label="np.linalg.eigh(h_eff)")
        occupation = self.problem.occupation_policy(eigenvalues)
        raw = density_from_eigensystem(eigenvectors, occupation.occupations)
        return eigenvalues, eigenvectors, occupation, raw, h_eff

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
            entropy_over_kb(rho)  # Fail early on an unphysical seed.

        for iteration in range(self.convergence.maximum_iterations):
            eigenvalues, eigenvectors, occupation, raw, h_eff = self.diagonalize(rho)
            residual = float(np.linalg.norm(raw - rho) / self.nk)
            rho_new, alpha = self.mixing.mix(
                rho,
                raw,
                energy=self.scf_objective,
            )
            energies = self.energy_components(rho_new)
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
        eigenvalues, eigenvectors, occupation, raw, h_eff = self.diagonalize(rho)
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
