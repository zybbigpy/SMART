"""Global fixed-particle-number occupation policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray
BOLTZMANN_EV_PER_K = 0.0259 / 300.0


@dataclass(frozen=True)
class OccupationResult:
    occupations: Array
    chemical_potential: float


@dataclass(frozen=True)
class ZeroTemperature:
    """Global Aufbau filling of ``n_particles`` lowest states.

    With ``degeneracy_tolerance=None`` (default) ties at the Fermi level are
    broken by stable ``argsort`` order, giving an integer (idempotent) filling.
    With a float tolerance, a shell that straddles the Fermi level (states within
    the tolerance of the last occupied level) is filled fractionally and equally,
    preserving the particle number exactly; the density is then not idempotent.
    """

    n_particles: int
    degeneracy_tolerance: float | None = None

    def __call__(self, eigenvalues: Array) -> OccupationResult:
        if self.degeneracy_tolerance is not None and (
            not np.isfinite(self.degeneracy_tolerance) or self.degeneracy_tolerance < 0
        ):
            raise ValueError("degeneracy_tolerance must be finite and nonnegative, or None")
        eigenvalues = np.asarray(eigenvalues, dtype=float)
        flat = eigenvalues.ravel()
        nstates = flat.size
        n = int(self.n_particles)
        if not 0 <= n <= nstates:
            raise ValueError(f"n_particles={n} outside [0,{nstates}]")
        order = np.argsort(flat, kind="stable")
        occ = np.zeros(nstates, dtype=float)
        occ[order[:n]] = 1.0
        if n == 0:
            mu = float(flat[order[0]] - 1.0)
        elif n == nstates:
            mu = float(flat[order[-1]] + 1.0)
        else:
            lower = float(flat[order[n - 1]])
            upper = float(flat[order[n]])
            mu = 0.5 * (lower + upper)
            tol = self.degeneracy_tolerance
            if tol is not None and upper - lower <= tol:
                shell = np.abs(flat - lower) <= tol
                below = flat < lower - tol
                n_below = int(np.count_nonzero(below))
                occ = np.where(below, 1.0, 0.0)
                occ[shell] = (n - n_below) / float(np.count_nonzero(shell))
                mu = lower
        return OccupationResult(occ.reshape(eigenvalues.shape), mu)


@dataclass(frozen=True)
class FermiDirac:
    n_particles: float
    temperature: float
    boltzmann: float = 1.0
    tolerance: float = 1e-12
    max_iterations: int = 200
    exponent_cutoff: float = 100.0

    @classmethod
    def kelvin(
        cls,
        n_particles: float,
        temperature_kelvin: float = 2.0e-3,
        *,
        tolerance: float = 1e-12,
        max_iterations: int = 200,
        exponent_cutoff: float = 100.0,
    ) -> "FermiDirac":
        """Finite-temperature occupation with energies measured in eV.

        This follows the legacy R5G convention ``k_B T = 0.0259 eV * T/300 K``.
        """

        return cls(
            n_particles,
            temperature_kelvin,
            boltzmann=BOLTZMANN_EV_PER_K,
            tolerance=tolerance,
            max_iterations=max_iterations,
            exponent_cutoff=exponent_cutoff,
        )

    def __call__(self, eigenvalues: Array) -> OccupationResult:
        eigenvalues = np.asarray(eigenvalues, dtype=float)
        nstates = eigenvalues.size
        target = float(self.n_particles)
        if not 0.0 <= target <= nstates:
            raise ValueError(f"n_particles={target} outside [0,{nstates}]")
        if nstates == 0:
            raise ValueError("eigenvalues must contain at least one state")
        kt = float(self.boltzmann * self.temperature)
        if kt <= 0:
            if not target.is_integer():
                raise ValueError("Zero temperature requires an integer particle number")
            return ZeroTemperature(int(target))(eigenvalues)

        span = max(1.0, 50.0 * kt, float(np.ptp(eigenvalues)) + 10.0 * kt)
        if target == 0.0:
            return OccupationResult(np.zeros_like(eigenvalues), float(np.min(eigenvalues) - span))
        if target == float(nstates):
            return OccupationResult(np.ones_like(eigenvalues), float(np.max(eigenvalues) + span))

        def occupation(mu: float) -> Array:
            x = (eigenvalues - mu) / kt
            clipped = np.clip(x, -self.exponent_cutoff, self.exponent_cutoff)
            f = 1.0 / (np.exp(clipped) + 1.0)
            f = np.where(x > self.exponent_cutoff, 0.0, f)
            f = np.where(x < -self.exponent_cutoff, 1.0, f)
            return f

        lo = float(np.min(eigenvalues) - span)
        hi = float(np.max(eigenvalues) + span)
        for _ in range(self.max_iterations):
            mu = 0.5 * (lo + hi)
            count = float(np.sum(occupation(mu)))
            if abs(count - target) <= self.tolerance:
                break
            if count < target:
                lo = mu
            else:
                hi = mu
        mu = 0.5 * (lo + hi)
        return OccupationResult(occupation(mu), float(mu))
