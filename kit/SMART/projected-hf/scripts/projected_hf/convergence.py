"""Convergence diagnostics and policies."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvergenceMetrics:
    iteration: int
    density_residual: float
    energy_change: float
    commutator_norm: float


@dataclass(frozen=True)
class ConvergencePolicy:
    """Convergence thresholds for the SCF loop.

    energy_tolerance applies to successive F=E-TS changes at positive
    temperature and to E changes at zero temperature, both per momentum cell.

    The defaults are set relative to the bundled complex64 JAX backend
    (``projected_hf.conventions.contract_kernel``), not to double-precision
    machine epsilon. Measured on non-trivial random test problems, that
    backend's per-iteration self-energy contraction has a density-residual
    noise floor around 1e-8 to 1e-9 (worst case observed ~6e-9) -- tighter
    defaults (this policy previously shipped with 1e-8/1e-10) cause the SCF
    loop to oscillate at that floor forever and report ``converged=False`` on
    problems that have genuinely stopped changing physically. These defaults
    carry roughly two orders of magnitude of margin above that floor. If you
    switch the interaction path to full double precision, tighter defaults
    are reasonable again; on the shipped complex64 backend, do not set
    ``density_tolerance`` below the low 1e-7 range without first confirming
    your specific problem's residual floor the way
    ``references/validation.md`` describes.
    """

    density_tolerance: float = 1e-6
    energy_tolerance: float | None = 1e-8
    commutator_tolerance: float | None = None
    minimum_iterations: int = 2
    maximum_iterations: int = 200

    def converged(self, metrics: ConvergenceMetrics) -> bool:
        if metrics.iteration + 1 < self.minimum_iterations:
            return False
        checks = [metrics.density_residual <= self.density_tolerance]
        if self.energy_tolerance is not None:
            checks.append(metrics.energy_change <= self.energy_tolerance)
        if self.commutator_tolerance is not None:
            checks.append(metrics.commutator_norm <= self.commutator_tolerance)
        return all(checks)
