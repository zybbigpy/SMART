"""Density-matrix mixing policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


Array = np.ndarray
EnergyFunction = Callable[[Array], float]


class MixingPolicy:
    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        raise NotImplementedError

    def reset(self) -> None:
        """Clear any accumulated history.

        Stateless policies (linear, energy-grid, quadratic) have nothing to
        clear. Stateful policies such as ``DIISMixing`` override this so a
        solver can start each ``solve()`` call with a fresh history instead of
        carrying stale vectors over from a previous run on the same instance.
        """


@dataclass(frozen=True)
class NoMixing(MixingPolicy):
    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        return np.asarray(raw).copy(), 1.0


@dataclass(frozen=True)
class LinearMixing(MixingPolicy):
    alpha: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must lie in (0,1]")

    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        return old + self.alpha * (raw - old), float(self.alpha)


@dataclass(frozen=True)
class EnergyGridMixing(MixingPolicy):
    points: int = 11
    minimum_alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.points < 2:
            raise ValueError("points must be at least 2")
        if not 0.0 <= self.minimum_alpha <= 1.0:
            raise ValueError("minimum_alpha must lie in [0,1]")

    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        if energy is None:
            raise ValueError("EnergyGridMixing requires an energy function")
        alphas = np.linspace(self.minimum_alpha, 1.0, self.points)
        candidates = [old + alpha * (raw - old) for alpha in alphas]
        values = [energy(candidate) for candidate in candidates]
        index = int(np.argmin(values))
        return candidates[index], float(alphas[index])


@dataclass(frozen=True)
class QuadraticOptimalMixing(MixingPolicy):
    """Minimize a quadratic HF energy along the raw-density direction.

    Hartree-Fock energy is quadratic in the density.  Three energy evaluations
    therefore determine the exact line minimum, avoiding a large trial grid in
    JAX-accelerated explicit-kernel calculations.
    """

    minimum_alpha: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_alpha <= 1.0:
            raise ValueError("minimum_alpha must lie in [0,1]")

    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        if energy is None:
            raise ValueError("QuadraticOptimalMixing requires an energy function")
        direction = raw - old
        midpoint = old + 0.5 * direction
        e0 = float(energy(old))
        em = float(energy(midpoint))
        e1 = float(energy(raw))
        quadratic = 2.0 * (e1 + e0 - 2.0 * em)
        linear = e1 - e0 - quadratic
        if quadratic > 0.0:
            alpha = float(np.clip(-linear / (2.0 * quadratic), self.minimum_alpha, 1.0))
        else:
            alpha = 1.0 if e1 <= e0 else self.minimum_alpha
        return old + alpha * direction, alpha


@dataclass
class DIISMixing(MixingPolicy):
    """Pulay input-density DIIS mixing on the density-matrix fixed-point residual.

    Treats the SCF step ``raw = g(old)`` as a fixed point iteration and
    extrapolates the input density as a linear combination of the last
    ``history`` input densities, choosing the combination that minimizes the
    norm of the corresponding combination of residuals ``e_i = raw_i - old_i``
    subject to ``sum(c_i) = 1``:

    ```text
    [B  -1] [c]   [0]
    [-1  0] [mu] = [-1]     B[i,j] = Re<e_i, e_j>
    ```

    ``rho_new = sum_i c_i * old_i``. This is the classic Pulay/DIIS
    *input-density* variant: it combines past ``old_i`` (not the ``raw_i``
    outputs, and not a damped ``old_i + beta * e_i`` blend). It is a standard,
    valid choice, but if you specifically need a damped-Anderson variant with
    an explicit mixing parameter ``beta``, this is not that -- extend it or
    add a sibling class rather than assuming this covers that case.

    Because the coefficients solve a real linear system, they are real, so a
    linear combination of Hermitian densities stays exactly Hermitian (the
    result is re-symmetrized anyway to remove roundoff). Trace/particle-number
    is preserved exactly since ``sum(c_i) = 1`` and every stored density has
    the same trace. Inputs are assumed to be density matrices with shape
    ``[Nk,Na,Na]``; this is not a generic 1D-vector Anderson accelerator.

    Falls back to plain linear mixing (``fallback_alpha``) in four cases:
    during the first ``warmup`` iterations (before enough history has built up
    for the local-linear extrapolation to be trustworthy -- with an implicit
    floor of 2, since DIIS needs at least two residual vectors to form a
    nontrivial combination), whenever the DIIS normal-equations matrix is
    singular or ill-conditioned (stored residuals becoming linearly
    dependent, common right at convergence), whenever the solved coefficients
    exceed ``coefficient_bound`` in magnitude, and -- if ``energy`` is
    supplied and ``energy_guard`` is enabled -- whenever the extrapolated
    density's energy is not finite or is worse than both ``old`` and ``raw``
    by more than ``energy_guard_slack``. The coefficient-magnitude guard
    matters because the density-to-density SCF map is generally quite
    nonlinear away from self-consistency; DIIS assumes local linearity, and
    without a magnitude check it can request a wildly extrapolated (and
    physically meaningless) combination that makes the energy oscillate
    instead of decrease. The energy guard catches the rarer case where the
    coefficients are modest in size yet still push a strongly nonlinear
    problem to a worse point than either input.

    The second element of the returned tuple is a linear-mixing-style
    ``alpha`` only when a fallback branch fires; a genuine DIIS step returns
    ``nan`` there rather than a DIIS coefficient, since those coefficients can
    be negative or exceed 1 and are not comparable to a mixing fraction --
    logging or plotting them as "alpha" is misleading. The most recent
    coefficient vector is still available for diagnostics via
    ``last_coefficients`` (``None`` on a fallback step).
    """

    history: int = 6
    warmup: int = 2
    fallback_alpha: float = 0.5
    regularization: float = 1e-10
    coefficient_bound: float = 10.0
    energy_guard: bool = True
    energy_guard_slack: float = 0.5

    def __post_init__(self) -> None:
        if self.history < 2:
            raise ValueError("history must be at least 2")
        if self.warmup < 1:
            raise ValueError("warmup must be at least 1")
        if not 0.0 < self.fallback_alpha <= 1.0:
            raise ValueError("fallback_alpha must lie in (0,1]")
        if self.coefficient_bound <= 1.0:
            raise ValueError("coefficient_bound must exceed 1 (the untied combination c_i=1)")
        if self.energy_guard_slack < 0.0:
            raise ValueError("energy_guard_slack must be non-negative")
        self._inputs: list[Array] = []
        self._errors: list[Array] = []
        self.last_coefficients: Array | None = None

    def reset(self) -> None:
        self._inputs = []
        self._errors = []
        self.last_coefficients = None

    def _fallback(self, old: Array, raw: Array) -> tuple[Array, float]:
        self.last_coefficients = None
        alpha = self.fallback_alpha
        return old + alpha * (raw - old), alpha

    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        old = np.asarray(old)
        raw = np.asarray(raw)
        self._inputs.append(old.copy())
        self._errors.append((raw - old).copy())
        if len(self._inputs) > self.history:
            self._inputs.pop(0)
            self._errors.pop(0)

        n = len(self._errors)
        if n <= self.warmup or n < 2:
            return self._fallback(old, raw)

        gram = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                value = float(np.real(np.vdot(self._errors[i], self._errors[j])))
                gram[i, j] = value
                gram[j, i] = value
        scale = np.max(np.abs(gram))
        if not np.isfinite(scale) or scale == 0.0:
            return self._fallback(old, raw)
        gram = gram + (self.regularization * scale) * np.eye(n)

        system = np.zeros((n + 1, n + 1))
        system[:n, :n] = gram
        system[:n, n] = -1.0
        system[n, :n] = -1.0
        rhs = np.zeros(n + 1)
        rhs[n] = -1.0

        try:
            solution = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            return self._fallback(old, raw)
        coeffs = solution[:n]
        if not np.all(np.isfinite(coeffs)) or np.max(np.abs(coeffs)) > self.coefficient_bound:
            return self._fallback(old, raw)

        # Limitation: input-only Pulay. `combined` lies in the affine hull of the stored
        # inputs, so the search space grows only through linear-mixing fallback steps;
        # a damped variant would use sum(c_i * (old_i + beta * e_i)).
        combined = sum(c * inp for c, inp in zip(coeffs, self._inputs))
        combined = 0.5 * (combined + np.swapaxes(np.conj(combined), -1, -2))

        if self.energy_guard and energy is not None:
            e_old = float(energy(old))
            e_raw = float(energy(raw))
            e_new = float(energy(combined))
            reference = max(e_old, e_raw)
            slack = self.energy_guard_slack * (abs(reference) + 1.0)
            if not np.isfinite(e_new) or e_new > reference + slack:
                return self._fallback(old, raw)

        self.last_coefficients = coeffs.copy()
        return combined, float("nan")


@dataclass
class AndersonMixing(MixingPolicy):
    """Damped Anderson mixing of the density matrix: the sibling that DIISMixing points to.

    DIISMixing combines only past inputs, so its search space grows only through
    its linear fallback steps. This policy combines the damped outputs,

    ```text
    rho_new = sum_i c_i * (old_i + beta * e_i),   e_i = raw_i - old_i,   sum_i c_i = 1,
    ```

    with the coefficients that minimize the norm of the combined residual. Each step
    therefore adds a new direction, and on gapped projected-HF problems it reaches a
    given density residual in roughly half the iterations of undamped linear mixing.

    The coefficients are real and sum to one, so the result is Hermitian with the
    correct trace. It is not idempotent: it is an input for the next mean field, not a
    physical state. Rebuild the reported density from the final eigensystem, as for
    any mixing policy, and recompute both residuals from that state.

    Extrapolation starts only after ``warmup`` calls and once the residual norm has
    fallen on ``contracting`` consecutive calls; until then every call is a plain step
    with ``beta``. A start close to a symmetric saddle point first moves away from it,
    with a growing residual, and accelerating there would pull it back to the saddle.
    When the residual norm exceeds ``restart_factor`` times the smallest one seen, the
    history is dropped and ``beta`` is halved, down to 0.2. Acceleration converges to a stationary point of the
    HF map, which need not be the lowest one reachable from the seed: keep several
    starts and rank the converged states by energy.

    The second element of the returned tuple is ``beta`` on a plain step and ``nan``
    on an extrapolated step, matching DIISMixing.
    """

    history: int = 6
    beta: float = 1.0
    warmup: int = 1
    contracting: int = 3
    restart_factor: float = 3.0

    def __post_init__(self) -> None:
        if self.contracting < 0:
            raise ValueError("contracting must be non-negative")
        if self.history < 1:
            raise ValueError("history must be at least 1")
        if not 0.0 < self.beta <= 1.0:
            raise ValueError("beta must lie in (0,1]")
        if self.warmup < 1:
            raise ValueError("warmup must be at least 1")
        if self.restart_factor <= 1.0:
            raise ValueError("restart_factor must exceed 1")
        self.reset()

    def reset(self) -> None:
        self._inputs: list[Array] = []
        self._errors: list[Array] = []
        self._best = np.inf
        self._previous = np.inf
        self._falling = 0
        self._beta = self.beta
        self._calls = 0

    def mix(self, old: Array, raw: Array, energy: EnergyFunction | None = None) -> tuple[Array, float]:
        old = np.asarray(old)
        raw = np.asarray(raw)
        error = raw - old
        self._calls += 1
        self._inputs = (self._inputs + [old.copy()])[-(self.history + 1):]
        self._errors = (self._errors + [error.copy()])[-(self.history + 1):]
        size = float(np.linalg.norm(error))
        self._falling = self._falling + 1 if size < self._previous else 0
        self._previous = size
        if size > self.restart_factor * self._best and len(self._inputs) > 2:
            self._falling = 0
            self._beta = max(0.2, 0.5 * self._beta)
        self._best = min(self._best, size)
        if self._falling < self.contracting:
            self._inputs, self._errors = self._inputs[-1:], self._errors[-1:]
        m = len(self._inputs) - 1
        new = old + self._beta * error
        if self._calls <= self.warmup or m < 1:
            return new, self._beta
        dx = [self._inputs[i + 1] - self._inputs[i] for i in range(m)]
        de = [self._errors[i + 1] - self._errors[i] for i in range(m)]
        gram = np.array([[float(np.real(np.vdot(a, b))) for b in de] for a in de])
        scale = float(np.trace(gram)) / m
        if not np.isfinite(scale) or scale <= 0.0:
            return new, self._beta
        rhs = np.array([float(np.real(np.vdot(a, error))) for a in de])
        gamma = np.linalg.lstsq(gram + 1.0e-12 * scale * np.eye(m), rhs, rcond=1.0e-10)[0]
        if not np.all(np.isfinite(gamma)):
            return new, self._beta
        for g, a, b in zip(gamma, dx, de):
            new = new - g * (a + self._beta * b)
        new = 0.5 * (new + np.swapaxes(np.conj(new), -1, -2))
        return new, float("nan")
