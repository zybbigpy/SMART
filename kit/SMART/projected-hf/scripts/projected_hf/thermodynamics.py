"""Fermionic entropy of the actual one-body density matrix."""

from __future__ import annotations

import numpy as np


class NonphysicalDensityError(ValueError):
    """The density lies outside the domain of the fermionic entropy."""


def entropy_over_kb(rho: np.ndarray) -> float:
    """Return S/k_B per momentum cell; never use rho-rho_reference here.

    The eigenvalues of rho are the occupations of this particular state.
    Occupations from a newly rebuilt Hamiltonian describe a different state
    away from self-consistency. Endpoint terms use 0 log 0 = 0.
    """
    rho = np.asarray(rho)
    if not np.issubdtype(rho.dtype, np.inexact):
        rho = rho.astype(float)
    tolerance = max(1e-10, 10 * np.finfo(rho.real.dtype).eps)
    if (rho.ndim != 3 or rho.shape[0] == 0 or rho.shape[1] == 0 or rho.shape[1] != rho.shape[2]
            or not np.all(np.isfinite(rho))
            or not np.allclose(rho, rho.conj().swapaxes(-1, -2), atol=tolerance, rtol=0)):
        raise NonphysicalDensityError("Entropy requires a finite Hermitian density stack")
    f = np.linalg.eigvalsh(rho)
    if np.any(f < -tolerance) or np.any(f > 1 + tolerance):
        raise NonphysicalDensityError("Entropy requires eigenvalues in [0,1]; use physical seeds and mixing")
    f = np.clip(f, 0, 1)  # Roundoff only; larger violations are rejected.
    x = f[(f > 0) & (f < 1)]
    return float(-np.sum(x * np.log(x) + (1 - x) * np.log1p(-x)) / len(rho))
