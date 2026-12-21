"""Canonical arrays and validation for the projected-HF core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class InteractionKernels:
    """Derivative-ready Hartree and Fock kernels.

    Both arrays have shape ``[Nk, Nk, Na, Na, Na, Na]`` and are contracted as
    ``sigma[k,a,b] = sum(K[k,p,a,b,c,d] * rho[p,d,c]) / Nk``.
    The Fock minus sign is applied by the solver, not stored in ``kf``.
    """

    kh: Array
    kf: Array
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        kh = np.asarray(self.kh)
        kf = np.asarray(self.kf)
        if kh.shape != kf.shape:
            raise ValueError(f"KH and KF shapes differ: {kh.shape} != {kf.shape}")
        if kh.ndim != 6:
            raise ValueError(f"Expected six-index kernels, got shape {kh.shape}")
        nk, np_, na, nb, nc, nd = kh.shape
        if nk != np_ or not (na == nb == nc == nd):
            raise ValueError(f"Expected [Nk,Nk,Na,Na,Na,Na], got {kh.shape}")

    @property
    def nk(self) -> int:
        return int(self.kh.shape[0])

    @property
    def nactive(self) -> int:
        return int(self.kh.shape[2])


def adjoint(matrices: Array) -> Array:
    return np.swapaxes(np.asarray(matrices).conj(), -1, -2)


def hermiticity_error(matrices: Array) -> float:
    matrices = np.asarray(matrices)
    return float(np.max(np.abs(matrices - adjoint(matrices))))


def kernel_pair_error(kernel: Array) -> float:
    """Return the exchange error between the two density-matrix pairs.

    The energy-functional symmetry exchanges ``(k,a,b)`` with ``(p,c,d)``
    without complex conjugation. Complex conjugation belongs to reversing the
    matrix indices inside both pairs; see ``kernel_hermiticity_error``.
    """

    kernel = np.asarray(kernel)
    partner = np.transpose(kernel, (1, 0, 4, 5, 2, 3))
    return float(np.max(np.abs(kernel - partner)))


def kernel_hermiticity_error(kernel: Array) -> float:
    """Return ``max |K[k,p,a,b,c,d] - K*[k,p,b,a,d,c]|``."""

    kernel = np.asarray(kernel)
    partner = np.transpose(kernel.conj(), (0, 1, 3, 2, 5, 4))
    return float(np.max(np.abs(kernel - partner)))


def validate_density(rho: Array, *, atol: float = 1e-10) -> None:
    rho = np.asarray(rho)
    if rho.ndim != 3 or rho.shape[-1] != rho.shape[-2]:
        raise ValueError(f"rho must have shape [Nk,Na,Na], got {rho.shape}")
    if not np.all(np.isfinite(rho)):
        raise ValueError("rho contains non-finite values")
    err = hermiticity_error(rho)
    if not np.isfinite(err) or err > atol:
        raise ValueError(f"rho is not Hermitian: max error {err:.3e}")


def validate_eigh_eigenvectors(
    eigenvectors: Array,
    *,
    atol: float = 1e-10,
    label: str = "np.linalg.eigh eigenvectors",
) -> None:
    """Require normalized eigenvectors before using an eigensystem for rho."""

    eigenvectors = np.asarray(eigenvectors)
    if eigenvectors.ndim == 2:
        eigenvectors = eigenvectors[None, ...]
    if eigenvectors.ndim != 3 or eigenvectors.shape[-1] != eigenvectors.shape[-2]:
        raise ValueError(f"eigenvectors must have shape [Nk,Na,Na] or [Na,Na], got {eigenvectors.shape}")
    for ik, vectors in enumerate(eigenvectors):
        if not np.all(np.isfinite(vectors)):
            raise ValueError(
                f"{label} contains non-finite values at k-index {ik}. The current "
                "NumPy/LAPACK environment is not trustworthy for Hartree-Fock "
                "density construction."
            )
        overlap = np.einsum("ia,ib->ab", vectors.conj(), vectors, optimize=True)
        err = float(np.max(np.abs(overlap - np.eye(overlap.shape[0]))))
        if not np.isfinite(err) or err > atol:
            raise ValueError(
                f"{label} failed U^dagger U = I normalization at k-index {ik}: "
                f"max error {err:.3e}. The current NumPy/LAPACK environment is "
                "not trustworthy for Hartree-Fock density construction."
            )


def validate_problem_shapes(h0: Array, kernels: InteractionKernels, rho: Array | None = None) -> None:
    h0 = np.asarray(h0)
    if h0.shape != (kernels.nk, kernels.nactive, kernels.nactive):
        raise ValueError(
            f"h0 shape {h0.shape} is incompatible with kernels "
            f"[{kernels.nk},{kernels.nactive},{kernels.nactive}]"
        )
    if rho is not None and np.asarray(rho).shape != h0.shape:
        raise ValueError(f"rho shape {np.asarray(rho).shape} != h0 shape {h0.shape}")


def trace_pair(left: Array, rho: Array) -> complex:
    """Return ``sum_k Tr(left[k] rho[k])`` under the canonical convention."""

    return np.einsum("kab,kba->", np.asarray(left), np.asarray(rho), optimize=True)


@jax.jit
def _contract_kernel_jax(kernel, rho):
    return jnp.einsum("kpabcd,pdc->kab", kernel, rho, optimize=True)


def contract_kernel(kernel: Array, rho: Array) -> Array:
    """Return ``sigma[k,a,b] = sum(kernel[k,p,a,b,c,d] * rho[p,d,c])``.

    No ``1/Nk`` factor is applied here; the solver divides by ``Nk`` exactly
    once. This is the single implementation of the kernel contraction shared
    by ``ProjectedHFSolver.mean_field`` and ``projected_hf.legacy_check``, so a
    legacy-adapter comparison can never silently drift from what the solver
    actually computes.
    """

    return np.asarray(
        _contract_kernel_jax(
            jnp.asarray(np.asarray(kernel, dtype=np.complex64)),
            jnp.asarray(np.asarray(rho, dtype=np.complex64)),
        )
    )
