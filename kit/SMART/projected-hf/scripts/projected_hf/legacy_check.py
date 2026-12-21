"""Automated checks for importing a legacy (non-canonical) HF tensor adapter.

See ``references/model-adapters.md`` ("Legacy tensor adapter") for the manual
recipe this module automates: build the canonical kernel, evaluate its
self-energy on a random density, and compare against the legacy code's own
self-energy on the same (possibly convention-translated) density.

The reason this needs dedicated tooling rather than relying on
``kernel_hermiticity_error`` / ``kernel_pair_error`` / the energy-derivative
test: those checks are all invariant under swapping a kernel's two momentum
axes. A ``coupling_exchange`` table built with its ``(k,p)`` axes in the wrong
order still produces a Hermitian, pair-symmetric, energy-derivative-correct
``KF`` -- it is simply the wrong physical interaction, and no purely internal
consistency check can catch that. Only a comparison against an independent
reference (the legacy code) can.

A common reverse-bra legacy convention is
``L_old[k,p,Q]=<psi[p]|Gamma[Q]|psi[k]>`` with
``V_old[Q,k,p]=V(p-k+Q)``.  With the canonical builder's bra at ``k`` and ket
at ``p``, pass ``V_old.swapaxes(1, 2)``, which is ``V(k-p+Q)`` for this
specific convention.  The table transpose, verified against the legacy
self-energy, is authoritative; never generalize the written sign change to a
different Fourier convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .conventions import contract_kernel
from .interaction import build_from_vertices


Array = np.ndarray
RhoTransform = Callable[[Array], Array]
LegacySelfEnergyFn = Callable[[Array], Array]


@dataclass(frozen=True)
class SelfEnergyComparison:
    """Result of comparing canonical vs. legacy Hartree/Fock self-energies."""

    max_hartree_error: float
    max_fock_error: float
    tolerance: float = 1e-5

    @property
    def matches(self) -> bool:
        # NaN comparisons are unordered: max(0.0, nan) can return 0.0.
        # A non-finite error or tolerance must never pass this pre-SCF gate.
        return bool(
            np.isfinite(self.max_hartree_error)
            and np.isfinite(self.max_fock_error)
            and np.isfinite(self.tolerance)
            and max(self.max_hartree_error, self.max_fock_error) < self.tolerance
        )


def compare_self_energy(
    kernels,
    rho: Array,
    legacy_sigma_h: LegacySelfEnergyFn,
    legacy_sigma_f: LegacySelfEnergyFn,
    *,
    rho_transform: RhoTransform | None = None,
    tolerance: float = 1e-5,
) -> SelfEnergyComparison:
    """Compare canonical (no ``1/Nk``) SigmaH/SigmaF against a legacy adapter.

    ``rho`` is supplied once, in the canonical
    ``rho[k,a,b]=<c^dagger[k,b] c[k,a]>`` convention. ``legacy_sigma_h`` and
    ``legacy_sigma_f`` are callables that take a density in the *legacy* code's
    own convention and return its Hartree/Fock self-energy (no ``1/Nk``,
    matching how ``InteractionKernels`` stores ``KH``/``KF``). If the legacy
    code uses a different rho index order (commonly the transpose -- see
    ``references/conventions.md``), pass the conversion as ``rho_transform``,
    e.g. ``rho_transform=lambda r: np.swapaxes(r, -1, -2)``. Passing the same
    ``rho`` (just transformed) into both sides is what makes this comparison
    meaningful rather than comparing two unrelated densities.
    """

    rho = np.asarray(rho)
    legacy_rho = rho if rho_transform is None else rho_transform(rho)
    sigma_h = contract_kernel(kernels.kh, rho)
    sigma_f = contract_kernel(kernels.kf, rho)
    legacy_h = np.asarray(legacy_sigma_h(legacy_rho))
    legacy_f = np.asarray(legacy_sigma_f(legacy_rho))
    return SelfEnergyComparison(
        max_hartree_error=float(np.max(np.abs(sigma_h - legacy_h))),
        max_fock_error=float(np.max(np.abs(sigma_f - legacy_f))),
        tolerance=tolerance,
    )


@dataclass(frozen=True)
class ExchangeOrientationDiagnosis:
    """Result of checking whether ``coupling_exchange``'s momentum axes are
    oriented the way ``build_from_vertices`` expects.

    ``build_from_vertices`` defines ``X[k,p,q,A,a,d]=<psi[k,a]|Gamma[A,q]|psi[p,d]>``
    and expects ``coupling_exchange[q,k,p,A,B]`` to pair with that same
    ``(k,p)`` order. A legacy code whose own exchange form factor puts the bra
    at momentum ``p`` and the ket at momentum ``k`` (the opposite order) needs
    its coupling table's momentum axes swapped, i.e.
    ``coupling_exchange.transpose(0, 2, 1, 3, 4)``, before being handed to
    ``build_from_vertices``. Feeding it in unswapped still yields a internally
    self-consistent kernel (Hermitian, pair-symmetric) -- it is just the wrong
    kernel, and this is the failure mode this diagnosis targets.
    """

    as_given_error: float
    momentum_swapped_error: float
    tolerance: float = 1e-5

    @property
    def as_given_matches(self) -> bool:
        return self.as_given_error < self.tolerance

    @property
    def swap_recommended(self) -> bool:
        return self.momentum_swapped_error < self.as_given_error and not self.as_given_matches

    @property
    def ambiguous(self) -> bool:
        """True when neither orientation matches -- look for a different bug."""

        return min(self.as_given_error, self.momentum_swapped_error) > max(self.tolerance, 1e-6)


def diagnose_exchange_momentum_orientation(
    psi: Array,
    vertices: Array,
    coupling_direct: Array,
    coupling_exchange: Array,
    rho: Array,
    legacy_sigma_f: LegacySelfEnergyFn,
    *,
    rho_transform: RhoTransform | None = None,
    tolerance: float = 1e-5,
) -> ExchangeOrientationDiagnosis:
    """Try both momentum orientations of ``coupling_exchange`` and report which
    one reproduces the legacy Fock self-energy.

    Run this once per adapter, on a small mesh, before trusting
    ``build_from_vertices``'s ``KF`` for the model. ``legacy_sigma_f`` is a
    callable taking a density in the legacy convention and returning its
    (``1/Nk``-free) Fock self-energy, exactly as in ``compare_self_energy``.
    """

    rho = np.asarray(rho)
    legacy_rho = rho if rho_transform is None else rho_transform(rho)
    legacy_f = np.asarray(legacy_sigma_f(legacy_rho))

    coupling_exchange = np.asarray(coupling_exchange)
    as_given = build_from_vertices(psi, vertices, coupling_direct, coupling_exchange)
    swapped_exchange = np.swapaxes(coupling_exchange, 1, 2)
    swapped = build_from_vertices(psi, vertices, coupling_direct, swapped_exchange)

    sigma_f_as_given = contract_kernel(as_given.kf, rho)
    sigma_f_swapped = contract_kernel(swapped.kf, rho)

    return ExchangeOrientationDiagnosis(
        as_given_error=float(np.max(np.abs(sigma_f_as_given - legacy_f))),
        momentum_swapped_error=float(np.max(np.abs(sigma_f_swapped - legacy_f))),
        tolerance=tolerance,
    )
