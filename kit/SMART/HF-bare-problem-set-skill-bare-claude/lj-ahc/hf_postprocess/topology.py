"""Gauge-covariant topology for explicitly selected Bloch subspaces.

Link, Wilson-loop, and Chern conventions are defined here: unitary links
from singular-value projection of subspace overlaps on the periodic mesh,
boundary sewing on the last mesh line, Wilson-loop phases as the sorted eigenphases of the
path-ordered link product along one reciprocal direction, resolved against
the transverse mesh coordinate.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def occupied_columns(
    hf_eigenvectors: Array,
    occupations: Array,
    *,
    threshold: float = 0.5,
) -> tuple[Array, int]:
    """Occupied eigenvector columns, requiring a fixed rank on the mesh."""
    occupation = np.asarray(occupations, dtype=float)
    mask = occupation > threshold
    counts = mask.sum(axis=1)
    if not np.all(counts == counts[0]):
        raise ValueError("Occupied rank changes across the mesh")
    rank = int(counts[0])
    if rank == 0:
        raise ValueError("Occupied rank is zero")
    vectors = np.asarray(hf_eigenvectors, dtype=complex)
    columns = np.empty((vectors.shape[0], vectors.shape[1], rank), dtype=complex)
    for k_index, selected in enumerate(mask):
        columns[k_index] = vectors[k_index][:, selected]
    return columns, rank


def reconstruct_hf_wavefunctions(active_wavefunctions: Array, hf_eigenvectors: Array) -> Array:
    """Rotate microscopic active-band columns into self-consistent HF columns."""

    return np.einsum(
        "kma,kan->kmn", np.asarray(active_wavefunctions), np.asarray(hf_eigenvectors), optimize=True
    )


def _unitary_part(matrix: Array, *, tolerance: float = 1e-12) -> Array:
    u, singular, vh = np.linalg.svd(matrix)
    if np.min(singular) < tolerance:
        raise ValueError(f"Singular subspace overlap; minimum singular value {np.min(singular):.3e}")
    return u @ vh


def _sewing_or_identity(sewing: Array | None, nbasis: int) -> Array:
    if sewing is None:
        return np.eye(nbasis, dtype=complex)
    sewing = np.asarray(sewing, dtype=complex)
    if sewing.shape != (nbasis, nbasis):
        raise ValueError(f"Sewing matrix must have shape {(nbasis, nbasis)}, got {sewing.shape}")
    return sewing


def link_matrices(
    occupied_wavefunctions: Array,
    *,
    sewing_x: Array | None = None,
    sewing_y: Array | None = None,
) -> tuple[Array, Array]:
    """Return unitary link matrices on a periodic two-dimensional mesh.

    Input shape is ``[N1,N2,Nbasis,Noccupied]``. ``sewing_x`` and ``sewing_y``
    map the first mesh line to its periodic image when a link wraps a boundary.
    """

    wave = np.asarray(occupied_wavefunctions, dtype=complex)
    if wave.ndim != 4:
        raise ValueError("occupied_wavefunctions must have shape [N1,N2,Nbasis,Noccupied]")
    n1, n2, nbasis, nocc = wave.shape
    sx = _sewing_or_identity(sewing_x, nbasis)
    sy = _sewing_or_identity(sewing_y, nbasis)
    ux = np.empty((n1, n2, nocc, nocc), dtype=complex)
    uy = np.empty_like(ux)
    for i in range(n1):
        for j in range(n2):
            next_x = wave[(i + 1) % n1, j]
            next_y = wave[i, (j + 1) % n2]
            if i == n1 - 1:
                next_x = sx @ next_x
            if j == n2 - 1:
                next_y = sy @ next_y
            ux[i, j] = _unitary_part(wave[i, j].conj().T @ next_x)
            uy[i, j] = _unitary_part(wave[i, j].conj().T @ next_y)
    return ux, uy


def berry_flux_grid(
    occupied_wavefunctions: Array,
    *,
    sewing_x: Array | None = None,
    sewing_y: Array | None = None,
) -> Array:
    ux, uy = link_matrices(
        occupied_wavefunctions, sewing_x=sewing_x, sewing_y=sewing_y
    )
    n1, n2 = ux.shape[:2]
    flux = np.empty((n1, n2), dtype=float)
    for i in range(n1):
        for j in range(n2):
            loop = (
                ux[i, j]
                @ uy[(i + 1) % n1, j]
                @ ux[i, (j + 1) % n2].conj().T
                @ uy[i, j].conj().T
            )
            determinant = loop[0, 0] if loop.shape == (1, 1) else np.linalg.det(loop)
            flux[i, j] = np.angle(determinant)
    return flux


def chern_number(
    occupied_wavefunctions: Array,
    *,
    sewing_x: Array | None = None,
    sewing_y: Array | None = None,
) -> float:
    return float(
        np.sum(
            berry_flux_grid(
                occupied_wavefunctions, sewing_x=sewing_x, sewing_y=sewing_y
            )
        )
        / (2.0 * np.pi)
    )


def wilson_loop_phases(
    occupied_wavefunctions: Array,
    *,
    direction: str = "y",
    sewing_x: Array | None = None,
    sewing_y: Array | None = None,
) -> Array:
    ux, uy = link_matrices(
        occupied_wavefunctions, sewing_x=sewing_x, sewing_y=sewing_y
    )
    links = uy if direction == "y" else ux if direction == "x" else None
    if links is None:
        raise ValueError("direction must be 'x' or 'y'")
    outer = links.shape[0] if direction == "y" else links.shape[1]
    inner = links.shape[1] if direction == "y" else links.shape[0]
    nocc = links.shape[-1]
    phases = np.empty((outer, nocc), dtype=float)
    for outer_index in range(outer):
        product = np.eye(nocc, dtype=complex)
        for inner_index in range(inner):
            link = links[outer_index, inner_index] if direction == "y" else links[inner_index, outer_index]
            product = product @ link
        phases[outer_index] = np.sort(np.angle(np.linalg.eigvals(product)))
    return phases
