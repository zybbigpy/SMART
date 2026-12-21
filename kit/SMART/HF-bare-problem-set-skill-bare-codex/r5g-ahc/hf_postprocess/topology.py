from __future__ import annotations

import numpy as np


def reconstruct_microscopic(
    active_wavefunctions: np.ndarray,
    hf_eigenvectors: np.ndarray,
) -> np.ndarray:
    """Rotate active-band columns into microscopic HF eigenstates."""

    psi = np.asarray(active_wavefunctions, dtype=complex)
    vectors = np.asarray(hf_eigenvectors, dtype=complex)
    if psi.ndim != 3 or vectors.ndim != 3:
        raise ValueError("wavefunctions and eigenvectors must both be rank-three arrays")
    if psi.shape[0] != vectors.shape[0] or psi.shape[2] != vectors.shape[1]:
        raise ValueError("active_wavefunctions and hf_eigenvectors have incompatible shapes")
    return np.einsum("kma,kan->kmn", psi, vectors, optimize=True)


def occupied_columns(
    hf_eigenvectors: np.ndarray,
    occupations: np.ndarray,
    *,
    threshold: float = 0.5,
) -> tuple[np.ndarray, int]:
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


def _unitary_part(matrix: np.ndarray, *, tolerance: float = 1.0e-12) -> np.ndarray:
    left, singular, right = np.linalg.svd(matrix)
    if np.min(singular) < tolerance:
        raise ValueError(
            f"Singular occupied-subspace overlap; minimum singular value "
            f"{np.min(singular):.3e}"
        )
    return left @ right


def link_matrices(
    occupied_wavefunctions: np.ndarray,
    *,
    sewing_x: np.ndarray,
    sewing_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    wave = np.asarray(occupied_wavefunctions, dtype=complex)
    if wave.ndim != 4:
        raise ValueError("occupied_wavefunctions must have shape [N1,N2,Nmicro,Nocc]")
    n1, n2, nmicro, noccupied = wave.shape
    sx = np.asarray(sewing_x, dtype=complex)
    sy = np.asarray(sewing_y, dtype=complex)
    if sx.shape != (nmicro, nmicro) or sy.shape != (nmicro, nmicro):
        raise ValueError("Boundary sewing matrices do not match the microscopic basis")

    link_x = np.empty((n1, n2, noccupied, noccupied), dtype=complex)
    link_y = np.empty_like(link_x)
    for i in range(n1):
        for j in range(n2):
            next_x = wave[(i + 1) % n1, j]
            next_y = wave[i, (j + 1) % n2]
            if i == n1 - 1:
                next_x = sx @ next_x
            if j == n2 - 1:
                next_y = sy @ next_y
            link_x[i, j] = _unitary_part(wave[i, j].conj().T @ next_x)
            link_y[i, j] = _unitary_part(wave[i, j].conj().T @ next_y)
    return link_x, link_y


def berry_flux(link_x: np.ndarray, link_y: np.ndarray) -> np.ndarray:
    n1, n2 = link_x.shape[:2]
    flux = np.empty((n1, n2), dtype=float)
    for i in range(n1):
        for j in range(n2):
            plaquette = (
                link_x[i, j]
                @ link_y[(i + 1) % n1, j]
                @ link_x[i, (j + 1) % n2].conj().T
                @ link_y[i, j].conj().T
            )
            flux[i, j] = np.angle(np.linalg.det(plaquette))
    return flux


def wilson_phases(
    link_x: np.ndarray,
    link_y: np.ndarray,
    *,
    direction: str,
) -> np.ndarray:
    links = link_x if direction == "x" else link_y if direction == "y" else None
    if links is None:
        raise ValueError("direction must be 'x' or 'y'")
    outer = links.shape[1] if direction == "x" else links.shape[0]
    inner = links.shape[0] if direction == "x" else links.shape[1]
    rank = links.shape[-1]
    phases = np.empty((outer, rank), dtype=float)
    for outer_index in range(outer):
        product = np.eye(rank, dtype=complex)
        for inner_index in range(inner):
            link = (
                links[inner_index, outer_index]
                if direction == "x"
                else links[outer_index, inner_index]
            )
            product = product @ link
        phases[outer_index] = np.sort(np.angle(np.linalg.eigvals(product)))
    return phases


def boundary_truncation_loss(
    occupied_wavefunctions: np.ndarray,
    sewing_x: np.ndarray,
    sewing_y: np.ndarray,
) -> float:
    losses = []
    for sewing, first_line in (
        (sewing_x, occupied_wavefunctions[0]),
        (sewing_y, occupied_wavefunctions[:, 0]),
    ):
        for state in first_line:
            norm = np.linalg.norm(state, axis=0) ** 2
            sewn_norm = np.linalg.norm(sewing @ state, axis=0) ** 2
            losses.extend(np.maximum(0.0, 1.0 - sewn_norm / norm).tolist())
    return float(max(losses, default=0.0))


def occupied_bundle_diagnostics(
    active_wavefunctions: np.ndarray,
    hf_eigenvectors: np.ndarray,
    occupations: np.ndarray,
    mesh_shape: tuple[int, int],
    sewing_x: np.ndarray,
    sewing_y: np.ndarray,
) -> dict[str, object]:
    occupied, rank = occupied_columns(hf_eigenvectors, occupations)
    microscopic = reconstruct_microscopic(active_wavefunctions, occupied)
    n1, n2 = mesh_shape
    if microscopic.shape[0] != n1 * n2:
        raise ValueError("mesh_shape is incompatible with the saved wavefunctions")
    wave = microscopic.reshape(n1, n2, microscopic.shape[1], rank)
    link_x, link_y = link_matrices(wave, sewing_x=sewing_x, sewing_y=sewing_y)
    flux = berry_flux(link_x, link_y)
    return {
        "occupied_rank": rank,
        "chern": float(np.sum(flux) / (2.0 * np.pi)),
        "maximum_plaquette_flux_rad": float(np.max(np.abs(flux))),
        "maximum_boundary_truncation_loss": boundary_truncation_loss(
            wave, sewing_x, sewing_y
        ),
        "berry_flux_rad": flux,
        "wilson_loop_x_phases_rad": wilson_phases(link_x, link_y, direction="x"),
        "wilson_loop_y_phases_rad": wilson_phases(link_x, link_y, direction="y"),
    }
