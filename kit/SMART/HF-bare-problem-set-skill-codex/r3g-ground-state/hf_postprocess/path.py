from __future__ import annotations

import numpy as np


def exact_line_path(
    k_vectors_angstrom_inv: np.ndarray,
    *,
    angle_deg: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Saved mesh rows lying exactly on the line through k=0 at ``angle_deg``.

    Returns the row indices and the signed coordinate along the line,
    ordered from negative to positive. No point is interpolated.
    """

    vectors = np.asarray(k_vectors_angstrom_inv, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 2:
        raise ValueError("k_vectors_angstrom_inv must have shape [Nk,2]")
    theta = np.deg2rad(angle_deg)
    direction = np.array([np.cos(theta), np.sin(theta)])
    normal = np.array([-np.sin(theta), np.cos(theta)])
    rows = np.flatnonzero(np.abs(vectors @ normal) <= tolerance)
    if len(rows) < 2:
        raise ValueError(f"Saved mesh contains fewer than two points on the {angle_deg:g} deg line")
    coordinate = vectors[rows] @ direction
    order = np.argsort(coordinate, kind="stable")
    rows, coordinate = rows[order], coordinate[order]
    if np.any(np.diff(coordinate) <= 0):
        raise ValueError(f"Saved {angle_deg:g} deg path contains duplicate coordinates")
    return rows, coordinate


def exact_ky_zero_path(
    k_vectors_angstrom_inv: np.ndarray,
    *,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return saved rows on ky=0, ordered by kx."""

    return exact_line_path(k_vectors_angstrom_inv, angle_deg=0.0, tolerance=tolerance)
