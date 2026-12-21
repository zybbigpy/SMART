from __future__ import annotations

import numpy as np


def select_positive_radial_cut(
    extra_arrays: dict[str, np.ndarray],
    momentum_window: tuple[float, float],
    *,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Select the saved nonnegative radial or exact Cartesian ky=0 cut."""

    has_radial = "k_radius_nm_inv" in extra_arrays
    has_cartesian = "k_vectors_nm_inv" in extra_arrays
    if has_radial == has_cartesian:
        raise ValueError(
            "extra_arrays.npz must contain exactly one of "
            "k_radius_nm_inv or k_vectors_nm_inv"
        )
    lower, upper = momentum_window
    if has_radial:
        coordinate = np.asarray(extra_arrays["k_radius_nm_inv"], dtype=float)
        if coordinate.ndim != 1:
            raise ValueError("k_radius_nm_inv must have shape [Nk]")
        if np.any(coordinate < -tolerance):
            raise ValueError("k_radius_nm_inv contains negative values")
        mask = (coordinate >= lower - tolerance) & (coordinate <= upper + tolerance)
        mode = "radial"
    else:
        vectors = np.asarray(extra_arrays["k_vectors_nm_inv"], dtype=float)
        if vectors.ndim != 2 or vectors.shape[1] != 2:
            raise ValueError("k_vectors_nm_inv must have shape [Nk,2]")
        coordinate = vectors[:, 0]
        mask = (
            (np.abs(vectors[:, 1]) <= tolerance)
            & (coordinate >= lower - tolerance)
            & (coordinate <= upper + tolerance)
        )
        mode = "cartesian_ky_zero"

    rows = np.flatnonzero(mask)
    if len(rows) < 2:
        raise ValueError(
            f"Saved {mode} mesh has fewer than two points in momentum window "
            f"[{lower}, {upper}] nm^-1"
        )
    order = np.argsort(coordinate[rows], kind="stable")
    rows = rows[order]
    selected = coordinate[rows]
    if np.any(np.diff(selected) <= 0):
        raise ValueError(f"Saved {mode} path contains duplicate momentum coordinates")
    return rows, selected, mode
