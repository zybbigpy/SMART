from __future__ import annotations

from math import gcd

import numpy as np


HIGH_SYMMETRY_FRAC = {
    "G": np.array([0.0, 0.0]),
    "K": np.array([2.0 / 3.0, 1.0 / 3.0]),
    "M": np.array([0.5, 0.0]),
}

HIGH_SYMMETRY_LABELS = {
    "G": r"$\Gamma$",
    "K": r"$K$",
    "M": r"$M$",
}


def path_distances(
    fractional: np.ndarray,
    b_vectors_nm_inv: np.ndarray,
) -> np.ndarray:
    """Return cumulative Cartesian distance along an unwrapped path."""

    coordinates = np.asarray(fractional, dtype=float)
    basis = np.asarray(b_vectors_nm_inv, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("fractional must have shape [Npath,2]")
    if basis.shape != (2, 2):
        raise ValueError("b_vectors_nm_inv must have shape [2,2]")
    cartesian = coordinates @ basis
    distance = np.zeros(len(cartesian), dtype=float)
    if len(cartesian) > 1:
        distance[1:] = np.cumsum(
            np.linalg.norm(np.diff(cartesian, axis=0), axis=1)
        )
    return distance


def integer_mesh_path(
    n1: int,
    n2: int,
    labels: tuple[str, ...] = ("G", "K", "M", "G"),
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Return row-major indices for an exact mesh high-symmetry path."""

    if n1 != n2:
        raise ValueError("The supplied triangular-mesh path requires N1 == N2.")
    integer_nodes = []
    for label in labels:
        fractional = HIGH_SYMMETRY_FRAC[label]
        node = fractional * np.array([n1, n2])
        rounded = np.rint(node).astype(int)
        if not np.allclose(node, rounded, atol=1.0e-12):
            raise ValueError(
                f"{label} is not represented exactly on a {n1}x{n2} mesh; "
                "use a mesh size divisible by 6."
            )
        integer_nodes.append(rounded)

    points: list[tuple[int, int]] = []
    ticks = [0]
    tick_labels = [HIGH_SYMMETRY_LABELS[labels[0]]]
    for start, end, end_label in zip(integer_nodes[:-1], integer_nodes[1:], labels[1:]):
        delta = end - start
        steps = gcd(abs(int(delta[0])), abs(int(delta[1])))
        if steps == 0:
            continue
        step = delta // steps
        for offset in range(steps + 1):
            point = tuple((start + offset * step).astype(int) % np.array([n1, n2]))
            if not points or point != points[-1]:
                points.append(point)
        ticks.append(len(points) - 1)
        tick_labels.append(HIGH_SYMMETRY_LABELS[end_label])

    flat = np.asarray([i * n2 + j for i, j in points], dtype=int)
    fractional = np.asarray([[i / n1, j / n2] for i, j in points], dtype=float)
    return flat, fractional, ticks, tick_labels
