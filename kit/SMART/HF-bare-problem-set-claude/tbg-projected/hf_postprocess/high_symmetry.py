from __future__ import annotations

from math import gcd

import numpy as np


HIGH_SYMMETRY_FRAC = {
    "G": np.array([0.0, 0.0]),
    "M": np.array([0.5, 0.0]),
    "K": np.array([2.0 / 3.0, 1.0 / 3.0]),
    "Kp": np.array([1.0 / 3.0, 2.0 / 3.0]),
}

HIGH_SYMMETRY_LABELS = {
    "G": r"$\Gamma$",
    "M": r"$M$",
    "K": r"$K$",
    "Kp": r"$K'$",
}


def _distance_squared(
    delta: np.ndarray,
    b1: np.ndarray | None,
    b2: np.ndarray | None,
) -> float:
    if (b1 is None) != (b2 is None):
        raise ValueError("b1 and b2 must be supplied together")
    if b1 is None:
        # Ideal TBG reciprocal vectors have equal norms and a 120-degree angle.
        return float(delta[0] ** 2 + delta[1] ** 2 - delta[0] * delta[1])
    cartesian = delta[0] * np.asarray(b1) + delta[1] * np.asarray(b2)
    return float(np.dot(cartesian, cartesian))


def unwrap_fractional_vertices(
    labels: list[str] | tuple[str, ...],
    *,
    b1: np.ndarray | None = None,
    b2: np.ndarray | None = None,
) -> np.ndarray:
    """Choose the nearest reciprocal image for each successive path vertex."""

    if not labels:
        raise ValueError("At least one high-symmetry label is required")
    unknown = [label for label in labels if label not in HIGH_SYMMETRY_FRAC]
    if unknown:
        raise ValueError(f"Unknown high-symmetry labels: {unknown}")

    vertices = [HIGH_SYMMETRY_FRAC[labels[0]].copy()]
    for label in labels[1:]:
        canonical = HIGH_SYMMETRY_FRAC[label]
        candidates = []
        for shift1 in range(-2, 3):
            for shift2 in range(-2, 3):
                shift = np.array([shift1, shift2], dtype=float)
                point = canonical + shift
                distance = _distance_squared(point - vertices[-1], b1, b2)
                candidates.append((distance, shift1, shift2, point))

        minimum = min(item[0] for item in candidates)
        tolerance = 1.0e-12 * max(1.0, abs(minimum))
        nearest = [item for item in candidates if item[0] <= minimum + tolerance]
        _, _, _, selected = min(
            nearest,
            key=lambda item: (
                item[1] ** 2 + item[2] ** 2,
                abs(item[1]) + abs(item[2]),
                item[1],
                item[2],
            ),
        )
        vertices.append(selected)
    return np.asarray(vertices)


def interpolate_fractional_path(
    labels: list[str] | tuple[str, ...] = ("K", "G", "M", "Kp"),
    points_per_segment: int = 80,
    *,
    b1: np.ndarray | None = None,
    b2: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int], list[str]]:
    if points_per_segment < 1:
        raise ValueError("points_per_segment must be positive")
    vertices = unwrap_fractional_vertices(labels, b1=b1, b2=b2)
    coords: list[np.ndarray] = [vertices[0]]
    ticks = [0]
    tick_labels = [HIGH_SYMMETRY_LABELS[labels[0]]]
    for start, end, end_label in zip(vertices[:-1], vertices[1:], labels[1:]):
        for i in range(1, points_per_segment + 1):
            t = i / points_per_segment
            coords.append((1.0 - t) * start + t * end)
        ticks.append(len(coords) - 1)
        tick_labels.append(HIGH_SYMMETRY_LABELS[end_label])
    return np.asarray(coords), ticks, tick_labels


def path_distances(frac_coords: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    cart = frac_coords[:, 0, None] * b1 + frac_coords[:, 1, None] * b2
    dist = np.zeros(len(cart), dtype=float)
    if len(cart) > 1:
        steps = np.linalg.norm(cart[1:] - cart[:-1], axis=1)
        dist[1:] = np.cumsum(steps)
    return dist


def integer_mesh_path(
    n1: int,
    n2: int,
    labels: list[str] | tuple[str, ...] = ("K", "G", "M", "Kp"),
    *,
    b1: np.ndarray | None = None,
    b2: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Return wrapped mesh indices and unwrapped path coordinates.

    For the default `K-G-M-Kp` path this requires `N1=N2` divisible by 6.
    """
    if n1 != n2:
        raise ValueError("The integer high-symmetry path currently assumes N1 == N2.")
    n = n1
    vertices = unwrap_fractional_vertices(labels, b1=b1, b2=b2)
    int_points: list[np.ndarray] = []
    for label, frac in zip(labels, vertices):
        point = frac * n
        rounded = np.rint(point).astype(int)
        if not np.allclose(point, rounded, atol=1e-12):
            raise ValueError(
                f"High-symmetry point {label}={frac.tolist()} is not on a {n}x{n} mesh. "
                "Use N divisible by 6 for paths containing K/K'."
            )
        int_points.append(rounded)

    mesh_points: list[tuple[int, int]] = []
    ticks = [0]
    tick_labels = [HIGH_SYMMETRY_LABELS[labels[0]]]
    for start, end, end_label in zip(int_points[:-1], int_points[1:], labels[1:]):
        delta = end - start
        n_steps = gcd(abs(int(delta[0])), abs(int(delta[1])))
        if n_steps == 0:
            continue
        step = delta // n_steps
        for i in range(n_steps + 1):
            point = tuple((start + i * step).astype(int))
            if mesh_points and point == mesh_points[-1]:
                continue
            mesh_points.append(point)
        ticks.append(len(mesh_points) - 1)
        tick_labels.append(HIGH_SYMMETRY_LABELS[end_label])

    flat = np.array(
        [(ik1 % n1) * n2 + (ik2 % n2) for ik1, ik2 in mesh_points],
        dtype=int,
    )
    frac = np.array([[ik1 / n1, ik2 / n2] for ik1, ik2 in mesh_points], dtype=float)
    return flat, frac, ticks, tick_labels
