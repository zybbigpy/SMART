from __future__ import annotations

from math import gcd

import numpy as np


LABELS = {"G": r"$\Gamma$", "M": r"$M$", "K": r"$K$"}


def reciprocal_basis_from_mesh(
    k_integer: np.ndarray,
    k_vectors_nm_inv: np.ndarray,
    mesh_shape: tuple[int, int],
) -> np.ndarray:
    """Recover row-vector reciprocal basis from exact neighboring mesh rows."""

    integer = np.asarray(k_integer, dtype=int)
    vectors = np.asarray(k_vectors_nm_inv, dtype=float)
    n1, n2 = (int(value) for value in mesh_shape)
    if integer.ndim != 2 or integer.shape[1] != 2:
        raise ValueError("k_integer must have shape [Nk,2]")
    if vectors.shape != integer.shape:
        raise ValueError("k_vectors_nm_inv must have shape [Nk,2]")
    periodic = integer % np.array([n1, n2])
    lookup = {tuple(coordinate.tolist()): row for row, coordinate in enumerate(periodic)}
    required = ((0, 0), (1, 0), (0, 1))
    missing = [coordinate for coordinate in required if coordinate not in lookup]
    if missing:
        raise ValueError(f"Cannot recover reciprocal basis; missing mesh rows {missing}")
    origin = vectors[lookup[(0, 0)]]
    basis = np.vstack(
        [
            n1 * (vectors[lookup[(1, 0)]] - origin),
            n2 * (vectors[lookup[(0, 1)]] - origin),
        ]
    )
    if abs(float(np.linalg.det(basis))) < 1.0e-14:
        raise ValueError("Recovered reciprocal basis is singular")
    return basis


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


def exact_mesh_path(
    k_integer: np.ndarray,
    mesh_shape: tuple[int, int],
    path_fractional: np.ndarray,
    path_labels: list[str],
) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Map an integer high-symmetry path to saved row indices."""

    integer = np.asarray(k_integer, dtype=int)
    if integer.ndim != 2 or integer.shape[1] != 2:
        raise ValueError("k_integer must have shape [Nk,2]")
    n1, n2 = (int(value) for value in mesh_shape)
    if n1 < 2 or n2 < 2:
        raise ValueError("mesh_shape entries must be at least two")
    periodic = integer % np.array([n1, n2])
    lookup = {}
    for row, coordinate in enumerate(periodic):
        key = tuple(coordinate.tolist())
        if key in lookup:
            raise ValueError(f"Duplicate periodic mesh coordinate {key}")
        lookup[key] = row

    fractional_nodes = np.asarray(path_fractional, dtype=float)
    if fractional_nodes.shape != (len(path_labels), 2):
        raise ValueError("path_fractional and path_labels are incompatible")
    scaled = fractional_nodes * np.array([n1, n2], dtype=float)
    nodes = np.rint(scaled).astype(int)
    if not np.allclose(scaled, nodes, atol=1.0e-12):
        raise ValueError(
            f"High-symmetry nodes are not exact on a {n1}x{n2} mesh"
        )

    coordinates: list[tuple[int, int]] = []
    ticks = [0]
    tick_labels = [LABELS.get(path_labels[0], path_labels[0])]
    for start, end, end_label in zip(nodes[:-1], nodes[1:], path_labels[1:]):
        delta = end - start
        steps = gcd(abs(int(delta[0])), abs(int(delta[1])))
        if steps == 0:
            continue
        step = delta // steps
        for offset in range(steps + 1):
            coordinate = tuple((start + offset * step).tolist())
            if not coordinates or coordinate != coordinates[-1]:
                coordinates.append(coordinate)
        ticks.append(len(coordinates) - 1)
        tick_labels.append(LABELS.get(end_label, end_label))

    missing = [
        tuple((np.asarray(coordinate) % np.array([n1, n2])).tolist())
        for coordinate in coordinates
        if tuple((np.asarray(coordinate) % np.array([n1, n2])).tolist()) not in lookup
    ]
    if missing:
        raise ValueError(f"Path coordinates are missing from saved mesh: {missing}")
    rows = np.asarray(
        [
            lookup[tuple((np.asarray(coordinate) % np.array([n1, n2])).tolist())]
            for coordinate in coordinates
        ],
        dtype=int,
    )
    fractional = np.asarray(coordinates, dtype=float) / np.array([n1, n2])
    return rows, fractional, ticks, tick_labels
