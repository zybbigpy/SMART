"""One-body modified Lieb-lattice tight-binding model.

The primitive lattice vectors are (1, 0) and (0, 1), and the orbital basis is
A=(0,0), B=(1/2,0), C=(0,1/2). Hopping amplitudes enter the Hamiltonian with
the signs stored in :class:`TBParameters`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


A, B, C = 0, 1, 2
SUBLATTICES = ("A", "B", "C")
N_SUBLATTICES = 3
ORBITAL_POSITIONS = np.asarray(
    [[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]], dtype=float
)

HIGH_SYMMETRY_POINTS = {
    "G": np.asarray([0.0, 0.0]),
    "M": np.asarray([np.pi, np.pi]),
    "X": np.asarray([np.pi, 0.0]),
    "Y": np.asarray([0.0, np.pi]),
}
PATH = ("G", "M", "X", "G", "Y", "M", "G")
PATH_LABELS = (r"$\Gamma$", "$M$", "$X$", r"$\Gamma$", "$Y$", "$M$", r"$\Gamma$")


@dataclass(frozen=True)
class TBParameters:
    """Frozen one-body parameters in units of ``abs(t1)``."""

    t1: float = -1.0
    t2: float = 0.4
    eps_A: float = 10.0

    @classmethod
    def from_dict(cls, values: dict) -> "TBParameters":
        return cls(
            t1=float(values["t1"]),
            t2=float(values["t2"]),
            eps_A=float(values["eps_A"]),
        )


def site_index(ix: int, iy: int, alpha: int, Lx: int, Ly: int) -> int:
    """Flatten ``(ix, iy, alpha)`` in cell-major, sublattice-minor order."""
    if Lx <= 0 or Ly <= 0:
        raise ValueError("Lx and Ly must be positive")
    if alpha not in (A, B, C):
        raise ValueError("alpha must be A, B, or C")
    return ((ix % Lx) * Ly + (iy % Ly)) * N_SUBLATTICES + alpha


def site_table(
    Lx: int, Ly: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sublattice, primitive-cell coordinate, and physical position."""
    if Lx <= 0 or Ly <= 0:
        raise ValueError("Lx and Ly must be positive")
    n_sites = Lx * Ly * N_SUBLATTICES
    sublattice = np.empty(n_sites, dtype=int)
    cell = np.empty((n_sites, 2), dtype=int)
    position = np.empty((n_sites, 2), dtype=float)
    for ix in range(Lx):
        for iy in range(Ly):
            for alpha in range(N_SUBLATTICES):
                index = site_index(ix, iy, alpha, Lx, Ly)
                sublattice[index] = alpha
                cell[index] = (ix, iy)
                position[index] = cell[index] + ORBITAL_POSITIONS[alpha]
    return sublattice, cell, position


def gamma_centered_mesh(
    n1: int,
    n2: int | None = None,
    *,
    Lx: int = 1,
    Ly: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return reduced-zone vectors and integer labels for a periodic mesh.

    The supercell reciprocal periods are ``2*pi/Lx`` and ``2*pi/Ly``. Mesh
    vectors are ordered with the second integer coordinate varying fastest.
    """
    n2 = n1 if n2 is None else n2
    if min(n1, n2, Lx, Ly) <= 0:
        raise ValueError("mesh and supercell dimensions must be positive")
    integer = np.asarray([(i, j) for i in range(n1) for j in range(n2)], dtype=int)
    kx = 2.0 * np.pi * np.fft.fftfreq(n1) / Lx
    ky = 2.0 * np.pi * np.fft.fftfreq(n2) / Ly
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    vectors = np.column_stack([KX.ravel(), KY.ravel()])
    return vectors, integer


def supercell_bloch_h0(
    k_vectors: np.ndarray,
    Lx: int,
    Ly: int,
    parameters: TBParameters,
) -> np.ndarray:
    """Spinless one-body Bloch matrices for an ``Lx`` by ``Ly`` supercell.

    The basis is the ordering returned by :func:`site_table`. True orbital
    positions are retained in the Fourier phases. The input vectors use the
    primitive reciprocal coordinates and should lie in the reduced zone.
    """
    vectors = np.asarray(k_vectors, dtype=float)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    if vectors.ndim != 2 or vectors.shape[1] != 2:
        raise ValueError("k_vectors must have shape [Nk,2]")
    if Lx <= 0 or Ly <= 0:
        raise ValueError("Lx and Ly must be positive")

    n_sites = Lx * Ly * N_SUBLATTICES
    matrices = np.zeros((len(vectors), n_sites, n_sites), dtype=complex)

    def add_bond(i: int, j: int, displacement: tuple[float, float], value: float) -> None:
        phase = np.exp(1j * (vectors @ np.asarray(displacement, dtype=float)))
        matrices[:, i, j] += value * phase
        matrices[:, j, i] += value * phase.conj()

    for ix in range(Lx):
        for iy in range(Ly):
            a = site_index(ix, iy, A, Lx, Ly)
            matrices[:, a, a] += parameters.eps_A

            add_bond(a, site_index(ix, iy, B, Lx, Ly), (0.5, 0.0), parameters.t1)
            add_bond(a, site_index(ix - 1, iy, B, Lx, Ly), (-0.5, 0.0), parameters.t1)
            add_bond(a, site_index(ix, iy, C, Lx, Ly), (0.0, 0.5), parameters.t1)
            add_bond(a, site_index(ix, iy - 1, C, Lx, Ly), (0.0, -0.5), parameters.t1)

            b = site_index(ix, iy, B, Lx, Ly)
            for dx in (0, 1):
                for dy in (0, -1):
                    displacement = (dx - 0.5, dy + 0.5)
                    c = site_index(ix + dx, iy + dy, C, Lx, Ly)
                    add_bond(b, c, displacement, parameters.t2)
    return matrices


def primitive_bloch_h0(
    k_vectors: np.ndarray, parameters: TBParameters
) -> np.ndarray:
    """Spinless primitive-cell Bloch Hamiltonian in the ``(A,B,C)`` basis."""
    return supercell_bloch_h0(k_vectors, 1, 1, parameters)


def real_space_h0(Lx: int, Ly: int, parameters: TBParameters) -> np.ndarray:
    """One-body matrix on an ``Lx`` by ``Ly`` periodic torus."""
    return supercell_bloch_h0(np.zeros((1, 2)), Lx, Ly, parameters)[0].real


def k_from_path_coordinate(coordinate: np.ndarray) -> np.ndarray:
    """Map equal-width path coordinates onto the fixed seven-node path."""
    x = np.atleast_1d(np.asarray(coordinate, dtype=float))
    n_segments = len(PATH) - 1
    if np.any(x < 0.0) or np.any(x > n_segments):
        raise ValueError(f"path coordinate must lie in [0,{n_segments}]")
    segment = np.minimum(np.floor(x).astype(int), n_segments - 1)
    fraction = x - segment
    start = np.asarray([HIGH_SYMMETRY_POINTS[name] for name in PATH[:-1]])
    stop = np.asarray([HIGH_SYMMETRY_POINTS[name] for name in PATH[1:]])
    return start[segment] + fraction[:, None] * (stop[segment] - start[segment])


def kpath(n_per_segment: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return vectors, coordinate, and ticks for equal-width path segments."""
    if n_per_segment <= 0:
        raise ValueError("n_per_segment must be positive")
    n_segments = len(PATH) - 1
    coordinate = np.linspace(0.0, float(n_segments), n_per_segment * n_segments + 1)
    return k_from_path_coordinate(coordinate), coordinate, np.arange(len(PATH), dtype=float)
