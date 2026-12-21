"""Shared, plotting-independent helpers for the R3G postprocessor.

Everything here works on the saved on-mesh eigen-decomposition only. The
mean-field Hamiltonian is rebuilt exactly as ``H(k) = U(k) diag(E(k)) U(k)^dagger``
from ``bands.npz``; nothing is interpolated or recomputed from a model.
"""

from __future__ import annotations

import numpy as np


DIM = 24
ORBITAL_DIM = 6
# Storage order of the six layer-sublattice orbitals (problem.md Sections 4-5).
ORBITAL_LABELS = ("A_1", "B_3", "B_1", "A_2", "B_2", "A_3")

FLAVOR_LABELS = ("K up", "K' up", "K down", "K' down")
FLAVOR_SLICES = {
    label: slice(ORBITAL_DIM * index, ORBITAL_DIM * (index + 1))
    for index, label in enumerate(FLAVOR_LABELS)
}
FLAVOR_TEX = {
    "K up": r"K$\uparrow$",
    "K' up": r"K$'\uparrow$",
    "K down": r"K$\downarrow$",
    "K' down": r"K$'\downarrow$",
}
FLAVOR_COLORS = {
    "K up": "#1f77b4",
    "K' up": "#d62728",
    "K down": "#2ca02c",
    "K' down": "#9467bd",
}
# (spin, valley) of each flavor index; valley 0 = K, 1 = K'.
FLAVOR_SPIN_VALLEY = ((0, 0), (0, 1), (1, 0), (1, 1))


def use_style() -> None:
    """Arial text, Computer Modern math, small APS-like sizes."""

    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 0.9,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def to_mev(values, energy_unit: str) -> np.ndarray:
    if energy_unit == "eV":
        return 1000.0 * np.asarray(values, dtype=float)
    if energy_unit == "meV":
        return np.asarray(values, dtype=float)
    raise ValueError(f"Unsupported energy unit {energy_unit!r}")


def check_r3g_shapes(artifact) -> None:
    if artifact.eigenvalues.shape[1] != DIM:
        raise ValueError("R3G eigenvalues must have shape [Nk,24]")
    if "k_vectors_angstrom_inv" not in artifact.extra_arrays:
        raise ValueError("extra_arrays.npz is missing k_vectors_angstrom_inv")
    if len(artifact.extra_arrays["k_vectors_angstrom_inv"]) != artifact.eigenvalues.shape[0]:
        raise ValueError("k_vectors_angstrom_inv length does not match saved bands")


def state_label(artifact, label: str) -> str:
    converged = bool(artifact.metadata.get("converged", False))
    return label if converged else f"{label} (unconverged)"


def saved_hamiltonian_mev(artifact) -> np.ndarray:
    """Exact on-mesh H(k) = U diag(E) U^dagger in meV, Hermitized."""

    energies = to_mev(artifact.eigenvalues, artifact.metadata["energy_unit"])
    vectors = artifact.eigenvectors
    h = np.einsum("kan,kn,kbn->kab", vectors, energies, vectors.conj(), optimize=True)
    return 0.5 * (h + np.conj(np.swapaxes(h, 1, 2)))


def flavor_sectors(h_mev: np.ndarray, tolerance_mev: float) -> list[tuple[int, ...]]:
    """Group the four flavors into blocks that H actually couples.

    Two flavors share a sector when ``max_k ||H_{ff'}(k)||_F > tolerance``.
    A flavor-diagonal state gives four one-flavor sectors; a spin-diagonal
    IVC state gives two (K s, K' s) sectors; a fully mixed state gives one.
    """

    parent = list(range(4))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for f in range(4):
        for g in range(f + 1, 4):
            block = h_mev[:, FLAVOR_SLICES[FLAVOR_LABELS[f]], FLAVOR_SLICES[FLAVOR_LABELS[g]]]
            if np.max(np.linalg.norm(block, axis=(1, 2))) > tolerance_mev:
                parent[find(f)] = find(g)
    groups: dict[int, list[int]] = {}
    for f in range(4):
        groups.setdefault(find(f), []).append(f)
    return [tuple(group) for group in sorted(groups.values())]


def sector_indices(sector: tuple[int, ...]) -> np.ndarray:
    return np.concatenate([np.arange(ORBITAL_DIM * f, ORBITAL_DIM * (f + 1)) for f in sector])


def _degenerate_average(values: np.ndarray, energies: np.ndarray, tolerance: float) -> np.ndarray:
    """Average ``values[k, n, ...]`` over exactly degenerate groups of ``energies[k, n]``.

    Weights of individual eigenvectors inside a degenerate subspace are gauge
    dependent; their group average is not.
    """

    out = values.copy()
    nk, nb = energies.shape
    for k in range(nk):
        start = 0
        while start < nb:
            stop = start + 1
            while stop < nb and energies[k, stop] - energies[k, stop - 1] <= tolerance:
                stop += 1
            if stop - start > 1:
                out[k, start:stop] = values[k, start:stop].mean(axis=0)
            start = stop
    return out


def sector_bands(rho: np.ndarray, h_mev: np.ndarray, sectors, degeneracy_tolerance_mev: float) -> list[dict]:
    """Diagonalize each flavor sector of H separately.

    Returns, per sector, sorted energies [Nk,n], gauge-invariant flavor weights
    [Nk,n,4] and occupations <v|rho|v> [Nk,n] (both degenerate-averaged).
    Bands of decoupled sectors may cross freely, so drawing each sector's
    sorted bands as lines no longer produces false avoided crossings.
    """

    out = []
    for sector in sectors:
        idx = sector_indices(sector)
        block = h_mev[:, idx[:, None], idx[None, :]]
        energies, vectors = np.linalg.eigh(block)
        weights = np.zeros(energies.shape + (4,))
        for position, f in enumerate(sector):
            part = slice(ORBITAL_DIM * position, ORBITAL_DIM * (position + 1))
            weights[:, :, f] = np.sum(np.abs(vectors[:, part, :]) ** 2, axis=1)
        rho_block = rho[:, idx[:, None], idx[None, :]]
        occupations = np.real(np.einsum("kan,kab,kbn->kn", vectors.conj(), rho_block, vectors, optimize=True))
        weights = _degenerate_average(weights, energies, degeneracy_tolerance_mev)
        occupations = _degenerate_average(occupations, energies, degeneracy_tolerance_mev)
        out.append(
            {
                "flavors": sector,
                "energies_mev": energies,
                "flavor_weights": weights,
                "occupations": occupations,
            }
        )
    return out


def sector_name(sector: tuple[int, ...]) -> str:
    return " + ".join(FLAVOR_LABELS[f] for f in sector)


def sector_tex(sector: tuple[int, ...]) -> str:
    return r"$\oplus$".join(FLAVOR_TEX[FLAVOR_LABELS[f]] for f in sector)


def blend_colors(weights: np.ndarray) -> np.ndarray:
    """RGB colour from flavor weights [...,4] (weights renormalized to sum 1)."""

    from matplotlib.colors import to_rgb

    palette = np.array([to_rgb(FLAVOR_COLORS[label]) for label in FLAVOR_LABELS])
    norm = np.clip(weights.sum(axis=-1, keepdims=True), 1.0e-12, None)
    return np.clip((weights / norm) @ palette, 0.0, 1.0)


def nearest_neighbor_spacing(k: np.ndarray) -> float:
    sample = k[: min(len(k), 64)]
    distances = np.linalg.norm(sample[:, None, :] - k[None, :, :], axis=2)
    distances[distances < 1.0e-12] = np.inf
    return float(distances.min())


def rotation_map(k: np.ndarray, angle_rad: float, tolerance: float) -> np.ndarray | None:
    """Index map k -> R k on the saved mesh, or None if the mesh is not closed."""

    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rotated = k @ np.array([[c, -s], [s, c]]).T
    try:
        from scipy.spatial import cKDTree

        distance, index = cKDTree(k).query(rotated)
    except ImportError:  # pragma: no cover - SciPy is part of the benchmark environment
        d = np.linalg.norm(rotated[:, None, :] - k[None, :, :], axis=2)
        index = np.argmin(d, axis=1)
        distance = d[np.arange(len(k)), index]
    if np.max(distance) > tolerance:
        return None
    return np.asarray(index)
