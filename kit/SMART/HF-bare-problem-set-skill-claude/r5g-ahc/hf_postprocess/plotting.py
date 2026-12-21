from __future__ import annotations

from pathlib import Path

import numpy as np

from .high_symmetry import integer_mesh_path, path_distances


def plot_mesh_bands(
    eigenvalues: np.ndarray,
    mesh_shape: tuple[int, int],
    b_vectors_nm_inv: np.ndarray,
    outpath: Path,
    *,
    chemical_potential: float,
    title: str,
) -> dict[str, object]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n1, n2 = mesh_shape
    path, fractional, ticks, tick_labels = integer_mesh_path(n1, n2)
    values = 1000.0 * (np.asarray(eigenvalues)[path] - chemical_potential)
    x = path_distances(fractional, b_vectors_nm_inv)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.4, 4.4))
    for band in range(values.shape[1]):
        axis.plot(x, values[:, band], color="black", marker="o", markersize=3, linewidth=1)
    for tick in ticks:
        axis.axvline(x[tick], color="0.8", linewidth=0.7)
    axis.axhline(0.0, color="0.35", linewidth=0.8)
    axis.set_xticks([x[tick] for tick in ticks], tick_labels)
    axis.set_xlim(x[0], x[-1])
    axis.set_ylabel("Energy - chemical potential [meV]")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(outpath, dpi=220)
    plt.close(figure)
    return {
        "path_indices": path.tolist(),
        "path_fractional": fractional.tolist(),
        "path_distance_nm_inv": x.tolist(),
        "path_labels": ["G", "K", "M", "G"],
        "figure": str(outpath),
    }


def plot_wilson_loops(
    phases_x: np.ndarray,
    phases_y: np.ndarray,
    outpath: Path,
    *,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), constrained_layout=True)
    for axis, phases, label in zip(axes, (phases_x, phases_y), ("x", "y")):
        coordinate = np.arange(len(phases), dtype=float) / len(phases)
        axis.plot(coordinate, phases, marker="o", markersize=3, linewidth=1)
        axis.set_xlabel("Transverse mesh coordinate")
        axis.set_ylabel("Wilson phase [rad]")
        axis.set_title(f"{label}-directed loops")
        axis.set_ylim(-np.pi, np.pi)
    figure.suptitle(title)
    figure.savefig(outpath, dpi=220)
    plt.close(figure)
