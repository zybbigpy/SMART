from __future__ import annotations

from pathlib import Path

import numpy as np

from .high_symmetry import (
    exact_mesh_path,
    path_distances,
    reciprocal_basis_from_mesh,
)


def _to_mev(values: np.ndarray, energy_unit: str) -> np.ndarray:
    if energy_unit == "eV":
        return 1000.0 * np.asarray(values)
    if energy_unit == "meV":
        return np.asarray(values)
    raise ValueError(f"Unsupported energy unit {energy_unit!r}")


def plot_exact_mesh_bands(
    eigenvalues: np.ndarray,
    k_integer: np.ndarray,
    k_vectors_nm_inv: np.ndarray,
    mesh_shape: tuple[int, int],
    path_fractional: np.ndarray,
    path_labels: list[str],
    outpath: Path,
    data_path: Path,
    *,
    energy_unit: str,
    title: str,
) -> dict[str, object]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, fractional, ticks, tick_labels = exact_mesh_path(
        k_integer,
        mesh_shape,
        path_fractional,
        path_labels,
    )
    all_bands_mev = _to_mev(eigenvalues, energy_unit)
    reference_mev = float(np.min(all_bands_mev))
    path_bands_mev = all_bands_mev[rows] - reference_mev
    basis = reciprocal_basis_from_mesh(k_integer, k_vectors_nm_inv, mesh_shape)
    x = path_distances(fractional, basis)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.4, 4.4))
    for band in range(path_bands_mev.shape[1]):
        axis.plot(
            x,
            path_bands_mev[:, band],
            color="#174a7c",
            marker="o",
            markersize=3.0,
            linewidth=0.9,
        )
    for tick in ticks:
        axis.axvline(x[tick], color="0.78", linewidth=0.7)
    axis.set_xticks([x[tick] for tick in ticks], tick_labels)
    axis.set_xlim(x[0], x[-1])
    axis.set_ylabel("Energy - global band minimum [meV]")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(outpath, dpi=220)
    plt.close(figure)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        data_path,
        source_row_indices=rows,
        path_fractional=fractional,
        path_distance_nm_inv=x,
        path_bands_mev=path_bands_mev,
        global_band_minimum_mev=np.asarray(reference_mev),
        tick_indices=np.asarray(ticks, dtype=int),
    )
    return {
        "figure": str(outpath),
        "data": str(data_path),
        "source_row_indices": rows.tolist(),
        "path_fractional": fractional.tolist(),
        "path_distance_nm_inv": x.tolist(),
        "path_labels": path_labels,
        "global_band_minimum_mev": reference_mev,
    }
