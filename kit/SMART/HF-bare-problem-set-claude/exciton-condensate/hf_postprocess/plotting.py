from __future__ import annotations

from pathlib import Path

import numpy as np

from .artifacts import HFRunArtifact
from .path import select_positive_radial_cut


def _to_mev(values: np.ndarray | float, energy_unit: str) -> np.ndarray:
    if energy_unit == "eV":
        return 1000.0 * np.asarray(values)
    if energy_unit == "meV":
        return np.asarray(values)
    raise ValueError(f"Unsupported energy unit {energy_unit!r}")


def extract_band_cut(
    artifact: HFRunArtifact,
    momentum_window: tuple[float, float],
    *,
    tolerance: float,
) -> dict[str, np.ndarray | str]:
    if artifact.eigenvalues.shape[1] != 2:
        raise ValueError("Exciton bands must have exactly two active states")
    coordinate_key = (
        "k_radius_nm_inv"
        if "k_radius_nm_inv" in artifact.extra_arrays
        else "k_vectors_nm_inv"
    )
    if coordinate_key in artifact.extra_arrays:
        if len(artifact.extra_arrays[coordinate_key]) != artifact.eigenvalues.shape[0]:
            raise ValueError(f"{coordinate_key} length does not match saved bands")
    rows, momentum, mode = select_positive_radial_cut(
        artifact.extra_arrays,
        momentum_window,
        tolerance=tolerance,
    )
    chemical_potential_mev = float(
        _to_mev(artifact.chemical_potential, artifact.metadata["energy_unit"])
    )
    eigenvalues_mev = np.sort(
        _to_mev(artifact.eigenvalues[rows], artifact.metadata["energy_unit"]),
        axis=1,
    )
    record: dict[str, np.ndarray | str] = {
        "source_row_indices": rows,
        "momentum_nm_inv": momentum,
        "lower_mev": eigenvalues_mev[:, 0] - chemical_potential_mev,
        "upper_mev": eigenvalues_mev[:, 1] - chemical_potential_mev,
        "path_mode": mode,
    }

    if "h_diagonal" in artifact.extra_arrays:
        diagonal = np.asarray(artifact.extra_arrays["h_diagonal"])
        if diagonal.shape != artifact.rho.shape:
            raise ValueError("h_diagonal must have shape [Nk,2,2]")
        diagonal_mev = _to_mev(
            np.diagonal(diagonal[rows], axis1=-2, axis2=-1).real,
            artifact.metadata["energy_unit"],
        )
        record["diagonal_e_mev"] = diagonal_mev[:, 0] - chemical_potential_mev
        record["diagonal_h_mev"] = diagonal_mev[:, 1] - chemical_potential_mev

    if "mean_field_hamiltonian" in artifact.extra_arrays:
        mean_field = np.asarray(artifact.extra_arrays["mean_field_hamiltonian"])
        if mean_field.shape != artifact.rho.shape:
            raise ValueError("mean_field_hamiltonian must have shape [Nk,2,2]")
        record["delta_abs_mev"] = np.abs(
            _to_mev(mean_field[rows, 0, 1], artifact.metadata["energy_unit"])
        )
    return record


def save_band_cut(record: dict[str, np.ndarray | str], path: Path) -> None:
    arrays = {
        key: value
        for key, value in record.items()
        if isinstance(value, np.ndarray)
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def plot_representative_bands(
    records: dict[str, dict[str, np.ndarray | str]],
    metadata: dict[str, dict],
    outpath: Path,
    *,
    momentum_window: tuple[float, float],
    energy_window: tuple[float, float],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(records)
    columns = 2
    rows = (len(labels) + columns - 1) // columns
    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(9.0, 3.3 * rows),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    for axis, label in zip(axes.flat, labels):
        record = records[label]
        momentum = np.asarray(record["momentum_nm_inv"])
        axis.plot(momentum, record["lower_mev"], color="#1f77b4", linewidth=1.8, label="lower")
        axis.plot(momentum, record["upper_mev"], color="#d62728", linewidth=1.8, label="upper")
        if "diagonal_e_mev" in record:
            axis.plot(
                momentum,
                record["diagonal_e_mev"],
                color="0.35",
                linewidth=1.0,
                linestyle="--",
                label="diagonal e",
            )
            axis.plot(
                momentum,
                record["diagonal_h_mev"],
                color="0.55",
                linewidth=1.0,
                linestyle="--",
                label="diagonal h",
            )
        axis.axhline(0.0, color="black", linewidth=0.7)
        details = metadata[label]
        title_parts = [label]
        if "mu_ex_mev" in details:
            title_parts.append(rf"$\mu_{{ex}}={details['mu_ex_mev']:g}$ meV")
        if "temperature_kelvin" in details:
            title_parts.append(rf"$T={details['temperature_kelvin']:g}$ K")
        axis.set_title(", ".join(title_parts))
        axis.set_xlim(*momentum_window)
        axis.set_ylim(*energy_window)
        axis.set_ylabel(r"$E-\mu$ [meV]")
    for axis in axes[-1]:
        axis.set_xlabel(r"$k$ [nm$^{-1}$]")
    for axis in axes.flat[len(labels) :]:
        axis.set_visible(False)
    axes.flat[0].legend(loc="upper right", fontsize=8)
    figure.savefig(outpath, dpi=220)
    plt.close(figure)
