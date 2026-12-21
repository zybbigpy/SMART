from __future__ import annotations

from pathlib import Path

import numpy as np

from .artifacts import HFRunArtifact


PATH_ARRAYS = (
    "path_coordinate",
    "path_k_vectors",
    "path_eigenvalues",
    "path_spin_z",
    "path_tick_positions",
)


def plot_path_spectrum(
    artifact: HFRunArtifact,
    outpath: Path,
    *,
    labels: list[str],
    energy_window: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Plot solver-supplied path eigenvalues, colored by saved spin-z weight."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    missing = [name for name in PATH_ARRAYS if name not in artifact.extra_arrays]
    if missing:
        raise ValueError(f"missing path arrays: {missing}")
    coordinate = np.asarray(artifact.extra_arrays["path_coordinate"], dtype=float)
    vectors = np.asarray(artifact.extra_arrays["path_k_vectors"], dtype=float)
    energies = np.asarray(artifact.extra_arrays["path_eigenvalues"], dtype=float)
    spin_z = np.asarray(artifact.extra_arrays["path_spin_z"], dtype=float)
    ticks = np.asarray(artifact.extra_arrays["path_tick_positions"], dtype=float)
    if vectors.shape != (len(coordinate), 2):
        raise ValueError("path_k_vectors has incompatible shape")
    if energies.ndim != 2 or energies.shape[0] != len(coordinate):
        raise ValueError("path_eigenvalues has incompatible shape")
    if spin_z.shape != energies.shape:
        raise ValueError("path_spin_z must match path_eigenvalues")
    if len(labels) != len(ticks):
        raise ValueError("path label and tick counts differ")

    shifted = energies - artifact.chemical_potential
    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.0, 4.6))
    for band in range(shifted.shape[1]):
        axis.plot(coordinate, shifted[:, band], color="0.75", linewidth=0.6, zorder=1)
        axis.scatter(
            coordinate,
            shifted[:, band],
            c=spin_z[:, band],
            cmap="coolwarm",
            vmin=-0.5,
            vmax=0.5,
            s=4,
            linewidths=0,
            zorder=2,
        )
    for tick in ticks:
        axis.axvline(tick, color="0.85", linewidth=0.7)
    axis.axhline(0.0, color="0.25", linewidth=0.8)
    axis.set_xticks(ticks, labels)
    axis.set_xlim(float(coordinate[0]), float(coordinate[-1]))
    if energy_window is not None:
        axis.set_ylim(*energy_window)
    axis.set_ylabel(r"$E-\mu$ [$|t_1|$]")
    axis.set_title(artifact.metadata["run_label"])
    figure.tight_layout()
    figure.savefig(outpath, dpi=220)
    plt.close(figure)
    return {
        "figure": str(outpath),
        "path_points": int(len(coordinate)),
        "bands": int(energies.shape[1]),
        "path_start": vectors[0].tolist(),
        "path_stop": vectors[-1].tolist(),
    }


def plot_site_order(artifact: HFRunArtifact, outpath: Path) -> dict[str, object]:
    """Plot saved local charge and in-plane spin arrows without classification."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extra = artifact.extra_arrays
    required = ("site_positions", "site_sublattice", "site_charge", "site_spin")
    missing = [name for name in required if name not in extra]
    if missing:
        raise ValueError(f"missing site-order arrays: {missing}")
    position = np.asarray(extra["site_positions"], dtype=float)
    sublattice = np.asarray(extra["site_sublattice"], dtype=int)
    charge = np.asarray(extra["site_charge"], dtype=float)
    spin = np.asarray(extra["site_spin"], dtype=float)
    if position.shape != (len(charge), 2) or spin.shape != (len(charge), 3):
        raise ValueError("site arrays have incompatible shapes")

    colors = np.asarray(["#777777", "#1677b8", "#d1493f"])[sublattice]
    sizes = 35.0 + 90.0 * np.clip(charge, 0.0, None)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.4, 5.0))
    axis.scatter(position[:, 0], position[:, 1], s=sizes, c=colors, edgecolors="white")
    axis.quiver(
        position[:, 0],
        position[:, 1],
        spin[:, 0],
        spin[:, 1],
        spin[:, 2],
        cmap="coolwarm",
        clim=(-0.5, 0.5),
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.009,
    )
    axis.set_aspect("equal")
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_title(f"{artifact.metadata['run_label']}: saved site fields")
    figure.tight_layout()
    figure.savefig(outpath, dpi=220)
    plt.close(figure)
    return {"figure": str(outpath), "sites": int(len(charge))}
