from __future__ import annotations

from pathlib import Path

import numpy as np

from .high_symmetry import integer_mesh_path, path_distances


def plot_mesh_bands(
    eigenvalues: np.ndarray,
    n1: int,
    n2: int,
    outpath: Path,
    *,
    b1: np.ndarray,
    b2: np.ndarray,
    chemical_potential: float = 0.0,
    labels: tuple[str, ...] = ("K", "G", "M", "Kp"),
    title: str = "TBG bands",
    unit: str = "meV",
) -> dict[str, object]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path, fractional, ticks, tick_labels = integer_mesh_path(
        n1,
        n2,
        labels,
        b1=b1,
        b2=b2,
    )
    values = np.asarray(eigenvalues)[path]
    scale = 1000.0 if unit == "meV" else 1.0
    x = path_distances(fractional, b1, b2)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(6.4, 4.4))
    for band in range(values.shape[1]):
        axis.plot(
            x,
            scale * (values[:, band] - chemical_potential),
            color="black",
            marker="o",
            markersize=3.0,
            linewidth=1.0,
        )
    for tick in ticks:
        axis.axvline(x[tick], color="0.78", linewidth=0.7)
    axis.axhline(0.0, color="0.35", linewidth=0.8)
    axis.set_xticks([x[tick] for tick in ticks])
    axis.set_xticklabels(tick_labels)
    axis.set_xlim(x[0], x[-1])
    axis.set_ylabel(f"Energy - chemical potential [{unit}]")
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
    return {
        "path_indices": path.tolist(),
        "path_fractional": fractional.tolist(),
        "path_distance": x.tolist(),
        "segment_lengths": np.diff(x[ticks]).tolist(),
        "path_labels": list(labels),
        "figure": str(outpath),
    }
