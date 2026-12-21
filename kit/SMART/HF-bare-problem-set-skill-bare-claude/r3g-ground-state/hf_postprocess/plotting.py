"""HF band plots on exact saved-mesh line cuts.

Improvements over the original single two-panel ky=0 plot:

* H(k) is rebuilt exactly from the saved eigenpairs and diagonalized per
  coupled flavor sector, so bands of decoupled flavors cross instead of
  being joined by sorted-eigenvalue kinks;
* flavor colours are degenerate-subspace averaged (gauge invariant) and
  blended continuously, so valley-coherent bands show mixed colour;
* several exact line cuts through the valley centre (default ky=0 and kx=0;
  the C3-related directions are not equivalent to their negatives);
* a zoom panel around the chemical potential with occupation markers
  (face opacity = occupation: filled = occupied, open = empty).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .artifacts import HFRunArtifact
from .common import (
    FLAVOR_COLORS,
    FLAVOR_LABELS,
    FLAVOR_SLICES,
    FLAVOR_TEX,
    blend_colors,
    check_r3g_shapes,
    flavor_sectors,
    saved_hamiltonian_mev,
    sector_bands,
    sector_name,
    state_label,
    to_mev,
    use_style,
)
from .path import exact_line_path

__all__ = [
    "FLAVOR_COLORS",
    "FLAVOR_SLICES",
    "flavor_weights",
    "plot_band_cuts",
    "plot_ky_zero_bands",
]


def _to_mev(values, energy_unit: str) -> np.ndarray:  # kept for backward compatibility
    return to_mev(values, energy_unit)


def flavor_weights(eigenvectors: np.ndarray) -> dict[str, np.ndarray]:
    """Raw per-eigenvector flavor weights (not degenerate averaged)."""

    vectors = np.asarray(eigenvectors)
    if vectors.ndim != 3 or vectors.shape[1:] != (24, 24):
        raise ValueError("R3G eigenvectors must have shape [Nk,24,24]")
    return {
        label: np.sum(np.abs(vectors[:, basis_slice, :]) ** 2, axis=1)
        for label, basis_slice in FLAVOR_SLICES.items()
    }


def _cut_axis_label(angle_deg: float) -> str:
    angle = float(angle_deg) % 360.0
    if np.isclose(angle, 0.0) or np.isclose(angle, 180.0):
        return r"$k_x$ (Å$^{-1}$),  $k_y=0$"
    if np.isclose(angle, 90.0) or np.isclose(angle, 270.0):
        return r"$k_y$ (Å$^{-1}$),  $k_x=0$"
    return rf"$k_\parallel$ (Å$^{{-1}}$) along {angle:g}°"


def _draw_sector_lines(axis, coordinate, sectors_on_cut, linewidth: float) -> None:
    from matplotlib.collections import LineCollection

    for order, sector in enumerate(sectors_on_cut):
        energies = sector["energies_mev"]
        colors = blend_colors(sector["flavor_weights"])
        width = linewidth * (1.0 + 0.55 * (len(sectors_on_cut) - 1 - order))  # degenerate sectors stay visible
        for band in range(energies.shape[1]):
            points = np.column_stack([coordinate, energies[:, band]])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            segment_colors = 0.5 * (colors[:-1, band] + colors[1:, band])
            axis.add_collection(LineCollection(segments, colors=segment_colors, linewidths=width, capstyle="round"))


def _draw_occupation_markers(axis, coordinate, sectors_on_cut, window) -> None:
    for sector in sectors_on_cut:
        energies = sector["energies_mev"]
        colors = blend_colors(sector["flavor_weights"])
        occupations = np.clip(sector["occupations"], 0.0, 1.0)
        x = np.repeat(coordinate[:, None], energies.shape[1], axis=1)
        inside = (energies >= window[0]) & (energies <= window[1])
        face = np.concatenate([colors[inside], occupations[inside][:, None]], axis=1)  # opacity = occupation
        edge = np.concatenate([colors[inside], np.ones((int(inside.sum()), 1))], axis=1)
        axis.scatter(x[inside], energies[inside], s=9, facecolors=face, edgecolors=edge, linewidths=0.6, zorder=3)


def plot_band_cuts(
    artifact: HFRunArtifact,
    outpath: Path,
    data_path: Path,
    *,
    label: str,
    coordinate_tolerance: float,
    energy_window_mev: tuple[float, float],
    zoom_window_mev: tuple[float, float] = (-20.0, 20.0),
    line_angles_deg: tuple[float, ...] = (0.0, 90.0),
    degeneracy_tolerance_mev: float = 1.0e-6,
    sector_tolerance_mev: float = 1.0e-3,
) -> dict[str, object]:
    use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    check_r3g_shapes(artifact)
    k = artifact.extra_arrays["k_vectors_angstrom_inv"]
    energy_unit = artifact.metadata["energy_unit"]
    mu_mev = float(to_mev(artifact.chemical_potential, energy_unit))

    h_mev = saved_hamiltonian_mev(artifact)
    sectors = flavor_sectors(h_mev, sector_tolerance_mev)

    cuts = []
    for angle in line_angles_deg:
        try:
            rows, coordinate = exact_line_path(k, angle_deg=float(angle), tolerance=coordinate_tolerance)
        except ValueError:
            if np.isclose(float(angle), 0.0):
                raise
            continue
        cuts.append((float(angle), rows, coordinate))

    figure, axes = plt.subplots(
        len(cuts), 2, figsize=(7.0, 2.45 * len(cuts)), squeeze=False, constrained_layout=True,
        gridspec_kw={"width_ratios": [1.0, 1.0]},
    )
    data: dict[str, np.ndarray] = {}
    record_cuts = []
    for row, (angle, rows, coordinate) in enumerate(cuts):
        h_cut = h_mev[rows]
        on_cut = sector_bands(artifact.rho[rows], h_cut, sectors, degeneracy_tolerance_mev)
        for sector in on_cut:
            sector["energies_mev"] = sector["energies_mev"] - mu_mev

        wide, zoom = axes[row]
        _draw_sector_lines(wide, coordinate, on_cut, linewidth=0.9)
        _draw_sector_lines(zoom, coordinate, on_cut, linewidth=0.9)
        _draw_occupation_markers(zoom, coordinate, on_cut, zoom_window_mev)
        for axis, window in ((wide, energy_window_mev), (zoom, zoom_window_mev)):
            axis.axhline(0.0, color="0.45", linestyle=(0, (3, 2)), linewidth=0.6, zorder=0)
            axis.set_xlim(coordinate[0], coordinate[-1])
            axis.set_ylim(*window)
            axis.set_xlabel(_cut_axis_label(angle))
        wide.set_ylabel(r"$E-\mu$ (meV)")
        wide.text(0.5, 0.96, state_label(artifact, label), transform=wide.transAxes, ha="center", va="top")
        zoom.text(0.5, 0.96, "near $\\mu$", transform=zoom.transAxes, ha="center", va="top", color="0.3")

        key = f"cut{angle:g}"
        data[f"{key}_source_row_indices"] = rows
        data[f"{key}_coordinate_angstrom_inv"] = coordinate
        sector_records = []
        for index, sector in enumerate(on_cut):
            data[f"{key}_sector{index}_energies_minus_mu_mev"] = sector["energies_mev"]
            data[f"{key}_sector{index}_flavor_weights"] = sector["flavor_weights"]
            data[f"{key}_sector{index}_occupations"] = sector["occupations"]
            sector_records.append({"index": index, "flavors": sector_name(sector["flavors"])})
        record_cuts.append(
            {"angle_deg": angle, "source_row_indices": rows.tolist(), "coordinate_angstrom_inv": coordinate.tolist(), "sectors": sector_records}
        )

    handles = [Line2D([], [], color=FLAVOR_COLORS[name], lw=1.4, label=FLAVOR_TEX[name]) for name in FLAVOR_LABELS]
    handles.append(Line2D([], [], ls="", marker="o", ms=3.5, mfc="0.3", mec="0.3", label="occupied"))
    handles.append(Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", mec="0.3", label="empty"))
    axes[0, 0].legend(handles=handles[:4], loc="lower center", ncol=2, frameon=False, handlelength=1.4, columnspacing=1.0)
    axes[0, 1].legend(handles=handles[4:], loc="lower center", ncol=2, frameon=False, handletextpad=0.3)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(outpath, dpi=300)
    plt.close(figure)

    # Backward-compatible ky=0 arrays (global sorted bands, raw eigenvector weights).
    rows0, kx0 = exact_line_path(k, angle_deg=0.0, tolerance=coordinate_tolerance)
    raw = flavor_weights(artifact.eigenvectors[rows0])
    data.update(
        source_row_indices=rows0,
        kx_angstrom_inv=kx0,
        bands_minus_mu_mev=to_mev(artifact.eigenvalues[rows0], energy_unit) - mu_mev,
        flavor_weight_K_up=raw["K up"],
        flavor_weight_Kp_up=raw["K' up"],
        flavor_weight_K_down=raw["K down"],
        flavor_weight_Kp_down=raw["K' down"],
    )
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_path, **data)
    return {
        "figure": str(outpath),
        "data": str(data_path),
        "chemical_potential_mev": mu_mev,
        "flavor_sectors": [sector_name(sector) for sector in sectors],
        "cuts": record_cuts,
        # kept for older readers
        "source_row_indices": rows0.tolist(),
        "kx_angstrom_inv": kx0.tolist(),
    }


def plot_ky_zero_bands(
    artifact: HFRunArtifact,
    k_vectors_angstrom_inv: np.ndarray,
    outpath: Path,
    data_path: Path,
    *,
    coordinate_tolerance: float,
    energy_window_mev: tuple[float, float],
    title: str,
    **options,
) -> dict[str, object]:
    """Backward-compatible entry point; ``title`` is used only as the state label."""

    if len(k_vectors_angstrom_inv) != artifact.eigenvalues.shape[0]:
        raise ValueError("k_vectors_angstrom_inv length does not match saved bands")
    label = title.split(":")[0]
    return plot_band_cuts(
        artifact,
        outpath,
        data_path,
        label=label,
        coordinate_tolerance=coordinate_tolerance,
        energy_window_mev=energy_window_mev,
        **options,
    )
