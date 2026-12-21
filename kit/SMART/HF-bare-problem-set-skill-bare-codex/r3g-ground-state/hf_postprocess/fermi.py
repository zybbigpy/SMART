"""Total and flavor-resolved Fermi-surface plots on the saved mesh.

At zero or low temperature the saved occupations are (almost) all 0 or 1, so a
"Fermi-surface weight" such as ``1-|2f-1|`` vanishes except on degenerate or
thermally smeared points and must not be used. The Fermi sea is shown instead by
the carrier density per saved k point,

    n(k) - n_ref = Tr rho(k) - n_ref,          n_f(k) - n_ref/4 = Tr_f rho(k) - n_ref/4,

whose boundary is the Fermi surface, and the Fermi contours are drawn as the
level set E_n(k) = mu of every band of every coupled flavor sector (bands are
obtained from the exact on-mesh H(k); the contour line is linear
interpolation of energies between saved points and is a guide to the eye).
Partially occupied saved states (``partial_floor < f < 1 - partial_floor``:
degenerate shells at mu, or thermal smearing at T > 0) are marked, and a
pocket whose band extremum is pinned at mu without crossing it (so it has
no level set E_n(k) = mu) is marked with open circles in the flavor panel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import (
    FLAVOR_COLORS,
    FLAVOR_LABELS,
    FLAVOR_SLICES,
    FLAVOR_TEX,
    blend_colors,
    check_r3g_shapes,
    flavor_sectors,
    saved_hamiltonian_mev,
    nearest_neighbor_spacing,
    sector_bands,
    sector_name,
    sector_tex,
    state_label,
    to_mev,
    use_style,
)


def _triangulation(k: np.ndarray, spacing: float):
    import matplotlib.tri as mtri

    tri = mtri.Triangulation(k[:, 0], k[:, 1])
    vertices = k[tri.triangles]
    edges = np.linalg.norm(vertices - np.roll(vertices, 1, axis=1), axis=2)
    tri.set_mask(edges.max(axis=1) > 1.6 * spacing)
    return tri


def _carrier_text(value: float) -> str:
    return "0" if abs(value) < 0.05 else f"{value:+.1f}"


def _marker_area(spacing: float, half_extent: float, axis_inches: float, fill: float) -> float:
    diameter_pt = fill * spacing / (2.0 * half_extent) * axis_inches * 72.0
    return float(diameter_pt**2)


def _inset_colorbar(figure, axis, mappable, title: str, ticks=None, fmt=None, color="k"):
    """Equal-size horizontal colour key inside the panel, bottom-right, no box."""

    cax = axis.inset_axes([0.58, 0.085, 0.36, 0.035])
    if ticks is None:
        lo, hi = mappable.norm.vmin, mappable.norm.vmax
        ticks = [lo, 0.5 * (lo + hi), hi]
    bar = figure.colorbar(mappable, cax=cax, orientation="horizontal", ticks=ticks, format=fmt)
    bar.outline.set_linewidth(0.4)
    cax.tick_params(labelsize=5.5, length=1.5, width=0.4, direction="out", top=False, pad=1, colors=color)
    cax.set_title(title, fontsize=6.2, pad=1.5, color=color)
    return bar


def _keys_cover_data(figure, keyed_axes, margin: float) -> bool:
    """True if any in-panel key (legend, inset colour bar) covers a data point."""

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis, keys, points in keyed_axes:
        if len(points) == 0:
            continue
        to_data = axis.transData.inverted()
        for key in keys:
            if key is None:
                continue
            box = key.get_tightbbox(renderer).transformed(to_data)
            inside = (
                (points[:, 0] > box.x0 - margin) & (points[:, 0] < box.x1 + margin)
                & (points[:, 1] > box.y0 - margin) & (points[:, 1] < box.y1 + margin)
            )
            if np.any(inside):
                return True
    return False


def _clear_keys(
    figure, axes, keyed_axes, half_extent: float, margin: float, top_of_data: float,
    step: float = 1.05, tries: int = 16, top_room: float = 0.12,
) -> tuple[float, float]:
    """Keep the keys at their corners and move/widen the view until they cover no data.

    First the window is shifted down (data move up, marker sizes unchanged) as
    long as the top of the data stays ``top_room`` (axes fraction) below the
    top edge, where the panel labels sit. Only then is the view widened;
    marker areas were sized to the mesh spacing in display units, so they are
    rescaled with it. Returns (half_extent, vertical centre).
    """

    from matplotlib.collections import PathCollection

    centre = 0.0

    def apply():
        for axis in axes:
            axis.set_xlim(-half_extent, half_extent)
            axis.set_ylim(centre - half_extent, centre + half_extent)

    for _ in range(tries):
        if not _keys_cover_data(figure, keyed_axes, margin):
            break
        shift = 0.025 * half_extent
        if top_of_data + margin < centre - shift + half_extent * (1.0 - 2.0 * top_room):
            centre -= shift
        else:
            half_extent *= step
            for axis in axes:
                for collection in axis.collections:
                    if not isinstance(collection, PathCollection):  # scatter markers only
                        continue
                    sizes = collection.get_sizes()
                    if len(sizes):
                        collection.set_sizes(sizes / step**2)
        apply()
    return half_extent, centre


def plot_fermi_surface(
    artifact,
    outpath: Path,
    data_path: Path,
    *,
    label: str,
    reference_filling_per_k: float = 12.0,
    sector_tolerance_mev: float = 1.0e-3,
    degeneracy_tolerance_mev: float = 1.0e-6,
    carrier_floor: float = 1.0e-3,
    draw_contours: bool = True,
    half_extent: float | None = None,
    partial_floor: float = 0.01,
) -> dict[str, object]:
    use_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    check_r3g_shapes(artifact)
    k = np.asarray(artifact.extra_arrays["k_vectors_angstrom_inv"], dtype=float)
    spacing = nearest_neighbor_spacing(k)
    mu_mev = float(to_mev(artifact.chemical_potential, artifact.metadata["energy_unit"]))
    rho = artifact.rho

    carriers_total = np.real(np.einsum("kaa->k", rho)) - reference_filling_per_k
    carriers_flavor = {
        name: np.real(np.einsum("kaa->k", rho[:, sl, sl])) - reference_filling_per_k / 4.0
        for name, sl in FLAVOR_SLICES.items()
    }

    h_mev = saved_hamiltonian_mev(artifact)
    sectors = flavor_sectors(h_mev, sector_tolerance_mev)
    bands = sector_bands(rho, h_mev, sectors, degeneracy_tolerance_mev)

    # Partially occupied saved states: degenerate shells pinned at mu (T = 0)
    # or thermally smeared states (T > 0). A fixed floor keeps the count
    # meaningful at finite temperature, where every state has 0 < f < 1.
    fractional = []
    pinned = []  # sector bands with partial occupation that never cross mu on the mesh
    for index, sector in enumerate(bands):
        occ = sector["occupations"]
        partial = (occ > partial_floor) & (occ < 1.0 - partial_floor)
        ks, ns = np.nonzero(partial)
        for kk, nn in zip(ks, ns):
            fractional.append((int(kk), index, int(nn), float(occ[kk, nn])))
        energies = sector["energies_mev"]
        for band in range(energies.shape[1]):
            values = energies[:, band]
            if values.min() < mu_mev < values.max() or not np.any(partial[:, band]):
                continue
            rows = np.flatnonzero(partial[:, band])
            pinned.append(
                {
                    "sector_index": index,
                    "sector": sector_name(sector["flavors"]),
                    "band_in_sector": band,
                    "k_indices": rows,
                    "carriers": float(np.sum(occ[:, band] - (1.0 if values.max() <= mu_mev else 0.0))),
                    "band_extremum_minus_mu_mev": float(
                        (values.max() if values.max() <= mu_mev else values.min()) - mu_mev
                    ),
                }
            )
    fractional_k = np.array(sorted({item[0] for item in fractional}), dtype=int)

    tri = _triangulation(k, spacing)
    radius = np.linalg.norm(k, axis=1)
    active = np.abs(carriers_total) > carrier_floor
    for values in carriers_flavor.values():
        active |= np.abs(values) > carrier_floor
    if half_extent is None:
        reach = radius[active].max() if np.any(active) else radius.max() / 3.0
        half_extent = float(min(radius.max() * 1.04, 1.25 * reach + 2.0 * spacing))

    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.45), constrained_layout=True)
    axis_inches = 3.2
    area = _marker_area(spacing, half_extent, axis_inches, fill=0.92)

    # (a) total carrier density per k point
    ax = axes[0]
    vmax = max(float(np.max(np.abs(carriers_total))), 1.0e-6)
    sc = ax.scatter(k[:, 0], k[:, 1], c=carriers_total, s=area, cmap="RdBu_r", vmin=-vmax, vmax=vmax, linewidths=0)
    contour_records = []
    contour_arrays: dict[str, np.ndarray] = {}
    if draw_contours:
        for index, sector in enumerate(bands):
            energies = sector["energies_mev"]
            flavors = sector["flavors"]
            color = FLAVOR_COLORS[FLAVOR_LABELS[flavors[0]]] if len(flavors) == 1 else blend_colors(np.eye(4)[list(flavors)].sum(axis=0))
            for band in range(energies.shape[1]):
                values = energies[:, band]
                if not (values.min() < mu_mev < values.max()):
                    continue
                cs_total = ax.tricontour(tri, values, levels=[mu_mev], colors="k", linewidths=0.7, linestyles="solid")
                axes[1].tricontour(
                    tri, values, levels=[mu_mev], colors=[color],
                    linewidths=max(0.6, 2.4 - 0.55 * index), linestyles="solid", zorder=4,
                )
                segments = cs_total.allsegs[0]
                for number, segment in enumerate(segments):
                    contour_arrays[f"contour_sector{index}_band{band}_{number}"] = segment
                contour_records.append(
                    {
                        "sector": sector_name(sector["flavors"]),
                        "band_in_sector": band,
                        "pieces": len(segments),
                        "closed_pieces": int(sum(np.allclose(s[0], s[-1]) for s in segments if len(s) > 2)),
                    }
                )
    legend_total = None
    if len(fractional_k):
        ax.scatter(k[fractional_k, 0], k[fractional_k, 1], marker="x", s=10, c="k", linewidths=0.6, zorder=5)
        legend_total = ax.legend(
            handles=[Line2D([], [], ls="", marker="x", ms=3.5, mec="k", mew=0.6,
                            label=f"partially occupied, {partial_floor:g} < f < {1 - partial_floor:g} ({len(fractional)} states)")],
            loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.3,
        )
    bar_total = _inset_colorbar(figure, ax, sc, rf"$n(\mathbf{{k}})-{reference_filling_per_k:g}$", ticks=[-vmax, 0.0, vmax], fmt="%.2g")
    ax.text(0.97, 0.97, state_label(artifact, label), transform=ax.transAxes, ha="right", va="top")
    ax.text(0.03, 0.97, "total", transform=ax.transAxes, ha="left", va="top", color="0.3")

    # (b) flavor-resolved carriers. Single-flavor sectors use their flavor
    # trace; a valley-coherent sector is shown by its sector trace (the
    # flavor-diagonal traces of an IVC state are split evenly and carry no
    # information about which coherent band is emptied). Sub-dot offsets
    # inside each mesh cell are display only.
    ax = axes[1]
    ax.scatter(k[:, 0], k[:, 1], s=0.6, c="0.82", linewidths=0, zorder=0)
    offsets = 0.22 * spacing * np.array([[-1, 1], [1, 1], [-1, -1], [1, -1]])
    from matplotlib.colors import to_rgba

    groups = []
    for index, sector in enumerate(bands):
        flavors = sector["flavors"]
        values = sum(carriers_flavor[FLAVOR_LABELS[f]] for f in flavors)
        if len(flavors) == 1:
            color, tex = FLAVOR_COLORS[FLAVOR_LABELS[flavors[0]]], FLAVOR_TEX[FLAVOR_LABELS[flavors[0]]]
        else:
            color, tex = blend_colors(np.eye(4)[list(flavors)].sum(axis=0)), sector_tex(flavors) + " (coherent)"
        groups.append((index, flavors, values, color, tex))
    group_max = max(max(float(np.max(np.abs(v))) for _, _, v, _, _ in groups), 1.0e-12)
    handles = []
    for index, flavors, values, color, tex in groups:
        keep = np.abs(values) > carrier_floor
        slot = offsets[flavors[0]] if len(groups) > 1 else np.zeros(2)
        if np.any(keep):
            rgba = np.tile(to_rgba(color), (int(keep.sum()), 1))
            rgba[:, 3] = 0.15 + 0.85 * np.abs(values[keep]) / group_max
            size = area / 4.5 if len(groups) > 2 else area / 2.2
            ax.scatter(k[keep, 0] + slot[0], k[keep, 1] + slot[1], s=size, c=rgba, linewidths=0, zorder=2)
        handles.append(Line2D([], [], ls="-", marker="s", ms=3.2, lw=1.0, color=color, label=f"{tex}  {_carrier_text(float(values.sum()))}"))
    # Pockets whose band extremum sits at mu without crossing it have no level
    # set E_n(k) = mu; mark their partially occupied points with open circles.
    if pinned:
        for item in pinned:
            _, flavors, _, color, _ = groups[item["sector_index"]]
            slot = offsets[flavors[0]] if len(groups) > 1 else np.zeros(2)
            rows = item["k_indices"]
            ax.scatter(k[rows, 0] + slot[0], k[rows, 1] + slot[1], s=area / 1.6, facecolors="none",
                       edgecolors=[color], linewidths=0.7, zorder=5)
        handles.append(Line2D([], [], ls="", marker="o", ms=4.0, mfc="none", mec="0.25", mew=0.7,
                              label="pocket pinned at $\\mu$"))
    legend_flavor = ax.legend(handles=handles, loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.3)
    ax.text(0.97, 0.97, state_label(artifact, label), transform=ax.transAxes, ha="right", va="top")
    ax.text(0.03, 0.97, "flavor resolved", transform=ax.transAxes, ha="left", va="top", color="0.3")

    for ax in axes:
        ax.set_xlim(-half_extent, half_extent)
        ax.set_ylim(-half_extent, half_extent)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$k_x$ (Å$^{-1}$)")
    axes[0].set_ylabel(r"$k_y$ (Å$^{-1}$)")

    # Keys stay at their fixed corners; widen the view if they would hide data.
    shown = active.copy()
    shown[fractional_k] = True
    for item in pinned:
        shown[item["k_indices"]] = True
    half_extent, view_centre_y = _clear_keys(
        figure,
        axes,
        [
            (axes[0], [legend_total, bar_total.ax], k[shown]),
            (axes[1], [legend_flavor], k[shown]),
        ],
        half_extent,
        margin=0.3 * spacing,
        top_of_data=float(k[shown, 1].max()) if np.any(shown) else 0.0,
    )

    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(outpath, dpi=300)
    plt.close(figure)

    data = {
        "k_vectors_angstrom_inv": k,
        "carriers_total": carriers_total,
        "fractional_k_indices": fractional_k,
        "fractional_occupations": np.array([item[3] for item in fractional]),
        **{f"carriers_{name.replace(chr(39), 'p').replace(' ', '_')}": values for name, values in carriers_flavor.items()},
        **contour_arrays,
    }
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_path, **data)
    return {
        "figure": str(outpath),
        "data": str(data_path),
        "chemical_potential_mev": mu_mev,
        "reference_filling_per_k": reference_filling_per_k,
        "flavor_sectors": [sector_name(s) for s in sectors],
        "carriers_per_flavor": {name: float(values.sum()) for name, values in carriers_flavor.items()},
        "carriers_total": float(carriers_total.sum()),
        "partial_occupation_floor": partial_floor,
        "num_fractional_states": len(fractional),
        "pinned_pockets": [
            {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in item.items()}
            for item in pinned
        ],
        "fractional_occupation_values": sorted({round(item[3], 6) for item in fractional}),
        "fermi_contours": contour_records,
        "plot_half_extent_angstrom_inv": half_extent,
        "plot_centre_ky_angstrom_inv": view_centre_y,
        "note": "contours are linear interpolation of on-mesh band energies; scatter values are raw per-k data",
    }
