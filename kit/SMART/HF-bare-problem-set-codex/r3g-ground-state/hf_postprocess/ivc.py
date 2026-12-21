"""Intervalley-coherence (IVC) amplitude, phase-winding and valley-polarization maps.

For a valley-off-diagonal flavor pair (f in K, g in K') the saved density
block is

    Delta_ab(k) = rho_{(f,a),(g,b)}(k) = <c^dagger_{g b}(k) c_{f a}(k)>.

It is written in the fixed orbital basis, so its phase is free of band-gauge
ambiguity; only a global valley-U(1) phase is arbitrary. Winding numbers and
vortices are therefore physical, while the absolute phase is not.

Phase winding is measured three independent ways:

* ring windings W(r): wrapped phase increments summed counter-clockwise
  around saved-mesh annuli |k| ~ r on which |Delta_ab| stays above the floor
  (a ring is rejected when any step exceeds ``max_step_deg``, i.e. when the
  mesh does not resolve the phase);
* the C3 charge m: Delta_ab(R k) = lambda Delta_ab(k) with R a +120 deg
  rotation of the saved mesh; |lambda| = 1 for a C3-symmetric state and
  arg(lambda) = 2 pi m / 3, which requires W = m (mod 3);
* plaquette vortices on the saved-mesh triangulation (integer circulation of
  each triangle whose three corners are above the floor).

Phase is never interpolated: maps are scatter plots on saved points, faded
by amplitude and masked below the floor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import (
    FLAVOR_LABELS,
    FLAVOR_SLICES,
    FLAVOR_TEX,
    ORBITAL_LABELS,
    check_r3g_shapes,
    nearest_neighbor_spacing,
    rotation_map,
    state_label,
    use_style,
)
from .fermi import _clear_keys, _inset_colorbar, _marker_area, _triangulation

# (K flavor, K' flavor) index pairs; the two spin-diagonal channels are always reported.
SPIN_DIAGONAL_CHANNELS = ((0, 1), (2, 3))
SPIN_FLIP_CHANNELS = ((0, 3), (2, 1))


def _wrap(phase: np.ndarray) -> np.ndarray:
    return (phase + np.pi) % (2.0 * np.pi) - np.pi


def _channel_tex(f: int, g: int) -> str:
    return f"{FLAVOR_TEX[FLAVOR_LABELS[f]]}–{FLAVOR_TEX[FLAVOR_LABELS[g]]}"


def _channel_name(f: int, g: int) -> str:
    return f"{FLAVOR_LABELS[f]} / {FLAVOR_LABELS[g]}"


def ring_windings(
    k: np.ndarray,
    values: np.ndarray,
    mask: np.ndarray,
    spacing: float,
    *,
    max_step_deg: float = 108.0,
) -> list[dict]:
    radius = np.linalg.norm(k, axis=1)
    angle = np.arctan2(k[:, 1], k[:, 0])
    out = []
    for r in np.arange(1.5 * spacing, radius.max() - spacing, 0.5 * spacing):
        ring = np.flatnonzero(np.abs(radius - r) <= 0.6 * spacing)
        if len(ring) < 12:
            continue
        ring = ring[np.argsort(angle[ring], kind="stable")]
        theta = angle[ring]
        gaps = np.diff(np.concatenate([theta, theta[:1] + 2.0 * np.pi]))
        resolved_mask = bool(np.all(mask[ring]))
        steps = _wrap(np.diff(np.angle(values[np.concatenate([ring, ring[:1]])])))
        circulation = float(steps.sum() / (2.0 * np.pi))
        valid = resolved_mask and gaps.max() < 2.0 * np.pi / 8.0 and np.max(np.abs(steps)) < np.deg2rad(max_step_deg)
        out.append(
            {
                "radius_angstrom_inv": float(r),
                "points": int(len(ring)),
                "winding": int(np.rint(circulation)),
                "raw_circulation": circulation,
                "max_step_deg": float(np.rad2deg(np.max(np.abs(steps)))),
                "above_floor": resolved_mask,
                "valid": bool(valid),
                "_rows": ring,
            }
        )
    return out


def plaquette_vortices(tri, values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = tri.triangles[~tri.mask] if tri.mask is not None else tri.triangles
    keep = np.all(mask[triangles], axis=1)
    triangles = triangles[keep]
    x, y = tri.x[triangles], tri.y[triangles]
    orientation = np.sign((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
    phase = np.angle(values[triangles])
    circulation = (
        _wrap(phase[:, 1] - phase[:, 0]) + _wrap(phase[:, 2] - phase[:, 1]) + _wrap(phase[:, 0] - phase[:, 2])
    ) / (2.0 * np.pi)
    charge = np.rint(circulation * orientation).astype(int)
    centers = np.column_stack([x.mean(axis=1), y.mean(axis=1)])
    nonzero = charge != 0
    return centers[nonzero], charge[nonzero]


def c3_charge(values: np.ndarray, rotation: np.ndarray | None) -> dict:
    if rotation is None:
        return {"available": False}
    norm = float(np.sum(np.abs(values) ** 2))
    if norm <= 0.0:
        return {"available": False}
    eigen = complex(np.sum(values[rotation] * np.conj(values)) / norm)
    m = int(np.rint(np.angle(eigen) / (2.0 * np.pi / 3.0)))
    m = ((m + 1) % 3) - 1  # representative in {-1, 0, 1}
    return {
        "available": True,
        "lambda_abs": abs(eigen),
        "lambda_phase_deg": float(np.rad2deg(np.angle(eigen))),
        "charge_mod3": m,
        "amplitude_c3_spread": float(np.max(np.abs(np.abs(values[rotation]) - np.abs(values)))),
    }


def _analyse_channel(k, rho, f, g, spacing, rotation, tri, relative_floor, orbital_labels, max_pairs):
    block = rho[:, FLAVOR_SLICES[FLAVOR_LABELS[f]], FLAVOR_SLICES[FLAVOR_LABELS[g]]]
    amplitude = np.linalg.norm(block, axis=(1, 2))
    weights = np.sum(np.abs(block) ** 2, axis=0)
    total = float(weights.sum())
    pairs = []
    if total > 0.0 and max_pairs > 0:
        order = np.argsort(weights.ravel())[::-1]
        for flat in order[:max_pairs]:
            a, b = divmod(int(flat), 6)
            fraction = float(weights[a, b] / total)
            if fraction < 0.02 and pairs:
                break
            values = block[:, a, b]
            mask = np.abs(values) > relative_floor * np.abs(values).max()
            rings = ring_windings(k, values, mask, spacing)
            valid = [ring for ring in rings if ring["valid"]]
            centers, charges = plaquette_vortices(tri, values, mask)
            c3 = c3_charge(values, rotation)
            windings = sorted({ring["winding"] for ring in valid})
            consistent = None
            if c3.get("available") and c3["lambda_abs"] > 0.99 and windings:
                consistent = all((w - c3["charge_mod3"]) % 3 == 0 for w in windings)
            pairs.append(
                {
                    "orbitals": (a, b),
                    "orbital_labels": (orbital_labels[a], orbital_labels[b]),
                    "weight_fraction": fraction,
                    "max_abs": float(np.abs(values).max()),
                    "ring_windings": windings,
                    "num_valid_rings": len(valid),
                    "num_rings_tested": len(rings),
                    "c3": c3,
                    "winding_consistent_with_c3": consistent,
                    "plaquette_vortices": {"+": int(np.sum(charges > 0)), "-": int(np.sum(charges < 0))},
                    "_values": values,
                    "_mask": mask,
                    "_rings": rings,
                    "_vortices": (centers, charges),
                }
            )
    spin_f, spin_g = f // 2, g // 2
    return {
        "channel": _channel_name(f, g),
        "flavors": (f, g),
        "spin_diagonal": spin_f == spin_g,
        "max_amplitude": float(amplitude.max()),
        "integrated_weight": total,
        "pairs": pairs,
        "_amplitude": amplitude,
    }


def _public(record):
    if isinstance(record, dict):
        return {key: _public(value) for key, value in record.items() if not key.startswith("_")}
    if isinstance(record, (list, tuple)):
        return [_public(value) for value in record]
    if isinstance(record, (np.floating, np.integer)):
        return record.item()
    return record


def plot_ivc(
    artifact,
    outpath: Path,
    data_path: Path,
    *,
    label: str,
    detection_floor: float = 1.0e-4,
    relative_phase_floor: float = 0.05,
    orbital_labels: list[str] | None = None,
    max_pairs: int = 8,
    rings_shown: int = 3,
) -> dict[str, object] | None:
    """Return None (and plot nothing) when no channel exceeds ``detection_floor``."""

    check_r3g_shapes(artifact)
    k = np.asarray(artifact.extra_arrays["k_vectors_angstrom_inv"], dtype=float)
    rho = artifact.rho
    labels = list(orbital_labels) if orbital_labels else list(ORBITAL_LABELS)
    spacing = nearest_neighbor_spacing(k)
    rotation = rotation_map(k, 2.0 * np.pi / 3.0, tolerance=1.0e-6 * spacing + 1.0e-12)
    tri = _triangulation(k, spacing)

    channels = []
    for f, g in SPIN_DIAGONAL_CHANNELS + SPIN_FLIP_CHANNELS:
        block = rho[:, FLAVOR_SLICES[FLAVOR_LABELS[f]], FLAVOR_SLICES[FLAVOR_LABELS[g]]]
        pair_budget = max_pairs if np.linalg.norm(block, axis=(1, 2)).max() > detection_floor else 0
        record = _analyse_channel(k, rho, f, g, spacing, rotation, tri, relative_phase_floor, labels, pair_budget)
        channels.append(record)
    if max(record["max_amplitude"] for record in channels) <= detection_floor:
        return None
    shown = [c for c in channels if c["spin_diagonal"] or c["max_amplitude"] > detection_floor]

    valley_polarization = {}
    for spin, (fk, fkp) in enumerate(SPIN_DIAGONAL_CHANNELS):
        sk = FLAVOR_SLICES[FLAVOR_LABELS[fk]]
        skp = FLAVOR_SLICES[FLAVOR_LABELS[fkp]]
        valley_polarization[spin] = np.real(np.einsum("kaa->k", rho[:, sk, sk]) - np.einsum("kaa->k", rho[:, skp, skp]))

    use_style()
    import matplotlib.pyplot as plt
    
    radius = np.linalg.norm(k, axis=1)
    active_points = np.zeros(len(k), dtype=bool)
    for c in shown:
        if c["max_amplitude"] > detection_floor:
            active_points |= c["_amplitude"] > relative_phase_floor * c["max_amplitude"]
    half_extent = float(min(radius.max() * 1.04, 1.2 * radius[active_points].max() + 2.0 * spacing))
    panel_inches = 1.62
    area = _marker_area(spacing, half_extent, panel_inches, fill=0.95)

    figure, axes = plt.subplots(len(shown), 5, figsize=(9.0, 1.86 * len(shown)), squeeze=False, constrained_layout=True)
    amp_max = max(c["max_amplitude"] for c in shown)
    vp_max = max(max(float(np.max(np.abs(v))) for v in valley_polarization.values()), 1.0e-6)
    phase_cmap = plt.get_cmap("hsv")
    state = state_label(artifact, label)

    def middle_ring(pair):
        valid = [ring for ring in pair["_rings"] if ring["valid"]]
        return valid[len(valid) // 2] if valid else None

    def draw_phase(ax, pair):
        values, mask = pair["_values"], pair["_mask"]
        phase = np.angle(values)
        rgba = phase_cmap((phase[mask] + np.pi) / (2.0 * np.pi))
        rgba[:, 3] = np.clip(np.abs(values[mask]) / np.abs(values).max(), 0.25, 1.0)
        ax.scatter(k[mask, 0], k[mask, 1], s=area, c=rgba, linewidths=0, zorder=1)
        length = 0.75 * spacing
        ax.quiver(
            k[mask, 0], k[mask, 1], np.cos(phase[mask]), np.sin(phase[mask]),
            angles="xy", scale_units="xy", scale=1.0 / length, width=0.004, headwidth=3.5,
            headlength=3.5, headaxislength=3.0, pivot="mid", color="k", zorder=2,
        )
        centers, charges = pair["_vortices"]
        if len(charges):
            ax.scatter(centers[charges > 0, 0], centers[charges > 0, 1], marker="+", s=12, c="k", linewidths=0.7, zorder=3)
            ax.scatter(centers[charges < 0, 0], centers[charges < 0, 1], marker="_", s=12, c="k", linewidths=0.7, zorder=3)
        ring = middle_ring(pair)
        if ring is not None:
            ax.add_patch(plt.Circle((0, 0), ring["radius_angstrom_inv"], fill=False, ls=(0, (2, 1.5)), lw=0.6, color="k", zorder=2))
        oa, ob = pair["orbital_labels"]
        text = rf"arg $\Delta_{{{oa},{ob}}}$"
        if ring is not None:
            text += f"\nW = {ring['winding']:+d}"
        ax.text(0.97, 0.97, text, transform=ax.transAxes, ha="right", va="top", linespacing=1.1)
        sm = plt.cm.ScalarMappable(cmap=phase_cmap, norm=plt.Normalize(-np.pi, np.pi))
        bar = _inset_colorbar(figure, ax, sm, "phase", ticks=[-np.pi, 0, np.pi])
        bar.ax.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
        keyed.append((ax, [bar.ax], k[mask]))

    keyed = []  # (axis, in-panel keys, data points they must not cover)
    for row, c in enumerate(shown):
        f, g = c["flavors"]
        ax_amp, ax_phase, ax_phase2, ax_wind, ax_vp = axes[row]
        tag = _channel_tex(f, g)

        sc = ax_amp.scatter(k[:, 0], k[:, 1], c=c["_amplitude"], s=area, cmap="viridis", vmin=0.0, vmax=amp_max, linewidths=0)
        bar = _inset_colorbar(figure, ax_amp, sc, r"$\|\Delta(\mathbf{k})\|_F$", ticks=[0.0, amp_max], fmt="%.2g", color="w")
        keyed.append((ax_amp, [bar.ax], k[c["_amplitude"] > relative_phase_floor * max(c["max_amplitude"], detection_floor)]))
        ax_amp.text(0.97, 0.97, tag, transform=ax_amp.transAxes, ha="right", va="top", color="w")

        for ax in (ax_phase, ax_phase2):
            ax.scatter(k[:, 0], k[:, 1], s=area, c="0.88", linewidths=0, zorder=0)
        if c["pairs"] and c["max_amplitude"] > detection_floor:
            dominant = c["pairs"][0]
            draw_phase(ax_phase, dominant)
            # second map: the largest |W| among the listed pairs (else the next pair)
            others = c["pairs"][1:]
            winding_pairs = [p for p in others if middle_ring(p) is not None and middle_ring(p)["winding"] != 0]
            second = max(winding_pairs, key=lambda p: (abs(middle_ring(p)["winding"]), p["weight_fraction"])) if winding_pairs else (others[0] if others else None)
            if second is not None:
                draw_phase(ax_phase2, second)
            else:
                ax_phase2.text(0.5, 0.5, "single element", transform=ax_phase2.transAxes, ha="center", va="center", color="0.4")

            styles = ["-", "--", ":"]
            colors = ["0.0", "#d62728", "#1f77b4"]
            span = 1.0
            lowest = 0.0
            drawn = 0
            seen = set()
            for other in [dominant] + ([second] if second is not None else []) + others:
                if drawn >= rings_shown or other is None or id(other) in seen:
                    continue
                seen.add(id(other))
                ring = middle_ring(other)
                if ring is None:
                    continue
                rows = ring["_rows"]
                theta = np.arctan2(k[rows, 1], k[rows, 0])
                unwrapped = np.unwrap(np.angle(other["_values"][rows]))
                unwrapped -= unwrapped[0]
                span = max(span, float(np.max(np.abs(unwrapped / np.pi))))
                lowest = min(lowest, float(np.min(unwrapped / np.pi)))
                oa, ob = other["orbital_labels"]
                ax_wind.plot(theta / np.pi, unwrapped / np.pi, ls=styles[drawn], marker="o", ms=1.5, lw=0.8, color=colors[drawn],
                             label=rf"$\Delta_{{{oa},{ob}}}$ ({100 * other['weight_fraction']:.0f}%)  W = {ring['winding']:+d}")
                drawn += 1
            # leave the lower-left corner free for the legend when curves descend
            ax_wind.set_ylim(-(1.65 if lowest < -0.5 else 1.3) * span, 1.3 * span)
            if drawn:
                ax_wind.legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.2, fontsize=5.8)
            else:
                ax_wind.text(0.5, 0.5, "no resolved ring", transform=ax_wind.transAxes, ha="center", va="center", color="0.4")
            c3 = dominant["c3"]
            if c3.get("available"):
                ax_wind.text(0.03, 0.97, f"C3: m = {c3['charge_mod3']:+d}, |λ| = {c3['lambda_abs']:.3f}",
                             transform=ax_wind.transAxes, ha="left", va="top", fontsize=6.0)
        else:
            for ax in (ax_phase, ax_phase2):
                ax.text(0.5, 0.5, "|Δ| below floor", transform=ax.transAxes, ha="center", va="center", color="0.4")
            ax_wind.text(0.5, 0.5, "no IVC", transform=ax_wind.transAxes, ha="center", va="center", color="0.4")
        ax_wind.set_xlim(-1, 1)
        ax_wind.set_xlabel(r"$\theta_{\mathbf{k}}/\pi$")
        ax_wind.set_ylabel(r"$[\varphi(\theta)-\varphi(-\pi)]/\pi$", labelpad=1)

        spin = f // 2
        vp = valley_polarization[spin]
        sc = ax_vp.scatter(k[:, 0], k[:, 1], c=vp, s=area, cmap="RdBu_r", vmin=-vp_max, vmax=vp_max, linewidths=0)
        bar = _inset_colorbar(figure, ax_vp, sc, r"$n_K-n_{K'}$", ticks=[-vp_max, 0.0, vp_max], fmt="%.1f")
        keyed.append((ax_vp, [bar.ax], k[np.abs(vp) > 0.05 * vp_max]))
        ax_vp.text(0.07, 0.97, state, transform=ax_vp.transAxes, ha="left", va="top", fontsize=6.2)
        ax_vp.text(0.97, 0.97, "spin " + ("$\\uparrow$" if spin == 0 else "$\\downarrow$"), transform=ax_vp.transAxes, ha="right", va="top")

        for ax in (ax_amp, ax_phase, ax_phase2, ax_vp):
            ax.set_xlim(-half_extent, half_extent)
            ax.set_ylim(-half_extent, half_extent)
            ax.set_aspect("equal")
            ax.set_xlabel(r"$k_x$ (Å$^{-1}$)")
        ax_amp.set_ylabel(r"$k_y$ (Å$^{-1}$)", labelpad=1)
        ax_amp.set_facecolor("#440154")

    # Colour keys stay bottom-right; move/widen all maps together if a key would hide data.
    map_axes = [ax for row_axes in axes for index, ax in enumerate(row_axes) if index != 3]
    covered = [points for _, _, points in keyed if len(points)]
    top = float(max(points[:, 1].max() for points in covered)) if covered else 0.0
    half_extent, view_centre_y = _clear_keys(
        figure, map_axes, keyed, half_extent, margin=0.3 * spacing, top_of_data=top, top_room=0.17,
    )

    outpath.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(outpath, dpi=300)
    plt.close(figure)

    data = {"k_vectors_angstrom_inv": k}
    for spin, vp in valley_polarization.items():
        data[f"valley_polarization_spin{spin}"] = vp
    for c in channels:
        f, g = c["flavors"]
        data[f"ivc_amplitude_{f}{g}"] = c["_amplitude"]
        for pair in c["pairs"]:
            a, b = pair["orbitals"]
            data[f"ivc_element_{f}{g}_{a}{b}"] = pair["_values"]
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_path, **data)

    summary = {
        "figure": str(outpath),
        "data": str(data_path),
        "element_definition": "Delta_ab(k) = rho_{(f,a),(g,b)}(k) = <c^dagger_{g b} c_{f a}>, f in K, g in K'",
        "orbital_labels": labels,
        "relative_phase_floor": relative_phase_floor,
        "plot_half_extent_angstrom_inv": half_extent,
        "plot_centre_ky_angstrom_inv": view_centre_y,
        "c3_rotation_map_available": rotation is not None,
        "channels": _public(channels),
        "valley_polarization_total": {("up" if s == 0 else "down"): float(v.sum()) for s, v in valley_polarization.items()},
    }
    for channel in summary["channels"]:
        for pair in channel["pairs"]:
            pair["ring_windings_detail"] = None
    # keep a compact per-ring table for the dominant pair of each channel
    for public, c in zip(summary["channels"], channels):
        if c["pairs"]:
            public["pairs"][0]["ring_windings_detail"] = [
                {key: value for key, value in ring.items() if not key.startswith("_")} for ring in c["pairs"][0]["_rings"]
            ]
    return summary
