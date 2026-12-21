from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import load_run
from .fermi import plot_fermi_surface
from .ivc import plot_ivc
from .plotting import plot_band_cuts

PRODUCTS = ("bands", "fermi", "ivc")


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot exact saved-mesh R3G HF bands, Fermi surfaces and IVC phase maps from common artifacts."
    )
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--output", default=None, help="override config paths.postprocess")
    parser.add_argument("--only", nargs="*", choices=PRODUCTS, default=None, help="subset of products (default: all)")
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    runs = _resolve(base, args.runs or config["paths"]["runs"])
    output = _resolve(base, args.output or config["paths"]["postprocess"])
    products = tuple(args.only) if args.only else PRODUCTS

    band_config = config["band_plot"]
    fermi_config = config.get("fermi_surface", {})
    ivc_config = config.get("ivc", {})
    labels = args.labels or band_config["labels"]
    tolerance = float(band_config["coordinate_tolerance_angstrom_inv"])
    sector_tolerance = float(band_config.get("sector_tolerance_mev", 1.0e-3))
    degeneracy_tolerance = float(band_config.get("degeneracy_tolerance_mev", 1.0e-6))

    summary = {"schema": "r3g_postprocess_v2", "products": list(products), "runs": {}}
    for label in labels:
        artifact = load_run(runs / label)
        if "k_vectors_angstrom_inv" not in artifact.extra_arrays:
            raise ValueError(f"{label}: extra_arrays.npz is missing k_vectors_angstrom_inv")
        entry = {"metadata": artifact.metadata, "reported_observables": artifact.observables}
        if "bands" in products:
            entry["band_path"] = plot_band_cuts(
                artifact,
                output / "figs" / f"{label}_hf_bands.png",
                output / "data" / f"{label}_band_path.npz",
                label=label,
                coordinate_tolerance=tolerance,
                energy_window_mev=tuple(float(v) for v in band_config["energy_window_mev"]),
                zoom_window_mev=tuple(float(v) for v in band_config.get("zoom_window_mev", (-20.0, 20.0))),
                line_angles_deg=tuple(float(v) for v in band_config.get("line_angles_deg", (0.0, 90.0))),
                degeneracy_tolerance_mev=degeneracy_tolerance,
                sector_tolerance_mev=sector_tolerance,
            )
        if "fermi" in products:
            entry["fermi_surface"] = plot_fermi_surface(
                artifact,
                output / "figs" / f"{label}_hf_fermi.png",
                output / "data" / f"{label}_fermi.npz",
                label=label,
                reference_filling_per_k=float(fermi_config.get("reference_filling_per_k", 12.0)),
                sector_tolerance_mev=sector_tolerance,
                degeneracy_tolerance_mev=degeneracy_tolerance,
                carrier_floor=float(fermi_config.get("carrier_floor", 1.0e-3)),
                partial_floor=float(fermi_config.get("partial_occupation_floor", 0.01)),
                draw_contours=bool(fermi_config.get("contours", True)),
                half_extent=fermi_config.get("half_extent_angstrom_inv"),
            )
        if "ivc" in products:
            entry["ivc"] = plot_ivc(
                artifact,
                output / "figs" / f"{label}_hf_ivc.png",
                output / "data" / f"{label}_ivc.npz",
                label=label,
                detection_floor=float(ivc_config.get("detection_floor", 1.0e-4)),
                relative_phase_floor=float(ivc_config.get("relative_phase_floor", 0.05)),
                orbital_labels=ivc_config.get("orbital_labels"),
            )
        summary["runs"][label] = entry
        print(f"{label}: done", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "postprocess_summary.json"
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"postprocess summary: {destination}")


if __name__ == "__main__":
    main()
