from __future__ import annotations

import argparse
import json
from pathlib import Path

from .artifacts import load_run
from .plotting import extract_band_cut, plot_representative_bands, save_band_cut


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot P1-P4 exciton HF bands from common artifacts."
    )
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--labels", nargs="*", default=None)
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    runs = _resolve(base, args.runs or config["paths"]["runs"])
    output = _resolve(base, config["paths"]["postprocess"])
    band_config = config["band_plot"]
    labels = args.labels or band_config["labels"]
    momentum_window = tuple(float(value) for value in band_config["momentum_window_nm_inv"])
    energy_window = tuple(float(value) for value in band_config["energy_window_mev"])
    tolerance = float(band_config["coordinate_tolerance_nm_inv"])

    records = {}
    metadata = {}
    summary = {"schema": "exciton_band_postprocess_v1", "runs": {}}
    for label in labels:
        artifact = load_run(runs / label)
        record = extract_band_cut(
            artifact,
            momentum_window,
            tolerance=tolerance,
        )
        data_path = output / "data" / f"{label}_band_cut.npz"
        save_band_cut(record, data_path)
        records[label] = record
        metadata[label] = artifact.metadata
        summary["runs"][label] = {
            "metadata": artifact.metadata,
            "reported_observables": artifact.observables,
            "path_mode": record["path_mode"],
            "source_row_indices": record["source_row_indices"].tolist(),
            "data": str(data_path),
        }

    figure_path = output / "figs" / "representative_bands.png"
    plot_representative_bands(
        records,
        metadata,
        figure_path,
        momentum_window=momentum_window,
        energy_window=energy_window,
    )
    summary["figure"] = str(figure_path)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "postprocess_summary.json"
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"postprocess summary: {destination}")


if __name__ == "__main__":
    main()
