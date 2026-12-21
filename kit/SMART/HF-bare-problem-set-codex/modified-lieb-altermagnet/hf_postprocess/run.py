from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import load_run
from .diagnostics import site_order_summary, spectral_summary
from .plotting import plot_path_spectrum, plot_site_order


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def _json_ready(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Postprocess modified-Lieb HF artifacts.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--labels", nargs="*", default=None)
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    runs = _resolve(base, args.runs or config["paths"]["runs"])
    output = _resolve(base, config["paths"]["postprocess"])
    labels = args.labels or sorted(path.name for path in runs.iterdir() if path.is_dir())
    if not labels:
        raise FileNotFoundError(f"No run directories found below {runs}")

    plot_config = config["band_plot"]
    path_labels = [r"$\Gamma$" if value == "G" else f"${value}$" for value in plot_config["path_labels"]]
    energy_window = tuple(float(value) for value in plot_config["energy_window"])
    summary: dict[str, object] = {"schema": "modified_lieb_postprocess_v1", "runs": {}}
    for label in labels:
        artifact = load_run(runs / label)
        if artifact.metadata["case_id"] != config["case_id"]:
            raise ValueError(f"case_id mismatch in run {label}")
        figures = output / "figs"
        path_record = plot_path_spectrum(
            artifact,
            figures / f"{label}_bands.png",
            labels=path_labels,
            energy_window=energy_window,
        )
        site_record = plot_site_order(artifact, figures / f"{label}_site_order.png")
        summary["runs"][label] = {
            "metadata": artifact.metadata,
            "reported_observables": artifact.observables,
            "spectral": spectral_summary(artifact),
            "site_order": site_order_summary(artifact.extra_arrays),
            "path": path_record,
            "site_figure": site_record,
        }

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "postprocess_summary.json"
    destination.write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    print(f"postprocess summary: {destination}")


if __name__ == "__main__":
    main()
