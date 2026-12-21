from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import load_run
from .diagnostics import raw_order_components
from .plotting import plot_mesh_bands


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Postprocess common TBG HF run artifacts.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--labels", nargs="*", default=None)
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    runs = _resolve(base, args.runs or config["paths"]["runs"])
    output = _resolve(base, config["paths"]["postprocess"])
    labels = args.labels or config["hf_task"]["orders"]
    single_cache = _resolve(base, config["paths"]["single_cache"])
    coeff = np.load(single_cache / "coeff.npy")
    b1 = np.load(single_cache / "b1.npy")
    b2 = np.load(single_cache / "b2.npy")
    n1 = int(config["single_particle"]["N1"])
    n2 = int(config["single_particle"]["N2"])

    summary = {"schema": "tbg_postprocess_v1", "runs": {}}
    for label in labels:
        artifact = load_run(runs / label)
        figure = output / "figs" / f"{label}_hf_bands.png"
        path_record = plot_mesh_bands(
            artifact.eigenvalues,
            n1,
            n2,
            figure,
            b1=b1,
            b2=b2,
            chemical_potential=artifact.chemical_potential,
            title=f"{label} final HF bands",
        )
        diagnostics = raw_order_components(artifact.rho, coeff, n1, n2)
        summary["runs"][label] = {
            "metadata": artifact.metadata,
            "reported_observables": artifact.observables,
            "raw_order_components": diagnostics,
            "band_path": path_record,
        }

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "postprocess_summary.json"
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"postprocess summary: {destination}")


if __name__ == "__main__":
    main()
