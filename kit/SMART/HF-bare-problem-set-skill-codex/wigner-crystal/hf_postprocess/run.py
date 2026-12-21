from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import load_run
from .plotting import plot_exact_mesh_bands


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot exact-mesh Wigner-crystal HF bands from common artifacts."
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

    summary = {"schema": "wigner_crystal_band_postprocess_v1", "runs": {}}
    for label in labels:
        artifact = load_run(runs / label)
        required = {"k_integer", "k_vectors_nm_inv", "mesh_shape"}
        missing = sorted(required - artifact.extra_arrays.keys())
        if missing:
            raise ValueError(f"{label}: extra_arrays.npz is missing {missing}")
        k_integer = artifact.extra_arrays["k_integer"]
        k_vectors = artifact.extra_arrays["k_vectors_nm_inv"]
        if k_integer.shape != (artifact.eigenvalues.shape[0], 2):
            raise ValueError(f"{label}: k_integer must have shape [Nk,2]")
        if k_vectors.shape != (artifact.eigenvalues.shape[0], 2):
            raise ValueError(f"{label}: k_vectors_nm_inv must have shape [Nk,2]")
        if artifact.extra_arrays["mesh_shape"].shape != (2,):
            raise ValueError(f"{label}: mesh_shape must have shape [2]")
        mesh_shape = tuple(
            int(value) for value in artifact.extra_arrays["mesh_shape"].tolist()
        )
        if mesh_shape[0] * mesh_shape[1] != artifact.eigenvalues.shape[0]:
            raise ValueError(f"{label}: mesh_shape product does not equal Nk")
        record = plot_exact_mesh_bands(
            artifact.eigenvalues,
            k_integer,
            k_vectors,
            mesh_shape,
            np.asarray(band_config["path_fractional"], dtype=float),
            list(band_config["path_labels"]),
            output / "figs" / f"{label}_hf_bands.png",
            output / "data" / f"{label}_band_path.npz",
            energy_unit=artifact.metadata["energy_unit"],
            title=f"{label}: exact-mesh HF bands",
        )
        summary["runs"][label] = {
            "metadata": artifact.metadata,
            "reported_observables": artifact.observables,
            "band_path": record,
        }

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "postprocess_summary.json"
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"postprocess summary: {destination}")


if __name__ == "__main__":
    main()
