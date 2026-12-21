from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import load_run
from .density import occupied_density_fourier, plot_density, real_space_density
from .plotting import plot_mesh_bands, plot_wilson_loops
from .topology import occupied_bundle_diagnostics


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


def _spectral_diagnostics(
    eigenvalues: np.ndarray,
    occupations: np.ndarray,
    rho: np.ndarray,
) -> dict[str, float | int | None]:
    counts = np.sum(occupations > 0.5, axis=1)
    result: dict[str, float | int | None] = {
        "particles_total": float(np.trace(rho, axis1=-2, axis2=-1).real.sum()),
        "particles_per_cell": float(
            np.trace(rho, axis1=-2, axis2=-1).real.sum() / rho.shape[0]
        ),
        "hermiticity_error": float(
            np.max(np.abs(rho - np.swapaxes(rho.conj(), -1, -2)))
        ),
        "occupied_rank": int(counts[0]) if np.all(counts == counts[0]) else None,
        "direct_gap_ev": None,
        "indirect_gap_ev": None,
    }
    if result["occupied_rank"] is not None:
        rank = int(result["occupied_rank"])
        if 0 < rank < eigenvalues.shape[1]:
            result["direct_gap_ev"] = float(
                np.min(eigenvalues[:, rank] - eigenvalues[:, rank - 1])
            )
            result["indirect_gap_ev"] = float(
                np.min(eigenvalues[:, rank]) - np.max(eigenvalues[:, rank - 1])
            )
    return result


def _polarization_diagnostics(rho: np.ndarray) -> dict[str, float]:
    if rho.shape[1:] != (12, 12):
        raise ValueError("R5G active density must have shape [Nk,12,12]")
    diagonal = np.diagonal(rho, axis1=-2, axis2=-1).real.reshape(-1, 2, 2, 3)
    populations = diagonal.sum(axis=(0, 3)) / rho.shape[0]
    total = float(populations.sum())
    return {
        "valley_K1_per_cell": float(populations[0].sum()),
        "valley_K2_per_cell": float(populations[1].sum()),
        "spin_up_per_cell": float(populations[:, 0].sum()),
        "spin_down_per_cell": float(populations[:, 1].sum()),
        "normalized_valley_polarization": (
            float((populations[0].sum() - populations[1].sum()) / total)
            if total
            else 0.0
        ),
        "normalized_spin_polarization": (
            float((populations[:, 0].sum() - populations[:, 1].sum()) / total)
            if total
            else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Postprocess common R5G AHC HF artifacts.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--density-grid", type=int, default=181)
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    runs = _resolve(base, args.runs or config["paths"]["runs"])
    output = _resolve(base, config["paths"]["postprocess"])
    labels = args.labels or sorted(path.name for path in runs.iterdir() if path.is_dir())
    if not labels:
        raise FileNotFoundError(f"No run directories found below {runs}")

    cache_path = _resolve(base, config["paths"]["single_cache"]) / "single_particle.npz"
    with np.load(cache_path, allow_pickle=False) as arrays:
        cache = {name: np.asarray(arrays[name]) for name in arrays.files}
    mesh_shape = tuple(int(value) for value in config["single_particle"]["mesh_shape"])
    area_nm2 = float(abs(np.linalg.det(cache["a_vectors_nm"])))
    summary: dict[str, object] = {"schema": "r5g_ahc_postprocess_v1", "runs": {}}

    for label in labels:
        artifact = load_run(runs / label)
        figures = output / "figs"
        band_record = plot_mesh_bands(
            artifact.eigenvalues,
            mesh_shape,
            cache["b_vectors_nm_inv"],
            figures / f"{label}_hf_bands.png",
            chemical_potential=artifact.chemical_potential,
            title=f"{label}: final HF bands",
        )
        spectral = _spectral_diagnostics(
            artifact.eigenvalues, artifact.occupations, artifact.rho
        )
        polarizations = _polarization_diagnostics(artifact.rho)

        try:
            topology = occupied_bundle_diagnostics(
                cache["psi"],
                artifact.eigenvectors,
                artifact.occupations,
                mesh_shape,
                cache["sewing_x"],
                cache["sewing_y"],
            )
            plot_wilson_loops(
                topology["wilson_loop_x_phases_rad"],
                topology["wilson_loop_y_phases_rad"],
                figures / f"{label}_wilson_loops.png",
                title=f"{label}: occupied bundle",
            )
            topology_record: dict[str, object] = {"status": "computed", **topology}
        except ValueError as error:
            topology_record = {"status": "unavailable", "reason": str(error)}

        try:
            q_integer, density_fourier, density_diagnostics = occupied_density_fourier(
                cache["psi"],
                artifact.eigenvectors,
                artifact.occupations,
                cache["microscopic_g_integer"],
                cache["microscopic_channel_index"],
                cache["microscopic_layer_index"],
            )
            u, v, layer_density, imaginary_error = real_space_density(
                q_integer,
                density_fourier,
                grid_size=args.density_grid,
            )
            density_diagnostics["real_space_imaginary_error"] = imaginary_error
            density_diagnostics["minimum_total_density_nm2"] = float(
                np.min(layer_density.sum(axis=0) / area_nm2)
            )
            density_diagnostics["maximum_total_density_nm2"] = float(
                np.max(layer_density.sum(axis=0) / area_nm2)
            )
            density_figures = plot_density(
                layer_density / area_nm2,
                u,
                v,
                cache["a_vectors_nm"],
                figures,
                label=label,
            )
            data_path = output / "data" / f"{label}_density.npz"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                data_path,
                q_integer=q_integer,
                layer_density_fourier=density_fourier,
                u=u,
                v=v,
                layer_density_nm2=layer_density / area_nm2,
            )
            density_record: dict[str, object] = {
                "status": "computed",
                **density_diagnostics,
                **density_figures,
                "data": str(data_path),
            }
        except ValueError as error:
            density_record = {"status": "unavailable", "reason": str(error)}

        summary["runs"][label] = {
            "metadata": artifact.metadata,
            "reported_observables": artifact.observables,
            "spectral": spectral,
            "polarizations": polarizations,
            "topology": topology_record,
            "density": density_record,
            "band_path": band_record,
        }

    output.mkdir(parents=True, exist_ok=True)
    destination = output / "postprocess_summary.json"
    destination.write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    print(f"postprocess summary: {destination}")


if __name__ == "__main__":
    main()
