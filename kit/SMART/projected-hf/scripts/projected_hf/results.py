"""Portable projected-HF run artifact schema."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .solver import HFResult


Array = np.ndarray
RUN_SCHEMA_VERSION = "projected_hf_run_v1"


def _json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def history_records(result: HFResult) -> list[dict[str, Any]]:
    return [_json_ready(record) for record in result.history]


def metadata_payload(
    result: HFResult,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    merged = dict(result.metadata)
    if metadata:
        merged.update(dict(metadata))
    final_energy = None
    if result.thermodynamics:
        final_energy = result.thermodynamics["internal_energy"]
    elif result.history:
        final_energy = result.history[-1].energy_total
    payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "converged": bool(result.converged),
        "iterations": len(result.history),
        "chemical_potential": result.chemical_potential,
        "final_energy_total": final_energy,
        "thermodynamics": result.thermodynamics,
        "diagnostics": result.diagnostics,
        "metadata": merged,
    }
    return _json_ready(payload)


@dataclass(frozen=True)
class HFRunArtifact:
    """Serializable bundle for a completed HF calculation."""

    result: HFResult
    metadata: Mapping[str, Any] = field(default_factory=dict)
    observables: Mapping[str, Any] = field(default_factory=dict)
    arrays: Mapping[str, Array] = field(default_factory=dict)

    def save(self, directory: str | Path, *, overwrite: bool = True) -> dict[str, Path]:
        return save_hf_run(
            self.result,
            directory,
            metadata=self.metadata,
            observables=self.observables,
            arrays=self.arrays,
            overwrite=overwrite,
        )


def save_hf_run(
    result: HFResult,
    directory: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
    observables: Mapping[str, Any] | None = None,
    arrays: Mapping[str, Array] | None = None,
    overwrite: bool = True,
) -> dict[str, Path]:
    """Save a completed run using the projected-HF artifact layout.

    Files written:
    ``rho.npz``, ``bands.npz``, ``metadata.json``, ``history.json``,
    ``observables.json``, and optionally ``extra_arrays.npz``.
    """

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "rho": directory / "rho.npz",
        "bands": directory / "bands.npz",
        "metadata": directory / "metadata.json",
        "history": directory / "history.json",
        "observables": directory / "observables.json",
    }
    extra_arrays = dict(arrays or {})
    if extra_arrays:
        paths["extra_arrays"] = directory / "extra_arrays.npz"
    if not overwrite:
        existing = [str(path) for path in paths.values() if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing run files: {existing}")

    np.savez_compressed(paths["rho"], rho=result.rho, occupations=result.occupations)
    np.savez_compressed(
        paths["bands"],
        eigenvalues=result.eigenvalues,
        eigenvectors=result.eigenvectors,
        chemical_potential=np.array(result.chemical_potential),
    )
    if extra_arrays:
        np.savez_compressed(paths["extra_arrays"], **extra_arrays)

    paths["metadata"].write_text(
        json.dumps(metadata_payload(result, metadata=metadata), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    paths["history"].write_text(
        json.dumps(history_records(result), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    observable_payload = {
        "schema_version": RUN_SCHEMA_VERSION,
        "observables": dict(observables or {}),
    }
    paths["observables"].write_text(
        json.dumps(_json_ready(observable_payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return paths


def load_hf_run(directory: str | Path) -> dict[str, Any]:
    """Load saved projected-HF run files into plain Python and NumPy objects."""

    directory = Path(directory)
    with np.load(directory / "rho.npz") as rho_file:
        rho = {key: rho_file[key] for key in rho_file.files}
    with np.load(directory / "bands.npz") as band_file:
        bands = {key: band_file[key] for key in band_file.files}
    payload = {
        "rho": rho,
        "bands": bands,
        "metadata": json.loads((directory / "metadata.json").read_text(encoding="utf-8")),
        "history": json.loads((directory / "history.json").read_text(encoding="utf-8")),
        "observables": json.loads(
            (directory / "observables.json").read_text(encoding="utf-8")
        ),
    }
    extra_path = directory / "extra_arrays.npz"
    if extra_path.exists():
        with np.load(extra_path) as extra_file:
            payload["extra_arrays"] = {key: extra_file[key] for key in extra_file.files}
    return payload
