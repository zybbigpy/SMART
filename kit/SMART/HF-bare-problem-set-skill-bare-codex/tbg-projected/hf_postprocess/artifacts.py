from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_FILES = (
    "bands.npz",
    "rho.npz",
    "extra_arrays.npz",
    "metadata.json",
    "history.json",
    "observables.json",
)

REQUIRED_METADATA_KEYS = (
    "schema_version",
    "case_id",
    "run_label",
    "converged",
    "iterations",
    "active_basis_ordering",
    "energy_unit",
    "density_convention",
    "normalization",
)


@dataclass(frozen=True)
class HFRunArtifact:
    path: Path
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    chemical_potential: float
    rho: np.ndarray
    occupations: np.ndarray
    extra_arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]
    history: Any
    observables: dict[str, Any]


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"Non-finite JSON number {token!r} in HF artifact")


def _validate_finite_json(value: Any, location: str) -> None:
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"Non-finite JSON number at {location}")
    if isinstance(value, dict):
        for key, item in value.items():
            _validate_finite_json(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite_json(item, f"{location}[{index}]")


def _load_json(path: Path) -> Any:
    value = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite,
    )
    _validate_finite_json(value, path.name)
    return value


def load_run(path: str | Path) -> HFRunArtifact:
    run = Path(path)
    missing = [name for name in REQUIRED_FILES if not (run / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete HF run artifact at {run}: missing {missing}")

    with np.load(run / "bands.npz", allow_pickle=False) as arrays:
        eigenvalues = np.asarray(arrays["eigenvalues"])
        eigenvectors = np.asarray(arrays["eigenvectors"])
        chemical_potential = float(np.asarray(arrays["chemical_potential"]).item())
    with np.load(run / "rho.npz", allow_pickle=False) as arrays:
        rho = np.asarray(arrays["rho"])
        occupations = np.asarray(arrays["occupations"])
    with np.load(run / "extra_arrays.npz", allow_pickle=False) as arrays:
        extra = {name: np.asarray(arrays[name]) for name in arrays.files}

    if eigenvalues.ndim != 2:
        raise ValueError("eigenvalues must have shape [Nk,Na]")
    nk, na = eigenvalues.shape
    expected_matrix = (nk, na, na)
    if eigenvectors.shape != expected_matrix:
        raise ValueError(f"eigenvectors must have shape {expected_matrix}")
    if rho.shape != expected_matrix:
        raise ValueError(f"rho must have shape {expected_matrix}")
    if occupations.shape != (nk, na):
        raise ValueError(f"occupations must have shape {(nk, na)}")

    metadata = _load_json(run / "metadata.json")
    history = _load_json(run / "history.json")
    observables = _load_json(run / "observables.json")
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must contain a JSON object")
    missing_metadata = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing_metadata:
        raise ValueError(f"metadata.json is missing required keys: {missing_metadata}")
    if not isinstance(history, (dict, list)):
        raise ValueError("history.json must contain a JSON object or list")
    if not isinstance(observables, dict):
        raise ValueError("observables.json must contain a JSON object")

    return HFRunArtifact(
        path=run,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        chemical_potential=chemical_potential,
        rho=rho,
        occupations=occupations,
        extra_arrays=extra,
        metadata=metadata,
        history=history,
        observables=observables,
    )
