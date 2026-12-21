import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _metadata(case_id: str, label: str, energy_unit: str) -> dict:
    return {
        "schema_version": "1.0",
        "case_id": case_id,
        "run_label": label,
        "converged": True,
        "iterations": 3,
        "active_basis_ordering": "synthetic fixture",
        "energy_unit": energy_unit,
        "density_convention": "rho_ab=<c_b^dagger c_a>",
        "normalization": "per cell",
    }


def _write_run(
    path: Path,
    case_id: str,
    label: str,
    eigenvalues: np.ndarray,
    *,
    energy_unit: str,
    extra_arrays: dict[str, np.ndarray],
    metadata_extra: dict | None = None,
) -> None:
    path.mkdir(parents=True)
    nk, na = eigenvalues.shape
    eigenvectors = np.broadcast_to(np.eye(na), (nk, na, na)).copy()
    occupations = np.zeros((nk, na))
    occupations[:, : max(1, na // 2)] = 1.0
    rho = np.einsum(
        "kan,kn,kbn->kab", eigenvectors, occupations, eigenvectors.conj()
    )
    np.savez_compressed(
        path / "bands.npz",
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        chemical_potential=0.0,
    )
    np.savez_compressed(path / "rho.npz", rho=rho, occupations=occupations)
    np.savez_compressed(path / "extra_arrays.npz", **extra_arrays)
    metadata = _metadata(case_id, label, energy_unit)
    metadata.update(metadata_extra or {})
    (path / "metadata.json").write_text(json.dumps(metadata))
    (path / "history.json").write_text("[]")
    (path / "observables.json").write_text("{}")


def _run_postprocess(case_id: str, config: dict, tmp_path: Path) -> dict:
    config_path = tmp_path / f"{case_id}-config.json"
    config_path.write_text(json.dumps(config))
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["MPLBACKEND"] = "Agg"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "hf_postprocess.run",
            "--config",
            str(config_path),
            "--runs",
            str(tmp_path / case_id / "runs"),
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary_path = tmp_path / case_id / "postprocess" / "postprocess_summary.json"
    return json.loads(summary_path.read_text())


def test_wigner_band_postprocess_end_to_end(tmp_path):
    case_id = "wigner-crystal"
    root = tmp_path / case_id
    integer = np.asarray([(i, j) for i in range(12) for j in range(12)])
    vectors = integer.astype(float)
    bands = np.column_stack(
        [
            np.sum(vectors**2, axis=1),
            1.0 + np.sum(vectors**2, axis=1),
            2.0 + np.sum(vectors**2, axis=1),
        ]
    )
    _write_run(
        root / "runs" / "reference",
        case_id,
        "reference",
        bands,
        energy_unit="meV",
        extra_arrays={
            "k_integer": integer,
            "k_vectors_nm_inv": vectors,
            "mesh_shape": np.asarray([12, 12]),
        },
    )
    config = {
        "paths": {"postprocess": str(root / "postprocess")},
        "band_plot": {
            "labels": ["reference"],
            "path_labels": ["G", "M", "K", "G"],
            "path_fractional": [[0, 0], [0.5, 0], [2 / 3, 1 / 3], [0, 0]],
        },
    }
    summary = _run_postprocess(case_id, config, tmp_path)
    record = summary["runs"]["reference"]["band_path"]
    np.testing.assert_allclose(
        np.asarray(record["path_fractional"])[[0, 6, 8, -1]],
        [[0, 0], [0.5, 0], [2 / 3, 1 / 3], [0, 0]],
    )
    assert Path(record["figure"]).is_file()
