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


def test_exciton_band_postprocess_end_to_end(tmp_path):
    case_id = "exciton-condensate"
    root = tmp_path / case_id
    labels = ["P1", "P2", "P3", "P4"]
    radial = np.linspace(0.0, 0.8, 9)
    eigenvalues = np.column_stack([-10.0 + radial**2, 10.0 + radial**2])
    h_diagonal = np.zeros((len(radial), 2, 2))
    h_diagonal[:, 0, 0] = eigenvalues[:, 0]
    h_diagonal[:, 1, 1] = eigenvalues[:, 1]
    for index, label in enumerate(labels):
        if index % 2 == 0:
            extra = {
                "k_radius_nm_inv": radial,
                "h_diagonal": h_diagonal,
                "mean_field_hamiltonian": h_diagonal,
            }
        else:
            extra = {
                "k_vectors_nm_inv": np.column_stack([radial, np.zeros_like(radial)]),
                "h_diagonal": h_diagonal,
                "mean_field_hamiltonian": h_diagonal,
            }
        _write_run(
            root / "runs" / label,
            case_id,
            label,
            eigenvalues,
            energy_unit="meV",
            extra_arrays=extra,
            metadata_extra={
                "mu_ex_mev": -15.0 if label in {"P1", "P2"} else 15.0,
                "temperature_kelvin": 30.0 if label in {"P1", "P3"} else 70.0,
            },
        )
    config = {
        "paths": {"postprocess": str(root / "postprocess")},
        "band_plot": {
            "labels": labels,
            "coordinate_tolerance_nm_inv": 1e-12,
            "momentum_window_nm_inv": [0.0, 0.6],
            "energy_window_mev": [-45.0, 45.0],
        },
    }
    summary = _run_postprocess(case_id, config, tmp_path)
    assert summary["runs"]["P1"]["path_mode"] == "radial"
    assert summary["runs"]["P2"]["path_mode"] == "cartesian_ky_zero"
    assert Path(summary["figure"]).is_file()
