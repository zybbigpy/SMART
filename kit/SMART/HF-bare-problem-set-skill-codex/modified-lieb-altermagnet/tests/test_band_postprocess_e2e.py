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


def test_modified_lieb_postprocess_end_to_end(tmp_path):
    case_id = "modified-lieb-altermagnet"
    root = tmp_path / case_id
    nk, na = 4, 6
    eigenvalues = np.tile(np.linspace(-2.0, 3.0, na), (nk, 1))
    coordinate = np.linspace(0.0, 6.0, 13)
    path_eigenvalues = np.tile(np.linspace(-2.0, 3.0, na), (len(coordinate), 1))
    site_cell = np.zeros((3, 2), dtype=int)
    site_sublattice = np.arange(3, dtype=int)
    site_positions = np.asarray([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])
    site_charge = np.asarray([0.1, 0.95, 0.95])
    site_spin = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.4], [0.0, 0.0, -0.4]])
    _write_run(
        root / "runs" / "fixture",
        case_id,
        "fixture",
        eigenvalues,
        energy_unit="abs(t1)",
        extra_arrays={
            "k_integer": np.asarray([(0, 0), (0, 1), (1, 0), (1, 1)]),
            "k_vectors": np.zeros((nk, 2)),
            "mesh_shape": np.asarray([2, 2]),
            "supercell_shape": np.asarray([1, 1]),
            "site_cell": site_cell,
            "site_sublattice": site_sublattice,
            "site_positions": site_positions,
            "site_charge": site_charge,
            "site_spin": site_spin,
            "path_coordinate": coordinate,
            "path_k_vectors": np.zeros((len(coordinate), 2)),
            "path_eigenvalues": path_eigenvalues,
            "path_spin_z": np.zeros_like(path_eigenvalues),
            "path_tick_positions": np.arange(7, dtype=float),
        },
    )
    config = {
        "case_id": case_id,
        "paths": {"postprocess": str(root / "postprocess")},
        "band_plot": {
            "path_labels": ["G", "M", "X", "G", "Y", "M", "G"],
            "energy_window": [-4.0, 4.0],
        },
    }
    summary = _run_postprocess(case_id, config, tmp_path)
    record = summary["runs"]["fixture"]
    assert record["spectral"]["particles_per_primitive_cell"] == 3.0
    assert record["path"]["bands"] == na
    assert Path(record["path"]["figure"]).is_file()
    assert Path(record["site_figure"]["figure"]).is_file()
