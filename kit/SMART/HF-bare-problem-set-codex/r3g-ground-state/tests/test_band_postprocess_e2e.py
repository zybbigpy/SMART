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


def test_r3g_band_postprocess_end_to_end(tmp_path):
    case_id = "r3g-ground-state"
    root = tmp_path / case_id
    k_vectors = np.asarray(
        [[-0.2, 0.0], [-0.1, 0.01], [0.0, 0.0], [0.1, 0.0], [0.2, 0.0]]
    )
    bands = np.tile(np.linspace(-0.05, 0.05, 24), (len(k_vectors), 1))
    _write_run(
        root / "runs" / "fixture",
        case_id,
        "fixture",
        bands,
        energy_unit="eV",
        extra_arrays={"k_vectors_angstrom_inv": k_vectors},
    )
    config = {
        "paths": {"postprocess": str(root / "postprocess")},
        "band_plot": {
            "labels": ["fixture"],
            "coordinate_tolerance_angstrom_inv": 1e-12,
            "energy_window_mev": [-60, 60],
        },
    }
    summary = _run_postprocess(case_id, config, tmp_path)
    record = summary["runs"]["fixture"]["band_path"]
    assert record["source_row_indices"] == [0, 2, 3, 4]
    assert Path(record["figure"]).is_file()
    assert Path(record["data"]).is_file()


def test_r3g_all_products_from_saved_coherent_artifact(tmp_path):
    case_id = "r3g-ground-state"
    root = tmp_path / case_id
    k = np.array([[i+j/2, np.sqrt(3)*j/2] for i in range(-2, 3) for j in range(-2, 3)
                  if i*i+i*j+j*j <= 4])*.01
    bands = np.tile(np.linspace(-.05, .05, 24), (len(k), 1))
    run = root / "runs" / "coherent"
    _write_run(run, case_id, "coherent", bands, energy_unit="eV",
               extra_arrays={"k_vectors_angstrom_inv": k},
               metadata_extra={"benchmark_revision": "r3g-ft-v2", "temperature_K": 2.0})
    vectors = np.eye(24, dtype=complex)
    vectors[:, [6, 12]] = vectors[:, [12, 6]]
    a, b = vectors[:, 0].copy(), vectors[:, 12].copy()
    vectors[:, 0], vectors[:, 12] = (a+1j*b)/np.sqrt(2), (a-1j*b)/np.sqrt(2)
    vectors = np.broadcast_to(vectors, (len(k), 24, 24)).copy()
    occ = np.tile(np.r_[np.ones(12), np.zeros(12)], (len(k), 1))
    rho = np.einsum("kan,kn,kbn->kab", vectors, occ, vectors.conj())
    np.savez_compressed(run / "bands.npz", eigenvalues=bands, eigenvectors=vectors, chemical_potential=0.)
    np.savez_compressed(run / "rho.npz", rho=rho, occupations=occ)
    raw_before = {p.name: p.read_bytes() for p in run.iterdir()}
    config = {"paths": {"postprocess": str(root / "postprocess")},
              "band_plot": {"labels": ["coherent"], "coordinate_tolerance_angstrom_inv": 1e-12,
                            "energy_window_mev": [-60, 60]}}
    summary = _run_postprocess(case_id, config, tmp_path)
    record = summary["runs"]["coherent"]
    assert record["metadata"]["benchmark_revision"] == "r3g-ft-v2"
    assert [cut["angle_deg"] for cut in record["band_path"]["cuts"]] == [0., 90.]
    for key in ["band_path", "fermi_surface", "ivc"]:
        assert record[key] is not None
        assert Path(record[key]["figure"]).stat().st_size > 0
        with np.load(record[key]["data"]) as data:
            assert data.files
    assert {p.name: p.read_bytes() for p in run.iterdir()} == raw_before
