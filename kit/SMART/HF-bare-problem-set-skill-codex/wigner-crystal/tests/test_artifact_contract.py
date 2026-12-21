import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_artifact(path: Path) -> None:
    path.mkdir()
    nk, na = 3, 2
    eigenvalues = np.arange(nk * na, dtype=float).reshape(nk, na)
    eigenvectors = np.broadcast_to(np.eye(na), (nk, na, na)).copy()
    occupations = np.tile([1.0, 0.0], (nk, 1))
    rho = np.einsum("kan,kn,kbn->kab", eigenvectors, occupations, eigenvectors.conj())
    np.savez(
        path / "bands.npz",
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        chemical_potential=0.5,
    )
    np.savez(path / "rho.npz", rho=rho, occupations=occupations)
    np.savez(path / "extra_arrays.npz")
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "case_id": "fixture",
                "run_label": "fixture",
                "converged": True,
                "iterations": 2,
                "active_basis_ordering": "fixture",
                "energy_unit": "eV",
                "density_convention": "rho_ab=<c_b^dagger c_a>",
                "normalization": "per cell",
            }
        )
    )
    (path / "history.json").write_text("[]")
    (path / "observables.json").write_text("{}")


def test_local_loader_accepts_complete_artifact(tmp_path):
    module = _load_module(
        "local_artifacts",
        ROOT / "hf_postprocess" / "artifacts.py",
    )
    run = tmp_path / "complete"
    _write_artifact(run)
    artifact = module.load_run(run)
    assert artifact.eigenvalues.shape == (3, 2)
    assert artifact.rho.shape == (3, 2, 2)
    assert artifact.chemical_potential == 0.5


def test_loader_rejects_incomplete_artifact(tmp_path):
    module = _load_module(
        "incomplete_artifacts",
        ROOT / "hf_postprocess" / "artifacts.py",
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        module.load_run(tmp_path)


def test_loader_rejects_nonfinite_json(tmp_path):
    module = _load_module(
        "nonfinite_artifacts",
        ROOT / "hf_postprocess" / "artifacts.py",
    )
    run = tmp_path / "nonfinite"
    _write_artifact(run)
    (run / "observables.json").write_text('{"energy": NaN}')
    with pytest.raises(ValueError, match="Non-finite"):
        module.load_run(run)
