import importlib
import importlib.util
import sys
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_path_uses_saved_rows_in_the_local_reciprocal_basis():
    module = _module("lj_high_symmetry", ROOT / "hf_postprocess" / "high_symmetry.py")
    n = 6
    bands = np.arange(n * n, dtype=float)[:, None]
    basis = np.asarray([[1.0, -1.0 / np.sqrt(3.0)], [1.0, 1.0 / np.sqrt(3.0)]])
    distance, selected, ticks, labels = module.mesh_band_path(bands, n, basis)
    np.testing.assert_array_equal(selected[:, 0], [0, 7, 14, 18, 12, 6, 0])
    np.testing.assert_allclose(ticks, distance[[0, 2, 3, 6]])
    assert labels[1:3] == ["K", "M"]
    assert np.all(np.diff(distance) > 0)
