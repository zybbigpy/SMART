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


def test_exciton_path_supports_radial_and_cartesian_meshes():
    module = _module(
        "exciton_path",
        ROOT / "hf_postprocess" / "path.py",
    )
    rows, momentum, mode = module.select_positive_radial_cut(
        {"k_radius_nm_inv": np.asarray([0.0, 0.2, 0.4, 0.6, 0.8])},
        (0.0, 0.6),
        tolerance=1.0e-12,
    )
    np.testing.assert_array_equal(rows, [0, 1, 2, 3])
    np.testing.assert_allclose(momentum, [0.0, 0.2, 0.4, 0.6])
    assert mode == "radial"

    vectors = np.asarray(
        [[-0.2, 0.0], [0.0, 0.0], [0.2, 0.1], [0.2, 0.0], [0.6, 0.0]]
    )
    rows, momentum, mode = module.select_positive_radial_cut(
        {"k_vectors_nm_inv": vectors},
        (0.0, 0.6),
        tolerance=1.0e-12,
    )
    np.testing.assert_array_equal(rows, [1, 3, 4])
    np.testing.assert_allclose(momentum, [0.0, 0.2, 0.6])
    assert mode == "cartesian_ky_zero"
