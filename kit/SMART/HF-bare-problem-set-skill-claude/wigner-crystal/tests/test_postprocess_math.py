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


def test_wigner_path_uses_problem_integer_nodes():
    module = _module(
        "wc_high_symmetry",
        ROOT / "hf_postprocess" / "high_symmetry.py",
    )
    integer = np.asarray([(i, j) for i in range(12) for j in range(12)])
    rows, fractional, ticks, labels = module.exact_mesh_path(
        integer,
        (12, 12),
        np.asarray([[0, 0], [0.5, 0], [2 / 3, 1 / 3], [0, 0]]),
        ["G", "M", "K", "G"],
    )
    np.testing.assert_allclose(
        fractional[ticks],
        [[0, 0], [0.5, 0], [2 / 3, 1 / 3], [0, 0]],
    )
    np.testing.assert_array_equal(integer[rows[ticks]], [[0, 0], [6, 0], [8, 4], [0, 0]])
    assert labels == [r"$\Gamma$", r"$M$", r"$K$", r"$\Gamma$"]
    basis = np.asarray([[1.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0]])
    vectors = (integer / 12.0) @ basis
    recovered = module.reciprocal_basis_from_mesh(integer, vectors, (12, 12))
    np.testing.assert_allclose(recovered, basis)
    distance = module.path_distances(fractional, recovered)
    lengths = np.diff(distance[ticks])
    np.testing.assert_allclose(
        lengths / lengths[0],
        [1.0, 1.0 / np.sqrt(3.0), 2.0 / np.sqrt(3.0)],
    )
