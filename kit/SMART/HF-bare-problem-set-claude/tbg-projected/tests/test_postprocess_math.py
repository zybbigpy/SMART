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


def test_tbg_path_unwraps_kp_across_periodic_boundary():
    module = _module(
        "tbg_high_symmetry",
        ROOT / "hf_postprocess" / "high_symmetry.py",
    )
    b1 = np.array([-np.sqrt(3.0), 0.0])
    b2 = np.array([np.sqrt(3.0) / 2.0, -1.5])
    indices, fractional, ticks, labels = module.integer_mesh_path(
        12,
        12,
        b1=b1,
        b2=b2,
    )

    assert labels == [r"$K$", r"$\Gamma$", r"$M$", r"$K'$"]
    np.testing.assert_allclose(
        fractional[ticks],
        [[2 / 3, 1 / 3], [0, 0], [1 / 2, 0], [1 / 3, -1 / 3]],
    )
    np.testing.assert_array_equal(indices[-3:], [6 * 12, 5 * 12 + 10, 4 * 12 + 8])

    distances = module.path_distances(fractional, b1, b2)
    segment_lengths = np.diff(distances[ticks])
    np.testing.assert_allclose(segment_lengths, [1.0, np.sqrt(3.0) / 2.0, 0.5])
