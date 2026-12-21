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


def test_ahc_exact_mesh_path_contains_declared_nodes():
    module = _module(
        "ahc_high_symmetry",
        ROOT / "hf_postprocess" / "high_symmetry.py",
    )
    indices, fractional, ticks, labels = module.integer_mesh_path(12, 12)
    assert labels == [r"$\Gamma$", r"$K$", r"$M$", r"$\Gamma$"]
    np.testing.assert_allclose(fractional[ticks], [[0, 0], [2 / 3, 1 / 3], [1 / 2, 0], [0, 0]])
    assert np.all(indices >= 0)
    assert np.all(indices < 144)
    basis = np.asarray([[1.0, 0.0], [-0.5, np.sqrt(3.0) / 2.0]])
    distance = module.path_distances(fractional, basis)
    lengths = np.diff(distance[ticks])
    np.testing.assert_allclose(
        lengths / lengths[0],
        [1.0, 0.5, np.sqrt(3.0) / 2.0],
    )


def test_occupied_bundle_chern_on_periodic_two_band_model():
    module = _module(
        "ahc_topology",
        ROOT / "hf_postprocess" / "topology.py",
    )
    n = 12
    hamiltonians = []
    for i in range(n):
        for j in range(n):
            kx = 2 * np.pi * i / n
            ky = 2 * np.pi * j / n
            vector = np.array(
                [np.sin(kx), np.sin(ky), -1.0 + np.cos(kx) + np.cos(ky)]
            )
            hamiltonians.append(
                [
                    [vector[2], vector[0] - 1j * vector[1]],
                    [vector[0] + 1j * vector[1], -vector[2]],
                ]
            )
    _, eigenvectors = np.linalg.eigh(np.asarray(hamiltonians))
    identity = np.broadcast_to(np.eye(2), (n * n, 2, 2)).copy()
    occupations = np.tile([1.0, 0.0], (n * n, 1))
    result = module.occupied_bundle_diagnostics(
        identity,
        eigenvectors,
        occupations,
        (n, n),
        np.eye(2),
        np.eye(2),
    )
    assert abs(abs(result["chern"]) - 1.0) < 1e-10
    assert result["maximum_boundary_truncation_loss"] < 1e-12
