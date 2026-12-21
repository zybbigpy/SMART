import importlib
import importlib.util
import sys
from pathlib import Path
import numpy as np
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _package_module(package_name: str, package_dir: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(
        package_name,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    assert spec.loader is not None
    spec.loader.exec_module(package)
    return importlib.import_module(f"{package_name}.{module_name}")


def test_r3g_path_and_flavor_weights_use_complete_eigenvectors():
    path_module = _module(
        "r3g_path",
        ROOT / "hf_postprocess" / "path.py",
    )
    plotting_module = _package_module(
        "r3g_postprocess_math",
        ROOT / "hf_postprocess",
        "plotting",
    )
    vectors = np.asarray(
        [[0.1, 0.0], [-0.2, 0.0], [0.0, 0.01], [0.0, 0.0], [0.2, 0.0]]
    )
    rows, kx = path_module.exact_ky_zero_path(vectors, tolerance=1.0e-12)
    np.testing.assert_array_equal(rows, [1, 3, 0, 4])
    np.testing.assert_allclose(kx, [-0.2, 0.0, 0.1, 0.2])

    eigenvectors = np.broadcast_to(np.eye(24), (2, 24, 24)).copy()
    weights = plotting_module.flavor_weights(eigenvectors)
    np.testing.assert_allclose(weights["K up"][:, :6], 1.0)
    np.testing.assert_allclose(weights["K up"][:, 6:], 0.0)
    total = sum(weights.values())
    np.testing.assert_allclose(total, 1.0)


def test_saved_spectrum_reconstruction_and_coupled_sector_weights():
    common = _package_module("r3g_saved_spectrum", ROOT / "hf_postprocess", "common")
    rng = np.random.default_rng(8)
    h = np.zeros((2, 24, 24), complex)
    # Coherent valleys in one spin sector, two separate opposite-spin blocks.
    for start, stop in [(0, 12), (12, 18), (18, 24)]:
        x = rng.normal(size=(2, stop-start, stop-start)) + 1j*rng.normal(size=(2, stop-start, stop-start))
        h[:, start:stop, start:stop] = x + x.conj().swapaxes(-1, -2)
    energies, vectors = np.linalg.eigh(h)
    phases = np.exp(1j*rng.uniform(-np.pi, np.pi, energies.shape))
    artifact = SimpleNamespace(eigenvalues=energies/1000, eigenvectors=vectors*phases[:, None, :],
                               metadata={"energy_unit": "eV"})
    rebuilt = common.saved_hamiltonian_mev(artifact)
    np.testing.assert_allclose(rebuilt, h, atol=1e-12)
    occupations = 1/(1+np.exp(energies))
    rho = np.einsum("kan,kn,kbn->kab", vectors, occupations, vectors.conj())
    sectors = common.flavor_sectors(rebuilt, 1e-8)
    assert sectors == [(0, 1), (2,), (3,)]
    bands = common.sector_bands(rho, rebuilt, sectors, 1e-9)
    np.testing.assert_allclose(np.sort(np.concatenate([b["energies_mev"] for b in bands], axis=1)), energies, atol=1e-12)
    for band in bands:
        np.testing.assert_allclose(band["flavor_weights"].sum(axis=-1), 1, atol=1e-12)
        np.testing.assert_allclose(band["occupations"], 1/(1+np.exp(band["energies_mev"])), atol=1e-12)


def test_ivc_winding_and_c3_charge_of_synthetic_vortex():
    ivc = _package_module("r3g_vortex", ROOT / "hf_postprocess", "ivc")
    theta = np.arange(24)*2*np.pi/24
    k = np.concatenate([r*np.column_stack([np.cos(theta), np.sin(theta)]) for r in [.5, 1., 1.5]])
    values = k[:, 0] + 1j*k[:, 1]
    rotation = ivc.rotation_map(k, 2*np.pi/3, 1e-10)
    charge = ivc.c3_charge(values, rotation)
    assert charge["charge_mod3"] == 1
    np.testing.assert_allclose(charge["lambda_abs"], 1, atol=1e-12)
    valid = [r for r in ivc.ring_windings(k, values, np.ones(len(k), bool), .2) if r["valid"]]
    assert valid
    assert all(r["winding"] == 1 for r in valid)
