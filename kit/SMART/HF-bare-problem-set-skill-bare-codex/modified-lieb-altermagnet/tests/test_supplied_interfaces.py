import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _run_case(code: str, tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["BARE_TEST_TMP"] = str(tmp_path)
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_modified_lieb_single_particle_smoke(tmp_path):
    _run_case(
        """
import json
from pathlib import Path
import numpy as np
from single_particle.tb_model import (
    TBParameters,
    gamma_centered_mesh,
    primitive_bloch_h0,
    supercell_bloch_h0,
)

config = json.loads(Path("config_smoke.json").read_text())
parameters = TBParameters.from_dict(config["single_particle"])
k_vectors, k_integer = gamma_centered_mesh(4, 4)
h0 = primitive_bloch_h0(k_vectors, parameters)
assert h0.shape == (16, 3, 3)
assert k_integer.shape == (16, 2)
assert np.max(np.abs(h0 - h0.swapaxes(-1, -2).conj())) < 1e-13

k = np.array([[0.37, -0.21]])
matrix = primitive_bloch_h0(k, parameters)[0]
expected = np.array([
    [parameters.eps_A, 2*parameters.t1*np.cos(k[0,0]/2), 2*parameters.t1*np.cos(k[0,1]/2)],
    [2*parameters.t1*np.cos(k[0,0]/2), 0, 4*parameters.t2*np.cos(k[0,0]/2)*np.cos(k[0,1]/2)],
    [2*parameters.t1*np.cos(k[0,1]/2), 4*parameters.t2*np.cos(k[0,0]/2)*np.cos(k[0,1]/2), 0],
])
np.testing.assert_allclose(matrix, expected, atol=1e-13)

supercell = supercell_bloch_h0(np.zeros((1, 2)), 2, 2, parameters)[0]
assert supercell.shape == (12, 12)
assert np.max(np.abs(supercell - supercell.conj().T)) < 1e-13

k_reduced = np.array([[0.31, -0.22]])
folded = []
for mx in range(2):
    for my in range(2):
        shifted = k_reduced + np.array([[np.pi*mx, np.pi*my]])
        folded.extend(np.linalg.eigvalsh(primitive_bloch_h0(shifted, parameters)[0]))
supercell_bands = np.linalg.eigvalsh(
    supercell_bloch_h0(k_reduced, 2, 2, parameters)[0]
)
np.testing.assert_allclose(np.sort(supercell_bands), np.sort(folded), atol=1e-12)
""",
        tmp_path,
    )
