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


def test_r5g_single_particle_smoke(tmp_path):
    _run_case(
        """
import json
from pathlib import Path
import numpy as np
from single_particle.geometry import SingleParticleConfig
from single_particle.provider import build

config = json.loads(Path("config_smoke.json").read_text())
sp_config = SingleParticleConfig.from_dict(config["single_particle"])
payload = build(sp_config)
g_indices = sorted({label["G"] for label in payload["microscopic_labels"]})
vectors = np.asarray(g_indices) @ sp_config.b_vectors_nm_inv
radii = np.linalg.norm(vectors, axis=1) / np.linalg.norm(sp_config.b_vectors_nm_inv[0])
np.testing.assert_allclose(np.sort(radii**2), np.repeat([0, 1, 3, 4], [1, 6, 6, 6]))
assert payload["h0"].shape == (4, 12, 12)
assert payload["psi"].shape == (4, 760, 12)
overlap = np.einsum("kma,kmb->kab", payload["psi"].conj(), payload["psi"])
assert np.max(np.abs(overlap - np.eye(12))) < 1e-10
assert payload["sewing_x"].shape == (760, 760)
""",
        tmp_path,
    )
