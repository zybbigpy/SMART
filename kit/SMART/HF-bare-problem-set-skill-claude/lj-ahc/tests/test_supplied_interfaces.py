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


def test_lj_single_particle_smoke(tmp_path):
    _run_case(
        """
import json
from pathlib import Path
import numpy as np
from single_particle import SingleParticleConfig, build

config = json.loads(Path("config_smoke.json").read_text())
payload = build(SingleParticleConfig.from_dict(config["single_particle"]))
assert payload["h0"].shape == (4, 19, 19)
assert payload["psi"].shape == (4, 38, 19)
assert payload["sewing_x"].shape == (38, 38)
assert payload["g_integer"].shape == (19, 2)
overlap = np.einsum("kma,kmb->kab", payload["psi"].conj(), payload["psi"])
np.testing.assert_allclose(overlap, np.broadcast_to(np.eye(19), overlap.shape), atol=1e-12)
np.testing.assert_allclose(payload["h0"], payload["h0"].swapaxes(-1, -2).conj(), atol=1e-13)
""",
        tmp_path,
    )
