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


def test_tbg_single_particle_smoke(tmp_path):
    _run_case(
        """
import json
import os
from pathlib import Path
import numpy as np
from single_particle.tbg_single_particle import generate_single_particle

config = json.loads(Path("config_smoke.json").read_text())
out = Path(os.environ["BARE_TEST_TMP"]) / "tbg"
generate_single_particle(config["single_particle"], out, gauge_mode="c2t_tr")
coeff = np.load(out / "coeff.npy")
energy = np.load(out / "sp_energy.npy")
assert coeff.shape[:2] == (6, 6)
assert energy.shape == (6, 6, 2, 2)
assert np.max(np.abs(np.sum(np.abs(coeff) ** 2, axis=(2, 3, 6)) - 1.0)) < 1e-10
assert not (out / "interaction_ft.npy").exists()
""",
        tmp_path,
    )
