import json
import os
import re
import subprocess
import sys
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[1]


EXPECTED_HEADINGS = [
    "1. Objective",
    "2. Scope and information boundary",
    "3. Supplied infrastructure",
    "4. Fixed physical setup",
    "5. Scientific representation",
    "6. Interaction and normalization",
    "7. Required runs",
    "8. Required artifacts",
    "9. Acceptance criteria",
    "10. Reproduction interface",
    "11. Environment",
]


def test_local_problem_and_schema_are_available():
    text = (ROOT / "problem.md").read_text(encoding="utf-8")
    assert re.findall(r"^## (.+)$", text, re.MULTILINE) == EXPECTED_HEADINGS
    assert "schema/artifact-schema.md" in text
    assert (ROOT / "schema" / "artifact-schema.md").is_file()
    assert (ROOT / "hf_postprocess" / "artifacts.py").is_file()
    for document in ROOT.rglob("*.md"):
        if document == ROOT / "problem.md" or document.parts[-2] in {
            "schema", "single_particle", "hf_postprocess"
        }:
            assert "../" not in document.read_text(encoding="utf-8"), document


def test_problem_does_not_require_private_middleware():
    text = (ROOT / "problem.md").read_text(encoding="utf-8").lower()
    assert "$projected-hf" not in text
    assert "hf-skill-answers" not in text
    assert "use the skill" not in text


def test_supplied_config_paths_stay_inside_this_case():
    configs = sorted(ROOT.glob("config*.json"))
    assert configs
    for config_path in configs:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        assert config["case_id"]
        assert {"runs", "postprocess"} <= config["paths"].keys()
        for value in config["paths"].values():
            path = Path(value)
            assert not path.is_absolute() and not PureWindowsPath(value).drive
            assert ".." not in PureWindowsPath(value).parts
            assert (ROOT / path).resolve().is_relative_to(ROOT)


def test_supplied_command_entry_points_load_locally():
    modules = ["hf_postprocess.run"]
    modules += ["single_particle." + p.stem for p in sorted(
        (ROOT / "single_particle").glob("run*.py")
    )]
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["MPLBACKEND"] = "Agg"
    for module in modules:
        result = subprocess.run(
            [sys.executable, "-B", "-m", module, "--help"],
            cwd=ROOT, env=environment, capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "--config" in result.stdout
