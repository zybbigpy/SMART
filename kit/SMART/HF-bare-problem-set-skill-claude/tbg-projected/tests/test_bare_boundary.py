import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_no_generated_or_reference_answer_paths():
    forbidden_names = {
        "history.json",
        "observables.json",
        "results",
        "psu_results",
        "hf_core.py",
        "solver.py",
    }
    violations = []
    for path in (p for name in ("single_particle", "hf_postprocess")
                 for p in (ROOT / name).rglob("*")):
        if "outputs" in path.relative_to(ROOT).parts or path.name in forbidden_names:
            violations.append(str(path.relative_to(ROOT)))
    assert not violations, violations


def test_band_postprocessors_do_not_interpolate_or_import_solver_code():
    for source in (ROOT / "hf_postprocess").glob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert "scipy.interpolate" not in text
        assert "import solver" not in text
        assert "from solver" not in text


def _normalized(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def _identifier(node: ast.AST) -> str | None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def test_supplied_single_particle_code_is_strictly_one_body():
    forbidden_fragments = {
        "densitymatrix",
        "fock",
        "formfactor",
        "hartree",
        "interaction",
        "meanfield",
        "occupation",
        "projector",
        "scf",
        "seed",
        "selfenergy",
        "solver",
    }
    for source in (ROOT / "single_particle").rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(source))
        for node in ast.walk(tree):
            identifier = _identifier(node)
            if identifier is None:
                continue
            normalized = _normalized(identifier)
            matched = sorted(
                fragment for fragment in forbidden_fragments if fragment in normalized
            )
            assert not matched, (
                f"Supplied single-particle code contains forbidden HF identifier "
                f"{source.relative_to(ROOT)}:{getattr(node, 'lineno', '?')} "
                f"({identifier}; matched {matched})"
            )


def test_single_particle_config_sections_contain_no_interaction_parameters():
    forbidden_fragments = {
        "dielectric",
        "epsilon",
        "exchange",
        "gate",
        "hartree",
        "interaction",
        "screen",
    }
    for config_path in ROOT.glob("config*.json"):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for key in config.get("single_particle", {}):
            normalized = _normalized(key)
            matched = sorted(
                fragment for fragment in forbidden_fragments if fragment in normalized
            )
            assert not matched, (
                f"Interaction parameter {key!r} is inside single_particle in "
                f"{config_path.relative_to(ROOT)}"
            )


def test_postprocess_defines_no_hf_construction_entry_points():
    forbidden_fragments = {
        "buildfock",
        "buildhartree",
        "diagonalizehf",
        "formfactor",
        "meanfield",
        "selfconsistent",
        "selfenergy",
        "solvehf",
        "solver",
        "updatedensity",
    }
    for source in (ROOT / "hf_postprocess").rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            normalized = _normalized(node.name)
            matched = sorted(
                fragment for fragment in forbidden_fragments if fragment in normalized
            )
            assert not matched, (
                f"Postprocess defines an HF construction entry point: "
                f"{source.relative_to(ROOT)}:{node.lineno} ({node.name})"
            )


def test_postprocess_contains_no_hidden_hf_construction():
    forbidden_fragments = {
        "buildfock",
        "buildhartree",
        "diagonalizehf",
        "exchangeinteraction",
        "fockkernel",
        "formfactor",
        "hartreekernel",
        "interactionkernel",
        "makefock",
        "makehartree",
        "selfconsistent",
        "selfenergy",
        "solvehf",
        "updatedensity",
    }
    forbidden_calls = {
        "eigvalsh",
        "eigh",
        "fixedpoint",
        "minimize",
        "root",
        "solvehf",
    }
    forbidden_import_fragments = {
        "folded_pw.solver",
        "hartree_fock",
        "projected_hf",
    }

    for source in (ROOT / "hf_postprocess").rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            identifier = _identifier(node)
            if identifier is not None:
                normalized = _normalized(identifier)
                matched = sorted(
                    fragment for fragment in forbidden_fragments if fragment in normalized
                )
                assert not matched, (
                    f"Postprocess contains hidden HF construction identifier "
                    f"{source.relative_to(ROOT)}:{getattr(node, 'lineno', '?')} "
                    f"({identifier}; matched {matched})"
                )
            if isinstance(node, ast.Call):
                called = _identifier(node.func)
                if called is not None:
                    normalized = _normalized(called)
                    assert normalized not in forbidden_calls, (
                        f"Postprocess calls forbidden construction/diagonalization entry "
                        f"{source.relative_to(ROOT)}:{node.lineno} ({called})"
                    )
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = [node.module or ""]
            else:
                imported = []
            for module in imported:
                assert not any(
                    fragment in module.lower()
                    for fragment in forbidden_import_fragments
                ), (
                    f"Postprocess imports HF runtime module "
                    f"{source.relative_to(ROOT)}:{node.lineno} ({module})"
                )
