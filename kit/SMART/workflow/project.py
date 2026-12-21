"""Create portable task entry scripts and project-local hook configuration."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

from . import runtime

BOOTSTRAP = '''from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
TASK = ROOT / "hf_task.json"
config = json.loads(TASK.read_text(encoding="utf-8-sig"))
collection = (ROOT / config["collection"]).resolve()
sys.path.insert(0, str(collection))
sys.dont_write_bytecode = True
'''


# The projected-HF kernels run in complex64, whose density residual has a noise floor near 1e-8;
# that skill's own solver defaults to 1e-6. A default at the floor could never be met reliably.
DENSITY_TOLERANCE = {"projected-hf": 1e-6}


def scaffold(root, collection, skill):
    root, collection = Path(root).resolve(), Path(collection).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if skill not in runtime.SKILLS:
        raise ValueError("Unknown skill")
    # Different Windows drives have no relative path; keep collection and task together.
    try:
        relative_collection = Path(os.path.relpath(collection, root)).as_posix()
    except ValueError:
        raise ValueError("Place the task and collection on the same volume before creating portable launchers")
    task = root / "hf_task.json"
    if not task.exists():
        runtime.write(task, {"version": runtime.SCHEMA, "collection": relative_collection, "skill": skill,
                            "adapter": "case_adapter.py", "inputs": ["case_adapter.py", "config.json"],
                            "specification": ["specification.md"], "postprocess": "hf-postprocess",
                            "seeds": ["symmetric", "ordered"],
                            "energy_residual": {"definition": "absolute_successive_energy_change", "tolerance": 1e-8,
                                                "quantity": "HF_energy", "units": "",
                                                "normalization": ""},
                            "density_residual": {"definition": "declare_unmixed_density_norm",
                                                 "tolerance": DENSITY_TOLERANCE.get(skill, 1e-8)},
                            # A placeholder the task rejects: the agent must state the budget.
                            "iterations": {"maximum": 0, "fixed_by_problem": False},
                            "refinement": None,
                            "checks": {"code": ["density_convention", "noninteracting_limit"],
                                       "results": ["particle_number", "energy_consistency"]}})
    else:
        data = runtime.read(task)
        data["collection"] = relative_collection
        runtime.write(task, data)
    for name, kind in (("hf_smoke.py", "smoke"), ("hf_run.py", "run"), ("hf_postprocess.py", "postprocess")):
        text = BOOTSTRAP + f'from workflow.runtime import entry\n\nif __name__ == "__main__":\n    raise SystemExit(entry("{kind}", __file__))\n'
        target = root / name
        if target.exists() and target.read_text(encoding="utf-8") != text:
            raise ValueError("Refusing to replace a custom entry script: " + name)
        target.write_text(text, encoding="utf-8")
    hook = BOOTSTRAP + 'from workflow.hooks import main\n\nif __name__ == "__main__":\n    raise SystemExit(main(TASK))\n'
    target = root / "hf_hook.py"
    if target.exists() and target.read_text(encoding="utf-8") != hook:
        raise ValueError("Refusing to replace a custom hf_hook.py")
    target.write_text(hook, encoding="utf-8")
    return {"status": "created", "entries": ["hf_smoke.py", "hf_run.py", "hf_postprocess.py", "hf_hook.py"],
            "message": "Fill hf_task.json and implement the scientific adapter; then install project hooks."}


HOOK_CODE = "import pathlib,runpy; p=pathlib.Path.cwd(); f=next((d/'hf_hook.py' for d in (p,*p.parents) if (d/'hf_hook.py').is_file()),None); runpy.run_path(str(f),run_name='__main__') if f else None"


def hook_python(executable=None):
    """Select and probe a local interpreter without resolving venv symlinks."""
    value = os.fspath(executable) if executable is not None else sys.executable
    if not value or any(char in value for char in "\r\n\x00"):
        raise ValueError("Specify a Python 3.10+ executable with --python")
    candidate = os.path.expanduser(value)
    if not os.path.isfile(candidate):
        candidate = shutil.which(candidate)
    if not candidate:
        raise ValueError("Hook Python executable was not found: " + value)
    # resolve()/realpath() can turn a venv/bin/python symlink into system Python.
    candidate = os.path.abspath(candidate)
    probe = "import json,sys; print(json.dumps({'version':list(sys.version_info[:3]),'executable':sys.executable}))"
    try:
        result = subprocess.run([candidate, "-B", "-c", probe], capture_output=True,
                                text=True, timeout=15, check=True)
        identity = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("Cannot start hook Python " + candidate + ": " + str(exc)) from exc
    version = identity.get("version") if isinstance(identity, dict) else None
    if (not isinstance(version, list) or len(version) != 3
            or any(type(part) is not int for part in version)):
        raise ValueError("Hook Python returned an invalid version: " + candidate)
    if tuple(version) < (3, 10, 0):
        raise ValueError("HF workflow hooks require Python 3.10+; " + candidate
                         + " reports " + ".".join(map(str, version))
                         + ". Run setup with your intended environment or use --python.")
    actual = identity.get("executable")
    if not isinstance(actual, str) or not os.path.isabs(actual) or not os.path.isfile(actual):
        raise ValueError("Python did not identify an accessible interpreter: " + candidate)
    # A launcher such as py.exe or a PATH shim is not a stable interpreter.
    # Pin the executable it actually started, preserving any venv symlink.
    return os.path.abspath(actual), ".".join(map(str, version))


def hook_command(executable, *, windows):
    if windows:
        # Works when the host starts commands through either cmd or PowerShell.
        # Encoding keeps spaces, Unicode and shell metacharacters literal.
        quote = lambda value: "'" + value.replace("'", "''") + "'"
        script = "$ErrorActionPreference = 'Stop'; & " + quote(executable) + " -B -c " + quote(HOOK_CODE) + "; exit $LASTEXITCODE"
        encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        return "powershell.exe -NoProfile -NonInteractive -EncodedCommand " + encoded
    return shlex.quote(executable) + " -B -c " + shlex.quote(HOOK_CODE)


def verify_hook_launch(root, executable, command):
    """Exercise the exact shell command and stdin before changing host settings."""
    token = uuid.uuid4().hex
    payload = json.dumps({"hook_event_name": "HFWorkflowProbe", "probe": token})
    try:
        result = subprocess.run(command, shell=True, cwd=root, input=payload,
                                capture_output=True, text=True, timeout=30, check=True)
        response = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise ValueError("Hook startup check failed before installation: " + str(detail)[-2000:]) from exc
    if (not isinstance(response, dict) or response.get("probe") != token
            or response.get("task") != str(root / "hf_task.json")
            or os.path.normcase(response.get("python", "")) != os.path.normcase(executable)):
        raise ValueError("Hook startup check did not reach the selected Python and task. "
                         "Check the generated hf_hook.py and its collection path.")
    return {"launcher": "passed", "stdin": "passed", "workflow_import": "passed",
            "native_dispatch": "unverified"}


def owned_hook_command(command):
    """Recognize our exact bootstrap, even if a copied task lacks its receipt."""
    if not isinstance(command, str):
        return False
    try:
        parts = shlex.split(command)
        if len(parts) == 4 and parts[1:] == ["-B", "-c", HOOK_CODE]:
            return True
        prefix = "powershell.exe -NoProfile -NonInteractive -EncodedCommand "
        if command.startswith(prefix):
            script = base64.b64decode(command[len(prefix):], validate=True).decode("utf-16le")
            start = "$ErrorActionPreference = 'Stop'; & '"
            end = "' -B -c '" + HOOK_CODE.replace("'", "''") + "'; exit $LASTEXITCODE"
            if script.startswith(start) and script.endswith(end):
                executable = script[len(start):-len(end)].replace("''", "'")
                return command == hook_command(executable, windows=True)
    except (ValueError, UnicodeError):
        pass
    return False


def hook_config(root, harness, write=False, python=None):
    root = Path(root).resolve()
    if not (root / "hf_hook.py").is_file():
        raise ValueError("Create the portable task entry scripts first")
    if harness not in ("codex", "claude"):
        raise ValueError("Supported harnesses: codex, claude")
    executable, version = hook_python(python)
    # Project inputs stay relative; host settings deliberately bind a local
    # interpreter. Regenerate settings after moving to another environment.
    command = hook_command(executable, windows=os.name == "nt")
    launch_check = verify_hook_launch(root, executable, command)
    handler = {"type": "command", "command": command, "timeout": 30}
    if harness == "codex":
        if os.name == "nt":
            handler["commandWindows"] = command
        target = root / ".codex" / "hooks.json"
    else:
        target = root / ".claude" / "settings.json"
    hooks = {"PreToolUse": [{"matcher": "Bash|PowerShell", "hooks": [handler]}],
             "PostToolUse": [{"matcher": "*", "hooks": [handler]}]}
    if harness == "claude":
        hooks["PostToolUseFailure"] = [{"matcher": "*", "hooks": [handler]}]
    config = {"hooks": hooks}
    if write:
        receipt = root / ".hf" / ("hook-installation-" + harness + ".json")
        previous = runtime.read(receipt) if receipt.exists() else {}
        config = runtime.read(target) if target.exists() else {}
        existing = config.setdefault("hooks", {})
        # Retire the exact legacy launchers and prior installations, including
        # a different interpreter, while preserving unrelated hooks.
        owned_commands = {command, 'python3 -B -c "' + HOOK_CODE + '"',
                          'python -B -c "' + HOOK_CODE + '"'}
        owned_commands.update(previous.get("commands", []))
        for event, groups in hooks.items():
            kept = []
            for group in existing.get(event, []):
                # A matching basename alone does not make another hook ours.
                others = [h for h in group.get("hooks", [])
                          if h.get("command") not in owned_commands
                          and not owned_hook_command(h.get("command"))]
                if others:
                    kept.append({**group, "hooks": others})
            existing[event] = kept + groups
        runtime.write(target, config)
        runtime.write(receipt, {"python": executable, "python_version": version,
                                "platform": sys.platform, "commands": [command],
                                "launch_check": launch_check})
    return {"status": "written" if write else "preview", "file": target.relative_to(root).as_posix(),
            "python": executable, "python_version": version,
            "launch_check": launch_check,
            "configuration": config, "message": "Hooks are bound to this Python executable. Regenerate settings after moving machines or environments. Follow the host's hook review/reload procedure, then verify both callbacks through real tool events. Standalone handler tests do not prove host activation."}


def environment_report(skill, python=None):
    """Check runtime capabilities in the selected interpreter, not this process."""
    if skill not in runtime.SKILLS:
        raise ValueError("Unknown skill")
    executable, version = hook_python(python)
    probe = r'''
import json, re, sys
report = {"checks": {}, "packages": {}, "issues": []}
def minimum(module, name, required):
    value = module.__version__
    report["packages"][name] = value
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", value)
    if not match or tuple(map(int, match.groups())) < required:
        raise RuntimeError(name + " requires >= " + ".".join(map(str, required)) + "; found " + value)
try:
    import numpy as np
    minimum(np, "numpy", (1, 26, 4))
    matrix = np.array([[1., .2+.3j], [.2-.3j, -1.]], dtype=np.complex128)
    energy, vectors = np.linalg.eigh(matrix)
    error = float(max(np.max(np.abs(vectors.conj().T @ vectors - np.eye(2))),
                      np.max(np.abs(matrix @ vectors - vectors * energy))))
    report["checks"]["numpy_eigensystem"] = {"passed": bool(np.isfinite(error) and error <= 1e-10), "error": error}
    if not report["checks"]["numpy_eigensystem"]["passed"]:
        raise RuntimeError("NumPy/LAPACK failed the complex Hermitian eigensystem check")
except Exception as exc:
    report["issues"].append("NumPy: " + type(exc).__name__ + ": " + str(exc))
if sys.argv[1] == "projected-hf":
    try:
        import jax, jaxlib, jax.numpy as jnp
        minimum(jax, "jax", (0, 4, 30))
        minimum(jaxlib, "jaxlib", (0, 4, 30))
        kernel = np.arange(16).reshape(1, 1, 2, 2, 2, 2).astype(np.complex64) * (1+.25j)
        density = np.array([[[.6, .1j], [-.1j, .4]]], dtype=np.complex64)
        contract = jax.jit(lambda k, r: jnp.einsum("kpabcd,pdc->kab", k, r))
        observed = np.asarray(contract(jnp.asarray(kernel), jnp.asarray(density)))
        expected = np.einsum("kpabcd,pdc->kab", kernel, density)
        error = float(np.max(np.abs(observed - expected)))
        report["checks"]["jax_jit_contraction"] = {"passed": bool(np.isfinite(error) and error <= 1e-5), "error": error}
        report["backend"] = jax.default_backend()
        report["devices"] = [str(device) for device in jax.devices()]
        if not report["checks"]["jax_jit_contraction"]["passed"]:
            raise RuntimeError("JAX failed the compiled complex kernel-density contraction")
    except Exception as exc:
        report["issues"].append("JAX: " + type(exc).__name__ + ": " + str(exc))
print(json.dumps(report, ensure_ascii=True))
'''
    try:
        completed = subprocess.run([executable, "-B", "-c", probe, skill], capture_output=True,
                                   text=True, timeout=60, check=True)
        result = json.loads(completed.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        result = {"checks": {}, "packages": {}, "issues": ["Environment probe failed: " + str(detail)[-2000:]]}
    # Nonfinite numerical output is a failed environment check, never evidence.
    for check in result.get("checks", {}).values():
        if not check.get("passed"):
            check["error"] = None
    return {**result, "status": "ready" if not result["issues"] else "environment_required",
            "python": executable, "python_version": version, "skill": skill,
            "scope": "Local environment startup and numerical operations; run model smoke tests in the actual compute environment."}
