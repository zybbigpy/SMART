"""Two entry points, two reports, and no separately managed workflow state.

The adapter owns scientific equations and saved-state validation. This module
owns report contracts, source freshness, seed coverage, immutable attempts, and
the decision of which results may support a claim.
Python 3.10+; standard library only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PureWindowsPath
import signal
import sys
import threading
import time
import traceback
import uuid

SKILLS = ("hartree-fock-kp", "hartree-fock-folded-plane-wave", "projected-hf", "hartree-fock-realspace")
FACTOR = 10
SETTLED = 0.01
SCHEMA = 3
DRY_RUN_SECONDS = 300


def finite_tree(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite JSON value")
    if isinstance(value, dict):
        for child in value.values():
            finite_tree(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            finite_tree(child)


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    result = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    finite_tree(result)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object: " + str(path))
    return result


def write(path, data):
    finite_tree(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def relative(root, value):
    if (not isinstance(value, str) or not value or Path(value).is_absolute()
            or PureWindowsPath(value).drive or PureWindowsPath(value).root):
        raise ValueError("Use a nonempty relative path: " + str(value))
    return (Path(root) / value.replace("\\", "/")).resolve()


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def strings(value, name):
    if (not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() for x in value)
            or len(set(value)) != len(value)):
        raise ValueError(name + " must be a nonempty list of unique strings")
    return value


class Task:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.root = self.path.parent
        self.data = d = read(self.path)
        if d.get("version") != SCHEMA or d.get("skill") not in SKILLS:
            raise ValueError("Task requires version 3 and a supported HF skill. Declare separate energy_residual and density_residual contracts; never relabel an old density residual as energy.")
        self.collection = relative(self.root, d["collection"])
        self.skill = self.collection / d["skill"]
        if not (self.skill / "SKILL.md").is_file():
            raise ValueError("Selected skill is missing")
        self.adapter_path = relative(self.root, d["adapter"])
        if not self.adapter_path.is_file():
            raise ValueError("Adapter does not exist")
        strings(d["inputs"], "inputs")
        strings(d["specification"], "specification")
        strings(d["seeds"], "seeds")
        for name in d["specification"] + [d["postprocess"]]:
            if not relative(self.root, name).exists():
                raise ValueError("Missing supplied input: " + name)
        for name in ("energy_residual", "density_residual"):
            tolerance = d[name]["tolerance"]
            if type(tolerance) not in (int, float) or tolerance <= 0 or not math.isfinite(FACTOR * tolerance):
                raise ValueError(name + " tolerance must be positive and finite")
            if not isinstance(d[name].get("definition"), str) or not d[name]["definition"].strip():
                raise ValueError("Declare the " + name + " definition")
        if d["energy_residual"]["definition"] != "absolute_successive_energy_change":
            raise ValueError("Energy residual must be abs(E_n - E_previous), with the declared thermodynamic quantity")
        for field in ("quantity", "units", "normalization"):
            value = d["energy_residual"].get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Declare energy " + field)
        budget = d.get("iterations")
        if (not isinstance(budget, dict) or type(budget.get("maximum")) is not int or budget["maximum"] < 1
                or type(budget.get("fixed_by_problem")) is not bool):
            raise ValueError('Declare the SCF iteration budget as "iterations": {"maximum": <positive integer>, '
                             '"fixed_by_problem": <true|false>}. Use the maximum the problem states when it states one')
        levels = d.get("refinement")
        if not isinstance(levels, list) or any(
                not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(not isinstance(label, str) or not label.strip() for label in pair) for pair in levels):
            raise ValueError('Declare the refinement levels as "refinement": [["<coarser group>", "<finer group>"], ...], one pair per '
                             'cutoff, mesh, or grid the problem leaves open or asks to refine, using the group labels of the records. '
                             'Use [] only when the problem fixes every numerical parameter and asks for no refinement')
        for stage in ("code", "results"):
            strings(d["checks"][stage], "checks." + stage)
        # True while hf_smoke.py executes the adapter, including its dry run of compute().
        self.smoke = False
        self.smoke_report = self.root / "smoke_report.json"
        self.latest = self.root / ".hf" / "latest.json"

    def revision(self):
        files = {"task": self.path, "adapter": self.adapter_path}
        for name in ("hf_smoke.py", "hf_run.py", "hf_hook.py"):
            if (self.root / name).is_file():
                files["entry:" + name] = self.root / name
        names = self.data["inputs"] + self.data["specification"] + [self.data["postprocess"]]
        for name in names:
            source = relative(self.root, name)
            if not source.exists():
                raise ValueError("Missing tracked input: " + name)
            if source == self.root or any(source == self.root / x for x in ("runs", ".hf", "validation")):
                raise ValueError("Track source directories, not the task root or outputs")
            for file in sorted(source.rglob("*")) if source.is_dir() else [source]:
                if file.is_file() and not any(x in file.parts for x in ("__pycache__", ".git", ".pytest_cache")) and file.suffix not in (".pyc", ".pyo"):
                    label = file.relative_to(source).as_posix() if source.is_dir() else ""
                    files["input:" + name + "/" + label] = file
        # Include the selected scientific implementation as well as its prose.
        for base, label in ((self.skill, "skill"),):
            for file in sorted(base.rglob("*")):
                if not file.is_file() or any(x in file.parts for x in ("__pycache__", "verification", "tests")):
                    continue
                if file.suffix in (".py", ".md", ".json", ".yaml"):
                    files[label + ":" + file.relative_to(base).as_posix()] = file
        for name in ("runtime.py", "hooks.py"):
            files["workflow:" + name] = self.collection / "workflow" / name
        return hashlib.sha256(json.dumps([(name, digest(file)) for name, file in sorted(files.items())]).encode()).hexdigest()

    def module(self, path):
        sys.dont_write_bytecode = True
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        name = "hf_adapter_" + uuid.uuid4().hex
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def adapter(self):
        return self.module(self.adapter_path)

    def postprocessor(self, adapter=None):
        """Plotting glue. case_postprocess.py is outside the source fingerprint, so repairing a
        figure or a file path does not invalidate an accepted calculation."""
        glue = self.root / "case_postprocess.py"
        module = self.module(glue) if glue.is_file() else (adapter or self.adapter())
        return getattr(module, "postprocess", None)


@contextmanager
def operation(task):
    path = task.root / ".hf" / "operation.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        raise ValueError("Task is already running. Inspect .hf/operation.lock before removing an interrupted lock.")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"pid": os.getpid(), "started": timestamp()}, stream)
        yield
    finally:
        path.unlink(missing_ok=True)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


REVISION = ("A declared target may be revised once, when it is shown to be unattainable for an understood numerical reason "
            "(for example basis truncation at the declared cutoff). State that reason in the check's revision_reason and in the report. "
            "Never change the model, the basis, or the solution in order to satisfy a limit")


def reasoned(check):
    reason = check.get("revision_reason")
    return isinstance(reason, str) and len(reason.strip()) >= 20


def check_issues(checks, required, baseline=None):
    """Validate reported checks. Returns (issues, failures, revisions).

    ``issues`` are defects of the report itself: a missing, malformed, inconsistent, or
    weakened check. ``failures`` are well-formed checks whose result is a failure.
    ``revisions`` are targets relaxed in the one documented way described below.

    A quantitative check is an upper bound: observed <= limit. ``baseline`` holds what
    the first production attempt that reported a check declared for it, before its
    result was known: the numeric limit, or the wording of a non-numeric check. A later
    attempt may tighten that target freely. It may raise a numeric limit once, with a stated
    reason; the revised limit then binds every later attempt. A reworded non-numeric
    expectation is recorded as a revision and disclosed.
    """
    if not isinstance(checks, dict):
        return ["checks must be an object keyed by check ID"], [], []
    base = baseline or {}
    limits, wording, revised = base.get("limits", {}), base.get("expected", {}), base.get("revised", {})
    issues, failures, revisions = ["Missing check: " + key for key in required if key not in checks], [], []
    for key, check in checks.items():
        if not isinstance(check, dict) or type(check.get("passed")) is not bool or "observed" not in check or "expected" not in check:
            issues.append("Malformed check: " + key)
            continue
        try:
            finite_tree(check)
        except ValueError:
            issues.append("Nonfinite check: " + key)
            continue
        observed, limit = check["observed"], check.get("limit")
        if number(observed):
            if not number(limit):
                issues.append("Quantitative check lacks a numeric limit: " + key +
                              ". Report a nonnegative error as observed and its upper bound as limit")
            else:
                if check["passed"] != (observed <= limit):
                    issues.append("Inconsistent check: " + key + ". passed must equal observed <= limit")
                first = limits.get(key)
                if first is not None and limit > first * (1 + 1e-9):
                    if key in revised and limit > revised[key] * (1 + 1e-9):
                        issues.append("Relaxed check: " + key + " limit was already revised once, from " + repr(first) + " to " +
                                      repr(revised[key]) + ", and may not be raised again to " + repr(limit))
                    elif key in revised or reasoned(check):
                        revisions.append({"check": key, "from": first, "to": limit,
                                          "reason": check["revision_reason"].strip() if reasoned(check) else "revised in an earlier attempt"})
                    else:
                        issues.append("Relaxed check: " + key + " limit was raised from " + repr(first) + " to " + repr(limit) +
                                      " without a revision_reason. " + REVISION)
        elif key in limits:
            issues.append("Relaxed check: " + key + " no longer reports the numeric observed value and limit it first declared")
        elif key in wording and check["expected"] != wording[key]:
            # Wording cannot be compared like a number, so a reworded expectation is disclosed rather than refused.
            revisions.append({"check": key, "from": wording[key], "to": check["expected"],
                              "reason": check["revision_reason"].strip() if reasoned(check) else "reworded without a stated reason"})
        if not check["passed"]:
            failures.append("Failed check: " + key)
    return issues, failures, revisions


def declared_baseline(task, before=None):
    """Declarations of earlier production attempts in this task: what later attempts may not weaken.

    Read from the preserved attempts themselves, so there is no separate state to edit.
    ``limits`` holds, per result-check ID, the limit of the earliest attempt that reported it;
    ``expected`` holds the wording of each non-numeric check as first reported. ``revised``
    holds the one documented revision of a numeric limit, once an attempt has used it.
    ``task`` is the task snapshot of the earliest attempt that saved at least one result.
    """
    limits, wording, revised, first = {}, {}, {}, None
    runs = task.root / "runs"
    for folder in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []:
        if before is not None and folder.name >= before:
            break
        try:
            snapshot = read(folder / "task_snapshot.json")
            report = read(folder / "run_report.json")
        except (OSError, ValueError):
            continue
        seen, said, committed = {}, {}, False
        for row in report.get("records", []):
            committed = committed or bool(row.get("checks"))
            for key, check in (row.get("checks") or {}).items():
                if not isinstance(check, dict):
                    continue
                # Only a revision that stated its reason counts as the one revision used.
                if number(check.get("limit")):
                    if key not in limits or check["limit"] <= limits[key] * (1 + 1e-9) or reasoned(check):
                        seen[key] = max(seen.get(key, check["limit"]), check["limit"])
                elif isinstance(check.get("expected"), str) and not number(check.get("observed")):
                    said.setdefault(key, check["expected"])
        # An attempt that crashed before saving any result declared nothing binding: the scaffold's
        # placeholder seeds and checks may still be replaced by the problem's own.
        if first is None and committed:
            first = snapshot
        for key, value in seen.items():
            if value > limits.setdefault(key, value) * (1 + 1e-9):
                revised.setdefault(key, value)
        for key, value in said.items():
            if key not in limits:
                wording.setdefault(key, value)
    return {"limits": limits, "expected": wording, "revised": revised, "task": first}


def weakened_declarations(task, baseline):
    first = baseline.get("task")
    if not isinstance(first, dict):
        return []
    issues = []
    try:
        for key in first["checks"]["results"]:
            if key not in task.data["checks"]["results"]:
                issues.append("Required result check was removed after the first production attempt: " + key)
        for seed in first["seeds"]:
            if seed not in task.data["seeds"]:
                issues.append("Seed was removed after the first production attempt: " + seed)
        for name in ("energy_residual", "density_residual"):
            old, new = first[name]["tolerance"], task.data[name]["tolerance"]
            if number(old) and new > old * (1 + 1e-9):
                issues.append(name + " tolerance was relaxed from " + repr(old) + " to " + repr(new))
        old, new = first.get("iterations"), task.data["iterations"]
        if isinstance(old, dict) and old.get("fixed_by_problem") and (
                not new["fixed_by_problem"] or new["maximum"] != old.get("maximum")):
            issues.append("The iteration budget fixed by the problem was changed from " + repr(old.get("maximum")) +
                          " to " + repr(new["maximum"]))
    except (KeyError, TypeError):
        pass
    if issues:
        issues.append("Declarations may be tightened or extended but not weakened once a production attempt exists; "
                      "restore them and change the calculation instead")
    return issues


def smoke_status(task):
    try:
        report = read(task.smoke_report)
        issues, failures, _ = check_issues(report.get("checks"), task.data["checks"]["code"])
        issues += failures
        if report.get("schema_version") != SCHEMA or report.get("kind") != "smoke" or report.get("status") != "passed":
            issues.append("No passing smoke report")
        if report.get("revision") != task.revision():
            issues.append("Code, configuration, skill, or workflow changed after the smoke test")
        issues += report.get("issues", [])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        issues = ["Smoke report unavailable or invalid: " + str(exc)]
    return {"status": "validated" if not issues else "validation_required", "issues": issues}


@contextmanager
def time_limit(seconds):
    """Interrupt a runaway dry run. Without SIGALRM (Windows) the limit is not enforced."""
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def expire(signum, frame):
        raise TimeoutError("time limit of " + str(seconds) + " s exceeded")
    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def dry_run(task, adapter, folder):
    """Execute compute() once on the adapter's reduced configuration, before any production run.

    Production failures that have nothing to do with physics (a missing file, a record the
    runner cannot serialize, a definition that does not match the task) are then found in
    seconds. Convergence and the outcome of physical checks are not judged here.
    """
    result = {"records": [], "issues": []}
    seen, groups, started = set(), [], time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with time_limit(DRY_RUN_SECONDS):
            for row in adapter.compute(task, folder):
                record = assess_record(task, row, folder, dry=True)
                if record["seed"] in seen:
                    raise ValueError("Duplicate seed result: " + record["seed"])
                seen.add(record["seed"])
                groups.append({"group": record.get("group", "")})
                result["records"].append({"seed": record["seed"], "issues": record["issues"], "notes": record["notes"]})
                result["issues"] += [record["seed"] + ": " + issue for issue in record["issues"]]
        missing = [seed for seed in task.data["seeds"] if seed not in seen]
        if missing:
            result["issues"].append("compute() returned no record for: " + ", ".join(missing))
        else:
            result["issues"] += refinement_issues(task, groups)
    except TimeoutError:
        result["issues"].append("compute() ran longer than " + str(DRY_RUN_SECONDS) + " s. While task.smoke is true it must use a reduced "
                                "configuration: the smallest mesh and cutoff and a few iterations per start, with every declared start")
    except Exception as exc:
        result["issues"].append("compute() failed: " + type(exc).__name__ + ": " + str(exc))
        result["traceback"] = traceback.format_exc()
    result["seconds"] = time.monotonic() - started
    return result


def smoke(task):
    revision, started = task.revision(), time.monotonic()
    attempt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    report = {"schema_version": SCHEMA, "kind": "smoke", "revision": revision,
              "started": timestamp(), "checks": {}, "issues": []}
    task.smoke = True
    try:
        adapter = task.adapter()
        result = adapter.smoke(task)
        report["checks"] = result["checks"]
        finite_tree(result)
        report["details"] = {key: value for key, value in result.items() if key != "checks"}
        issues, failures, _ = check_issues(report["checks"], task.data["checks"]["code"])
        report["issues"] += issues + failures
        if not report["issues"]:
            dry = dry_run(task, adapter, task.root / "validation" / attempt / "dry_run")
            if "traceback" in dry:
                report["traceback"] = dry.pop("traceback")
            report["dry_run"] = dry
            report["issues"] += ["Dry run: " + issue for issue in dry["issues"]]
        if task.revision() != revision:
            report["issues"].append("Inputs changed during smoke tests")
    except Exception as exc:
        report["checks"] = {}
        report["issues"].append(type(exc).__name__ + ": " + str(exc))
        report["traceback"] = traceback.format_exc()
    finally:
        task.smoke = False
    report.update(status="failed" if report["issues"] else "passed", finished=timestamp(), seconds=time.monotonic() - started)
    write(task.smoke_report, report)
    write(task.root / "validation" / attempt / "smoke_report.json", report)
    return report


def assess_record(task, row, run_dir, baseline=None, dry=False):
    """Judge one start. ``issues`` make the attempt unacceptable; ``notes`` do not.

    A start that did not reach both tolerances is a valid record of an unconverged
    calculation: it is kept, it is labelled, and it supports no claim. Only a defect
    of the record itself, or a failed check on a converged state, is an issue.
    """
    finite_tree(row)
    if not isinstance(row, dict) or row.get("seed") not in task.data["seeds"]:
        raise ValueError("Adapter returned an unknown or missing seed")
    issues, failures, revisions = check_issues(row.get("checks"), task.data["checks"]["results"], baseline)
    notes, converged = [], {}
    for name in ("energy_residual", "density_residual"):
        value = row.get(name)
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        if not valid:
            issues.append("Missing or invalid " + name)
        matches = row.get(name + "_definition") == task.data[name]["definition"]
        if not matches:
            issues.append(name + " definition does not match the task")
        tolerance = task.data[name]["tolerance"]
        converged[name] = valid and matches and value <= tolerance
    points = row.get("points")
    batch = type(points) is int and points > 1
    if not number(row.get("energy")) and not batch:
        issues.append('Missing energy: report the final value of the declared energy quantity as the number "energy". '
                      'Only a batch record declaring "points" greater than 1 may omit it')
    budget, iterations = task.data["iterations"]["maximum"], row.get("iterations")
    if type(iterations) is not int or iterations < 0:
        issues.append('Missing iterations: report the number of SCF iterations as the integer "iterations" '
                      "(for a batch, the largest over its points)")
    elif iterations > budget:
        issues.append("Iteration budget exceeded: " + str(iterations) + " iterations against the declared maximum of " + str(budget) +
                      ". Every application of the HF map counts, including a final refinement or polish. "
                      "Stop at the budget and report the start as not converged")
    if "group" in row and (not isinstance(row["group"], str) or not row["group"].strip()):
        issues.append('group must be a nonempty label shared by the starts that solve the same Hamiltonian on the same mesh and cutoff')
    unresolved = row.get("unresolved_points")
    if unresolved is not None and (type(unresolved) is not int or unresolved < 0 or not batch or unresolved > points):
        issues.append("unresolved_points must be a count between 0 and points on a batch record")
    settled = row.get("settled_points")
    if settled is not None and (type(settled) is not int or settled < 0 or not batch
                                or settled + (unresolved if type(unresolved) is int else 0) > points):
        issues.append("settled_points must be a count on a batch record, and together with unresolved_points at most points")
    energies = row.get("point_energies")
    if energies is not None and (not batch or not isinstance(energies, list) or len(energies) != points
                                 or any(value is not None and not number(value) for value in energies)):
        issues.append("point_energies must list, on a batch record, one energy per point in a fixed order, "
                      "with null where this start did not meet both tolerances")
    shape = row.get("point_shape")
    if shape is not None and (not batch or not isinstance(shape, list) or not shape
                              or any(type(length) is not int or length < 1 for length in shape) or math.prod(shape) != points):
        issues.append("point_shape must list, on a batch record, the lengths of the scan axes, whose product is points")
    continued = row.get("continued_points")
    if continued is not None and (type(continued) is not int or continued < 0 or not batch or continued > points):
        issues.append("continued_points must be a count between 0 and points on a batch record")
    strict = all(converged.values())
    # A failed physical check on a converged state invalidates a claim. On a state that is not
    # converged, and in a dry run of a few iterations, it is only a description of that state.
    (issues if strict and not dry else notes).extend(failures)
    if not strict and not dry:
        notes.append("Not converged: energy residual " + repr(row.get("energy_residual")) + " (tolerance " +
                     repr(task.data["energy_residual"]["tolerance"]) + "), density residual " + repr(row.get("density_residual")) +
                     " (tolerance " + repr(task.data["density_residual"]["tolerance"]) + ") after " + repr(iterations) +
                     " iterations. This start supports no ranking, classification, or phase claim")
    hashes = {}
    artifacts = row.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        issues.append("No saved physical artifacts")
    else:
        for name in artifacts:
            try:
                path = relative(run_dir, name)
                if not path.is_relative_to(run_dir) or path == run_dir / "run_report.json":
                    raise ValueError("Artifact must be inside this attempt")
                hashes[path.relative_to(run_dir).as_posix()] = digest(path)
            except (ValueError, OSError, TypeError) as exc:
                issues.append(str(exc))
    return {**row, "issues": issues, "notes": notes, "revisions": revisions, "hashes": hashes,
            "energy_converged": converged["energy_residual"],
            "density_converged": converged["density_residual"],
            "strict_converged": strict,
            "claimable": strict and not issues,
            "accepted": not issues}


def scan_holes(records, margin):
    """Scan points at which starts that are separated on both sides end at the same energy: {group: {holes, points, seeds, continued}}.

    Compared are the batch records of one group that give ``point_energies`` and the same ``point_shape``: the lengths of the
    scan axes, with the energies in row-major order (last axis fastest). At a point the starts are separated when their converged
    energies differ by more than ``margin`` and merged when they agree within it; a point at which fewer than two starts
    converged is neither. A hole is a merged point with separated points on both sides of it along at least one scan axis.
    A solution that exists on both sides of a point normally exists at it too, so a hole is where a start has most likely lost
    its branch: a weak seed, or a warm start carried in from the symmetric side, converges to the symmetric solution and meets
    both tolerances, which no residual and no earlier attempt can show. ``continued`` adds up the ``continued_points`` that the
    records report: the points whose final solution was started from the converged solution of a neighbouring point.
    """
    found = {}
    for label in sorted({row.get("group", "") for row in records}):
        rows = [row for row in records if row.get("group", "") == label and isinstance(row.get("point_energies"), list)
                and isinstance(row.get("point_shape"), list) and row["point_shape"]
                and all(type(length) is int and length > 0 for length in row["point_shape"])]
        shapes = {tuple(row["point_shape"]) for row in rows}
        if len(rows) < 2 or len(shapes) != 1:
            continue
        shape = shapes.pop()
        total = math.prod(shape)
        if any(len(row["point_energies"]) != total for row in rows):
            continue
        state = []
        for values in zip(*(row["point_energies"] for row in rows)):
            known = [value for value in values if number(value)]
            state.append(max(known) - min(known) > margin if len(known) > 1 else None)
        hole, stride = [False] * total, total
        for length in shape:
            stride //= length
            for first in range(total):
                if (first // stride) % length:
                    continue  # not the first point of a line along this axis
                line = range(first, first + stride * length, stride)
                separated = [index for index in line if state[index]]
                for index in line:
                    if separated and separated[0] < index < separated[-1] and state[index] is False:
                        hole[index] = True
        if any(hole):
            found[label] = {"holes": sum(hole), "points": total, "seeds": [row["seed"] for row in rows],
                            "continued": sum(row["continued_points"] for row in rows if type(row.get("continued_points")) is int)}
    return found


def claims(task, records):
    """What an attempt can support, decided here from the reported residuals and energies.

    Only starts that meet both tolerances are ranked, and only against starts of the same
    ``group``: the same Hamiltonian on the same mesh and cutoff. The HF energy is variational,
    so a start that has not converged and already lies at or below the lowest converged energy
    of its group, within FACTOR times the larger of the energy tolerance and its own last energy
    change, may still end lower: the ground state of that group is then unresolved, whatever
    the converged starts say. The exception is a start whose energy has stopped changing (by less
    than SETTLED times the tolerance per iteration) and equals the lowest converged energy within
    FACTOR tolerances: it cannot lower the ground-state energy at this resolution, so it is listed as
    settled at the lowest energy and does not leave the ground state open.

    The workflow does not see the individual points of a batch record. The adapter applies the same
    two rules point by point and reports the counts: ``unresolved_points`` and ``settled_points``.
    Where batch records give ``point_energies`` and ``point_shape``, ``scan_holes`` finds the points
    at which starts that are separated on both sides end at the same energy.
    """
    spec = task.data["energy_residual"]
    good = [row for row in records if row.get("claimable")]
    loose = [row for row in records if not row.get("strict_converged")]
    batch = any(type(row.get("points")) is int and row["points"] > 1 for row in records)
    result = {"quantity": spec["quantity"], "units": spec["units"], "normalization": spec["normalization"],
              "converged": [row["seed"] for row in good],
              "unconverged": [{"seed": row.get("seed"), "group": row.get("group", ""), "energy": row.get("energy"),
                               "energy_residual": row.get("energy_residual"),
                               "density_residual": row.get("density_residual"),
                               "iterations": row.get("iterations")} for row in loose],
              "unresolved_points": {row["seed"]: row["unresolved_points"] for row in records if row.get("unresolved_points")},
              "batch_points": {row["seed"]: row["points"] for row in records if row.get("unresolved_points")},
              "settled_points": {row["seed"]: row["settled_points"] for row in records if row.get("settled_points")},
              "scan_holes": scan_holes(records, FACTOR * spec["tolerance"]),
              "groups": {}, "unresolved_competitors": [], "ground_state_resolved": None, "revised_targets": []}
    for row in records:
        for revision in row.get("revisions") or []:
            if revision not in result["revised_targets"]:
                result["revised_targets"].append(revision)
    if batch or not good:
        return result
    for label in sorted({row.get("group", "") for row in records}):
        ranked = sorted((row for row in good if row.get("group", "") == label), key=lambda row: row["energy"])
        mine = [row for row in loose if row.get("group", "") == label]
        entry = {"ranking": [], "lowest": None, "tied_with_lowest": [], "settled_at_lowest": [], "unresolved_competitors": [],
                 "ground_state_resolved": False}
        if ranked:
            low = ranked[0]["energy"]
            entry["ranking"] = [{"seed": row["seed"], "energy": row["energy"], "above_lowest": row["energy"] - low} for row in ranked]
            entry["lowest"] = ranked[0]["seed"]
            entry["tied_with_lowest"] = [row["seed"] for row in ranked[1:] if row["energy"] - low <= FACTOR * spec["tolerance"]]
            for row in mine:
                energy, change = row.get("energy"), row.get("energy_residual")
                margin = FACTOR * max(spec["tolerance"], change) if number(change) else None
                if (number(energy) and number(change) and change <= SETTLED * spec["tolerance"]
                        and abs(energy - low) <= FACTOR * spec["tolerance"]):
                    # Its energy no longer moves and equals the lowest converged energy: it cannot lower the ground-state energy.
                    entry["settled_at_lowest"].append(row.get("seed"))
                elif not number(energy) or margin is None or energy <= low + margin:
                    entry["unresolved_competitors"].append(row.get("seed"))
            entry["ground_state_resolved"] = not entry["unresolved_competitors"]
        else:
            # Nothing converged in this group, so nothing in it can be ranked.
            entry["unresolved_competitors"] = [row.get("seed") for row in mine]
        result["groups"][label] = entry
        result["unresolved_competitors"] += entry["unresolved_competitors"]
    result["ground_state_resolved"] = all(entry["ground_state_resolved"] for entry in result["groups"].values())
    return result


def refinement(task, records, summary):
    """Whether each declared refinement is established: both levels need a converged start.

    The finer level of a pair is the reference. A result quoted from the coarser level alone,
    or whose finer level did not converge, has no demonstrated stability under refinement.
    """
    entries = []
    for coarser, finer in task.data["refinement"]:
        entry = {"coarser": coarser, "finer": finer, "reference": finer, "established": True,
                 "coarser_lowest": None, "finer_lowest": None, "change": None}
        for side, label in (("coarser", coarser), ("finer", finer)):
            good = [row for row in records if row.get("group", "") == label and row.get("claimable")]
            energies = [row["energy"] for row in good if number(row.get("energy"))]
            entry[side + "_lowest"] = min(energies) if energies else None
            entry["established"] = entry["established"] and bool(good)
        if number(entry["coarser_lowest"]) and number(entry["finer_lowest"]):
            entry["change"] = entry["finer_lowest"] - entry["coarser_lowest"]
        entries.append(entry)
    summary["refinement"] = entries
    summary["refinement_established"] = all(entry["established"] for entry in entries)
    return summary


def refinement_issues(task, records):
    present = {row.get("group", "") for row in records}
    missing = sorted({label for pair in task.data["refinement"] for label in pair} - present)
    return ["Declared refinement group has no record: " + label + '. Give its starts "group": "' + label + '"' for label in missing]


NOTHING_CONVERGED = ("No start meets both tolerances with all required checks passing, so nothing can be claimed. "
                     "Improve the SCF within the declared iteration budget: damping, an accelerated mixer from the skill, or a better start")


def compute(task):
    gate = smoke_status(task)
    if gate["status"] != "validated":
        return {**gate, "message": "Read the selected skill and run hf_smoke.py before hf_run.py."}
    revision, started = task.revision(), time.monotonic()
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    run_dir = task.root / "runs" / run_id
    run_dir.mkdir(parents=True)
    report = {"schema_version": SCHEMA, "kind": "run", "run_id": run_id, "revision": revision,
              "status": "running", "started": timestamp(), "expected_seeds": task.data["seeds"],
              "energy_residual": task.data["energy_residual"],
              "density_residual": task.data["density_residual"],
              "iterations": task.data["iterations"],
              "acceptance_criterion": "A complete and honestly labelled record: every declared start reported within the iteration budget with its artifacts, at least one start within both tolerances, all required checks passing on every converged start, and no declaration weakened since earlier attempts. Starts outside the tolerances are kept as not converged and support no claim; see claims",
              "records": [], "issues": []}
    baseline = declared_baseline(task, before=run_id)
    report["declared_limits"] = baseline["limits"]
    report["declared_expectations"] = baseline["expected"]
    report["revised_limits"] = baseline["revised"]
    report["issues"] += weakened_declarations(task, baseline)
    write(run_dir / "task_snapshot.json", task.data)
    write(run_dir / "run_report.json", report)
    write(task.latest, {"run_id": run_id, "report": (run_dir / "run_report.json").relative_to(task.root).as_posix()})
    seen = set()
    try:
        for row in task.adapter().compute(task, run_dir):
            record = assess_record(task, row, run_dir, baseline)
            if record["seed"] in seen:
                raise ValueError("Duplicate seed result: " + record["seed"])
            seen.add(record["seed"])
            report["records"].append(record)
            write(run_dir / "run_report.json", report)
            print(json.dumps({"progress": len(seen), "total": len(report["expected_seeds"]),
                              "seed": record["seed"], "energy": record.get("energy"),
                              "energy_residual": record.get("energy_residual"),
                              "density_residual": record.get("density_residual"),
                              "converged": record["strict_converged"],
                              "issues": record["issues"]}), flush=True)
    except Exception as exc:
        report["issues"].append(type(exc).__name__ + ": " + str(exc))
        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    except BaseException:
        report["issues"].append("Computation interrupted")
        raise
    finally:
        for seed in report["expected_seeds"]:
            if seed not in seen:
                report["records"].append({"seed": seed, "accepted": False, "claimable": False, "strict_converged": False,
                                           "energy_converged": False, "density_converged": False,
                                           "issues": ["No completed saved result"], "notes": [], "revisions": [], "hashes": {}})
        # A later seed must not rewrite an earlier seed's physical evidence.
        for row in report["records"]:
            for name, sha in row["hashes"].items():
                try:
                    if digest(relative(run_dir, name)) != sha:
                        row["issues"].append("Saved artifact changed before completion: " + name)
                        row["accepted"] = row["claimable"] = False
                except OSError:
                    row["issues"].append("Saved artifact missing before completion: " + name)
                    row["accepted"] = row["claimable"] = False
        try:
            if task.revision() != revision:
                report["issues"].append("Inputs changed during computation")
        except Exception as exc:
            report["issues"].append("Cannot verify inputs: " + str(exc))
        if len(seen) == len(report["expected_seeds"]):
            report["issues"] += refinement_issues(task, report["records"])
        report["claims"] = refinement(task, report["records"], claims(task, report["records"]))
        if not report["issues"] and all(row["accepted"] for row in report["records"]) and not report["claims"]["converged"]:
            report["issues"].append(NOTHING_CONVERGED)
        accepted = not report["issues"] and all(row["accepted"] for row in report["records"])
        report.update(status="accepted" if accepted else "repair_required", finished=timestamp(), seconds=time.monotonic() - started)
        # This atomic replacement is the completion marker, written after all results.
        write(run_dir / "run_report.json", report)
    return report


def run_status(task):
    pointer = read(task.latest)
    path = relative(task.root, pointer["report"])
    if not path.is_relative_to(task.root / "runs"):
        raise ValueError("Latest report is outside task runs")
    report = read(path)
    if pointer["run_id"] != report.get("run_id") or path.parent.name != report.get("run_id"):
        raise ValueError("Run identity mismatch")
    if report.get("status") == "running":
        if (task.root / ".hf" / "operation.lock").exists():
            return report
        return {**report, "status": "repair_required", "issues": ["Attempt was interrupted before a completion report was written"]}
    issues = list(report.get("issues", []))
    if report.get("schema_version") != SCHEMA or report.get("kind") != "run" or not report.get("finished"):
        issues.append("Malformed completion report")
    if report.get("revision") != task.revision():
        issues.append("Current inputs differ from this run")
    baseline = declared_baseline(task, before=report.get("run_id"))
    expected = task.data["seeds"]
    if report.get("expected_seeds") != expected or sorted(row.get("seed", "") for row in report.get("records", [])) != sorted(expected):
        issues.append("Required seed coverage is incomplete or duplicated")
    current = []
    for row in report.get("records", []):
        if not row.get("accepted"):
            issues.append(row.get("seed", "?") + ": " + "; ".join(row.get("issues", ["Not accepted"])))
            continue
        fresh = assess_record(task, row, path.parent, baseline)
        if fresh["issues"] or fresh["hashes"] != row.get("hashes"):
            issues.append(row["seed"] + ": saved evidence changed or failed checks")
        current.append(fresh)
    summary = refinement(task, current, claims(task, current))
    if not issues and not summary["converged"]:
        issues.append(NOTHING_CONVERGED)
    return {**report, "issues": issues, "claims": summary, "status": "repair_required" if issues else "accepted"}


def status(task):
    validation = smoke_status(task)
    if validation["status"] != "validated":
        return validation
    if not task.latest.exists():
        return validation
    return run_status(task)


def postprocess(task):
    report = run_status(task)
    if report["status"] != "accepted":
        raise ValueError("Postprocessing requires a current accepted run; inspect status first")
    run_dir = task.root / "runs" / report["run_id"]
    function = task.postprocessor()
    if function is None:
        raise ValueError("No postprocess function. Define postprocess(task, run_dir) in case_postprocess.py")
    result = function(task, run_dir)
    # Plotting must not rewrite the accepted raw artifacts.
    after = run_status(task)
    if after["status"] != "accepted":
        raise ValueError("Postprocessing changed accepted evidence")
    return {"status": "postprocessed", "run_id": report["run_id"], "claims": after["claims"], "result": result}


def entry(kind, script):
    parser = argparse.ArgumentParser(description="Portable HF " + kind + " entry point")
    parser.add_argument("--task", type=Path, default=Path(script).resolve().with_name("hf_task.json"))
    args = parser.parse_args()
    try:
        task = Task(args.task)
        with operation(task):
            result = {"smoke": smoke, "run": compute, "postprocess": postprocess}[kind](task)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)
        # A completed scientific assessment is tool success, even when checks fail.
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}), flush=True)
        return 2
