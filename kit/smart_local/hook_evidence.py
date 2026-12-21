"""Read terminal evidence produced by the HF workflow. No case files are written."""

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


_PNG_START = b"\x89PNG\r\n\x1a\n"
_PNG_END = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"
_CYCLE = re.compile(
    r"\b(?:repair(?:\s+(?:cycle|round|attempt|loop))?|cycle|round)\s*#?\s*(\d+)\b"
    r"|\b(eighth|8th)\s+repair\b|\binitial\s+attempt\b", re.I)
_BUDGET = re.compile(
    r"\b(?:all\s+)?(?:eight|8)(?:\s*/\s*8)?\s+repair(?:s|\s+(?:cycles|rounds|attempts|loops))"
    r"\s+(?:(?:have\s+been|have|are|were)\s+)?(?:exhausted|used\s+up|failed|consumed)\b"
    r"|\brepair\s+(?:budget|limit)\s*(?::|[-–—])?\s*(?:(?:has\s+been|is|was)\s+)?(?:exhausted|reached)\b"
    r"|\b(?:exhausted|used\s+up)\s+(?:all\s+)?(?:eight|8)\s+repair", re.I)
_FAILURE = re.compile(
    r"(?:^|[|:;.=–—-])\s*(?:still\s+)?(?:fail(?:ed|ure)?|unsuccessful|unresolved|repair_required|"
    r"did\s+not\s+(?:pass|converge)|completed\s+unsuccessfully)\b"
    r"|\b(?:smoke(?:\s+(?:test|check|validation)s?)?|production(?:\s+run)?|run|checks?|validation|"
    r"repairs?|cycles?|problem|issue|gate|attempt)\s+(?:(?:has|is|are|was|were|still|again|remains?)\s+)*"
    r"(?:fail(?:ed|s)?|unsuccessful|unresolved|did\s+not\s+(?:pass|converge))\b", re.I)
_UNCERTAIN = re.compile(
    r"\b(?:if|unless|would|might|may|will|should|planned|planning|pending|upcoming|hypothesis|"
    r"previous|prior|earlier|diagnose|investigate|address|fix|not\s+(?:yet\s+)?(?:failed|exhausted)|"
    r"no\s+failures?)\b", re.I)


def _read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _result(detail, *, accepted=False, exhausted=False):
    return {"accepted": accepted, "exhausted": exhausted, "detail": detail}


def _fresh_png(folder, after):
    for image in folder.glob("*.png"):
        try:
            info = image.stat()
            if not image.is_file() or info.st_mtime < after or info.st_size < 45:
                continue
            with image.open("rb") as stream:
                header = stream.read(24)
                if (header[:16] != _PNG_START + b"\x00\x00\x00\rIHDR"
                        or not int.from_bytes(header[16:20], "big") or not int.from_bytes(header[20:24], "big")):
                    continue
                stream.seek(-12, 2)
                if stream.read(12) == _PNG_END:
                    return image
        except OSError:
            continue
    return None


def _current_run(case):
    pointer = case / ".hf" / "latest.json"
    if not pointer.is_file():
        return None, None
    data = _read(pointer)
    run_id = data["run_id"]
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("invalid latest HF run ID")
    rel = "runs/{}/run_report.json".format(run_id)
    if data["report"] != rel:
        raise ValueError("invalid latest HF report path")
    path = case / rel
    report = _read(path)
    if (report.get("schema_version"), report.get("kind"), report.get("run_id")) != (3, "run", run_id):
        raise ValueError("latest HF report does not match its pointer")
    return path, report


def _utc_stamp(value):
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _completed_report_time(path, data, start):
    # Native finished timestamps have a resolution of one second. The atomic
    # report replacement also supplies the filesystem's higher-resolution time.
    finished = _utc_stamp(data["finished"])
    mtime = path.stat().st_mtime
    if finished < int(start) or mtime < start:
        return None
    return finished, mtime


def _journal_section(journal):
    """Return the recorded final failure and its context, excluding plans and historical entries."""
    header = None
    active = False
    outcome = False
    section = []
    fence = None
    for raw in journal.splitlines():
        stripped = raw.lstrip()
        if stripped.startswith(("```", "~~~")):
            if fence is None:
                fence = stripped[:3]
            elif stripped.startswith(fence):
                fence = None
            continue
        if fence or stripped.startswith(">"):
            continue
        line = raw.replace("**", "").replace("__", "").replace("`", "")
        if line.lstrip().startswith("|"):
            cells = [part.strip() for part in line.strip().strip("|").split("|")]
            labels = [cell.lower() for cell in cells]
            cycles = [i for i, col in enumerate(labels) if col in {"repair", "cycle", "repair cycle", "round"}]
            if cycles:
                header = cycles[0]
            elif header is not None and header < len(cells) and re.fullmatch(r"\d+(?:\s*/\s*8)?", cells[header]):
                line = "Repair cycle " + cells[header] + ": " + line
        else:
            header = None
        match = _CYCLE.search(line)
        budget = _BUDGET.search(line)
        if match and re.search(r"\b(?:SCF|solver|mixing|DIIS)[ -]+$", line[:match.start()], re.I):
            continue
        if match:
            active = match.group(1) == "8" or match.group(2) is not None
            outcome = False
            section = []
        if budget and not _UNCERTAIN.search(line):
            active, outcome = True, True
        if active:
            section.append(line)
            if not _UNCERTAIN.search(line):
                rest = line[match.end():] if match else line
                # Ignore the denominator in an ordinary heading such as "Repair 8/8 failed".
                rest = re.sub(r"^\s*(?:/|of)\s*8\b", "", rest)
                if _FAILURE.search(rest):
                    outcome = True
            if re.search(r"\b(?:passed|accepted|resolved)\b", line, re.I) and not (
                    _FAILURE.search(line) or budget or _UNCERTAIN.search(line)):
                outcome = False
    return "\n".join(section) if outcome else None


@lru_cache(maxsize=512)
def _archive_info(path, mtime_ns, size):
    """Parse each immutable archive once until its metadata changes."""
    report = _read(path)
    if report.get("schema_version") != 3 or not report.get("finished"):
        return None
    revision = report.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        return None
    status = report.get("status")
    if path.name == "run_report.json":
        if (report.get("kind") != "run" or report.get("run_id") != path.parent.name
                or status not in {"repair_required", "accepted"}):
            return None
        failed = status == "repair_required"
        if failed and not (report.get("issues") or any(r.get("accepted") is False for r in report.get("records", []))):
            return None
    else:
        if report.get("kind") != "smoke" or status not in {"failed", "passed"}:
            return None
        failed = status == "failed"
        if failed and not report.get("issues"):
            return None
    return _utc_stamp(report["started"]), (_utc_stamp(report["finished"]), mtime_ns / 1e9), revision, failed


def _repair_exhaustion(case, start):
    journal = case / "memory.md"
    if not journal.is_file() or journal.stat().st_mtime < start:
        return None
    section = _journal_section(journal.read_text(encoding="utf-8-sig"))
    if not section:
        return None
    attempts = []
    for pattern in ("validation/*/smoke_report.json", "runs/*/run_report.json"):
        for path in case.glob(pattern):
            stat = path.stat()
            if stat.st_mtime < start:
                continue
            info = _archive_info(path, stat.st_mtime_ns, stat.st_size)
            if info:
                started, stamp, revision, failed = info
                if started >= int(start) and stamp[0] >= started:
                    attempts.append((stamp, path, revision, failed))
    if not attempts:
        return None
    latest = max(attempt[0] for attempt in attempts)
    last = [attempt for attempt in attempts if attempt[0] == latest]
    if journal.stat().st_mtime < latest[0] or not all(attempt[3] for attempt in last):
        return None
    for _, path, _, _ in last:
        archive_id = path.parent.name
        if re.search(r"\b(?:8|eight|eighth|8th)\b", section, re.I) and (
                path.relative_to(case).as_posix() in section or
                (re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", archive_id) and archive_id in section)):
            return latest
    # Smoke and production on the same input revision form a single attempt.
    # Unlabelled revisions may include parameter variants, so the journal's
    # completed eighth repair is required in addition to these nine failures.
    revisions = {revision for _, _, revision, failed in attempts if failed}
    return latest if len(revisions) >= 9 else None


def _native_acceptance(case, run_id):
    args = [sys.executable, "-B", str(case.parent.parent / "HF_WORKFLOW.py"),
            "status", "--task", str(case / "hf_task.json")]
    try:
        cmd = subprocess.run(args, cwd=case, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, timeout=300, check=False)
        if cmd.returncode != 0:
            return False
        current = json.loads(cmd.stdout)
        return current.get("status") == "accepted" and current.get("run_id") == run_id
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def inspect_case(path, started_at):
    """Inspect one hook-enabled case after its jobs/agent operations are idle.

    started_at is the Unix timestamp of the campaign's first launch of this
    case, not of a recovery or resumed process. Callers must honor live jobs
    and in-progress agent turns before acting on a terminal result.
    """
    case = Path(path).resolve()
    try:
        if (case / ".hf" / "operation.lock").exists():
            return _result("HF operation lock present")
        try:
            exhausted_at = _repair_exhaustion(case, started_at)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            exhausted_at = None
        latest_path, latest = _current_run(case)
        if latest is not None and latest.get("status") == "running":
            if exhausted_at is None or latest_path.stat().st_mtime > exhausted_at[1]:
                return _result("latest HF attempt has no completed report")
        if latest is not None and latest.get("status") == "accepted":
            stamp = _completed_report_time(latest_path, latest, started_at)
            if stamp and (exhausted_at is None or stamp >= exhausted_at):
                folder = Path(_read(case / "config.json")["paths"]["postprocess"])
                if folder.is_absolute() or ".." in folder.parts:
                    return _result("unexpected postprocessor output path")
                image = _fresh_png(case / folder / "figs", max(started_at, stamp[1]))
                if not image:
                    return _result("awaiting a fresh completed postprocessor PNG")
                if not _native_acceptance(case, latest["run_id"]):
                    return _result("latest HF result failed current workflow validation")
                return _result("workflow accepted {}; {}".format(latest["run_id"], image.relative_to(case)), accepted=True)
        if exhausted_at is not None:
            return _result("repair journal records exhaustion and archived workflow failures corroborate it", exhausted=True)
        return _result("waiting for HF acceptance or eight evidenced repair cycles")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return _result("HF evidence unavailable: " + str(exc))

