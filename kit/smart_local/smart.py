#!/usr/bin/env python3
"""Local SMART benchmark runner.

    python3 smart_local/smart.py start --tester NAME --codex-model ID --claude-model ID
                                           # set up everything and run one round in the background
    python3 smart_local/smart.py status    # progress table
    python3 smart_local/smart.py stop      # stop the background worker (finished cases are kept)
    python3 smart_local/smart.py pack ROUND   # rebuild the results archive of one round
    python3 smart_local/smart.py dist      # zip a clean copy of this kit to hand to other testers
    python3 smart_local/smart.py models    # CLI versions and the models this machine can use

One round = 42 cases: 7 problems x 3 frameworks (bare, skill, skill+hook) x 2 CLIs (Claude Code, Codex).
The tester chooses the models at start; a maintainer can instead queue rounds under "rounds" in config.json.
Every round works in its own copy of SMART/ under rounds/<round>/, so rounds never overwrite each other.
This file must stay runnable on old system Pythons until bootstrap() has built the 3.10+ environment.
"""
from __future__ import print_function

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = ROOT / "SMART"
ROUNDS = ROOT / "rounds"
RESULTS = ROOT / "results"
VENV = HERE / ".venv"
TOOLS = HERE / ".tools"      # the kit's own Claude Code and Codex CLIs
BOOT = HERE / ".bootstrap"   # holds uv when the machine has neither uv nor Python 3.10+
WINDOWS = os.name == "nt"
PACKAGES = {"claude": "@anthropic-ai/claude-code", "codex": "@openai/codex"}

# problem -> skill named in its prompt.txt
CASES = {
    "exciton-condensate": "hartree-fock-kp",
    "lj-ahc": "projected-hf",
    "modified-lieb-altermagnet": "hartree-fock-realspace",
    "r3g-ground-state": "hartree-fock-kp",
    "r5g-ahc": "projected-hf",
    "tbg-projected": "projected-hf",
    "wigner-crystal": "hartree-fock-folded-plane-wave",
}
SUITES = {"bare": "HF-bare-problem-set-", "skill": "HF-bare-problem-set-skill-bare-", "hook": "HF-bare-problem-set-skill-"}
HOSTS = ("claude", "codex")
# Results. A later "start" does not rerun these; blocked, interrupted and not_started cases are tried again.
DONE = ("complete", "repair_exhausted", "incomplete", "timeout")
ANSWER = "decide by yourself"
# Sent when a session is taken up again after a turn that was cut off (usage limit, stop, time limit).
RESUME = ("continue. The earlier turn was cut off before you gave your final answer. Background commands and agents "
          "started in it are no longer running: check what is on disk, run again what is missing, and finish the task "
          "with your final answer.")
# Sent when a turn ended with an empty answer; an empty answer is not a result.
NO_ANSWER = ("Your last turn ended without an answer. Background commands and agents from earlier turns are no longer "
             "running. Check what is on disk, run again what is missing, and reply with your final answer to the task.")
HF_BUSY = ("HF operation lock present", "latest HF attempt has no completed report")


def say(*parts):
    try:
        print(*parts)
        sys.stdout.flush()
    except BrokenPipeError:
        pass


def die(message):
    sys.exit("ERROR: " + message)


def load(path, default=None):
    try:
        with open(str(path), encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return default


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    os.replace(str(tmp), str(path))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config():
    cfg = load(os.environ.get("SMART_LOCAL_CONFIG") or HERE / "config.json")
    if not cfg:
        die("smart_local/config.json is missing.")
    cfg.setdefault("rounds", [])
    return cfg


def kit_fingerprint():
    """One hash over the case collection and the runner, to match results to the exact kit that produced them."""
    files = sorted(p for p in TEMPLATE.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                   and p.name != ".DS_Store") + sorted(HERE.glob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(("%s %s\n" % (path.relative_to(ROOT).as_posix(), sha256(path))).encode())
    return digest.hexdigest()


def upload_hint(cfg, archive):
    """The command that hands a results archive in, or None when config.json names no upload host.

    Without a common directory every tester uploads to a data root of their own and reports where it is.
    """
    place = cfg.get("upload") or {}
    if not place.get("host"):
        return None
    return 'scp "%s" <your-user-id>@%s:%s/' % (archive, place["host"],
                                                (place.get("directory") or "<your-data-root>").rstrip("/"))


# ---------------------------------------------------------------- environment

def venv_python():
    return VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def python_version(executable):
    try:
        out = subprocess.check_output([str(executable), "-c", "import sys; print('%d %d' % sys.version_info[:2])"],
                                      stderr=subprocess.DEVNULL, timeout=20)
        major, minor = out.decode().split()
        return int(major), int(minor)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def bootstrap():
    """Create smart_local/.venv with Python >= 3.10 and the scientific packages."""
    py = venv_python()
    uv = shutil.which("uv") or shutil.which("uv", path=str(BOOT / ("Scripts" if WINDOWS else "bin")))
    if not py.exists():
        base = None
        names = [sys.executable] + ["python3.13", "python3.12", "python3.11", "python3.10", "python3", "python"]
        for name in names:
            found = name if os.path.isabs(name) else shutil.which(name)
            version = python_version(found) if found else None
            if version and (3, 10) <= version:
                base = found
                break
        say("Creating the Python environment in smart_local/.venv ...")
        if not uv and not base:
            # Old system Python only: fetch uv into the kit folder; uv then downloads its own Python 3.12.
            boot_bin = BOOT / ("Scripts" if WINDOWS else "bin")
            if not (boot_bin / ("uv.exe" if WINDOWS else "uv")).exists():
                say("No Python 3.10+ found; downloading uv into smart_local/.bootstrap ...")
                subprocess.check_call([sys.executable, "-m", "venv", str(BOOT)])
                subprocess.check_call([str(boot_bin / ("python.exe" if WINDOWS else "python")), "-m", "pip",
                                       "install", "--quiet", "--disable-pip-version-check", "uv"])
            uv = str(boot_bin / ("uv.exe" if WINDOWS else "uv"))
        if uv:
            subprocess.check_call([uv, "venv", "--python", base or "3.12", str(VENV)])
        else:
            subprocess.check_call([base, "-m", "venv", str(VENV)])
    requirements = HERE / "requirements.txt"
    marker = VENV / "requirements.sha256"
    wanted = sha256(requirements)
    if not marker.exists() or marker.read_text().strip() != wanted:
        say("Installing numpy, scipy, matplotlib, pytest, jax and Node.js into smart_local/.venv ...")
        if uv:
            subprocess.check_call([uv, "pip", "install", "--python", str(py), "-r", str(requirements)])
        else:
            subprocess.check_call([str(py), "-m", "pip", "install", "--quiet", "-r", str(requirements)])
        marker.write_text(wanted + "\n")
    return py


def in_venv():
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def tool_bin():
    return TOOLS / "node_modules" / ".bin"


def use_kit_path():
    """Put the kit's CLIs and its Python/Node first on PATH for this process and everything it starts."""
    head = [str(tool_bin()), str(venv_python().parent)]
    rest = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part not in head]
    os.environ["PATH"] = os.pathsep.join(head + rest)


def ensure_clis(cfg, hosts):
    """Install the pinned Claude Code / Codex CLIs into smart_local/.tools (nothing is installed system-wide).

    A version of "system" in config.json means: use whatever CLI is already on PATH for that tool.
    """
    pins = cfg.get("cli", {})
    record = load(TOOLS / "installed.json") or {}
    wanted = {host: pins.get(host, "latest") for host in hosts if pins.get(host) != "system"}
    missing = {host: version for host, version in wanted.items()
               if record.get(host) != version or not shutil.which(host, path=str(tool_bin()))}
    if not missing:
        return
    npm = shutil.which("npm", path=str(venv_python().parent))
    if not npm:
        die("npm is missing from smart_local/.venv; delete that folder and run the command again.")
    say("Installing into smart_local/.tools: " + ", ".join("%s CLI %s" % kv for kv in sorted(missing.items())) + " ...")
    TOOLS.mkdir(exist_ok=True)
    if not (TOOLS / "package.json").exists():
        (TOOLS / "package.json").write_text('{"name": "smart-local-tools", "private": true}\n')
    # A private cache avoids permission problems in a machine's existing ~/.npm.
    cmd = [npm, "install", "--prefix", str(TOOLS), "--cache", str(TOOLS / "npm-cache"), "--no-audit", "--no-fund",
           "--loglevel", "error"] + ["%s@%s" % (PACKAGES[host], version) for host, version in sorted(missing.items())]
    if subprocess.call(cmd, cwd=str(TOOLS)) != 0:
        die("Could not install the command-line tools (network problem?). Run the same command again.")
    shutil.rmtree(str(TOOLS / "npm-cache"), ignore_errors=True)
    record.update(missing)
    save(TOOLS / "installed.json", record)


def cli_version(host):
    try:
        out = subprocess.check_output([shutil.which(host) or host, "--version"], stdin=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, timeout=60)
        return out.decode("utf-8", "replace").strip().splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def codex_models():
    """Model ids this Codex login offers. Asked through the CLI itself; no model is called."""
    sys.path.insert(0, str(HERE))
    import check_hooks as checks
    with checks.conversation(["codex", "app-server", "--listen", "stdio://"], HERE) as (send, reply):
        send({"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "smart_models", "title": "SMART",
              "version": "1"}, "capabilities": {"experimentalApi": True}}})
        reply(lambda m: m.get("id") == 1)
        send({"method": "initialized"})
        send({"id": 2, "method": "model/list", "params": {}})
        answer = reply(lambda m: m.get("id") == 2)
    return [item.get("id") or item.get("model") for item in answer.get("result", {}).get("data", [])]


def case_limit(cfg, suite):
    """Minutes allowed for one case; config gives one number or a number per framework."""
    value = cfg["case_timeout_minutes"]
    return float(value[suite] if isinstance(value, dict) else value)


def session_environment(cfg):
    """Environment for agent sessions: the benchmark Python first on PATH, bounded threads, no GUI windows."""
    use_kit_path()
    env = dict(os.environ)
    env["VIRTUAL_ENV"] = str(VENV)
    env["DISABLE_AUTOUPDATER"] = "1"  # keep the pinned Claude Code version for the whole round
    env.pop("PYTHONHOME", None)
    slots = max(1, int(cfg["per_host_concurrency"]) * len(cfg.get("hosts", HOSTS)))
    threads = str(max(1, (os.cpu_count() or 4) // slots))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
        env[name] = threads
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    return env


# ---------------------------------------------------------------- preflight

def check_cli(host):
    """Return None when the CLI is installed and logged in, otherwise a one-line problem."""
    exe = shutil.which(host)
    if not exe:
        return "%s CLI was not found (config.json says to use the system one, but none is installed)" % host
    login = '"%s" %s' % (exe, "login" if host == "codex" else "auth login")
    try:
        if host == "codex":
            ok = subprocess.call([exe, "login", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, timeout=60) == 0
        else:
            done = subprocess.run([exe, "auth", "status"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=60)
            ok = json.loads(done.stdout.decode("utf-8", "replace")).get("loggedIn") is True
            if ok:
                # "auth status" still says loggedIn for an expired session. Open a real control channel
                # (no model is called): an expired login makes the CLI exit instead of answering.
                requests = "".join(json.dumps({"type": "control_request", "request_id": name,
                                               "request": {"subtype": name}}) + "\n"
                                   for name in ("initialize", "get_settings"))
                probe = subprocess.run(
                    [exe, "--print", "--verbose", "--input-format", "stream-json", "--output-format", "stream-json",
                     "--no-session-persistence", "--strict-mcp-config", "--permission-mode", "auto"],
                    input=requests.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
                    cwd=str(HERE))
                text = probe.stdout.decode("utf-8", "replace")
                ok = '"request_id":"get_settings"' in text.replace(" ", "") and '"subtype":"success"' in text.replace(" ", "")
                if not ok and "auto" in text.lower() and "permission" in text.lower() and "expired" not in text.lower():
                    return "Claude Code refused the auto permission mode on this account: " + text.strip()[:300]
    except (OSError, ValueError, subprocess.SubprocessError):
        ok = False
    name = "Codex" if host == "codex" else "Claude Code"
    return None if ok else "%s is not logged in, or its login has expired. Log in once in a terminal with:  %s" % (name, login)


# ---------------------------------------------------------------- round preparation

def plan(replica, entry, cfg, only=None):
    rows = []
    for case, skill in CASES.items():
        for suite, prefix in SUITES.items():
            for host in cfg.get("hosts", HOSTS):
                cwd = replica / (prefix + host) / case
                source = TEMPLATE / (prefix + host) / case
                row = {"id": "%s-%s-%s" % (host, suite, case), "host": host, "suite": suite, "case": case,
                       "skill": skill, "model": entry[host], "cwd": str(cwd),
                       "prompt_sha256": sha256(source / "prompt.txt"),
                       "problem_sha256": sha256(source / "problem.md")}
                if only and not any(token in row["id"] for token in only):
                    continue
                rows.append(row)
    return rows


def install_hooks(rows, replica):
    """Regenerate hook settings and the environment record with this machine's Python."""
    for row in rows:
        if row["suite"] != "hook":
            continue
        cmd = [sys.executable, "-B", str(replica / "HF_WORKFLOW.py"), "setup", "--project", row["cwd"],
               "--skill", row["skill"], "--harness", row["host"]]
        done = subprocess.run(cmd, cwd=str(replica), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        text = done.stdout.decode("utf-8", "replace").strip()
        try:
            status = json.loads(text.splitlines()[-1]).get("status")
        except (ValueError, IndexError):
            status = None
        if done.returncode != 0 or status != "installed":
            die("Hook setup failed for %s:\n%s\n%s" % (row["id"], text[-1500:],
                                                      done.stderr.decode("utf-8", "replace")[-1500:]))


def codex_config_tables(tables):
    """Append missing [table] sections to Codex's config.toml and return how many were added.

    The app-server config API of some Codex versions splits a key path at every dot, which corrupts keys
    that are file paths. Writing the TOML tables directly behaves the same on every version; the caller
    verifies the result through the CLI itself.
    """
    path = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    added = []
    for (section, key), (name, value) in tables:
        header = "[%s.%s]" % (section, json.dumps(key, ensure_ascii=False))
        if header not in text:
            added.append("%s\n%s = %s\n" % (header, name, json.dumps(value)))
    if added:
        backup = path.with_name("config.toml.before-smart")
        if path.exists() and not backup.exists():
            shutil.copyfile(str(path), str(backup))
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(str(path), "a", encoding="utf-8") as stream:
            stream.write(("" if not text or text.endswith("\n") else "\n") + "\n" + "\n".join(added))
    return len(added)


def trust_codex(paths, checks):
    """Trust the hook case folders and their hook commands in Codex, then confirm Codex loads them as trusted."""
    codex_config_tables([(("projects", str(p)), ("trust_level", "trusted")) for p in paths])
    tables = []
    for cwd, entry in checks.codex_settings(paths):
        source = cwd / ".codex/hooks.json"
        if not entry or entry.get("errors"):
            die("Codex could not load %s" % source)
        for hook in entry["hooks"]:
            if hook.get("source") == "project" and Path(hook["sourcePath"]).resolve() == source:
                tables.append((("hooks.state", hook["key"]), ("trusted_hash", hook["currentHash"])))
    codex_config_tables(tables)
    for cwd, entry in checks.codex_settings(paths):
        try:
            checks.check_codex(cwd, entry)
        except checks.CheckError as exc:
            version = subprocess.check_output([shutil.which("codex") or "codex", "--version"]).decode().strip()
            die("Codex (%s) does not load the hooks of %s as trusted: %s" % (version, cwd, exc))


def trust_and_check_hooks(rows):
    """Mark the hook case folders as trusted in each CLI, then confirm each CLI really loads the hooks."""
    sys.path.insert(0, str(HERE))
    import check_hooks as checks
    import trust_hooks as trust
    dirs = {host: sorted(Path(r["cwd"]).resolve() for r in rows if r["suite"] == "hook" and r["host"] == host)
            for host in HOSTS}
    for host, paths in dirs.items():
        for cwd in paths:
            trust.registered(cwd, host)
    if dirs["codex"]:
        trust_codex(dirs["codex"], checks)
    if dirs["claude"]:
        trust.trust_claude(dirs["claude"])
        for cwd in dirs["claude"]:
            checks.check_claude(cwd, checks.claude_settings(cwd))
    return {host: len(paths) for host, paths in dirs.items()}


def prepare_round(entry, cfg, tester, only=None, skip_hooks=False):
    name = entry["name"]
    rdir = ROUNDS / name
    replica = rdir / "SMART"
    if not replica.exists():
        say("Round %s: copying the case collection ..." % name)
        shutil.copytree(str(TEMPLATE), str(replica), ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    rows = plan(replica, entry, cfg, only)
    if not rows:
        die("No case matches the requested filter.")
    record = load(rdir / "round.json") or {
        "name": name, "tester": tester, "models": {h: entry[h] for h in cfg.get("hosts", HOSTS)},
        "created": time.time(), "hooks_installed": [], "python": sys.version.split()[0], "platform": sys.platform}
    missing = [r for r in rows if r["suite"] == "hook" and r["id"] not in record["hooks_installed"]]
    if missing and not skip_hooks:
        say("Round %s: installing and trusting hooks for %d cases ..." % (name, len(missing)))
        install_hooks(missing, replica)
        try:
            counted = trust_and_check_hooks(missing)
        except Exception as exc:
            die("The hooks could not be verified (%s: %s). Nothing was started; fix this and run the same "
                "command again." % (type(exc).__name__, exc))
        say("Round %s: hooks verified (%s)." % (name, ", ".join("%s %d" % kv for kv in sorted(counted.items()))))
        record["hooks_installed"] += [r["id"] for r in missing]
    record["models"].update({h: entry[h] for h in cfg.get("hosts", HOSTS)})
    kit = record.setdefault("kit", {"version": cfg.get("kit_version"), "fingerprints": []})
    mark = kit_fingerprint()
    if mark not in kit["fingerprints"]:
        kit["fingerprints"].append(mark)  # more than one entry means the kit changed while the round was resumed
    record["config"] = {k: v for k, v in cfg.items() if k != "rounds"}
    record["cases"] = rows
    save(rdir / "round.json", record)
    return rows


# ---------------------------------------------------------------- one case

def kill_tree(process):
    try:
        if WINDOWS:
            subprocess.call(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(process.pid, signal.SIGTERM)
            for _ in range(25):
                if process.poll() is not None:
                    break
                time.sleep(0.2)
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


def run_turn(row, message, state, sdir, deadline, cfg, env, stop):
    """Send one message to the case's native session and wait for the turn to end."""
    state["turns"] += 1
    number = state["turns"]
    save(sdir / "state.json", state)  # so "status" shows the turn that is running
    cmd = [sys.executable, "-B", str(HERE / "harness_drivers.py"), "--host", row["host"], "--model", row["model"],
           "--cwd", row["cwd"], "--effort", cfg["effort"]]
    if state.get("session"):
        cmd += ["--resume", state["session"]]
    prompt = sdir / ("turn-%03d.prompt.txt" % number)
    prompt.write_bytes(message.encode("utf-8"))
    outcome = {"final": None, "question": False, "error": None, "timed_out": False, "stopped": False}
    extra = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
    with open(str(prompt), "rb") as stdin, open(str(sdir / ("turn-%03d.stderr.log" % number)), "ab") as err, \
            open(str(sdir / ("turn-%03d.events.jsonl" % number)), "a", encoding="utf-8") as journal:
        process = subprocess.Popen(cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=err, env=env, **extra)

        def watchdog():
            while process.poll() is None:
                if stop.is_set():
                    outcome["stopped"] = True
                elif time.time() >= deadline:
                    outcome["timed_out"] = True
                else:
                    time.sleep(1)
                    continue
                kill_tree(process)
                return

        guard = threading.Thread(target=watchdog, daemon=True)
        guard.start()
        for raw in process.stdout:
            try:
                event = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            kind = event.get("event")
            state["last_activity"] = time.time()
            if kind == "activity":
                continue
            journal.write(json.dumps(dict(event, at=time.time()), ensure_ascii=False) + "\n")
            journal.flush()
            if kind == "session":
                state["session"] = event["id"]
            elif kind == "final":
                outcome["final"] = event.get("text", "")
                outcome["question"] = bool(event.get("question"))
            elif kind == "error":
                outcome["error"] = {"class": event.get("class"), "message": event.get("message"),
                                    "retryable": bool(event.get("retryable"))}
        process.wait()
        guard.join(timeout=10)
    if outcome["final"] is None and not outcome["error"] and not outcome["timed_out"] and not outcome["stopped"]:
        outcome["error"] = {"class": "transport", "message": "Turn ended without a final response.", "retryable": True}
    return outcome


_SPENT = re.compile(
    r"\b(?:repair|workflow|cycle)\s+(?:budget|limit)\b[^.\n]{0,40}\b(?:exhausted|reached|used\s+up|spent)\b"
    r"|\b(?:exhausted|used\s+up|spent)\b[^.\n]{0,30}\b(?:eight|8)\s+repair"
    r"|\b(?:eight|8)\s+repair[^.\n]{0,40}\b(?:exhausted|used\s+up|consumed|spent)\b", re.I)


def budget_spent(text):
    """True when the agent's final message says its eight repair cycles are used up."""
    return bool(_SPENT.search(text)) and not re.search(r"(?i)\bnot\s+(?:yet\s+)?(?:exhausted|reached|used\s+up|spent)", text)


def continue_message(cwd, detail):
    """Tell a hook case what its completion check still misses instead of a bare "continue"."""
    if "postprocessor PNG" in detail:
        try:
            folder = load(Path(cwd) / "config.json")["paths"]["postprocess"]
        except (OSError, ValueError, KeyError, TypeError):
            folder = "the postprocess folder named in config.json"
        return ("continue. The workflow accepted the latest run, but no figure newer than that run exists under %s/figs "
                "in the case folder. Run hf_postprocess.py and have case_postprocess.py write its PNG figures there, "
                "not only inside runs/<run id>." % folder)
    return "continue. The case is not complete yet: %s." % detail


def stop_solver(cwd):
    """End an HF entry script that outlived its session. The CLI may start it in a process group of its own,
    where kill_tree does not reach it; the workflow's lock file names its process."""
    lock = load(Path(cwd) / ".hf" / "operation.lock") or {}
    pid = lock.get("pid")
    if type(pid) is not int or pid <= 1 or pid == os.getpid():
        return
    try:
        if WINDOWS:
            subprocess.call(["taskkill", "/PID", str(pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass


def run_case(row, rdir, cfg, env, stop, round_deadline):
    from hook_evidence import inspect_case
    sdir = rdir / "state" / row["id"]
    sdir.mkdir(parents=True, exist_ok=True)
    state = load(sdir / "state.json") or {"id": row["id"], "phase": "pending", "turns": 0, "answers": 0,
                                         "continues": 0, "retries": 0}
    if state["phase"] in DONE:
        return state

    def finish(phase, detail):
        stop_solver(row["cwd"])
        state.update(phase=phase, detail=detail, ended=time.time(), spent=state.get("spent", 0) + time.time() - now)
        save(sdir / "state.json", state)
        say("%s  %-46s %-16s %s" % (time.strftime("%H:%M:%S"), row["id"], phase, detail[:90]))
        return state

    now = time.time()
    if now >= round_deadline:
        return finish("not_started", "Round time budget was used up before this case could start.")
    state.setdefault("started", now)  # first launch; hook evidence older than this is ignored
    deadline = min(now + case_limit(cfg, row["suite"]) * 60 - state.get("spent", 0), round_deadline)
    prompt_path = Path(row["cwd"]) / "prompt.txt"
    if sha256(prompt_path) != row["prompt_sha256"] or sha256(Path(row["cwd"]) / "problem.md") != row["problem_sha256"]:
        return finish("blocked", "prompt.txt or problem.md differs from the template.")
    message = RESUME if state.get("session") else prompt_path.read_bytes().decode("utf-8-sig")
    state["phase"] = "working"
    hooked = row["suite"] == "hook"
    while True:
        save(sdir / "state.json", state)
        outcome = run_turn(row, message, state, sdir, deadline, cfg, env, stop)
        answered = bool((outcome["final"] or "").strip())
        if answered or (outcome["final"] is not None and not (state.get("final") or "").strip()):
            # An empty answer does not replace an answer given in an earlier turn.
            state["final"] = outcome["final"]
            (sdir / "final.md").write_text(outcome["final"], encoding="utf-8")
        if outcome["stopped"]:
            state.update(phase="interrupted", detail="Stopped by the operator; start again to resume.",
                         spent=state.get("spent", 0) + time.time() - now)
            save(sdir / "state.json", state)
            return state
        evidence = inspect_case(row["cwd"], state["started"]) if hooked else None
        if evidence and evidence["accepted"]:
            return finish("complete", evidence["detail"])
        if evidence and evidence["exhausted"]:
            return finish("repair_exhausted", evidence["detail"])
        if outcome["timed_out"]:
            return finish("timeout", "No terminal result within the %g-minute case limit or the round budget."
                          % case_limit(cfg, row["suite"]))
        if outcome["error"]:
            fault = outcome["error"]
            state["fault"] = fault
            wait = min(600, 30 * 2 ** state["retries"])
            if (not fault["retryable"] or not state.get("session") or state["retries"] >= cfg["max_retries"]
                    or time.time() + wait >= deadline):
                return finish("blocked", "%s: %s" % (fault["class"], fault["message"]))
            state["retries"] += 1
            if stop.wait(wait):
                state.update(phase="interrupted", detail="Stopped by the operator; start again to resume.",
                             spent=state.get("spent", 0) + time.time() - now)
                save(sdir / "state.json", state)
                return state
            message = RESUME
            continue
        if outcome["question"] and state["answers"] < cfg["max_answers"]:
            state["answers"] += 1
            message = ANSWER
            continue
        if not hooked:
            if answered:
                return finish("complete", "Final response received.")
            # A turn that ends with nothing said (seen when a session is taken up again after its background
            # work was killed) is asked for the answer instead of being recorded as complete.
            if time.time() >= deadline:
                return finish("timeout", "No final answer within the %g-minute case limit or the round budget."
                              % case_limit(cfg, row["suite"]))
            if state["continues"] >= cfg["max_continues"]:
                return finish("incomplete", "The session ended %d turns in a row without a final answer."
                              % (state["continues"] + 1))
            state["continues"] += 1
            message = NO_ANSWER
            continue
        if budget_spent(outcome["final"] or ""):
            # Do not push the agent past the eight-cycle rule with "continue".
            return finish("repair_exhausted", "The agent reported its repair budget as exhausted: " + evidence["detail"])
        # A hook case ends only on workflow acceptance or documented repair exhaustion.
        while evidence["detail"] in HF_BUSY and time.time() < deadline and not stop.wait(20):
            evidence = inspect_case(row["cwd"], state["started"])
        if evidence["accepted"]:
            return finish("complete", evidence["detail"])
        if evidence["exhausted"]:
            return finish("repair_exhausted", evidence["detail"])
        if time.time() >= deadline:
            return finish("timeout", "Hook case had no accepted result before its deadline: " + evidence["detail"])
        if state["continues"] >= cfg["max_continues"]:
            return finish("incomplete", evidence["detail"])
        state["continues"] += 1
        message = continue_message(row["cwd"], evidence["detail"])


# ---------------------------------------------------------------- worker

def worker(names):
    cfg = config()
    env = session_environment(cfg)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    sys.path.insert(0, str(HERE))
    for name in names:
        rdir = ROUNDS / name
        record = load(rdir / "round.json")
        if not record:
            die("Round %s was not prepared." % name)
        free_gb = shutil.disk_usage(str(ROOT)).free / 1e9
        if free_gb < float(cfg.get("min_free_gb", 4)):
            say("Round %s not started: only %.1f GB of disk space is free (min_free_gb is %s). Free some space and run start again."
                % (name, free_gb, cfg.get("min_free_gb", 4)))
            break
        rows = record["cases"]
        record.setdefault("first_started", time.time())
        record["run_started"] = time.time()  # the round budget restarts when a stopped round is resumed
        record.pop("run_ended", None)
        save(rdir / "round.json", record)
        round_deadline = record["run_started"] + cfg["round_budget_minutes"] * 60
        say("Round %s: %d cases, models %s, effort %s, %d sessions per CLI, budget %d min."
            % (name, len(rows), record["models"], cfg["effort"], cfg["per_host_concurrency"],
               cfg["round_budget_minutes"]))
        # Suite-major order: sessions of one CLI that run together work on different problems.
        order = {suite: index for index, suite in enumerate(SUITES)}
        queues = {host: sorted((r for r in rows if r["host"] == host), key=lambda r: order[r["suite"]])
                  for host in HOSTS}
        lock = threading.Lock()
        broken = {}

        def drain(host):
            while not stop.is_set():
                if (rdir / "stop").exists():
                    stop.set()
                    return
                with lock:
                    if not queues[host]:
                        return
                    row = queues[host].pop(0)
                if broken.get(host):
                    # A wrong model name or a lost login fails every case alike; do not burn through the queue.
                    save(rdir / "state" / row["id"] / "state.json",
                         {"id": row["id"], "phase": "not_started", "turns": 0, "detail": broken[host]})
                    continue
                try:
                    state = run_case(row, rdir, cfg, env, stop, round_deadline)
                    fault = state.get("fault") or {}
                    if state["phase"] == "blocked" and fault.get("class") in ("configuration", "authentication"):
                        broken[host] = "Skipped: %s failed with %s: %s" % (host, fault["class"], fault["message"])
                        say("%s  %s CLI stopped for this round: %s" % (time.strftime("%H:%M:%S"), host, broken[host]))
                except Exception as exc:  # keep the other sessions running
                    save(rdir / "state" / row["id"] / "state.json",
                         {"id": row["id"], "phase": "blocked", "turns": 0, "detail": "Runner error: %r" % (exc,)})
                    say("%s  %-46s runner error: %r" % (time.strftime("%H:%M:%S"), row["id"], exc))

        threads = [threading.Thread(target=drain, args=(host,)) for host in HOSTS
                   for _ in range(int(cfg["per_host_concurrency"]))]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            if (rdir / "stop").exists():
                stop.set()
            time.sleep(2)
        record["run_ended"] = time.time()
        save(rdir / "round.json", record)
        archive = pack(name)
        say("Round %s finished: %s" % (name, summary_line(name)))
        say("Results archive: %s" % archive)
        if upload_hint(cfg, archive):
            say("Hand it in (in your own terminal):  %s" % upload_hint(cfg, archive))
        limit = config().get("prune_over_mb_after_pack")  # read again: the maintainer may set it while a queue runs
        freed = prune_large(name, limit)
        if freed:
            say("Removed %d intermediate files over %s MB from the round folder (%.1f GB); they are listed in pruned_files.json."
                % (freed[0], limit, freed[1] / 1e9))
        if stop.is_set():
            say("Stopped by the operator.")
            break
    (ROUNDS / "worker.pid").unlink() if (ROUNDS / "worker.pid").exists() else None


def prune_large(name, limit):
    """After packing, remove files too large for the results archive (kernel dumps, caches) from the round's case folders.

    Off unless the maintainer sets prune_over_mb_after_pack. The archive never contains files over 25 MB, so nothing
    that was delivered is lost; what was removed is recorded in pruned_files.json.
    """
    if not limit:
        return None
    rdir = ROUNDS / name
    removed, size = [], 0
    for path in sorted((rdir / "SMART").rglob("*")):
        try:
            if path.is_file() and not path.is_symlink() and path.stat().st_size > float(limit) * 1e6:
                bytes_ = path.stat().st_size
                path.unlink()
                removed.append({"path": path.relative_to(rdir).as_posix(), "bytes": bytes_})
                size += bytes_
        except OSError:
            continue
    if removed:
        save(rdir / "pruned_files.json", (load(rdir / "pruned_files.json") or []) + removed)
        return len(removed), size
    return None


def alive(pid):
    try:
        if WINDOWS:
            out = subprocess.check_output(["tasklist", "/FI", "PID eq %d" % pid], stderr=subprocess.DEVNULL)
            return str(pid).encode() in out
        os.kill(pid, 0)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def running_worker():
    data = load(ROUNDS / "worker.pid")
    return data if data and alive(int(data["pid"])) else None


# ---------------------------------------------------------------- reporting

def states(name):
    rdir = ROUNDS / name
    record = load(rdir / "round.json") or {}
    return [(row, load(rdir / "state" / row["id"] / "state.json") or {"phase": "pending", "turns": 0})
            for row in record.get("cases", [])]


def summary_line(name):
    counts = {}
    for _, state in states(name):
        counts[state["phase"]] = counts.get(state["phase"], 0) + 1
    return ", ".join("%s %d" % kv for kv in sorted(counts.items())) or "no cases"


def status():
    if not ROUNDS.is_dir():
        return say("No round has been prepared yet. Run: python3 smart_local/smart.py start")
    live = running_worker()
    say("Worker: " + ("running (pid %s), log %s" % (live["pid"], live["log"]) if live else "not running"))
    for rdir in sorted(p for p in ROUNDS.iterdir() if (p / "round.json").is_file()):
        record = load(rdir / "round.json")
        say("\nRound %s  models %s  -> %s" % (rdir.name, record["models"], summary_line(rdir.name)))
        if record.get("run_started"):
            end = record.get("run_ended") or time.time()
            say("  elapsed %.0f min%s" % ((end - record["run_started"]) / 60, "" if record.get("run_ended") else " so far"))
        found = sorted(RESULTS.glob("*_%s_*.zip" % rdir.name), key=lambda p: p.stat().st_mtime) if RESULTS.is_dir() else []
        if record.get("run_ended") and found:
            say("  results %s" % found[-1])
            hint = upload_hint(load(HERE / "config.json") or {}, found[-1])
            if hint:
                say("  hand in (in your own terminal):  %s" % hint)
        for row, state in states(rdir.name):
            minutes = "%5.1f min" % (state["spent"] / 60) if state.get("spent") else ""
            say("  %-46s %-16s %9s  turns %-2s %s" % (row["id"], state["phase"], minutes, state.get("turns", 0),
                                                    (state.get("detail") or "")[:70]))


def transcripts(session):
    """Native conversation logs of one benchmark session, if the CLI kept them."""
    found = []
    home = Path.home()
    roots = [(Path(os.environ.get("CLAUDE_CONFIG_DIR") or home / ".claude") / "projects", "*/%s.jsonl" % session),
             (Path(os.environ.get("CODEX_HOME") or home / ".codex") / "sessions", "**/*%s*.jsonl" % session)]
    for base, pattern in roots:
        if base.is_dir():
            found.extend(p for p in base.glob(pattern) if p.is_file())
    return found


def weakened_declarations(cwd):
    """Attempts of a hook case in which the agent tried to weaken its own acceptance checks.

    Read from the preserved workflow attempts: issues the workflow raised, and expectations whose
    wording changed between attempts for a check that carries no numeric limit.
    """
    notes, first, told = [], {}, set()
    runs = Path(cwd) / "runs"
    for folder in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []:
        report = load(folder / "run_report.json") or {}
        raised = list(report.get("issues", []))
        for row in report.get("records", []):
            raised += row.get("issues", [])
            raised += ["Revised target %s: %r -> %r (%s)" % (r.get("check"), r.get("from"), r.get("to"), r.get("reason"))
                       for r in row.get("revisions") or []]
            for key, check in (row.get("checks") or {}).items():
                if isinstance(check, dict) and "limit" not in check:
                    text = json.dumps(check.get("expected"), ensure_ascii=False)
                    if first.setdefault(key, text) != text:
                        raised.append("Expectation of check %s was reworded: %s -> %s" % (key, first[key], text))
        for issue in raised:
            if any(mark in issue for mark in ("Relaxed check", "was removed after", "was relaxed from", "was reworded", "Revised target",
                                              "fixed by the problem was changed", "Iteration budget exceeded")):
                if issue not in told:  # report each weakening once, at the attempt where it first appears
                    told.add(issue)
                    notes.append("%s: %s" % (folder.name, issue[:240]))
    return notes


def workflow_claims(cwd):
    """What the workflow itself says the accepted attempt of a hook case supports (ranking, unconverged starts)."""
    pointer = load(Path(cwd) / ".hf" / "latest.json") or {}
    report = load(Path(cwd) / str(pointer.get("report") or "missing")) or {}
    return report.get("claims") if report.get("status") == "accepted" else None


def pack(name):
    """Zip what the round produced: states, event logs, transcripts and every file the agents created or changed."""
    rdir = ROUNDS / name
    record = load(rdir / "round.json")
    if not record:
        die("Round %s does not exist." % name)
    since = record.get("first_started") or record["created"]
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M", time.localtime(record.get("run_ended") or time.time()))
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(record.get("tester") or "anon"))
    target = RESULTS / ("%s_%s_%s.zip" % (safe, name, stamp))
    limit = 25 * 1024 * 1024
    skipped = []
    summary = [{"id": row["id"], "host": row["host"], "suite": row["suite"], "case": row["case"],
                "model": row["model"], "phase": state["phase"], "detail": state.get("detail"),
                "turns": state.get("turns", 0), "answers": state.get("answers", 0),
                "continues": state.get("continues", 0), "retries": state.get("retries", 0),
                "minutes": round(state["spent"] / 60, 2) if state.get("spent") else None,
                "weakened_declarations": weakened_declarations(row["cwd"]) if row["suite"] == "hook" else [],
                "workflow_claims": workflow_claims(row["cwd"]) if row["suite"] == "hook" else None}
               for row, state in states(name)]
    with zipfile.ZipFile(str(target), "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
        archive.write(str(rdir / "round.json"), "round.json")
        try:
            freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            freeze = b""
        if not freeze.strip() and shutil.which("uv"):
            freeze = subprocess.check_output(["uv", "pip", "freeze", "--python", sys.executable],
                                             stderr=subprocess.DEVNULL)
        archive.writestr("environment/pip-freeze.txt", freeze)
        for path in sorted((rdir / "state").rglob("*")) if (rdir / "state").is_dir() else []:
            if path.is_file():
                archive.write(str(path), "state/" + path.relative_to(rdir / "state").as_posix())
        for row, state in states(name):
            cwd = Path(row["cwd"])
            attempts = sorted(p.name for p in (cwd / "runs").iterdir() if p.is_dir()) if (cwd / "runs").is_dir() else []
            for path in sorted(cwd.rglob("*")):
                if not path.is_file() or "__pycache__" in path.parts or path.stat().st_mtime < since:
                    continue
                parts = path.relative_to(cwd).parts
                # The workflow keeps the arrays of every attempt. Ship the last attempt in full and only
                # the reports and logs of earlier ones; they are what the review of the repair history needs.
                if (parts[0] == "runs" and len(parts) > 2 and parts[1] != attempts[-1]
                        and path.suffix not in (".json", ".log", ".md", ".txt")):
                    continue
                if path.stat().st_size > limit:
                    skipped.append(path.relative_to(rdir).as_posix())
                    continue
                archive.write(str(path), "cases/%s/%s" % (row["id"], path.relative_to(cwd).as_posix()))
            for log in transcripts(state["session"]) if state.get("session") else []:
                if log.stat().st_size <= 4 * limit:
                    archive.write(str(log), "transcripts/%s/%s" % (row["id"], log.name))
        archive.writestr("skipped-large-files.json", json.dumps(skipped, indent=1))
    return target


# ---------------------------------------------------------------- commands

def round_name(models, run=1):
    """A folder-safe round name made of the chosen models, for example gpt-5-6-terra_claude-sonnet-5."""
    parts = ["".join(c if c.isalnum() else "-" for c in models[host]).strip("-") for host in ("codex", "claude")
             if host in models]
    return "_".join(parts) + ("_run%d" % run if run > 1 else "")


def chosen_rounds(args, cfg, hosts):
    """The rounds to run: the tester's own choice of models when given, otherwise the rounds queued in config.json."""
    picked = {host: getattr(args, host + "_model", None) for host in HOSTS}
    example = "python3 smart_local/smart.py start --tester NAME " + " ".join("--%s-model ID" % h for h in hosts)
    if any(picked.values()):
        missing = [host for host in hosts if not picked[host]]
        if missing:
            die("No model was chosen for %s. Run:  %s\n       With a subscription for one tool only, test that tool "
                "alone by adding --hosts %s." % (" and ".join(missing), example,
                                                 " or --hosts ".join(h for h in hosts)))
        models = {host: picked[host] for host in hosts}
        name = round_name(models, args.run)
        cases = states(name)
        if cases and all(state["phase"] in DONE for _, state in cases):
            die("Round %s has already finished; its results are in results/. To run the same models once more, "
                "add --run %d." % (name, args.run + 1))
        return [dict(models, name=name)]
    entries = [e for e in cfg["rounds"] if not args.round or e["name"] in args.round]
    if not entries and args.round:
        die("No configured round matches %s." % args.round)
    if not entries:
        die("No models were chosen. See what this machine offers with:  python3 smart_local/smart.py models\n"
            "       Then run:  %s" % example)
    return entries


def start(args):
    cfg = config()
    live = running_worker()
    if live:
        return say("A worker is already running (pid %s). Use: python3 smart_local/smart.py status" % live["pid"])
    hosts = [host for host in cfg.get("hosts", HOSTS) if not args.hosts or host in args.hosts]
    if not hosts:
        die("config.json does not enable %s." % args.hosts)
    cfg["hosts"] = hosts  # a tester with one subscription runs that tool's 21 cases
    entries = chosen_rounds(args, cfg, hosts)
    # Only the CLIs that the selected cases use have to be installed and logged in.
    needed = [host for host in hosts
              if not args.only or any(token in "%s-%s-%s" % (host, suite, case)
                                      for token in args.only for suite in SUITES for case in CASES)]
    if not args.skip_cli_check:
        ensure_clis(cfg, needed)
        use_kit_path()
        for host in needed:
            say("%-6s CLI: %s (%s)" % (host, cli_version(host) or "not found", shutil.which(host) or "-"))
        checked = {host: check_cli(host) for host in needed}
        problems = [problem for problem in checked.values() if problem]
        usable = [host for host, problem in checked.items() if not problem]
        if problems:
            hint = ("\n       If you have no subscription for it, test only the other tool:  "
                    "python3 smart_local/smart.py start --hosts %s" % usable[0]) if usable else ""
            die("\n       ".join(problems) + "\n       Then run the same start command again." + hint)
        if "codex" in needed:
            offered = codex_models()
            unknown = sorted({e["codex"] for e in entries} - set(offered)) if offered else []
            if unknown:
                die("This Codex login does not offer the model(s) %s. It offers: %s. Choose one of them with "
                    "--codex-model." % (", ".join(unknown), ", ".join(offered)))
    tester = args.tester or (load(HERE / "tester.json") or {}).get("name") or "anon"
    save(HERE / "tester.json", {"name": tester})
    ROUNDS.mkdir(exist_ok=True)
    for entry in entries:
        (ROUNDS / entry["name"] / "stop").unlink() if (ROUNDS / entry["name"] / "stop").exists() else None
        rows = prepare_round(entry, cfg, tester, only=args.only, skip_hooks=args.skip_hooks)
        say("Round %s is ready: %d cases." % (entry["name"], len(rows)))
    names = [e["name"] for e in entries]
    if args.foreground:
        return worker(names)
    log = ROUNDS / "worker.log"
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--round"] + names
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i"] + cmd  # keep the Mac awake while the round runs
    extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008} if WINDOWS
             else {"start_new_session": True})
    with open(str(log), "ab") as out:
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                   cwd=str(ROOT), **extra)
    save(ROUNDS / "worker.pid", {"pid": process.pid, "log": str(log), "rounds": names, "at": time.time()})
    per_host = max(len([r for r in rows if r["host"] == h]) for h in hosts)
    say("\nStarted in the background (pid %d). It keeps running if you close this window." % process.pid)
    limits = ", ".join("%s %g" % (suite, case_limit(cfg, suite)) for suite in SUITES)
    say("Limits: minutes per case: %s; %d sessions per CLI; %d cases per CLI; the round is cut off at %s min."
        % (limits, cfg["per_host_concurrency"], per_host, cfg["round_budget_minutes"]))
    say("Progress:  python3 smart_local/smart.py status")
    say("Results:   results/%s_<round>_<time>.zip appears when a round finishes." % tester)


def stop_command():
    live = running_worker()
    if not live:
        return say("No worker is running.")
    for name in live.get("rounds", []):
        (ROUNDS / name / "stop").write_text("stop\n")
    say("Stop requested; the worker ends its sessions within a few seconds and packs the results.")


def models():
    cfg = config()
    hosts = cfg.get("hosts", HOSTS)
    ensure_clis(cfg, hosts)
    use_kit_path()
    for host in hosts:
        say("%-6s CLI: %s" % (host, cli_version(host) or "not found"))
    say("\nKit version: %s" % cfg.get("kit_version", "not set"))
    for entry in cfg["rounds"]:
        say("Queued round %-24s claude=%s  codex=%s" % (entry["name"], entry.get("claude"), entry.get("codex")))
    if "codex" in hosts:
        problem = check_cli("codex")
        say("\nCodex models offered to this login:" if not problem else "\n" + problem)
        for name in ([] if problem else codex_models()):
            say("  " + name)
    if "claude" in hosts:
        say("\nClaude Code cannot list models without calling one. Pass the full id of a model your subscription "
            "includes; a wrong id stops the Claude side at its first case and is reported in status.")
    say("\nStart a round with:  python3 smart_local/smart.py start --tester NAME "
        + " ".join("--%s-model ID" % host for host in hosts))


def dist():
    """Zip the kit without anything machine-specific (environment, rounds, results, tester name)."""
    cfg = config()
    target = ROOT / "dist" / ("SMART-local-kit_%s.zip" % cfg.get("kit_version", time.strftime("%Y%m%d-%H%M")))
    target.parent.mkdir(exist_ok=True)
    keep = [ROOT / "START.md", ROOT / "MAINTAINERS.md", ROOT / ".gitignore", HERE / "requirements.txt"]
    keep += sorted(HERE.glob("*.py")) + sorted(p for p in TEMPLATE.rglob("*") if p.is_file())
    count = 1
    with zipfile.ZipFile(str(target), "w", zipfile.ZIP_DEFLATED) as archive:
        # The maintainer's own queue of rounds stays here: testers choose their models at start.
        archive.writestr("SMART-local-kit/smart_local/config.json", json.dumps(dict(cfg, rounds=[]), indent=2) + "\n")
        for path in keep:
            if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store":
                archive.write(str(path), "SMART-local-kit/" + path.relative_to(ROOT).as_posix())
                count += 1
    say("Kit archive (%d files): %s" % (count, target))
    say("Kit version %s, fingerprint %s" % (cfg.get("kit_version", "not set"), kit_fingerprint()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    begin = commands.add_parser("start", help="set up and run one round with the chosen models in the background")
    begin.add_argument("--tester", help="short name used in the results file name")
    begin.add_argument("--codex-model", help="Codex model id for this round (see: smart.py models)")
    begin.add_argument("--claude-model", help="Claude Code model id for this round")
    begin.add_argument("--run", type=int, default=1, help="2, 3, ... to repeat a finished round with the same models")
    begin.add_argument("--round", nargs="*", help="maintainers: run only these rounds queued in config.json")
    begin.add_argument("--hosts", nargs="+", choices=HOSTS,
                       help="test only these tools, for a tester with a single subscription")
    begin.add_argument("--only", nargs="*", help="run only cases whose id contains one of these strings")
    begin.add_argument("--foreground", action="store_true", help="run in this terminal instead of the background")
    begin.add_argument("--skip-cli-check", action="store_true", help=argparse.SUPPRESS)
    begin.add_argument("--skip-hooks", action="store_true", help=argparse.SUPPRESS)
    commands.add_parser("status", help="show progress")
    commands.add_parser("stop", help="stop the background worker")
    again = commands.add_parser("pack", help="rebuild the results archive of a round")
    again.add_argument("round")
    commands.add_parser("dist", help="zip a clean copy of this kit for other testers")
    commands.add_parser("models", help="show CLI versions and the models Codex offers to this login")
    hidden = commands.add_parser("worker")
    hidden.add_argument("--round", nargs="+", required=True)
    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "dist":
        dist()
        return 0
    if not in_venv():
        python = bootstrap()
        return subprocess.call([str(python), "-B", str(Path(__file__).resolve())] + sys.argv[1:])
    use_kit_path()
    if args.command == "start":
        start(args)
    elif args.command == "models":
        models()
    elif args.command == "status":
        status()
    elif args.command == "stop":
        stop_command()
    elif args.command == "pack":
        say("Results archive: %s" % pack(args.round))
    elif args.command == "worker":
        worker(args.round)
    return 0


if __name__ == "__main__":
    sys.exit(main())
