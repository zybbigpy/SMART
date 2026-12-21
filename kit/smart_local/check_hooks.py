"""Inspect the prepared SMART campaign's hook-enabled directories using each native CLI."""

from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time


class CheckError(Exception):
    pass


@contextmanager
def conversation(args, cwd):
    options = ({"start_new_session": True} if os.name == "posix" else
               {"creationflags": subprocess.CREATE_NO_WINDOW})
    # Local change: resolve the executable so Windows .cmd shims start.
    args = [shutil.which(args[0]) or args[0]] + list(args[1:])
    child = subprocess.Popen(args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, encoding="utf-8", **options)
    messages = queue.Queue()

    def receive():
        try:
            for line in child.stdout:
                messages.put(json.loads(line))
        except (ValueError, OSError):
            pass
        finally:
            messages.put(None)

    reader = threading.Thread(target=receive, daemon=True)
    reader.start()

    def send(data):
        child.stdin.write(json.dumps(data) + "\n")
        child.stdin.flush()

    def reply(matches):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            try:
                msg = messages.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if msg is None:
                raise CheckError("CLI closed its control stream before replying")
            if matches(msg):
                return msg
            if msg.get("type") == "control_request" or ("method" in msg and "id" in msg):
                raise CheckError("CLI requested interactive input during configuration inspection")
        raise CheckError("CLI did not answer within 45 seconds")

    try:
        yield send, reply
    finally:
        try:
            child.stdin.close()
            child.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass
        # No user input or model turn was sent. Close the inspection process group
        # while its leader is still our unreaped child, even if stdout stopped early.
        try:
            if child.returncode is not None:
                pass
            elif os.name == "posix":
                os.killpg(child.pid, signal.SIGKILL)
            else:
                child.kill()
        except ProcessLookupError:
            pass
        child.wait()
        child.stdin.close()
        reader.join(timeout=2)
        if not reader.is_alive():
            child.stdout.close()


def codex_settings(cwds):
    with conversation(["codex", "app-server", "--listen", "stdio://"], Path(__file__).resolve().parent) as (send, reply):
        def request(seq, method, params):
            send({"id": seq, "method": method, "params": params})
            msg = reply(lambda x: x.get("id") == seq and "method" not in x)
            if "error" in msg or "result" not in msg:
                raise CheckError("Codex rejected " + method)
            return msg["result"]

        request(1, "initialize", {"clientInfo": {"name": "smart_hooks", "version": "1"},
                                  "capabilities": {"experimentalApi": True}})
        send({"method": "initialized"})
        for start in range(0, len(cwds), 12):
            batch = cwds[start:start + 12]
            result = request(2 + start, "hooks/list", {"cwds": [str(p) for p in batch]})
            entries = {Path(x["cwd"]).resolve(): x for x in result["data"]}
            for path in batch:
                yield path, entries.get(path)


def claude_settings(cwd):
    for key in ("CLAUDE_CODE_SIMPLE", "CLAUDE_CODE_SAFE_MODE"):
        if os.environ.get(key, "").lower() in {"1", "true", "yes", "on"}:
            raise CheckError(f"{key} disables Claude project hooks")
    args = ["claude", "--print", "--verbose", "--input-format", "stream-json",
            "--output-format", "stream-json", "--no-session-persistence", "--strict-mcp-config",
            "--setting-sources", "user,project,local", "--permission-mode", "auto"]
    with conversation(args, cwd) as (send, reply):
        for method in ("initialize", "get_settings"):
            send({"type": "control_request", "request_id": method, "request": {"subtype": method}})
            msg = reply(lambda x: x.get("type") == "control_response" and
                        x.get("response", {}).get("request_id") == method)
            response = msg["response"]
            if response.get("subtype") != "success":
                raise CheckError("Claude rejected " + method)
        return response["response"]


def commands(settings):
    records = Counter()
    for event, groups in settings.get("hooks", {}).items():
        for group in groups:
            for handler in group["hooks"]:
                if handler.get("type") == "command":
                    records[(event, group.get("matcher") or "*", handler["command"],
                             handler.get("timeout"), bool(handler.get("async")))] += 1
    return records


def expected(cwd, host):
    path = cwd / (".claude/settings.json" if host == "claude" else ".codex/hooks.json")
    records = commands(json.loads(path.read_text(encoding="utf-8-sig")))
    required = {"PreToolUse", "PostToolUse"}
    if host == "claude":
        required.add("PostToolUseFailure")
    missing = required.difference(event for event, *_ in records)
    if missing:
        raise CheckError(f"{path.name} has no command for {', '.join(sorted(missing))}")
    return records


def compare(wanted, actual, source):
    remaining = list(actual.elements())
    for event, matcher, command, timeout, asynchronous in wanted.elements():
        for idx, item in enumerate(remaining):
            if (item[:3] == (event, matcher, command) and item[4] == asynchronous
                    and (timeout is None or item[3] == timeout)):
                remaining.pop(idx)
                break
        else:
            raise CheckError(f"{source} lacks the configured {event} command for matcher {matcher!r}")


def check_codex(cwd, entry):
    wanted = expected(cwd, "codex")
    if entry is None or entry.get("errors"):
        raise CheckError("Codex omitted the directory or reported hook loading errors")
    source = (cwd / ".codex/hooks.json").resolve()
    available = Counter()
    for hook in entry["hooks"]:
        if hook.get("source") != "project" or Path(hook["sourcePath"]).resolve() != source:
            continue
        if hook.get("handlerType") != "command":
            continue
        event = hook["eventName"][:1].upper() + hook["eventName"][1:]
        if hook["enabled"] is not True or hook["trustStatus"] != "trusted":
            raise CheckError(f"Codex {event} has enabled={hook['enabled']}, trust={hook['trustStatus']}")
        available[(event, hook.get("matcher") or "*", hook["command"],
                   hook["timeoutSec"], bool(hook.get("async")))] += 1
    compare(wanted, available, "Codex trusted project hooks")


def check_claude(cwd, info):
    wanted = expected(cwd, "claude")
    effective = info["effective"]
    if effective.get("disableAllHooks") is True:
        raise CheckError("Claude effective settings disable all hooks")
    project = Counter()
    for layer in info["sources"]:
        settings = layer["settings"]
        if layer["source"] == "projectSettings":
            project.update(commands(settings))
        if layer["source"] in ("policySettings", "managedSettings"):
            lock = settings.get("strictPluginOnlyCustomization", False)
            if (settings.get("allowManagedHooksOnly") is True or lock is True
                    or isinstance(lock, list) and "hooks" in lock):
                raise CheckError("Claude managed settings block project hooks")
    compare(wanted, project, "Claude project settings")
    compare(wanted, commands(effective), "Claude effective settings")


def main():
    sys.dont_write_bytecode = True
    from scheduler import manifest, REPLICAS
    rows = manifest()
    selected = {host: sorted({Path(r["cwd"]).resolve() for r in rows
                              if r["suite"] == "hook" and r["host"] == host})
                for host in ("codex", "claude")}
    per_host = len(REPLICAS) * 7
    if any(len(paths) != per_host for paths in selected.values()):
        raise CheckError(f"Expected {per_host} distinct hook-enabled directories per CLI")
    failed = 0
    checked = Counter()
    errors = (CheckError, OSError, ValueError, KeyError, TypeError)

    def inspect(host, cwd, action):
        nonlocal failed
        checked[host] += 1
        try:
            action()
        except errors as exc:
            failed += 1
            print(f"FAIL {host} {cwd}: {exc}", file=sys.stderr, flush=True)

    try:
        for cwd, entry in codex_settings(selected["codex"]):
            inspect("codex", cwd, lambda: check_codex(cwd, entry))
    except errors as exc:
        for cwd in selected["codex"][checked["codex"]:]:
            print(f"FAIL codex {cwd}: {exc}", file=sys.stderr)
            failed += 1
    print(f"Inspected {checked['codex']} Codex directories. Checking Claude individually.", flush=True)
    for cwd in selected["claude"]:
        inspect("claude", cwd, lambda: check_claude(cwd, claude_settings(cwd)))
        if checked["claude"] % 14 == 0:
            print(f"Inspected {checked['claude']} of {per_host} Claude directories.", flush=True)
    print(f"Hook visibility: {2 * per_host - failed} of {2 * per_host} directories passed.", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CheckError, OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
