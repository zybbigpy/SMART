"""Trust the installed HF case hooks for the current user's two native CLIs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time

import check_hooks as checks


def config_write(edits):
    if not edits:
        return
    with checks.conversation(["codex", "app-server", "--listen", "stdio://"], Path.cwd()) as (send, reply):
        send({"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "smart_project_setup",
              "version": "1"}, "capabilities": {"experimentalApi": True}}})
        reply(lambda m: m.get("id") == 1)
        send({"method": "initialized"})
        send({"id": 2, "method": "config/batchWrite", "params": {"edits": edits}})
        result = reply(lambda m: m.get("id") == 2)
        if result.get("result", {}).get("status") != "ok":
            raise RuntimeError(f"Codex could not save project trust: {result.get('error')}")


def edit(key, value):
    return {"keyPath": key, "value": value, "mergeStrategy": "replace"}


def registered(cwd, host):
    receipt = cwd / ".hf" / ("hook-installation-" + host + ".json")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    cmd, = record["commands"]
    if record["launch_check"]["launcher"] != "passed":
        raise ValueError(f"Hook launcher check did not pass in {cwd}")
    events = {"PreToolUse": "Bash|PowerShell", "PostToolUse": "*"}
    if host == "claude":
        events["PostToolUseFailure"] = "*"
    handler = {"type": "command", "command": cmd, "timeout": 30}
    if host == "codex" and record.get("platform") == "win32":
        # The installer (SMART/workflow/project.py) adds the Windows command field for Codex on Windows.
        handler["commandWindows"] = cmd
    expected = {"hooks": {event: [{"matcher": match, "hooks": [dict(handler)]}] for event, match in events.items()}}
    path = cwd / (".codex/hooks.json" if host == "codex" else ".claude/settings.json")
    if json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError(f"Review changed project settings before granting trust: {path}")
    return cmd


def trust_claude(paths):
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / ".claude.json"
    if not config.exists() and not os.environ.get("CLAUDE_CONFIG_DIR"):
        config = Path.home() / ".claude.json"
    # Claude uses an adjacent lock directory for its project registry.
    lock = config.with_name(config.name + ".lock")
    if lock.exists():
        checks.claude_settings(paths[0])
    for _ in range(60):
        try:
            lock.mkdir(mode=0o700)
            break
        except FileExistsError:
            time.sleep(0.5)
    else:
        raise RuntimeError(f"Claude's registry lock is busy: {lock}. Close active Claude sessions and retry.")
    tmp = None
    try:
        original = config.read_bytes() if config.exists() else None
        settings = json.loads(original) if original is not None else {}
        projects = settings.setdefault("projects", {})
        for cwd in paths:
            projects.setdefault(str(cwd), {})["hasTrustDialogAccepted"] = True
        if original is not None and json.loads(original) == settings:
            return
        with tempfile.NamedTemporaryFile(mode="w", dir=config.parent, encoding="utf-8", delete=False) as out:
            tmp = Path(out.name)
            json.dump(settings, out, indent=2, ensure_ascii=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        if (config.read_bytes() if config.exists() else None) != original:
            raise RuntimeError("Claude registry changed concurrently. Retry setup.")
        tmp.chmod(stat.S_IMODE(config.stat().st_mode) & 0o700 if original is not None else 0o600)
        os.replace(tmp, config)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        lock.rmdir()


def apply(rows):
    dirs = {h: sorted(Path(r["cwd"]).resolve() for r in rows if r["suite"] == "hook" and r["host"] == h)
            for h in ("codex", "claude")}
    if not all(dirs.values()):
        raise ValueError("No prepared hook cases.")
    for host, paths in dirs.items():
        for cwd in paths:
            registered(cwd, host)
    config_write([edit("projects." + json.dumps(str(p)) + ".trust_level", "trusted") for p in dirs["codex"]])
    edits = []
    for cwd, entry in checks.codex_settings(dirs["codex"]):
        source = cwd / ".codex/hooks.json"
        want = checks.expected(cwd, "codex")
        seen = Counter()
        if not entry or entry.get("errors"):
            raise ValueError(f"Codex could not load {source}")
        for h in entry["hooks"]:
            if h.get("source") != "project" or Path(h["sourcePath"]).resolve() != source:
                continue
            name = h["eventName"][:1].upper() + h["eventName"][1:]
            key, digest = h["key"], h["currentHash"]
            signature = (name, h.get("matcher") or "*", h.get("command"), h.get("timeoutSec"), bool(h.get("async")))
            if (not key.startswith(str(source) + ":") or not re.fullmatch("sha256:[0-9a-f]{64}", digest)
                    or h.get("handlerType") != "command" or signature not in want):
                raise ValueError(f"Unexpected native hook in {source}")
            seen[signature] += 1
            edits.append(edit("hooks.state." + json.dumps(key) + ".trusted_hash", digest))
        if seen != want:
            raise ValueError(f"Codex returned different hooks for {cwd}")
    config_write(edits)
    trust_claude(dirs["claude"])
    print(f"Saved trust for {len(edits)} Codex hooks and {len(dirs['claude'])} Claude project directories.")


if __name__ == "__main__":
    from scheduler import manifest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Save trust for the listed campaign in your account.")
    args = parser.parse_args()
    rows = [r for r in manifest() if r["suite"] == "hook"]
    if args.apply:
        apply(rows)
    else:
        for r in rows:
            cwd = Path(r["cwd"])
            print(r["host"], cwd, registered(cwd, r["host"]), sep="\t")
