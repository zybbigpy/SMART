"""Run one resumable native agent turn. Read the prompt on stdin; write NDJSON events.

Copied from the PSU smart-test-kit. Local changes: --effort is a parameter (was fixed at
xhigh), the CLI executable is resolved with shutil.which so Windows .cmd shims start, and
Claude Code's "authentication_failed" is classified as an authentication fault.
"""

import argparse
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

ANSWER = "decide by yourself"
CLAUDE_AUTH = ("authentication_error", "authentication_failed", "unauthorized", "not logged in",
               "login required", "invalid api key")
LIMITS = ("rate_limit", "rate limit", "ratelimit", "usage_limit", "usage limit", "quota", "429", "out of credits")


def emit(event, **fields):
    # ASCII escapes: the parent decodes UTF-8, while Windows pipes use the locale code page (cp949 on Korean systems)
    print(json.dumps({"event": event, **fields}, ensure_ascii=True), flush=True)


class DriverError(Exception):
    def __init__(self, message, category=None):
        super().__init__(message)
        value = str(message).lower()
        if not category:
            if any(t in value for t in LIMITS):
                category = "rate_limit"
            elif any(t in value for t in CLAUDE_AUTH):
                category = "authentication"
            elif any(t in value for t in ("permission", "policy", "forbidden", "access denied")):
                category = "policy"
            elif any(t in value for t in ("unsupported", "not supported", "model not found", "unknown model", "invalid model")):
                category = "configuration"
            elif any(t in value for t in ("timed out", "timeout", "overloaded", "connection", "disconnected", "502", "503", "504")):
                category = "transport"
            else:
                category = "runtime"
        self.category = category


def claude_model_matches(requested, resolved):
    # Claude may add a snapshot date and a context size to a resolved alias.
    def base(value):
        return re.sub(r"(?:-\d{8})?(?:\[1m\])?$", "", value or "")
    return requested == resolved or (base(requested) == requested and base(resolved) == requested)


def final_question(text):
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not lines:
        return False
    ending = " ".join(lines[-3:])[-900:]
    if re.search(r"[?\uFF1F][\s*_\x22\x27)\]]*$", lines[-1]):
        return True
    return bool(re.search(
        r"(?i)(?:\b(?:please|can you|could you|would you|let me know|i need you to)\s+"
        r"(?:confirm|choose|clarify|specify|provide|decide|tell|which|whether|if)\b|"
        r"\b(?:waiting for|awaiting|need) your (?:answer|confirmation|decision|approval)\b)",
        ending))


class Channel:
    def __init__(self, args, cwd):
        # On Roar, a killed wrapper must not leave an unclaimed, billable CLI running.
        parent = os.getpid()
        def die_with_parent():
            if ctypes.CDLL(None).prctl(1, int(signal.SIGTERM), 0, 0, 0) != 0:
                os._exit(126)
            if os.getppid() != parent:
                os._exit(126)
        self.p = subprocess.Popen(args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=sys.stderr, encoding="utf-8", errors="replace", bufsize=1,
                                  preexec_fn=die_with_parent if sys.platform.startswith("linux") else None)
        self.last_progress = 0
        self.progress_values = {}

    def activity(self, kind, force=False):
        now = time.monotonic()
        if force or now - self.last_progress >= 2:
            emit("activity", kind=kind)
            self.last_progress = now

    def changed(self, kind, item, value):
        key = (kind, item)
        if value and self.progress_values.get(key) != value:
            self.progress_values[key] = value
            self.activity(kind)

    def send(self, msg):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def messages(self):
        for ln in self.p.stdout:
            if ln.strip():
                yield json.loads(ln)
        rc = self.p.wait()
        raise DriverError("CLI closed output before the turn finished (exit %s)" % rc, "transport")

    def close(self):
        try:
            self.p.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.p.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            try:
                self.p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        finally:
            self.p.stdout.close()


def form_response(params):
    # Do not fabricate choices or authentication/consent for a constrained external form.
    schema = params.get("requestedSchema") or params.get("requested_schema") or {}
    if params.get("mode", "form") not in {"form", "openai/form", "openaiForm"}:
        return {"action": "decline"}
    props = schema.get("properties", {})
    if not props or not set(schema.get("required", [])) <= props.keys():
        return {"action": "decline"}
    if any(v.get("type") != "string" or set(v) - {"type", "title", "description", "default"}
           or re.search(r"password|credential|token|secret", k, re.I) for k, v in props.items()):
        return {"action": "decline"}
    return {"action": "accept", "content": {k: ANSWER for k in props}}


def codex_request(msg):
    method = msg["method"]
    args = msg.get("params", {})
    if method == "item/tool/requestUserInput":
        questions = args["questions"]
        if any(q.get("isSecret") for q in questions):
            raise DriverError("Secret input cannot be delegated", "authentication")
        result = {"answers": {q["id"]: {"answers": [ANSWER]} for q in questions}}
        emit("question", kind=method, answer=ANSWER)
    elif method == "mcpServer/elicitation/request":
        result = form_response(args)
        emit("question" if result["action"] == "accept" else "policy", kind=method,
             answer=ANSWER if result["action"] == "accept" else "decline")
    elif method in ("item/commandExecution/requestApproval", "item/fileChange/requestApproval"):
        result = {"decision": "decline"}
        emit("policy", kind=method, answer="decline")
    elif method in ("execCommandApproval", "applyPatchApproval"):
        result = {"decision": "denied"}
        emit("policy", kind=method, answer="denied")
    elif method == "item/permissions/requestApproval":
        result = {"permissions": {}, "scope": "turn"}
        emit("policy", kind=method, answer="no additional permissions")
    elif method == "currentTime/read":
        result = {"currentTimeAt": int(time.time())}
    elif method == "item/tool/call":
        result = {"success": False, "contentItems": [{"type": "inputText", "text": "No client-provided tools are configured."}]}
    else:
        raise DriverError("Unsupported native client request: " + method,
                          "authentication" if method.startswith(("account/", "attestation/")) else "protocol")
    return {"id": msg["id"], "result": result}


def run_codex(args, prompt):
    ch = Channel([shutil.which("codex") or "codex", "app-server", "--listen", "stdio://"], args.cwd)
    try:
        hello = {"clientInfo": {"name": "smart_benchmark", "title": "SMART Benchmark", "version": "1"},
                 "capabilities": {"experimentalApi": True}}
        ch.send({"id": 1, "method": "initialize", "params": hello})
        session = None
        turn = None
        final = ""
        for msg in ch.messages():
            method = msg.get("method")
            if "id" in msg and method:
                ch.send(codex_request(msg))
                continue
            if "id" in msg:
                if "error" in msg:
                    raise DriverError(str(msg["error"]))
                req = msg["id"]
                payload = msg["result"]
                if req == 1:
                    ch.send({"method": "initialized"})
                    params = {"cwd": args.cwd, "model": args.model, "sandbox": "danger-full-access", "approvalPolicy": "never",
                              "config": {"model_reasoning_effort": args.effort}}
                    if args.resume:
                        params["threadId"] = args.resume
                    else:
                        params["allowProviderModelFallback"] = False
                    ch.send({"id": 2, "method": "thread/resume" if args.resume else "thread/start", "params": params})
                elif req == 2:
                    session = payload["thread"]["id"]
                    if args.resume and session != args.resume:
                        raise DriverError("Codex returned a different thread on resume", "protocol")
                    if (payload["model"] != args.model or payload.get("sandbox", {}).get("type") != "dangerFullAccess"
                            or payload.get("approvalPolicy") != "never" or payload.get("reasoningEffort") not in (None, args.effort)
                            or Path(payload["cwd"]).resolve() != Path(args.cwd).resolve()):
                        raise DriverError("Codex runtime configuration differs from requested model, cwd, permissions, or effort", "configuration")
                    emit("session", id=session)
                    ch.send({"id": 3, "method": "turn/start", "params": {"threadId": session, "model": args.model,
                             "effort": args.effort, "input": [{"type": "text", "text": prompt}]}})
                elif req == 3:
                    turn = payload["turn"]["id"]
                continue
            p = msg.get("params", {})
            if not session or p.get("threadId") != session:
                continue
            if method == "turn/started":
                turn = p["turn"]["id"]
                continue
            if p.get("turnId") and turn and p["turnId"] != turn:
                continue
            if method == "model/rerouted" and p.get("toModel") != args.model:
                raise DriverError("Codex rerouted the benchmark turn to " + str(p.get("toModel")), "configuration")
            if method == "turn/completed":
                result = p["turn"]
                if turn and result["id"] != turn:
                    continue
                if result["status"] != "completed":
                    raise DriverError(str(result.get("error") or result["status"]))
                emit("final", text=final, question=final_question(final))
                return
            if method in ("item/started", "item/completed"):
                item = p["item"]
                if item.get("type") != "userMessage":
                    ch.activity(method + "/" + str(item.get("type")), force=True)
                if method == "item/completed" and item.get("type") == "agentMessage" and item.get("phase") != "commentary":
                    final = item.get("text", "")
            elif method in ("item/agentMessage/delta", "item/reasoning/summaryTextDelta", "item/reasoning/textDelta",
                            "item/plan/delta", "item/commandExecution/outputDelta", "item/fileChange/outputDelta"):
                if p.get("delta", "").strip():
                    ch.activity(method)
            elif method == "item/commandExecution/terminalInteraction" and p.get("stdin"):
                ch.activity(method)
            elif method == "item/fileChange/patchUpdated" and p.get("changes"):
                ch.changed(method, p["itemId"], hash(json.dumps(p["changes"], sort_keys=True)))
            elif method == "item/mcpToolCall/progress":
                ch.changed(method, p["itemId"], p.get("message", "").strip())
            elif method == "error" and not p.get("willRetry", False):
                raise DriverError(str(p.get("error")))
    finally:
        ch.close()


def claude_control(msg):
    req = msg["request"]
    mode = req["subtype"]
    rid = msg["request_id"]
    if mode == "can_use_tool":
        name = req.get("tool_name", "")
        data = req.get("input") or {}
        if name == "AskUserQuestion":
            answers = {q["question"]: ANSWER for q in data["questions"]}
            result = {"behavior": "allow", "updatedInput": {**data, "answers": answers}}
            emit("question", kind=name, answer=ANSWER)
        else:
            result = {"behavior": "deny", "message": ANSWER}
            emit("policy", kind=name, answer=ANSWER)
    elif mode == "elicitation":
        result = form_response(req)
        emit("question" if result["action"] == "accept" else "policy", kind=mode,
             answer=ANSWER if result["action"] == "accept" else "decline")
    else:
        return {"type": "control_response", "response": {"subtype": "error", "request_id": rid,
                "error": "Unsupported control request: " + mode}}
    return {"type": "control_response", "response": {"subtype": "success", "request_id": rid, "response": result}}


def run_claude(args, prompt):
    sid = args.resume or str(uuid.uuid4())
    cmd = [shutil.which("claude") or "claude", "--print", "--verbose", "--input-format", "stream-json", "--output-format", "stream-json",
           "--include-partial-messages", "--permission-mode", "auto", "--permission-prompt-tool", "stdio",
           "--setting-sources", "user,project,local",
           "--model", args.model, "--effort", args.effort, "--resume" if args.resume else "--session-id", sid]
    ch = Channel(cmd, args.cwd)
    try:
        ch.send({"type": "control_request", "request_id": "smart-init", "request": {"subtype": "initialize"}})
        started = False
        # Background commands and agents that are still running. Claude Code ends its turn while they
        # run and starts a new turn by itself when one finishes, as long as its input stays open.
        background = set()
        for msg in ch.messages():
            kind = msg.get("type")
            if kind == "system" and msg.get("subtype") == "background_tasks_changed":
                background = {task.get("task_id") for task in msg.get("tasks") or []}
                ch.changed("background_tasks", "all", ",".join(sorted(map(str, background))) or "none")
            elif kind == "control_response" and msg.get("response", {}).get("request_id") == "smart-init":
                response = msg["response"]
                if response.get("subtype") != "success":
                    raise DriverError(str(response.get("error", "Claude initialization failed")))
                emit("session", id=sid)
                ch.send({"type": "user", "message": {"role": "user", "content": prompt}, "session_id": sid, "parent_tool_use_id": None})
            elif kind == "control_request":
                ch.send(claude_control(msg))
            elif kind == "system" and msg.get("subtype") == "init":
                if msg.get("session_id") != sid:
                    raise DriverError("Claude returned a different session", "protocol")
                if msg.get("permissionMode") != "auto" or not claude_model_matches(args.model, msg.get("model")):
                    raise DriverError("Claude runtime model or permission mode differs from the requested settings", "configuration")
                started = True
            elif kind == "assistant":
                if msg.get("error"):
                    raise DriverError(str(msg["error"]))
                message = msg.get("message", {})
                reported = message.get("model")
                if (not msg.get("parent_tool_use_id") and reported and reported != "<synthetic>"
                        and not claude_model_matches(args.model, reported)):
                    raise DriverError("Claude used a different model for the benchmark turn: " + reported,
                                      "configuration")
                if message.get("content"):
                    ch.activity("assistant", force=True)
            elif kind == "user" and any(isinstance(x, dict) and x.get("type") == "tool_result" for x in msg.get("message", {}).get("content", [])):
                ch.activity("tool_result", force=True)
            elif kind == "tool_use_summary" and msg.get("summary"):
                ch.activity(kind)
            elif kind == "system" and msg.get("task_id"):
                # Background tools emit elapsed-time heartbeats even while asleep.
                # Only work counters and lifecycle changes advance the inactivity clock.
                subtype = msg.get("subtype")
                if subtype == "task_progress":
                    usage = msg.get("usage") or {}
                    work = (usage.get("total_tokens", 0), usage.get("tool_uses", 0))
                    if any(work):
                        ch.changed(subtype, msg["task_id"], work)
                elif subtype in ("task_started", "task_notification", "task_updated"):
                    status = (msg.get("patch") or {}).get("status") or msg.get("status")
                    ch.changed("task_status", msg["task_id"], status or ("started" if subtype == "task_started" else None))
                    if subtype == "task_started" and msg.get("is_backgrounded"):
                        background.add(msg["task_id"])
                    elif status in ("completed", "failed", "killed", "stopped", "cancelled"):
                        background.discard(msg["task_id"])
            elif kind == "stream_event":
                event = msg.get("event", {})
                if event.get("type") in ("content_block_start", "content_block_delta"):
                    ch.activity(event["type"])
            elif kind == "result":
                if msg.get("is_error") or msg.get("subtype") != "success":
                    raise DriverError(str(msg.get("errors") or msg.get("result") or msg.get("subtype")))
                if not started:
                    raise DriverError("Claude finished without confirming its session ID", "protocol")
                answer = msg.get("result") or ""
                if background or msg.get("queued_turn_count"):
                    # Not the answer yet: the session waits for background work, or a further turn is
                    # queued. Keep it as the answer so far (the runner keeps the last one) and stay.
                    emit("final", text=answer, question=False, background=len(background))
                    continue
                emit("final", text=answer, question=final_question(answer))
                return
    finally:
        ch.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, choices=("claude", "codex"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--effort", default="xhigh", choices=("low", "medium", "high", "xhigh"))
    args = parser.parse_args()
    try:
        args.cwd = str(Path(args.cwd).resolve(strict=True))
        if args.resume:
            uuid.UUID(args.resume)
        # Read bytes so universal newline translation cannot alter a benchmark prompt.
        prompt = sys.stdin.buffer.read().decode("utf-8")
        if not prompt.strip():
            raise DriverError("Empty prompt", "configuration")
        (run_codex if args.host == "codex" else run_claude)(args, prompt)
    except Exception as exc:
        fault = exc if isinstance(exc, DriverError) else DriverError(str(exc), "transport" if isinstance(exc, (OSError, BrokenPipeError)) else "protocol")
        emit("error", **{"class": fault.category, "message": str(fault), "retryable": fault.category in ("rate_limit", "transport")})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

