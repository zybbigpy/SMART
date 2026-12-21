"""Offline tests of how the runner decides that a bare or skill case has an answer.

No session is started: run_turn is replaced by a script of turn outcomes. Run from the project root:

    python3 experiments/workflow_tests/test_runner_answers.py
"""
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__import__("os").environ.get("SMART_LOCAL_DIR", ROOT / "smart_local"))))
import smart  # noqa: E402

CFG = {"case_timeout_minutes": {"bare": 40, "skill": 40, "hook": 60}, "max_answers": 5, "max_continues": 8,
       "max_retries": 3, "effort": "xhigh"}


def turn(final=None, error=None, timed_out=False, question=False):
    return {"final": final, "question": question, "error": error, "timed_out": timed_out, "stopped": False}


RATE_LIMIT = {"class": "rate_limit", "message": "rate_limit", "retryable": True}


def play(script, state=None, suite="skill", stop_wait=False):
    """Run one case against the scripted outcomes; return (final state, messages sent, final.md text or None)."""
    sent, pending = [], list(script)

    def fake_turn(row, message, state, sdir, deadline, cfg, env, stop):
        state["turns"] += 1
        state.setdefault("session", "session-1")
        sent.append(message)
        return pending.pop(0)

    with tempfile.TemporaryDirectory() as tmp:
        rdir, cwd = Path(tmp) / "round", Path(tmp) / "case"
        cwd.mkdir()
        (cwd / "prompt.txt").write_text("PROMPT", encoding="utf-8")
        (cwd / "problem.md").write_text("PROBLEM", encoding="utf-8")
        row = {"id": "claude-%s-test" % suite, "host": "claude", "model": "m", "suite": suite, "cwd": str(cwd),
               "prompt_sha256": smart.sha256(cwd / "prompt.txt"), "problem_sha256": smart.sha256(cwd / "problem.md")}
        sdir = rdir / "state" / row["id"]
        if state:
            sdir.mkdir(parents=True)
            smart.save(sdir / "state.json", dict(state, id=row["id"]))
        stop = threading.Event()
        if stop_wait:
            stop.wait = lambda seconds: False  # skip the pause before a retry
        original = smart.run_turn
        smart.run_turn = fake_turn
        try:
            end = smart.run_case(row, rdir, CFG, {}, stop, time.time() + 3600)
        finally:
            smart.run_turn = original
        final = (sdir / "final.md").read_text(encoding="utf-8") if (sdir / "final.md").exists() else None
    assert not pending, "unused scripted turns: %r" % pending
    return end, sent, final


def check(name, condition):
    print("%-4s %s" % ("ok" if condition else "FAIL", name))
    return bool(condition)


def main():
    passed = []

    end, sent, final = play([turn(final="E = -0.431 eV")])
    passed.append(check("1 a plain answer completes the case",
                        end["phase"] == "complete" and sent == ["PROMPT"] and final == "E = -0.431 eV"))

    end, sent, final = play([turn(final=""), turn(final="E = -0.431 eV")])
    passed.append(check("2 an empty answer is asked again, then the answer completes",
                        end["phase"] == "complete" and sent == ["PROMPT", smart.NO_ANSWER]
                        and final == "E = -0.431 eV" and end["continues"] == 1))

    end, sent, final = play([turn(final="  \n")] * 9)
    passed.append(check("3 nine empty answers end as incomplete, never complete",
                        end["phase"] == "incomplete" and len(sent) == 9 and end["continues"] == 8))

    # The pattern seen on the cluster: usage limit cuts turn 1, the resumed turn returns nothing at once.
    end, sent, final = play([turn(error=RATE_LIMIT), turn(final=""), turn(final="Altermagnet, E = -1.2")],
                            stop_wait=True)
    passed.append(check("4 usage limit, empty resumed turn, then answer",
                        end["phase"] == "complete" and sent == ["PROMPT", smart.RESUME, smart.NO_ANSWER]
                        and final == "Altermagnet, E = -1.2"))

    # A case taken up again by a later "start" (state says interrupted, session known).
    earlier = {"phase": "interrupted", "turns": 1, "answers": 0, "continues": 0, "retries": 0,
               "session": "session-1", "started": time.time() - 100, "spent": 100}
    end, sent, final = play([turn(final=""), turn(final="done: nu = 1")], state=earlier)
    passed.append(check("5 a resumed case gets the resume message and is not complete on an empty turn",
                        end["phase"] == "complete" and sent == [smart.RESUME, smart.NO_ANSWER]
                        and final == "done: nu = 1"))

    end, sent, final = play([turn(final="E = 3", timed_out=True)])
    passed.append(check("6 a time limit still ends as timeout and keeps the last text",
                        end["phase"] == "timeout" and final == "E = 3"))

    end, sent, final = play([turn(final="Which mesh?", question=True), turn(final="E = 5")])
    passed.append(check("7 a question is answered as before",
                        end["phase"] == "complete" and sent == ["PROMPT", smart.ANSWER] and final == "E = 5"))

    # Hook case: an empty turn after an answer must not blank final.md.
    import hook_evidence
    replies = [{"accepted": False, "exhausted": False, "detail": "no accepted run"},
               {"accepted": True, "exhausted": False, "detail": "workflow accepted"}]
    original = hook_evidence.inspect_case
    hook_evidence.inspect_case = lambda cwd, started: replies.pop(0) if len(replies) > 1 else replies[0]
    try:
        end, sent, final = play([turn(final="P1 EI, P2 NI"), turn(final="")], suite="hook")
    finally:
        hook_evidence.inspect_case = original
    passed.append(check("8 hook case: accepted after an empty turn keeps the earlier answer",
                        end["phase"] == "complete" and final == "P1 EI, P2 NI"))

    print("%d of %d passed" % (sum(passed), len(passed)))
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
