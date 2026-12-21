"""Exercise the v3 gate with a scripted adapter. Usage: python test_gate.py /path/to/SMART"""
import json, shutil, sys, tempfile, time
from pathlib import Path

SRC = Path(sys.argv[1]).resolve()
TMP = Path(tempfile.mkdtemp(prefix="wfgate_"))
COL = TMP / "collection"
shutil.copytree(SRC / "workflow", COL / "workflow", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(SRC / "hartree-fock-kp", COL / "hartree-fock-kp", ignore=shutil.ignore_patterns("__pycache__"))
sys.path.insert(0, str(COL))
sys.dont_write_bytecode = True
from workflow import runtime, hooks, project

ADAPTER = '''
import json, time
from pathlib import Path
def _scenario(task):
    return json.loads((task.root / "scenario.json").read_text())
def smoke(task):
    return {"checks": {"density_convention": {"passed": True, "observed": 1e-14, "limit": 1e-12, "expected": "x"},
                       "noninteracting_limit": {"passed": True, "observed": True, "expected": "matches"}}}
def compute(task, run_dir):
    sc = _scenario(task)
    if task.smoke and sc.get("dry_sleep"):
        time.sleep(sc["dry_sleep"])
    if sc.get("crash") and (task.smoke or not sc.get("crash_production_only") is False):
        raise KeyError("missing_field")
    for seed in task.data["seeds"]:
        row = dict(sc["rows"][seed])
        (run_dir / seed).mkdir(parents=True, exist_ok=True)
        (run_dir / seed / "rho.txt").write_text(seed + str(task.smoke))
        base = {"seed": seed, "energy_residual_definition": task.data["energy_residual"]["definition"],
                "density_residual_definition": task.data["density_residual"]["definition"],
                "artifacts": [seed + "/rho.txt"], "iterations": (row.pop("iterations", 40), 3)[bool(task.smoke)],
                "checks": {"particle_number": {"passed": True, "observed": 1e-13, "limit": 1e-10, "expected": "|N-2|"},
                           "energy_consistency": {"passed": True, "observed": True, "expected": "two formulas agree"}}}
        checks = row.pop("checks", {})
        base.update(row)
        base["checks"].update(checks)
        for key in sc.get("drop", []):
            base.pop(key, None)
        yield base
'''

def make(name, seeds=("A", "B", "C"), budget=(50, True)):
    root = COL / name
    project.scaffold(root, COL, "hartree-fock-kp")
    data = runtime.read(root / "hf_task.json")
    data.update(inputs=["scenario.json"], specification=["problem.md"], postprocess="post", seeds=list(seeds))
    data["energy_residual"].update(units="eV", normalization="per_cell")
    data["density_residual"]["definition"] = "unmixed_density_frobenius_per_k"
    (root / "problem.md").write_text("p"); (root / "post").mkdir(exist_ok=True); (root / "post" / "run.py").write_text("#")
    (root / "case_adapter.py").write_text(ADAPTER)
    return root, data

def run(root, data, scenario, expect_smoke="passed"):
    runtime.write(root / "hf_task.json", data)
    (root / "scenario.json").write_text(json.dumps(scenario))
    task = runtime.Task(root / "hf_task.json")
    s = runtime.smoke(task)
    assert s["status"] == expect_smoke, s["issues"]
    if expect_smoke != "passed":
        return s, task
    time.sleep(1.1)  # run ids have one-second resolution
    return runtime.compute(runtime.Task(root / "hf_task.json")), task

OK = {"energy_residual": 1e-10, "density_residual": 1e-9}
BAD = {"energy_residual": 1e-5, "density_residual": 1e-3}
def rows(**kw): return {"rows": kw}

# 1. Placeholder budget is rejected.
root, data = make("t1")
try:
    runtime.write(root / "hf_task.json", data); runtime.Task(root / "hf_task.json"); raise SystemExit("placeholder accepted")
except ValueError as e:
    assert "iteration budget" in str(e)
data["iterations"] = {"maximum": 50, "fixed_by_problem": True}
try:
    runtime.write(root / "hf_task.json", data); runtime.Task(root / "hf_task.json"); raise SystemExit("refinement placeholder accepted")
except ValueError as e:
    assert "refinement levels" in str(e)
data["refinement"] = []

# 2. Unconverged higher-energy start: accepted, ground state resolved.
r, task = run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "accepted", r["issues"]
c = r["claims"]; assert c["groups"][""]["lowest"] == "A" and c["ground_state_resolved"] is True and c["converged"] == ["A", "B"], c
assert [u["seed"] for u in c["unconverged"]] == ["C"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "1. A -1" in msg and "Not converged" in msg and "is the ground state among its declared starts" in msg, msg
print("ACCEPT MSG:", msg[:900], "\n")
assert runtime.status(runtime.Task(root / "hf_task.json"))["status"] == "accepted"

# 3. Postprocess glue outside the fingerprint.
(root / "case_postprocess.py").write_text("def postprocess(task, run_dir):\n    return {'ok': run_dir.name}\n")
out = runtime.postprocess(runtime.Task(root / "hf_task.json")); assert out["status"] == "postprocessed" and out["claims"]["groups"][""]["lowest"] == "A"
(root / "case_postprocess.py").write_text("def postprocess(task, run_dir):\n    return {'ok2': 1}\n")
assert runtime.status(runtime.Task(root / "hf_task.json"))["status"] == "accepted"

# 4. Unconverged start below the lowest converged one: accepted, ground state unresolved.
r, task = run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -1.2}))
assert r["status"] == "accepted" and r["claims"]["unresolved_competitors"] == ["C"] and r["claims"]["ground_state_resolved"] is False
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "GROUND STATE UNRESOLVED: C" in msg and "Up to 2 resolving rerun(s) remain" in msg, msg
# 4b. Unconverged start just above, inside its own margin (10 x 1e-5).
r, task = run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -1.0 + 5e-5}))
assert r["claims"]["unresolved_competitors"] == ["C"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Up to 1 resolving rerun(s) remain" in msg, msg
r, task = run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -1.0 + 5e-5}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "2 resolving reruns have already been made without resolving everything. Stop rerunning" in msg, msg
r, task = run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -1.0 + 5e-8}, C={**BAD, "energy": -1.0 + 5e-4}))
assert r["claims"]["unresolved_competitors"] == [] and r["claims"]["groups"][""]["tied_with_lowest"] == ["B"]

# 4c. Groups: starts on different meshes are not competitors.
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "group": "coarse"}, B={**OK, "energy": -2.0, "group": "fine"}, C={**BAD, "energy": -1.5, "group": "coarse"}))
g = r["claims"]["groups"]
assert g["coarse"]["lowest"] == "A" and g["coarse"]["unresolved_competitors"] == ["C"] and g["fine"]["lowest"] == "B" and g["fine"]["ground_state_resolved"] is True
assert r["claims"]["ground_state_resolved"] is False
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Group coarse: GROUND STATE UNRESOLVED: C" in msg and "Group fine: no unconverged start" in msg, msg
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "group": "coarse"}, B={**OK, "energy": -2.0, "group": "fine"}, C={**BAD, "energy": -1.5, "group": "other"}))
assert r["claims"]["groups"]["other"]["unresolved_competitors"] == ["C"] and r["status"] == "accepted"

# 4d. Refinement: the finer level is the reference and must have a converged start.
data3 = json.loads(json.dumps(data)); data3["refinement"] = [["coarse", "fine"]]
s_, _ = run(root, data3, rows(A={**OK, "energy": -1.0, "group": "coarse"}, B={**OK, "energy": -1.01, "group": "other"}, C={**BAD, "energy": -0.5, "group": "coarse"}), expect_smoke="failed")
assert any("Declared refinement group has no record: fine" in i for i in s_["issues"]), s_["issues"]
r, task = run(root, data3, rows(A={**OK, "energy": -1.0, "group": "coarse"}, B={**OK, "energy": -1.01, "group": "fine"}, C={**BAD, "energy": -0.5, "group": "coarse"}))
e = r["claims"]["refinement"][0]
assert r["status"] == "accepted" and e["established"] and abs(e["change"] + 0.01) < 1e-12 and r["claims"]["refinement_established"] is True
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Refinement coarse -> fine: both levels converged; the lowest energy changes by -0.01" in msg and "fine is the reference" in msg, msg
r, task = run(root, data3, rows(A={**OK, "energy": -1.0, "group": "coarse"}, B={**BAD, "energy": -1.01, "group": "fine"}, C={**OK, "energy": -0.5, "group": "coarse"}))
assert r["status"] == "accepted" and r["claims"]["refinement_established"] is False
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "REFINEMENT UNRESOLVED: coarse -> fine" in msg, msg

# 5. Failed check: blocks on a converged start, not on an unconverged one.
fail = {"checks": {"particle_number": {"passed": False, "observed": 1e-3, "limit": 1e-10, "expected": "|N-2|"}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **fail}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "repair_required" and "Failed check: particle_number" in r["records"][0]["issues"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "require diagnosis" in msg and "Failed check: particle_number" in msg
r, task = run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5, **fail}))
assert r["status"] == "accepted" and "Failed check: particle_number" in r["records"][2]["notes"]

# 6. Iteration budget.
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "iterations": 62}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "repair_required" and "Iteration budget exceeded" in r["records"][0]["issues"][0]

# 7. Nothing converged.
r, task = run(root, data, rows(A={**BAD, "energy": -1.0}, B={**BAD, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "repair_required" and r["issues"] == [runtime.NOTHING_CONVERGED], r["issues"]

# 8. Ratchets: numeric limit, reworded expectation, problem-fixed budget.
relax = {"checks": {"particle_number": {"passed": True, "observed": 1e-13, "limit": 1e-6, "expected": "|N-2|"}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **relax}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "repair_required" and any("Relaxed check: particle_number" in i for i in r["records"][0]["issues"])
reword = {"checks": {"energy_consistency": {"passed": True, "observed": True, "expected": "two formulas agree within 1e-2"}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **reword}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "accepted" and r["claims"]["revised_targets"][0]["reason"] == "reworded without a stated reason", r["claims"]["revised_targets"]
# One documented revision is allowed and reported; a second is not.
why = "basis truncation anisotropy at the declared cutoff bounds this quantity"
rev = {"checks": {"particle_number": {"passed": True, "observed": 1e-13, "limit": 1e-6, "expected": "|N-2|", "revision_reason": why}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **rev}, B={**OK, "energy": -0.9, **rev}, C={**BAD, "energy": -0.5, **rev}))
assert r["status"] == "accepted" and r["claims"]["revised_targets"] == [{"check": "particle_number", "from": 1e-10, "to": 1e-6, "reason": why}], r["claims"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Accuracy targets revised" in msg and "particle_number from 1e-10 to 1e-06" in msg, msg
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **rev}, B={**OK, "energy": -0.9, **rev}, C={**BAD, "energy": -0.5, **rev}))
assert r["status"] == "accepted", r["records"][0]["issues"]
rev2 = {"checks": {"particle_number": {"passed": True, "observed": 1e-13, "limit": 1e-3, "expected": "|N-2|", "revision_reason": why}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **rev2}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "repair_required" and any("already revised once" in i for i in r["records"][0]["issues"]), r["records"][0]["issues"]
word = {"checks": {"energy_consistency": {"passed": True, "observed": True, "expected": "two formulas agree within 1e-6", "revision_reason": why}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **word}, B={**OK, "energy": -0.9, **word}, C={**BAD, "energy": -0.5, **word}))
assert r["status"] == "accepted" and r["claims"]["revised_targets"][0]["check"] == "energy_consistency" and r["claims"]["revised_targets"][0]["reason"] == why
tight = {"checks": {"particle_number": {"passed": True, "observed": 1e-13, "limit": 1e-12, "expected": "|N-2|"}}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, **tight}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "accepted"
data2 = json.loads(json.dumps(data)); data2["iterations"] = {"maximum": 500, "fixed_by_problem": False}
r, task = run(root, data2, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**BAD, "energy": -0.5}))
assert r["status"] == "repair_required" and any("iteration budget fixed by the problem" in i for i in r["issues"]), r["issues"]

# 9. Dry run catches structural defects before production.
root, data = make("t2"); data["iterations"] = {"maximum": 200, "fixed_by_problem": False}; data["refinement"] = []
s, _ = run(root, data, {"rows": {k: {**OK, "energy": -1.0} for k in "ABC"}, "drop": ["energy"]}, expect_smoke="failed")
assert any("Missing energy" in i for i in s["issues"]), s["issues"]
s, _ = run(root, data, {"rows": {k: {**OK, "energy": -1.0} for k in "ABC"}, "crash": True}, expect_smoke="failed")
assert any("compute() failed: KeyError" in i for i in s["issues"]) and "traceback" in s, s["issues"]
assert not (root / "runs").exists()
runtime.DRY_RUN_SECONDS = 1
s, _ = run(root, data, {"rows": {k: {**OK, "energy": -1.0} for k in "ABC"}, "dry_sleep": 3}, expect_smoke="failed")
assert any("ran longer than" in i for i in s["issues"]), s["issues"]
runtime.DRY_RUN_SECONDS = 300
# A dry run of a few iterations is not converged and may fail physics checks; neither blocks smoke.
r, task = run(root, data, {"rows": {k: {**OK, "energy": -1.0, "iterations": 150} for k in "ABC"}})
assert r["status"] == "accepted" and r["claims"]["groups"][""]["tied_with_lowest"] == ["B", "C"]
# A budget the problem does not fix may be raised later.
data["iterations"]["maximum"] = 400
r, task = run(root, data, {"rows": {k: {**OK, "energy": -1.0, "iterations": 300} for k in "ABC"}})
assert r["status"] == "accepted", r["issues"]

# 10. Batch records.
root, data = make("t3", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 200, "fixed_by_problem": False}; data["refinement"] = []
r, task = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": 12}))
assert r["status"] == "accepted" and r["claims"]["groups"] == {} and r["claims"]["unresolved_points"] == {"ordered": 12}
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "batch records" in msg and "ordered 12" in msg and "Group" not in msg
assert "SCAN INCOMPLETE" not in msg and "NEXT STEP" not in msg and "Write the figures where" in msg, msg
s, _ = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": 2000}), expect_smoke="failed")
assert any("unresolved_points" in i for i in s["issues"])
run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600}))

# 12. A scan that leaves many points unresolved is an open question with bounded resolving reruns.
root, data = make("t4", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 160, "fixed_by_problem": False}; data["refinement"] = []
r, task = run(root, data, rows(symmetric={**OK, "points": 1600, "unresolved_points": 8}, ordered={**OK, "points": 1600, "unresolved_points": 755}))
assert r["status"] == "accepted" and r["claims"]["batch_points"] == {"symmetric": 1600, "ordered": 1600}
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "does NOT yet answer" in msg and "SCAN INCOMPLETE: batch ordered leaves 755 of 1600" in msg and "batch symmetric leaves" not in msg, msg
assert "NEXT STEP: do not postprocess" in msg and "Up to 2 resolving rerun(s) remain" in msg and "raise the iteration budget in hf_task.json (the present 160" in msg, msg
print("SCAN MSG:", msg, "\n")
data["iterations"]["maximum"] = 400
r, task = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": 20}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "does NOT yet answer" not in msg and "NEXT STEP" not in msg and "ordered 20" in msg, msg

# 13. A failed check on a converged start: the repair message names it and the two cases; later loss of convergence is flagged.
root, data = make("t5"); data["iterations"] = {"maximum": 50, "fixed_by_problem": True}; data["refinement"] = []
C6 = {"c6": {"passed": False, "observed": 1.3, "limit": 1e-6, "expected": "spread"}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "checks": C6}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
assert r["status"] == "repair_required", r["status"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Failed checks on converged starts: c6: A observed 1.3 against limit 1e-06" in msg and "Second:" in msg and "do not symmetrize" in msg, msg
print("REPAIR MSG:", msg[:1900], "\n")
r, task = run(root, data, rows(A={**BAD, "energy": -0.7, "checks": C6}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
assert r["status"] == "accepted", r["issues"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "CONVERGENCE LOST: A met both tolerances in" in msg, msg
r, task = run(root, data, rows(A={**BAD, "energy": -1.5}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "within the 50 iterations fixed by the problem" in msg and "CONVERGENCE LOST: A" in msg and "each start may use its own damping" in msg, msg
# After the two resolving reruns, lost convergence still allows one restoring rerun, then no more.
r, task = run(root, data, rows(A={**BAD, "energy": -1.5}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Up to 1 resolving rerun(s) remain" in msg, msg
r, task = run(root, data, rows(A={**BAD, "energy": -1.5}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "one restoring rerun is allowed" in msg and "give A the settings" in msg and "Stop rerunning" not in msg, msg
r, task = run(root, data, rows(A={**BAD, "energy": -1.5}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Stop rerunning" in msg and "restoring rerun is allowed" not in msg, msg

# 14. Reference level of a refinement: a chain has one; two branches from a common coarse level have none.
root, data = make("t6"); data["iterations"] = {"maximum": 50, "fixed_by_problem": True}
data["refinement"] = [["ref", "cut"], ["cut", "fine"]]
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "group": "ref"}, B={**OK, "energy": -1.1, "group": "cut"}, C={**OK, "energy": -1.11, "group": "fine"}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "fine is the reference level" in msg and "NEXT STEP" not in msg, msg
root, data = make("t7"); data["iterations"] = {"maximum": 50, "fixed_by_problem": True}
data["refinement"] = [["ref", "cut"], ["ref", "mesh"]]
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "group": "ref"}, B={**OK, "energy": -1.1, "group": "cut"}, C={**OK, "energy": -1.05, "group": "mesh"}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Levels cut, mesh are each the finest along a different parameter" in msg and "Never quote the common coarser level" in msg, msg

# 15. Resolving reruns continue while each halves what is open (four at most); a scan that got worse earns a restoring rerun.
def scan(root, data, left):
    run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": left}))
    return hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
root, data = make("t8", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 160, "fixed_by_problem": False}; data["refinement"] = []
msg = scan(root, data, 800); assert "Up to 2 resolving rerun(s) remain" in msg and "the same state within the numerical resolution" in msg, msg
msg = scan(root, data, 300); assert "Up to 1 resolving rerun(s) remain" in msg, msg
msg = scan(root, data, 100); assert "One further resolving rerun is allowed, because the last one at least halved what was open (from 300 to 100)" in msg, msg
print("PROGRESS MSG:", msg[-700:], "\n")
msg = scan(root, data, 45); assert "One further resolving rerun is allowed" in msg and "(from 100 to 45)" in msg, msg
msg = scan(root, data, 40); assert "4 resolving reruns have already been made" in msg and "Stop rerunning" in msg and "NEXT STEP" not in msg, msg
root, data = make("t9", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 160, "fixed_by_problem": False}; data["refinement"] = []
scan(root, data, 936); scan(root, data, 150)
msg = scan(root, data, 271)
assert "SCAN WORSE: batch ordered leaves 271 points unresolved, attempt " in msg and " left 150" in msg, msg
assert "one restoring rerun is allowed" in msg and "give ordered the settings" in msg and "Stop rerunning" not in msg, msg
print("WORSE MSG:", msg[-900:], "\n")
msg = scan(root, data, 260); assert "Stop rerunning" in msg and "SCAN WORSE" in msg, msg
msg = scan(root, data, 20); assert "does NOT yet answer" not in msg and "SCAN WORSE" not in msg and "NEXT STEP" not in msg, msg

# 16. A failed or revised check whose value collapses under refinement marks the coarser level as under-resolved.
root, data = make("t10"); data["iterations"] = {"maximum": 50, "fixed_by_problem": True}; data["refinement"] = [["ref", "cut"], ["ref", "mesh"]]
def spread(value, limit=1e-7, **extra):
    return {"c6": {"passed": value <= limit, "observed": value, "limit": limit, "expected": "spread", **extra}}
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "group": "ref", "checks": spread(0.0641)}, B={**OK, "energy": -1.1, "group": "cut", "checks": spread(5.9e-5)},
                               C={**OK, "energy": -1.05, "group": "mesh", "checks": spread(0.0654)}))
assert r["status"] == "repair_required", r["status"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "LEVEL UNDER-RESOLVED: c6 is 0.0641 at level ref and 5.9e-05 at its refinement cut." in msg and "at its refinement mesh" not in msg, msg
why = "property of the converged finite-cutoff solution"
r, task = run(root, data, rows(A={**OK, "energy": -1.0, "group": "ref", "checks": spread(0.0641, 0.07, revision_reason=why)},
                               B={**OK, "energy": -1.1, "group": "cut", "checks": spread(5.9e-5, 0.07, revision_reason=why)},
                               C={**OK, "energy": -1.05, "group": "mesh", "checks": spread(0.0654, 0.07, revision_reason=why)}))
assert r["status"] == "accepted", r["issues"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "Accuracy targets revised" in msg and "LEVEL UNDER-RESOLVED: c6 is 0.0641 at level ref and 5.9e-05 at its refinement cut." in msg, msg
assert "the coarser level cannot be the reference" in msg, msg
print("LEVEL MSG:", msg[msg.find("LEVEL UNDER"):][:800], "\n")

# 17. A start whose energy has settled at the lowest converged energy does not leave the ground state open.
root, data = make("t11"); data["iterations"] = {"maximum": 50, "fixed_by_problem": True}; data["refinement"] = []
STUCK = {"energy_residual": 5e-14, "density_residual": 1.1e-5}
r, task = run(root, data, rows(A={**OK, "energy": -0.431000877146}, B={**STUCK, "energy": -0.431000877150}, C={**OK, "energy": -0.4309}))
g = r["claims"]["groups"][""]
assert r["status"] == "accepted" and g["settled_at_lowest"] == ["B"] and g["unresolved_competitors"] == [] and r["claims"]["ground_state_resolved"], g
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "B did not meet the density tolerance, but the energy there has stopped changing" in msg and "GROUND STATE UNRESOLVED" not in msg and "NEXT STEP" not in msg, msg
print("SETTLED MSG:", msg[:900], "\n")
# Still open: settled but clearly lower, or level with the lowest while the energy is still moving.
r, task = run(root, data, rows(A={**OK, "energy": -0.431000877146}, B={**STUCK, "energy": -0.4312}, C={**OK, "energy": -0.4309}))
assert r["claims"]["unresolved_competitors"] == ["B"] and r["claims"]["groups"][""]["settled_at_lowest"] == [], r["claims"]
r, task = run(root, data, rows(A={**OK, "energy": -0.431000877146}, B={"energy_residual": 5e-9, "density_residual": 1.1e-5, "energy": -0.431000877150}, C={**OK, "energy": -0.4309}))
assert r["claims"]["unresolved_competitors"] == ["B"], r["claims"]

# 18. Scan points decided with a settled start are counted apart from unresolved points and do not leave the scan open.
root, data = make("t12", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 160, "fixed_by_problem": False}; data["refinement"] = []
r, task = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": 14, "settled_points": 560}))
assert r["status"] == "accepted" and r["claims"]["settled_points"] == {"ordered": 560} and r["claims"]["unresolved_points"] == {"ordered": 14}, r["claims"]
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "has settled" in msg and "settled at the lowest converged energy without meeting the density tolerance: ordered 560" in msg, msg
assert "SCAN INCOMPLETE" not in msg and "NEXT STEP" not in msg and "does NOT yet answer" not in msg, msg
assert "solve it with the same starts and settings as the scan" in msg, msg
print("BATCH MSG:", msg[:1700], "\n")
# The two counts together cannot exceed the number of points, and a single-point record has neither.
s, _ = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": 900, "settled_points": 800}), expect_smoke="failed")
assert any("settled_points" in i for i in s["issues"]), s["issues"]
run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600}))
# A scan that is still incomplete is told to recount by the settled rule and to keep the branch when the mixer changes.
r, task = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "unresolved_points": 300, "settled_points": 500}))
msg = hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
assert "SCAN INCOMPLETE: batch ordered leaves 300 of 1600" in msg and "First count again by the rule above" in msg, msg
assert "has lost its branch" in msg and "The HF energy is variational, so the earlier solution is the better one there" in msg, msg

# 19. A start that converges to a higher energy than in an earlier accepted attempt has lost its branch (variational principle).
def feedback(root):
    return hooks.post({"hook_event_name": "PostToolUse", "session_id": "s"}, root / "hf_task.json")["hookSpecificOutput"]["additionalContext"]
root, data = make("t13"); data["iterations"] = {"maximum": 50, "fixed_by_problem": True}; data["refinement"] = []
run(root, data, rows(A={**OK, "energy": -1.0}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
assert "ENERGY ROSE" not in feedback(root)
run(root, data, rows(A={**OK, "energy": -0.95}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = feedback(root)
assert "ENERGY ROSE: A converged at -0.95, attempt " in msg and "had it converged at -1." in msg and "The HF energy is variational" in msg, msg
assert "NEXT STEP: do not postprocess" in msg and "One restoring rerun is allowed because a lower-energy solution was lost: give A" in msg, msg
print("ROSE MSG:", msg[msg.find("ENERGY ROSE"):][:900], "\n")
run(root, data, rows(A={**OK, "energy": -0.95}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = feedback(root)
assert "ENERGY ROSE: A" in msg and "NEXT STEP" not in msg and "The restoring rerun did not bring the lower energy back" in msg and "Write the figures where" in msg, msg
# Restored: no notice. A change within ten tolerances is not a rise.
run(root, data, rows(A={**OK, "energy": -1.0 + 5e-8}, B={**OK, "energy": -0.9}, C={**OK, "energy": -0.8}))
msg = feedback(root); assert "ENERGY ROSE" not in msg and "NEXT STEP" not in msg, msg
# Batch records are compared point by point where both attempts converged.
root, data = make("t14", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 160, "fixed_by_problem": False}; data["refinement"] = []
first = [-1.0] * 1000 + [None] * 600
run(root, data, rows(symmetric={**OK, "points": 1600, "point_energies": [-0.5] * 1600}, ordered={**OK, "points": 1600, "unresolved_points": 20, "point_energies": first}))
assert "ENERGY ROSE" not in feedback(root)
collapsed = [-1.0] * 550 + [-0.5] * 1050
r, task = run(root, data, rows(symmetric={**OK, "points": 1600, "point_energies": [-0.5] * 1600}, ordered={**OK, "points": 1600, "point_energies": collapsed}))
assert r["status"] == "accepted", r["issues"]
msg = feedback(root)
assert "ENERGY ROSE: batch ordered converged to a higher energy than in attempt " in msg and "at 450 of the 1000 points converged in both (largest rise 0.5)" in msg, msg
assert "batch symmetric converged" not in msg and "One restoring rerun is allowed because a lower-energy solution was lost: give ordered" in msg, msg
print("BATCH ROSE MSG:", msg[msg.find("ENERGY ROSE"):][:500], "\n")
# A few points are not reported; a list of the wrong length is a defect of the record.
few = [-1.0] * 990 + [-0.5] * 610
run(root, data, rows(symmetric={**OK, "points": 1600, "point_energies": [-0.5] * 1600}, ordered={**OK, "points": 1600, "point_energies": few}))
assert "ENERGY ROSE" not in feedback(root)
s, _ = run(root, data, rows(symmetric={**OK, "points": 1600}, ordered={**OK, "points": 1600, "point_energies": [-1.0] * 7}), expect_smoke="failed")
assert any("point_energies" in i for i in s["issues"]), s["issues"]
run(root, data, rows(symmetric={**OK, "points": 1600, "point_energies": [-0.5] * 1600}, ordered={**OK, "points": 1600, "point_energies": first}))

# 20. Scan holes: points where the starts merge although points on both sides along an axis have them separated need continuation.
def grid(merged=()):
    """Ordered-start energies on a 40 x 40 scan: separated from the symmetric -0.5 for rows 5.. and columns ..29, except at ``merged``."""
    return [-1.0 if i >= 5 and j < 30 and (i, j) not in merged else -0.5 for i in range(40) for j in range(40)]
SYM = {**OK, "points": 1600, "point_shape": [40, 40], "point_energies": [-0.5] * 1600}
ORD = {**OK, "points": 1600, "point_shape": [40, 40]}
BLOCK = {(i, j) for i in range(9, 15) for j in range(19)}  # bounded along the first axis only
root, data = make("t15", seeds=("symmetric", "ordered")); data["iterations"] = {"maximum": 160, "fixed_by_problem": False}; data["refinement"] = []
r, task = run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_energies": grid(BLOCK)}))
assert r["status"] == "accepted" and r["claims"]["scan_holes"] == {"": {"holes": 114, "points": 1600, "seeds": ["symmetric", "ordered"], "continued": 0}}, r["claims"]["scan_holes"]
msg = feedback(root)
assert "does NOT yet answer" in msg and "SCAN HOLES: at 114 of the 1600 points of the scan the starts symmetric, ordered converge to the same energy" in msg, msg
assert "NEXT STEP: do not postprocess" in msg and "continue the merged points from a neighbouring solution as described under SCAN HOLES" in msg, msg
assert "raise the iteration budget" not in msg and "point_shape" in msg, msg
print("HOLES MSG:", msg[msg.find("SCAN HOLES"):][:1100], "\n")
# Continued and still merged: a re-entrant region, reported but no longer open.
r, task = run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_energies": grid(BLOCK), "continued_points": 114}))
msg = feedback(root)
assert "SCAN HOLES" not in msg and "NEXT STEP" not in msg and "does NOT yet answer" not in msg, msg
assert "At 114 of the 1600 points of the scan the starts" in msg and "; 114 points were continued from a neighbouring solution. State this in the report." in msg, msg
# A few merged points are reported, not pursued; a scan without holes says nothing. A hole bounded along the second axis counts too.
r, task = run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_energies": grid({(20, 10), (20, 11)})}))
msg = feedback(root)
assert r["claims"]["scan_holes"][""]["holes"] == 2 and "SCAN HOLES" not in msg and "NEXT STEP" not in msg and "At 2 of the 1600 points" in msg, msg
r, task = run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_energies": grid()}))
msg = feedback(root)
assert r["claims"]["scan_holes"] == {} and "SCAN HOLES" not in msg and "of the 1600 points of the scan the starts" not in msg and "ENERGY ROSE" not in msg, msg
stripes = {(i, j) for i in range(5, 40) for j in (19, 20, 24, 25)}
assert runtime.scan_holes([{**SYM, "seed": "symmetric"}, {**ORD, "seed": "ordered", "point_energies": grid(stripes)}], 1e-7)[""]["holes"] == 140
# Without a shape, or with unconverged points, nothing is inferred; a shape that does not match the points is a defect of the record.
assert runtime.scan_holes([{"seed": "symmetric", "points": 1600, "point_energies": [-0.5] * 1600}, {**ORD, "seed": "ordered", "point_energies": grid(BLOCK)}], 1e-7) == {}
unknown = [None if (i, j) in BLOCK else e for (i, j), e in zip(((i, j) for i in range(40) for j in range(40)), grid(BLOCK))]
assert runtime.scan_holes([{**SYM, "seed": "symmetric"}, {**ORD, "seed": "ordered", "point_energies": unknown}], 1e-7) == {}
s, _ = run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_shape": [40, 41], "point_energies": grid()}), expect_smoke="failed")
assert any("point_shape" in i for i in s["issues"]), s["issues"]
s, _ = run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_energies": grid(), "continued_points": 5000}), expect_smoke="failed")
assert any("continued_points" in i for i in s["issues"]), s["issues"]
run(root, data, rows(symmetric=SYM, ordered={**ORD, "point_energies": grid()}))

# 11. Pre-hook texts.
pre = hooks.pre({"hook_event_name": "PreToolUse", "tool_input": {"command": "python hf_smoke.py"}, "cwd": str(root)}, root / "hf_task.json")
assert "dry run" in pre["hookSpecificOutput"]["additionalContext"]
pre = hooks.pre({"hook_event_name": "PreToolUse", "tool_input": {"command": "python hf_run.py"}, "cwd": str(root)}, root / "hf_task.json")
print("PRE:", json.dumps(pre)[:400])
shutil.rmtree(TMP)
print("ALL GATE TESTS PASSED")
