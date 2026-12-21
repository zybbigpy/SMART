"""PreToolUse validation gate and PostToolUse result feedback.

Also register the post handler for PostToolUseFailure on hosts with that event.
The hook output never approves a permission request or changes a pending command.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

from . import runtime


def deny(message):
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                    "permissionDecisionReason": message}}


def context(event, message):
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": message}}


def command_entry(payload, task):
    """Recognize the documented standalone Python entry; do not parse shell programs.

    A leading PowerShell call operator is supported. Paths may be quoted and
    contain spaces. Pipelines, chaining, shell backgrounding and Python -c are
    deliberately outside this small interface.
    """
    inp = payload.get("tool_input", {})
    if not isinstance(inp, dict):
        return None, None
    command = inp.get("command", inp.get("cmd", ""))
    if not isinstance(command, str):
        return None, None
    command = command.strip()
    if command.startswith("& "):
        command = command[2:].lstrip()
    try:
        tokens = shlex.split(command, posix=False)
    except ValueError:
        return None, "Use a standalone, correctly quoted Python entry command" if "hf_run.py" in command else None
    tokens = [x[1:-1] if len(x) >= 2 and x[0] == x[-1] and x[0] in "\"'" else x for x in tokens]
    if not tokens or not re.fullmatch(r"(?:python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?", tokens[0].replace("\\", "/").split("/")[-1], re.I):
        return None, None
    index = 1
    while index < len(tokens) and tokens[index].startswith("-"):
        if tokens[index] in ("-c", "-m"):
            return None, "Launch hf_run.py directly, not through Python -c or -m" if "hf_run.py" in command else None
        index += 2 if tokens[index] in ("-X", "-W") else 1
    if index >= len(tokens):
        return None, None
    script = tokens[index].replace("\\", "/")
    base = script.split("/")[-1]
    if base not in ("hf_run.py", "hf_smoke.py"):
        # Catch a compound command attached directly to the script token.
        if base.startswith("hf_run.py"):
            return None, "Run hf_run.py as a standalone command"
        return None, None
    quote = None
    for char in command:
        if char in "\"'":
            quote = None if quote == char else char if quote is None else quote
        elif quote is None and char in ";|&\n\r":
            return base, "Run HF entry scripts as separate foreground tool calls; do not chain or background them"
    if inp.get("run_in_background") or inp.get("background"):
        return base, "Keep the HF runner attached until it has waited for and collected all required jobs"
    cwd = inp.get("workdir") or payload.get("cwd") or str(task.root)
    path = Path(script) if Path(script).is_absolute() else Path(cwd) / script
    if path.resolve() != task.root / base:
        return None, None
    trailing = tokens[index + 1:]
    if trailing and trailing != ["--task", str(task.path)] and trailing != ["--task", "hf_task.json"]:
        return base, "Use the task-local entry without extra arguments; numerical settings belong in tracked configuration"
    return base, None


def pre(payload, path):
    # A broken active task must not silently bypass a requested production run.
    command = str(payload.get("tool_input", {}))
    if "hf_run.py" not in command and "hf_smoke.py" not in command:
        return {}
    try:
        task = runtime.Task(path)
        entry, error = command_entry(payload, task)
        if error:
            return deny(error)
        if entry == "hf_smoke.py":
            return context("PreToolUse", "HF smoke tests: use the selected skill's validation requirements, test this model, and preserve quantitative failures. "
                           "After the code checks pass, this entry calls compute() once with task.smoke true as a dry run of the production path: "
                           "use a reduced configuration there (smallest mesh and cutoff, a few iterations, every declared start). "
                           "task.smoke may change sizes only and must not skip any step that production executes, including saving, summaries, and figures. "
                           "Production requires a fresh passing smoke_report.json.")
        if entry != "hf_run.py":
            return {}
        assessment = runtime.smoke_status(task)
        if assessment["status"] != "validated":
            return deny("HF production has not started. " + "; ".join(assessment["issues"]) +
                        ". Read " + task.data["skill"] + "/SKILL.md and references/validation.md, inspect the implementation, "
                        "run hf_smoke.py, and repair failing checks before retrying hf_run.py. Record diagnoses in memory.md.")
        budget = task.data["iterations"]
        return context("PreToolUse", "HF smoke validation is current. Monitor and save both energy-change and unmixed density residuals throughout SCF. "
                       "Stop every start at the declared budget of " + str(budget["maximum"]) + " iterations" +
                       (" fixed by the problem" if budget["fixed_by_problem"] else "") +
                       "; a final refinement or polish counts toward it. Report energy, both residuals, and the iteration count for every declared start. "
                       "A start outside the tolerances stays in the record as not converged; the workflow keeps it out of every claim.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return deny("HF task setup needs repair before this command: " + str(exc))


def brief(value):
    return format(value, ".10g") if runtime.number(value) else "not reported"


RESOLVING_RERUNS = 2
RESTORING_RERUNS = 1
MAXIMUM_RERUNS = 4
BATCH_FRACTION = 0.02
LEVEL_FACTOR = 10


def incomplete_batches(claims):
    """Batch records that leave more than BATCH_FRACTION of their points unresolved: {seed: (unresolved, points)}."""
    totals = claims.get("batch_points") or {}
    return {seed: (count, totals.get(seed)) for seed, count in (claims.get("unresolved_points") or {}).items()
            if not runtime.number(totals.get(seed)) or count > BATCH_FRACTION * totals[seed]}


def open_holes(claims):
    """Scans with holes at more than BATCH_FRACTION of their points that continuation has not yet followed up: {group: entry}."""
    return {label: entry for label, entry in (claims.get("scan_holes") or {}).items()
            if entry["holes"] > BATCH_FRACTION * entry["points"] and entry["continued"] < entry["holes"]}


def open_questions(claims):
    return (bool(claims.get("unresolved_competitors")) or claims.get("refinement_established") is False
            or bool(incomplete_batches(claims)) or bool(open_holes(claims)))


def open_amount(claims):
    """How much an accepted record leaves open: undecided scan points, scan holes, unresolved competitors, and unresolved refinements."""
    return (sum(count for count, _ in incomplete_batches(claims).values()) + sum(entry["holes"] for entry in open_holes(claims).values())
            + len(claims.get("unresolved_competitors") or [])
            + sum(1 for entry in claims.get("refinement") or [] if not entry.get("established")))


def earlier_reports(task, run_id):
    runs = task.root / "runs"
    for folder in sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []:
        if run_id is not None and folder.name >= run_id:
            break
        try:
            yield folder.name, runtime.read(folder / "run_report.json")
        except (OSError, ValueError):
            continue


def earlier_unresolved(task, run_id):
    """Accepted attempts before this one that already left a ground state, a refinement, or a scan unresolved."""
    return sum(1 for _, report in earlier_reports(task, run_id)
               if report.get("status") == "accepted" and open_questions(report.get("claims") or {}))


def previous_amount(task, run_id):
    """What the latest earlier accepted attempt with open items left open, or None."""
    amounts = [open_amount(report.get("claims") or {}) for _, report in earlier_reports(task, run_id)
               if report.get("status") == "accepted" and open_questions(report.get("claims") or {})]
    return amounts[-1] if amounts else None


def worse_batches(task, assessment):
    """Incomplete batches that an earlier preserved attempt resolved further: {seed: (unresolved now, fewest earlier, run id)}."""
    now = incomplete_batches(assessment["claims"])
    worse = {}
    for name, report in earlier_reports(task, assessment.get("run_id")):
        for row in report.get("records", []):
            seed, count = row.get("seed"), row.get("unresolved_points", 0)
            if seed not in now or not runtime.number(row.get("points")) or not runtime.number(count):
                continue
            if now[seed][0] - count > BATCH_FRACTION * row["points"] and (seed not in worse or count < worse[seed][1]):
                worse[seed] = (now[seed][0], count, name)
    return worse


def worse_message(worse):
    if not worse:
        return ""
    return ("SCAN WORSE: " + "; ".join(f"batch {seed} leaves {now} points unresolved, attempt {run} left {best}" for seed, (now, best, run) in worse.items()) +
            ". A change made since that attempt cost points that had converged. Keep, for every point that converged then, the settings of that attempt, "
            "and apply new settings only to the points that were unresolved then.")


def level_dependence(task, records, keys):
    """Checks whose largest observed value falls at least LEVEL_FACTOR-fold from a level to its declared refinement."""
    worst = {}
    for record in records:
        if not record.get("strict_converged") or not isinstance(record.get("checks"), dict):
            continue
        for key in keys:
            check = record["checks"].get(key)
            if isinstance(check, dict) and runtime.number(check.get("observed")):
                slot = (key, record.get("group") or "")
                worst[slot] = max(worst.get(slot, 0.0), abs(check["observed"]))
    return [(key, coarser, worst[key, coarser], finer, worst[key, finer])
            for key in keys for coarser, finer in task.data["refinement"]
            if (key, coarser) in worst and (key, finer) in worst and worst[key, finer] * LEVEL_FACTOR <= worst[key, coarser]]


def level_message(rows):
    if not rows:
        return ""
    return ("LEVEL UNDER-RESOLVED: " + "; ".join(f"{key} is {brief(high)} at level {coarser} and {brief(low)} at its refinement {finer}"
                                                 for key, coarser, high, finer, low in rows) +
            ". A value that falls this much under refinement is a truncation effect of the coarser level, not a property of the solution. "
            "A limit raised to cover the coarser level records its value but does not give that level the property: the coarser level cannot be "
            "the reference. Quote the result, and save any reference artifacts the problem asks for, from the finer level or from one that combines "
            "the refinements, and report the coarser level's value as its limitation.")


def lost_convergence(task, assessment):
    """Starts that met both tolerances in an earlier preserved attempt and do not in this one: {seed: [run ids]}."""
    now = {row.get("seed") for row in assessment.get("records", []) if not row.get("strict_converged")}
    lost = {}
    for name, report in earlier_reports(task, assessment.get("run_id")):
        for row in report.get("records", []):
            if row.get("strict_converged") and row.get("seed") in now:
                lost.setdefault(row["seed"], []).append(name)
    return lost


def lost_message(lost):
    if not lost:
        return ""
    return ("CONVERGENCE LOST: " + "; ".join(f"{seed} met both tolerances in {', '.join(runs[-2:])}" for seed, runs in lost.items()) +
            " and does not now. Unless that earlier convergence was itself a reporting error, a change made since then cost it. "
            "Each start may have its own damping or mixer: give these starts back the settings under which they converged "
            "instead of reporting them as unresolved.")


def risen_energies(task, records, run_id):
    """Converged energies that an earlier accepted attempt had lower: {seed: (points risen, points compared, largest rise, energy now, energy then, run id)}.

    The HF energy is variational, so a start that converges higher than it did before has not been improved by the change made in between.
    A single start is compared through its energy, a batch through "point_energies" at the points that converged in both attempts.
    A batch counts when more than BATCH_FRACTION of its points rose.
    """
    margin = runtime.FACTOR * task.data["energy_residual"]["tolerance"]
    risen = {}
    for name, report in earlier_reports(task, run_id):
        if report.get("status") != "accepted":
            continue
        earlier = {(row.get("seed"), row.get("group", "")): row for row in report.get("records", []) if row.get("strict_converged")}
        for row in records:
            old = earlier.get((row.get("seed"), row.get("group", "")))
            if not old or not row.get("strict_converged"):
                continue
            now, then = row.get("point_energies"), old.get("point_energies")
            if isinstance(now, list) and isinstance(then, list) and len(now) == len(then):
                pairs = [(a, b) for a, b in zip(now, then) if runtime.number(a) and runtime.number(b)]
                rises = [a - b for a, b in pairs if a - b > margin]
                found = (len(rises), len(pairs), max(rises), None, None, name) if len(rises) > BATCH_FRACTION * len(now) else None
            elif runtime.number(row.get("energy")) and runtime.number(old.get("energy")) and row["energy"] - old["energy"] > margin:
                found = (1, 1, row["energy"] - old["energy"], row["energy"], old["energy"], name)
            else:
                found = None
            if found and (row["seed"] not in risen or (found[0], found[2]) > (risen[row["seed"]][0], risen[row["seed"]][2])):
                risen[row["seed"]] = found
    return risen


def risen_message(risen):
    if not risen:
        return ""
    rows = [f"{seed} converged at {brief(now)}, attempt {run} had it converged at {brief(then)}" if now is not None else
            f"batch {seed} converged to a higher energy than in attempt {run} at {count} of the {compared} points converged in both (largest rise {brief(rise)})"
            for seed, (count, compared, rise, now, then, run) in risen.items()]
    return ("ENERGY ROSE: " + "; ".join(rows) + ". The HF energy is variational: unless the Hamiltonian or the energy definition was corrected "
            "since that attempt, the earlier solution is the better one and a change made since then lost that branch. A start that converges faster "
            "onto a higher energy has not been improved. Give these starts or points back the mixer, damping and seed of that attempt, "
            "and do not report the higher solution as the lowest state there.")


def told_before(task, run_id):
    """Whether the latest earlier accepted attempt already carried an ENERGY ROSE notice."""
    accepted = [(name, report) for name, report in earlier_reports(task, run_id) if report.get("status") == "accepted"]
    return bool(accepted) and bool(risen_energies(task, accepted[-1][1].get("records", []), accepted[-1][0]))


def resolving_means(task):
    budget = task.data["iterations"]
    if budget["fixed_by_problem"]:
        return (f"change the damping or use an accelerated mixer from the skill within the {budget['maximum']} iterations fixed by the problem, "
                "never beyond them")
    return (f"raise the iteration budget in hf_task.json (the present {budget['maximum']} is your own declaration, not the problem's), "
            "change the damping, or use an accelerated mixer from the skill")


PER_START = ("Change only the starts or points that did not converge: each start may use its own damping or mixer, "
             "and a start that already converged keeps its settings.")


BATCH_RULES = ("These are batch records, so the workflow does not rank individual parameter points. Decide each point by the rules the workflow applies "
               "to single starts. The lowest converged solution decides a point when every other start there either met both tolerances or has settled: "
               "its energy has stopped changing (by less than one hundredth of the energy tolerance per iteration) and equals the lowest converged energy "
               "of that point within ten energy tolerances. A settled start cannot lower the energy at this resolution, so the point is decided: it takes "
               "the label of the converged solution, and the record counts it in \"settled_points\", not in \"unresolved_points\". A point is unresolved, "
               "and marked inconclusive in the saved arrays and figures, only when no start converged there, or when a start that did not converge "
               "lies below the lowest converged energy or still has a changing energy. "
               "At a point where two starts end within ten energy tolerances of each other they are the same state within the numerical resolution: "
               "an order parameter that separates them only at the level of the convergence tolerances is not a resolved broken symmetry, "
               "and the point takes the label of the symmetric solution. "
               "A point that the problem names individually is a point of the scan: solve it with the same starts and settings as the scan, "
               "and make sure its label agrees with the scan points around it. A start that keeps its order at the neighbouring points and loses it "
               "at the named point has lost its branch there; continue it from a neighbouring solution before labelling the point. "
               "Give every batch record \"point_energies\": one energy per point in a fixed order, null where the start did not meet both tolerances. "
               "The workflow compares them between attempts and reports the points at which a start now converges to a higher energy than before. "
               "Give every batch record also \"point_shape\": the lengths of the scan axes, with the energies in row-major order (last axis fastest). "
               "The workflow then finds the points at which the starts end at the same energy although points on both sides have them separated.")

HOLES = ("A solution that exists on both sides of a point normally exists at it too, so a start has most likely lost its branch there: "
         "a weak seed where the symmetric solution is also locally stable, or a warm start carried in from the symmetric side, converges to "
         "the symmetric solution and meets both tolerances. No residual shows this, and more iterations or another mixer do not help. "
         "Re-solve these points starting from the converged solution of a neighbouring point where the starts are separated, sweeping in "
         "from both sides, and keep for each point the solution of lower energy. Report in the batch record \"continued_points\": the number "
         "of its points whose final solution was started from a neighbouring solution. Points that still merge after that are a re-entrant "
         "region of the diagram; say so in the report.")

SAME_BRANCH = ("A change of mixer or damping must lead a point to the same solution as before. Compare, at the points that had already converged, "
               "the new energies with those of the earlier attempt: a start that now converges to a higher energy than it had has lost its branch. "
               "The HF energy is variational, so the earlier solution is the better one there, and those points keep their earlier settings.")


def finest_levels(pairs):
    """Levels that are never the coarser side of a declared refinement pair, in declaration order."""
    coarser = {pair[0] for pair in pairs}
    return list(dict.fromkeys(pair[1] for pair in pairs if pair[1] not in coarser))


def accepted_message(task, assessment):
    """State what the accepted record supports. The workflow, not the agent, decides this."""
    claims, records = assessment["claims"], assessment["records"]
    used = earlier_unresolved(task, assessment["run_id"])
    unanswered, retry = open_questions(claims), False
    before, amount = previous_amount(task, assessment["run_id"]), open_amount(claims)
    halved = before is not None and 2 * amount <= before
    if unanswered:
        retry = used < RESOLVING_RERUNS or (halved and used < MAXIMUM_RERUNS)
    parts = [f"HF run {assessment['run_id']} accepted as a complete record: {len(claims['converged'])} of {len(records)} declared starts meet both the energy and density tolerances."]
    if unanswered:
        parts.append("It does NOT yet answer the problem; the open items are marked below in capitals.")
    for label, entry in claims["groups"].items():
        name = f"Group {label}: " if label or len(claims["groups"]) > 1 else ""
        start = len(parts)
        if not entry["ranking"]:
            parts.append(name + "no start converged, so nothing in it can be ranked or claimed: " + ", ".join(entry["unresolved_competitors"]) + ".")
            parts[start:] = [text[:1].upper() + text[1:] for text in parts[start:]]
            continue
        rows = [f"{i}. {row['seed']} {brief(row['energy'])}" + (f" (+{brief(row['above_lowest'])})" if i > 1 else "")
                for i, row in enumerate(entry["ranking"], 1)]
        parts.append(name + f"workflow ranking of the converged starts by {claims['quantity']} ({claims['units']}, {claims['normalization']}): " + "; ".join(rows) + ".")
        if entry["tied_with_lowest"]:
            parts.append("Within ten energy tolerances of the lowest, hence numerically degenerate with it: " + ", ".join(entry["tied_with_lowest"]) + ".")
        if entry.get("settled_at_lowest"):
            parts.append(name + ", ".join(entry["settled_at_lowest"]) + " did not meet the density tolerance, but the energy there has stopped changing "
                         "(by less than one hundredth of the energy tolerance per iteration) and equals the lowest converged energy within ten tolerances. "
                         "Such a start cannot lower the ground-state energy at this resolution, so it does not leave the ground state open. "
                         "Report it as degenerate in energy with the lowest start and not converged in density, and do not classify its state.")
        if entry["unresolved_competitors"]:
            parts.append(name + "GROUND STATE UNRESOLVED: " + ", ".join(entry["unresolved_competitors"]) +
                         " did not converge and lie at or below the lowest converged energy within ten times the larger of the energy tolerance "
                         "and their own last energy change. The HF energy is variational, so a lower state cannot be excluded.")
        else:
            parts.append(name + ("no other unconverged start" if entry.get("settled_at_lowest") else "no unconverged start") +
                         " lies at or below the lowest converged energy within ten times the larger of the energy tolerance and its own last energy change, "
                         f"so the lowest converged start, {entry['lowest']}, is the ground state among its declared starts.")
        parts[start:] = [text[:1].upper() + text[1:] for text in parts[start:]]
    if not claims["groups"]:
        parts.append(BATCH_RULES)
    if claims["unresolved_points"]:
        parts.append("Points reported as unresolved: " + ", ".join(f"{seed} {count}" for seed, count in claims["unresolved_points"].items()) +
                     ". State these counts in the report.")
    if claims.get("settled_points"):
        parts.append("Points at which a start settled at the lowest converged energy without meeting the density tolerance: " +
                     ", ".join(f"{seed} {count}" for seed, count in claims["settled_points"].items()) + ". State these counts in the report.")
    for seed, (count, total) in incomplete_batches(claims).items():
        parts.append(f"SCAN INCOMPLETE: batch {seed} leaves {count}" + (f" of {total}" if runtime.number(total) else "") +
                     " points unresolved. A scan with that many undecided points does not answer the problem. First count again by the rule above: "
                     "a start that has settled at the lowest converged energy of its point does not leave that point unresolved. "
                     "For the points that remain, which converge slowly near a phase boundary, give them more iterations or an accelerated mixer "
                     "rather than relabelling them. " + SAME_BRANCH)
    holes = open_holes(claims)
    for label, entry in (claims.get("scan_holes") or {}).items():
        where = f"at {entry['holes']} of the {entry['points']} points of " + (f"group {label}" if label else "the scan")
        between = (f" the starts {', '.join(entry['seeds'])} converge to the same energy although, along a scan axis, points on both sides "
                   "have them separated by more than ten energy tolerances")
        if label in holes:
            parts.append("SCAN HOLES: " + where + between + ". " + HOLES)
        else:
            parts.append(where[:1].upper() + where[1:] + between +
                         (f"; {entry['continued']} points were continued from a neighbouring solution" if entry["continued"] else "") +
                         ". State this in the report.")
    if claims["unconverged"]:
        rows = [f"{row['seed']} (energy {brief(row['energy'])}, energy residual {brief(row['energy_residual'])}, density residual {brief(row['density_residual'])}, {row['iterations']} iterations)"
                for row in claims["unconverged"]]
        parts.append("Not converged, and therefore supporting no ranking, classification, energy comparison, or phase claim: " + "; ".join(rows) + ". Report them as not converged.")
    lost = lost_convergence(task, assessment)
    if lost:
        parts.append(lost_message(lost))
    worse = worse_batches(task, assessment)
    if worse:
        parts.append(worse_message(worse))
    risen = risen_energies(task, records, assessment["run_id"])
    if risen:
        parts.append(risen_message(risen))
    for entry in claims["refinement"]:
        if entry["established"]:
            parts.append(f"Refinement {entry['coarser']} -> {entry['finer']}: both levels converged" +
                         (f"; the lowest energy changes by {brief(entry['change'])}" if entry["change"] is not None else "") + ".")
        else:
            parts.append(f"REFINEMENT UNRESOLVED: {entry['coarser']} -> {entry['finer']} has a level without a converged start, so the stability of the result "
                         "under refinement is not established and the coarser level alone is not a reference.")
    finest = finest_levels(task.data["refinement"])
    if len(finest) == 1:
        parts.append(f"{finest[0]} is the reference level: quote its values as the result and the change from the next-coarser level as its numerical uncertainty. "
                     "A coarser level is a convergence comparison, never the headline result.")
    elif finest:
        parts.append("Levels " + ", ".join(finest) + " are each the finest along a different parameter, so no single level is refined in all of them. "
                     "Add one level that combines these refinements and make it the reference, or else quote each quantity from the level refined in the "
                     "parameter it depends on most and state the change. Never quote the common coarser level as the result.")
    mixed = [row["seed"] for row in claims["unconverged"] if row["seed"] in claims["unresolved_points"]]
    if mixed:
        parts.append("Batch " + ", ".join(mixed) + " is labelled not converged as a whole because its reported residuals exceed the tolerances. "
                     "A batch record reports the worst residuals over the points it presents as converged; the points counted in unresolved_points or settled_points are excluded from that maximum. "
                     "If you reported the worst over all points, correct the record and rerun so that the converged points can support claims.")
    if claims["revised_targets"]:
        parts.append("Accuracy targets revised after results were known; state each one and its reason in the report: " +
                     "; ".join(f"{r['check']} from {r['from']} to {r['to']} ({r['reason']})" for r in claims["revised_targets"]) + ".")
        dependent = level_dependence(task, records, list(dict.fromkeys(r["check"] for r in claims["revised_targets"])))
        if dependent:
            parts.append(level_message(dependent))
    if len(claims["groups"]) == 1 and "" in claims["groups"] and len(records) > 1:
        parts.append("All starts were ranked together. If they do not all solve the same Hamiltonian on the same mesh and cutoff, "
                     "give each record a \"group\" label so that only comparable starts are ranked against each other.")
    closing = ("State these facts in the report as given here, with both residuals. Apply the supplied postprocessor to this run with hf_postprocess.py; "
               "its glue belongs in case_postprocess.py, which can be repaired without invalidating this run. Write the figures where the problem or the "
               "case configuration asks for them, not only inside the run folder. "
               "Benchmark-specific ranking and topology requirements still apply.")
    if retry:
        allowance = (f"Up to {RESOLVING_RERUNS - used} resolving rerun(s) remain" if used < RESOLVING_RERUNS else
                     f"One further resolving rerun is allowed, because the last one at least halved what was open (from {before} to {amount}),")
        only_holes = holes and not (claims.get("unresolved_competitors") or claims.get("refinement_established") is False
                                    or incomplete_batches(claims))
        means = ("continue the merged points from a neighbouring solution as described under SCAN HOLES" if only_holes else
                 ("for SCAN HOLES, continuation from a neighbouring solution as described there; for the other items, " if holes else "")
                 + resolving_means(task))
        parts.append("NEXT STEP: do not postprocess or write the report yet. " + allowance + " for the items in capitals: "
                     + means + ". " + PER_START + " Keep everything else unchanged, then run hf_smoke.py and hf_run.py again. "
                     "Do not name a ground state, or quote a reference value, that stands unresolved above.")
    elif unanswered and (lost or worse or risen) and used < RESOLVING_RERUNS + RESTORING_RERUNS:
        parts.append(f"NEXT STEP: do not postprocess or write the report yet. The {RESOLVING_RERUNS} resolving reruns are used, but one restoring rerun is allowed "
                     "because convergence or a lower-energy solution was lost: give " + ", ".join(dict.fromkeys(list(lost) + list(worse) + list(risen))) +
                     " the settings under which they converged in the attempt named above, "
                     "leave every other start exactly as it is now, then run hf_smoke.py and hf_run.py again.")
    elif unanswered:
        parts.append(f"{used} resolving reruns have already been made without resolving everything. Stop rerunning and report the items in capitals as unresolved; "
                     "do not name a ground state or quote a reference value that stands unresolved above. " + closing)
    elif risen and not told_before(task, assessment["run_id"]):
        parts.append("NEXT STEP: do not postprocess or write the report yet. One restoring rerun is allowed because a lower-energy solution was lost: give "
                     + ", ".join(risen) + " the settings of the attempt named above, leave every other start exactly as it is now, "
                     "then run hf_smoke.py and hf_run.py again.")
    elif risen:
        parts.append("The restoring rerun did not bring the lower energy back. Stop rerunning: report the item in capitals, quote the lower earlier energy "
                     "as the best variational result for those starts or points, and do not present the higher solution as the lowest state. " + closing)
    else:
        parts.append(closing)
    return " ".join(parts)


def failed_checks(records):
    rows = {}
    for record in records:
        if not record.get("strict_converged") or not isinstance(record.get("checks"), dict):
            continue
        for key, check in record["checks"].items():
            if isinstance(check, dict) and check.get("passed") is False:
                rows.setdefault(key, []).append(f"{record.get('seed')} observed {check.get('observed')!r}" +
                                                (f" against limit {check['limit']!r}" if runtime.number(check.get("limit")) else ""))
    return rows


def repair_message(task, assessment):
    records = assessment.get("records", [])
    failures = [{"seed": r.get("seed"), "energy_residual": r.get("energy_residual"),
                 "density_residual": r.get("density_residual"), "issues": r.get("issues", [])}
                for r in records if not r.get("accepted")]
    text = ("HF results require diagnosis. Read " + task.data["skill"] + "/SKILL.md and references/validation.md. "
            "Only the issues listed below block acceptance: a defect of a record, a failed check on a converged start, a weakened declaration, "
            "an exceeded iteration budget, or no converged start at all. A start that merely did not converge within the budget does not block acceptance "
            "and needs no repair unless it is listed here. Preserve all attempts; append evidence, hypothesis, repair, and a discriminating test to memory.md. "
            "After changing tracked inputs, run hf_smoke.py before hf_run.py again. Do not weaken the model, seed list, or tolerances, "
            "and do not remove a check or seed. ")
    failed = failed_checks(records)
    if failed:
        text += ("Failed checks on converged starts: " + "; ".join(key + ": " + ", ".join(rows) for key, rows in failed.items()) + ". "
                 "Decide for each one, in this order. First: if it is an identity that every correct implementation satisfies (Hermiticity, particle number, "
                 "reconstruction of the saved density, agreement of two evaluations of the energy) or a threshold that the problem itself states, "
                 "the calculation contains an error; find and fix it. Second: if it measures a property of the converged solution (a symmetry spread, "
                 "an order parameter, a gap, a localization), confirm the geometry and conventions, such as reciprocal vectors and mesh centering; "
                 "if they are right, the limit was invented and the converged solution is the evidence. Keep the calculation unchanged, "
                 "raise that limit once so that it covers the observed value, state why in the check's revision_reason, and report the observed number. "
                 "In neither case change the Hamiltonian, the basis, or a seed, and do not symmetrize or project the density or the Hamiltonian, "
                 "so that a check passes: that replaces the calculation by a different one. ")
        dependent = level_dependence(task, records, list(failed))
        if dependent:
            text += level_message(dependent) + " "
    lost = lost_convergence(task, assessment)
    if lost:
        text += lost_message(lost) + " "
    return text + json.dumps({"run_id": assessment.get("run_id"), "issues": assessment["issues"], "failed_seeds": failures}, ensure_ascii=True)


def post(payload, path, *, deduplicate=True):
    if not Path(path).is_file():
        return {}
    task = runtime.Task(path)
    if not task.latest.is_file():
        return {}
    pointer = runtime.read(task.latest)
    report_path = runtime.relative(task.root, pointer["report"])
    report = runtime.read(report_path)
    event = payload.get("hook_event_name", "PostToolUse")
    if event not in ("PostToolUse", "PostToolUseFailure"):
        event = "PostToolUse"
    if report.get("status") == "running":
        entry, _ = command_entry(payload, task)
        if (event == "PostToolUseFailure" and entry == "hf_run.py") or not (task.root / ".hf" / "operation.lock").exists():
            return context(event, "HF attempt " + report.get("run_id", "?") + " has no completed report. Inspect the failed/interrupted process and its lock, preserve its outputs, then launch a new attempt. Do not postprocess it as accepted.")
        return {}
    stamps = []
    for row in report.get("records", []):
        for name in row.get("hashes", {}):
            try:
                stat = runtime.relative(report_path.parent, name).stat()
                stamps.append([name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
            except OSError:
                stamps.append([name, None])
    session = str(payload.get("session_id", "manual"))
    signature = hashlib.sha256(json.dumps([runtime.digest(report_path), task.revision(), stamps]).encode()).hexdigest()
    receipt = task.root / ".hf" / "notifications" / (hashlib.sha256(session.encode()).hexdigest()[:16] + ".json")
    if deduplicate and receipt.is_file() and runtime.read(receipt).get("signature") == signature:
        return {}
    assessment = runtime.run_status(task)
    message = accepted_message(task, assessment) if assessment["status"] == "accepted" else repair_message(task, assessment)
    if deduplicate:
        runtime.write(receipt, {"signature": signature, "run_id": assessment.get("run_id")})
    return context(event, message)


def main(path):
    event = "PostToolUse"
    try:
        raw = sys.stdin.buffer.read().decode("utf-8-sig")
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            raise ValueError("Hook event must be an object")
        event = payload.get("hook_event_name", "PostToolUse")
        if event == "HFWorkflowProbe":
            # Installer-only round trip: verify the real launcher and imports
            # before the scientific adapter/configuration has been completed.
            print(json.dumps({"probe": payload.get("probe"), "python": sys.executable,
                              "python_version": list(sys.version_info[:3]),
                              "prefix": sys.prefix, "task": str(Path(path).resolve())},
                             ensure_ascii=True, allow_nan=False))
            return 0
        packet = pre(payload, path) if event == "PreToolUse" else post(payload, path)
    except Exception as exc:
        message = "HF hook could not inspect the task: " + str(exc) + ". Run HF_WORKFLOW.py status --task <relative-task-path>."
        packet = deny(message) if event == "PreToolUse" else context(event, message)
    if packet:
        print(json.dumps(packet, ensure_ascii=True, allow_nan=False))
    return 0
