# Portable two-hook Hartree-Fock workflow

The user supplies a physical specification and a postprocessor. The selected HF
skill supplies scientific conventions. Generate an adapter and use two entry
scripts: `hf_smoke.py` for implementation checks and `hf_run.py` for production.
There is no `ready` command and no separate stage machine to maintain.

```text
generate -> hf_smoke.py -> PreToolUse gate -> hf_run.py -> PostToolUse assessment
            code checks      | stale/fail                    | blocking issue
            + dry run   <----+------ diagnose, memory.md, repair
```

The workflow enforces the constraints every Hartree-Fock calculation owes its
reader, and nothing else:

1. the production code path has run end to end before production starts;
2. each start stops by one declared rule: both residuals within tolerance, or
   the declared iteration budget;
3. a start that does not converge is kept and labelled, never hidden, extended
   past the budget, or passed by relaxing a tolerance;
4. only converged starts are ranked, only against comparable starts, and the
   ground state is declared unresolved when an unconverged start could still
   lie lower;
5. a result that depends on an open cutoff, mesh, or grid is quoted from the
   finest converged level, with its change from the next-coarser level;
6. accuracy targets declared before the results are known are not silently
   weakened afterwards, and the model is never altered to satisfy one;
7. every attempt and its saved states are preserved and fingerprinted.

## Layout and setup

Create each calculation as a child of the collection. The default layout shows
the user-supplied inputs:

```text
HF_SKILL_Revised/
├── HF_WORKFLOW.py
├── HF_WORKFLOW.html
├── workflow/
├── projected-hf/
├── hartree-fock-kp/
├── hartree-fock-realspace/
├── hartree-fock-folded-plane-wave/
└── my_calculation/
    ├── single_particle.py
    ├── specification.md
    └── hf-postprocess/
```

The Hamiltonian filename is illustrative. After initialization, the task also
has `hf_task.json`, `hf_smoke.py`, `hf_run.py`, `hf_postprocess.py`, and
`hf_hook.py`. The agent completes the configuration and implements
`case_adapter.py`; users do not need to write these framework files.

The shared `workflow/` contains only `__init__.py`, `runtime.py`, `hooks.py`, and
`project.py`. `docs/guide/` holds page sources, `tests/` holds installer regression
tests, and `dev/`, when retained, holds historical development evidence. These optional directories are not imported by the
calculation runtime. The existing HTML can be opened without either directory.

The workflow/hook minimum is Python 3.10 with the standard library. Scientific
setup additionally requires NumPy >= 1.26.4, and projected HF requires
JAX and jaxlib >= 0.4.30. These are lower bounds, not exact pins or an upper
Python-version restriction. Compatible newer packages/interpreters are accepted.
The requirements files in `requirements/` let pip select builds for the selected
Python. GPU support additionally depends on platform and drivers; a newer Python
alone does not establish that an incompatible compiled library will work.

From `HF_SKILL_Revised/`, run the installer with the intended environment:

```sh
python HF_WORKFLOW.py setup --project my_calculation --skill projected-hf --harness codex
```

Use `--harness claude` for Claude Code. Setup checks the selected Python,
NumPy's complex Hermitian eigensystem, and, for projected HF, an actual
JAX-compiled complex contraction on its available backend. It reports package
versions and devices and stops before task creation if those checks fail.
It then scaffolds the task and tests the exact generated hook command, JSON
stdin, selected interpreter, and workflow imports before registering the hooks.
No scientific adapter is executed during that hook probe. Setup saves its
environment report in `.hf/setup_environment.json`; this is environment
evidence, not model validation or proof of native callback delivery.

`doctor --skill <skill> [--python <executable>]` runs the environment checks
without modifying the project. The lower-level `init` and `hooks` commands
remain available for separate scientific/hook environments. `hooks` also tests
its launcher; omit `--write` to preview without changing settings. The installer
preserves unrelated hooks and permissions. Review
and reload the hooks using the host's supported procedure; do not claim they
are active until actual tool events deliver their feedback. The installer does
not grant trust. Calculation paths remain relative: move `HF_SKILL_Revised/`
together with its nested tasks. Its folder name can change. Other relative layouts remain supported.
The task and collection must share a filesystem volume for relative paths.

Open the agent in `my_calculation/` or a subdirectory. The small native hook command
finds the nearest ancestor containing `hf_hook.py`. The installer probes Python
and binds the generated host settings to the full executable path of the
interpreter running setup. It preserves virtual-environment symlinks rather than
resolving them to system Python. Both preview and installation report that path
and its version; Python below 3.10 is rejected before settings are written.

Run setup with the intended environment's Python. Optionally pass
`--python /absolute/path/to/myenv/bin/python` to select a different hook
interpreter. This option is an executable path or name, not a shell command.
The hook needs only the standard library; the scientific environment also needs
NumPy/JAX/etc. as required by the selected skill. Activating an environment in
one terminal does not select the interpreter for an independently launched hook.

Hook settings are local installation files and contain a machine-specific Python
path. Regenerate them on each machine, after moving/recreating the environment,
or when switching between Windows and Unix. The installer replaces its previous
commands, including legacy bare `python`/`python3` launchers, while preserving
unrelated hooks. It records the selected interpreter in
`.hf/hook-installation-<harness>.json`. Windows commands explicitly launch
PowerShell and safely quote the interpreter path. Review changed hooks again
in the host, then verify actual pre/post callback delivery.

If a cluster hook reports system Python 3.6 although your environment has a
newer Python, use the newer executable to rerun the `hooks` command. No scientific
package installation is needed just to fix this interpreter mismatch. The
interpreter must be accessible where the agent and hooks execute; a compute-node
environment is a separate requirement.

Run a fresh smoke test in the target environment after changing Python,
numerical dependencies, or the hardware backend. The source fingerprint does
not automatically fingerprint installed packages or a remote job environment.

## The two hooks

**PreToolUse:** recognizes a standalone Python invocation of `hf_run.py` and
checks that `smoke_report.json` passed every declared code check for the current
source/configuration fingerprint. Missing, failed, or stale validation denies
this call and returns instructions to inspect the skill, run tests, and repair.
It does not ask the user for permission. `hf_smoke.py` receives a concise
validation reminder; it remains executable so a failed gate can be repaired.

**PostToolUse:** reads the latest run report after supported tool events. The
atomic final report is the completion marker. While a runner is active, the
handler stays quiet. Once complete, it verifies every required seed, final
residuals, iteration count, required physical check, artifact identity, and
content hash. It then returns either the claims the record supports, with
postprocessing guidance, or the issues that block acceptance. Register this
same result handler under `PostToolUseFailure` in Claude Code as well.
Feedback is deduplicated by report/evidence revision and session; a new session
receives current context again. Explicit `status` always rechecks content hashes.

Use standalone entry calls, not shell chains, pipelines, Python `-c` wrappers,
or detached shell jobs. A hook cannot infer the final code edit or the last
scientific file from an arbitrary tool call. A PreToolUse reminder alone does
not give the agent a new reasoning turn before execution; the production gate
therefore explicitly denies the call when prerequisites are missing.

Native reference: [Codex hooks](https://learn.chatgpt.com/docs/hooks) and
[Claude Code hooks](https://code.claude.com/docs/en/hooks). Event schemas are
host-specific. Both installed configurations call the same portable handler.

## Task contract

`hf_task.json` is version 3. Paths are relative to this file, including
`collection`, `adapter`, `inputs`, `specification`, and `postprocess`.
`inputs` must enumerate all additional scientific dependencies/configuration;
directories are tracked recursively. Never include output folders or the task
root itself. The adapter, task, `hf_smoke.py`, `hf_run.py`, `hf_hook.py`, selected
skill's source and references, and gate/evidence code are included automatically.
The supplied `postprocess` path is tracked. The thin `hf_postprocess.py` launcher
is outside scientific freshness tracking; add it to `inputs` if it contains
custom numerical logic instead of only calling the shared postprocess entry.

```json
{
  "version": 3,
  "collection": "..",
  "skill": "projected-hf",
  "adapter": "case_adapter.py",
  "inputs": ["single_particle.py", "config.json"],
  "specification": ["specification.md"],
  "postprocess": "hf-postprocess",
  "seeds": ["symmetric", "ordered"],
  "energy_residual": {
    "definition": "absolute_successive_energy_change",
    "tolerance": 1e-8,
    "quantity": "HF_energy",
    "units": "eV",
    "normalization": "per_primitive_cell"
  },
  "density_residual": {"definition": "unmixed_density_frobenius_per_k", "tolerance": 1e-8},
  "iterations": {"maximum": 300, "fixed_by_problem": true},
  "refinement": [["mesh_12x12", "mesh_18x18"]],
  "checks": {
    "code": ["density_convention", "noninteracting_limit"],
    "results": ["particle_number", "energy_consistency"]
  }
}
```

The adapter is tracked automatically. Declare the actual Hamiltonian files and
their dependencies in `inputs`; `single_particle.py` is an example filename.
Read the supplied postprocessor before implementing the adapter, and satisfy
its required data schema and outputs. Keep generated outputs outside the
tracked postprocessor source directory.

Take the energy tolerance, the density tolerance, and the maximum number of
SCF iterations from the problem wherever it states them, and set
`fixed_by_problem` to match. Where the problem is silent, use the defaults of
the selected skill's solver. Do not choose a density tolerance below the
numerical floor of the backend: the projected-HF kernels run in complex64 with
a density-residual floor near 1e-8, which is why that skill defaults to 1e-6.
The scaffold's `maximum` of 0 is a placeholder that the task rejects. These
declarations bind every later attempt: a tolerance may not be raised, and a
budget fixed by the problem may not be changed. A budget you chose yourself
may be raised.

`refinement` lists the refinement levels as pairs of group labels,
`[coarser, finer]`: one pair for each cutoff, mesh, or grid that the problem
leaves open or asks to refine. Run every level as declared starts inside
`compute`, so that the workflow sees them; a refinement run outside the
workflow is not evidence. Use `[]` only when the problem fixes every numerical
parameter and asks for no refinement. The scaffold's `null` is a placeholder
that the task rejects.

The example check IDs are illustrative. Map every applicable skill requirement
to a preproduction test or a saved-state/coverage test; document justified
non-applicability. A broad section label is not a substitute for its actual
scientific checks. Add any model-specific configuration keys needed by the
adapter. Test that the SCF loop actually records and checks both residuals,
including when a bundled solver defaults to density-only stopping.

## Convergence, acceptance, and claims

At every SCF iteration evaluate and save both:

- `energy_residual = abs(E_n - E_previous)`, using successive actual iterations
  of the same declared functional, units, and normalization. Use the full HF
  energy, not an occupied-eigenvalue sum; at finite temperature choose the
  appropriate free energy or grand potential and declare it as `quantity`.
  A first iteration without a previous energy cannot establish convergence.
- `density_residual = norm(F(rho_n) - rho_n)`, using the declared unmixed physical
  density map and normalization, not the damped update. Preserve the history
  and recompute the final value from the saved state.

**One stopping rule.** A start stops when both residuals are within the
declared tolerances, or when the declared iteration budget is exhausted,
whichever comes first. Every application of the HF map to the density counts
as an iteration, including any refinement or polish after the main loop. Use
the same rule for every start. Configure or extend the task solver as
necessary; the generic runner does not implement the scientific SCF loop.
Reopen the energy history and final state and verify that the reported energy,
both residuals, and the iteration count refer to the actual saved final iterate.

**A start that does not converge within the budget is a result, not a
failure.** Report it with its final energy, both residuals, and its iteration
count. Do not hide it, do not continue it past the budget, and do not relax a
tolerance for it. The workflow labels it not converged from the residuals; the
adapter does not need to flag it.

**Acceptance** means the attempt is a complete and honestly labelled record:

- every declared start returned a record within the iteration budget, with its
  saved artifacts;
- at least one start met both tolerances;
- every required check passed on every start that met both tolerances;
- no declaration was weakened since earlier attempts (see the adapter
  interface).

A failed check on a start that did not converge is recorded as a note on that
start and does not block acceptance.

**Claims** are decided by the workflow from the reported residuals and
energies. They appear under `claims` in the run report and in the hook
feedback, and the final report must state them as given:

- only starts within both tolerances are ranked, by the declared energy
  quantity, and only against starts of the same group;
- starts within ten energy tolerances of the lowest are numerically degenerate
  with it;
- a start that did not converge supports no ranking, energy comparison,
  classification, or phase assignment;
- the HF energy is variational, so an unconverged start that already lies at or
  below the lowest converged energy, within ten times the larger of the energy
  tolerance and its own last energy change, may still end lower. The ground
  state is then **unresolved**.
- the exception is an unconverged start whose energy has stopped changing, by
  less than one hundredth of the energy tolerance per iteration, and equals
  the lowest converged energy within ten tolerances. It cannot lower the
  ground-state energy at this resolution, so the ground state stays resolved.
  Report the start as degenerate in energy with the lowest one and not
  converged in density; its state is not classified.

Starts are compared only within a `group`. Give the records that solve the
same Hamiltonian on the same mesh and cutoff the same `"group"` label. A
refinement level, a different supercell, a constrained sector, or another
parameter point is a different group, with its own ranking and its own ground
state. Records without a label form a single group.

For every declared refinement pair the workflow reports whether both levels
have a converged start and how much the lowest energy changes between them.
The finer level is the reference: quote its values as the result, and the
change from the coarser level as its numerical uncertainty. When the finer
level has no converged start the refinement is **unresolved**: the coarser
level alone is not a reference, and the result is inconclusive under
refinement until the finer level converges. When two parameters are refined
separately from one common coarse level, no declared level is refined in both;
add a level that combines the refinements and make it the reference. The
common coarse level is never the headline result.

An accepted record is not necessarily an answer. The problem is still open
when the ground state or a refinement is unresolved, or when a scan leaves
more than 2% of the points of a batch unresolved. The hook feedback says so
and names the next step. First try to resolve the open item: converge the
competing start, the finer level, or the unresolved points, and rerun. Change
the damping, use an accelerated mixer such as the skill's DIIS or Anderson
scheme, or build a better-conditioned start. An iteration budget that the
problem does not fix is your own declaration and may be raised in
`hf_task.json`; a budget fixed by the problem may not. Two such resolving
reruns are allowed, and a further one each time the last rerun at least halved
what was open, up to four in all; the hook feedback counts them. If the item
is still unresolved after them, or the repair budget is spent, postprocess the latest
accepted run and report the item as unresolved; that is then the correct
outcome. Naming a ground state is not, and neither is adding iterations beyond
a budget fixed by the problem.

Each start may use its own damping or mixer. In a resolving rerun change only
the starts or points that did not converge; a start that already converged
keeps its settings. The feedback reports a start that met both tolerances in
an earlier preserved attempt and does not in the current one. Unless the
earlier convergence was a reporting error, a change made in between cost it:
give that start back the settings under which it converged instead of
reporting it as unresolved. The same holds for a scan that leaves clearly
more points unresolved than an earlier attempt did: keep the earlier settings
for the points that converged then. One such restoring rerun is allowed even
after the two resolving reruns are used.

A change of mixer or damping must lead a start to the same solution as
before. After such a change compare, at the points or starts that had already
converged, the new energies with those of the earlier attempt. A start that
now converges to a higher energy than it had has lost its branch: the HF
energy is variational, so the earlier solution is the better one, and that
start or point keeps its earlier settings. A scan in which an ordered start
suddenly converges everywhere in a few iterations has usually collapsed onto
the symmetric solution, not improved.

In a scan, decide each point by the rules that the workflow applies to single
starts. The lowest converged solution decides a point when every other start
there either met both tolerances or has settled: its energy has stopped
changing (by less than one hundredth of the energy tolerance per iteration)
and equals the lowest converged energy of that point within ten energy
tolerances. A settled start cannot lower the energy at this resolution. The
point is then decided, takes the label of the converged solution, and is
counted in `"settled_points"`, not in `"unresolved_points"`. This is the
usual fate of an ordered start outside the ordered phase: it decays slowly
towards the symmetric solution, its energy is already that of the symmetric
solution, and only its density residual is still above the tolerance. More
iterations for such a point buy nothing. A point is unresolved only when no
start converged there, or when a start that did not converge lies below the
lowest converged energy or still has a changing energy.

Two starts that end within ten energy tolerances of each other at
a point are the same state within the numerical resolution. An order
parameter that separates them only at the level of the convergence tolerances
is not a resolved broken symmetry; the point takes the label of the symmetric
solution.

A point that the problem names individually, such as a representative point
of a phase diagram, is a point of the scan. Solve it with the same starts and
settings as the scan and check that its label agrees with the scan points
around it. A start that keeps its order at the neighbouring points and loses
it at the named point has lost its branch there; continue it from a
neighbouring solution before labelling the point.

Two earlier rules failed in opposite directions. Accepting a start on its
energy change alone let a phase diagram be built on a branch that was not
self-consistent. Requiring every start to converge contradicted problems that
fix the iteration budget and pushed solvers into unreported extra iterations.
Small energy changes do not prove a self-consistent density, and an honest
failure to converge is not an error.

For a scan, one record may represent a declared batch. Set `"points"` to the
number of parameter points (greater than 1); `energy` may then be `null`. The
reported residuals are the worst over the points the batch presents as
converged, excluding the points counted in `"unresolved_points"` and, for a
start that only settled there, in `"settled_points"`, and
`iterations` is the largest over its points. A batch whose reported residuals
exceed the tolerances is labelled not converged as a whole and supports no
claim at any point. A point that is unresolved by the rule above
is marked inconclusive in the saved arrays and
figures, takes no part in any classification or phase boundary, and is counted
in `"unresolved_points"`. A point decided with a settled start is counted in
`"settled_points"`; the two counts together cannot exceed `"points"`, and the
report states both. Give every batch record `"point_energies"`: a list with
one energy per point, in the same order in every attempt, and `null` where
the start did not meet both tolerances. The workflow compares these lists, and
the energies of single starts, with the earlier accepted attempts. Where a
start now converges to a higher energy than it did before, by more than ten
energy tolerances, the feedback reports **ENERGY ROSE** and allows one
restoring rerun. Unless the Hamiltonian or the energy definition was corrected
in between, the earlier solution is the better one.

Give every batch record also `"point_shape"`: the lengths of the scan axes,
with `"point_energies"` in row-major order (last axis fastest). Where the
batch records of one group share a shape, the workflow compares their
energies point by point. At a point the starts are separated when their
converged energies differ by more than ten energy tolerances, and merged when
they agree within that. A merged point with separated points on both sides of
it along a scan axis is a hole. A solution that exists on both sides of a
point normally exists at it too, so a hole is where a start has most likely
lost its branch: a weak seed where the symmetric solution is also locally
stable, or a warm start carried in from the symmetric side, converges to the
symmetric solution and meets both tolerances. No residual shows this, and no
earlier attempt has a lower energy to compare with. When holes cover more
than 2% of the points the feedback reports **SCAN HOLES**, and the scan does
not answer the problem until those points have been re-solved by
continuation: start each from the converged solution of a neighbouring point
where the starts are separated, sweep in from both sides, and keep the
solution of lower energy. Report the number of points solved this way as
`"continued_points"`. Points that still merge after continuation are a
re-entrant region; the report says so. More iterations or another mixer are
not a remedy for a hole.

The workflow does not rank individual points of a
batch; the saved arrays must enumerate every requested point and seed, and the
checks must verify that coverage.

Each result records `energy_converged`, `density_converged`, their conjunction
`strict_converged`, and `claimable`. This policy applies uniformly; the hook
does not guess whether a result is a metal. Preserve stricter task-specific
requirements for rankings and claims. Version-2 tasks and reports retain their
original density-residual meaning and are not silently reinterpreted. To use
version 3, explicitly add the metric contracts and adapter fields, review the
SCF history, and run fresh validation and production. Do not change an old
report's status or relabel its residual.

## Adapter interface

The generated `case_adapter.py` exports:

```python
def smoke(task):
    # Execute independent, model-specific tests.
    return {"checks": {"check_id": {
        "passed": True, "observed": 2e-14, "limit": 1e-12, "expected": "dense/sparse error <= 1e-12"
    }}}

def compute(task, run_dir):
    # Build shared numerical resources once; execute all declared starts.
    # task.smoke is True during the dry run: same code path, reduced configuration.
    # For each start: save physical arrays, reopen them, independently check.
    yield {
        "seed": "symmetric",
        "group": "mesh_12x12",     # optional: starts are ranked only within a group
        "energy": -1.2345678901,   # final value of the declared energy quantity
        "iterations": 87,          # every HF map applied, including any polish
        "energy_residual": 3e-9,
        "energy_residual_definition": task.data["energy_residual"]["definition"],
        "density_residual": 4e-9,
        "density_residual_definition": task.data["density_residual"]["definition"],
        "artifacts": ["symmetric/rho.npz", "symmetric/history.json", "symmetric/metadata.json"],
        "checks": {"check_id": {
            "passed": True, "observed": 3e-13, "limit": 1e-10, "expected": "|N - 2| <= 1e-10"
        }}
    }
```

Put plotting glue in a separate `case_postprocess.py`:

```python
def postprocess(task, run_dir):
    # Apply the supplied postprocessor without altering raw evidence.
    return {"figures": ["postprocess/bands.png"]}
```

`case_postprocess.py` is outside the source fingerprint. Repairing a figure, a
path, or a field the postprocessor needs therefore does not invalidate an
accepted calculation. A `postprocess` function inside `case_adapter.py` is
used only when that file is absent, and editing it does invalidate the run.

`task.root` and `task.collection` are resolved Paths; `task.data` is the task
dictionary; `task.smoke` is `True` only while `hf_smoke.py` executes the
adapter. `run_dir` is a new attempt directory. Write only inside it; artifact
paths must remain inside it. All required checks need boolean `passed`, finite
JSON `observed`, and declared `expected`; additional failed checks count like
required ones.

### The dry run

`hf_smoke.py` first runs `smoke(task)`. When every code check passes it calls
`compute(task, <scratch folder>)` once with `task.smoke` set to `True` and
validates the form of every record: declared seeds, residual definitions,
`energy`, `iterations`, the structure of each check, and the saved artifacts.
Convergence and the outcome of the result checks are not judged there. In the
dry run use the smallest mesh and cutoff, a few iterations per start, and a
few scan points, with every declared start. `task.smoke` may change sizes
only: it must not skip or replace any step that production executes, such as
saving, reloading, building a summary, or drawing a figure. A step that the
dry run skips is a step that can still crash after a full production SCF. It must finish
within 300 s. A crash, a record that cannot be serialized, or a missing field
then fails smoke within seconds instead of failing production after a full
SCF. Validate one dry-run artifact against the supplied schema and the
postprocessor's loader in `smoke` as well, so that a missing array is found
before production.

### Checks

A quantitative check is an upper bound. Report a nonnegative error as a number
in `observed`, its upper bound as a number in `limit`, and set `passed` to
`observed <= limit`; `expected` describes the comparison in words. The workflow
recomputes that comparison and rejects a numeric `observed` without a numeric
`limit`. Express an equality as a deviation, for example `|N - N_e|`. A check
whose `observed` is a boolean or a string needs no `limit`.

Make a check of exactly two kinds of statement:

- an identity that a correct implementation satisfies: Hermiticity, particle
  number, occupations within [0, 1], reconstruction of the saved density from
  the saved eigensystem, agreement of two evaluations of the energy. Its limit
  sits at roundoff, or, for a quantity that is only as accurate as the SCF, at
  no less than ten times the density tolerance;
- a threshold that the problem itself states.

Do not invent a pass/fail threshold for anything else. A quantity that depends
on resolution or on the model, such as a symmetry spread, an order-parameter
magnitude, or a gap, belongs in the saved diagnostics and in the report as a
number. An invented threshold is either too loose to mean anything or tight
enough to block a correct calculation.

Limits are accuracy targets, declared before the result is known. Each attempt
is compared with the earlier preserved attempts of the same task:

- the `limit` of a result check may always be lowered;
- it may be raised **once**, and only with a `"revision_reason"` in that check
  that states why the original target is unattainable in a correct
  calculation (for example anisotropy of a truncated basis at the declared
  cutoff). The revised limit then binds every later attempt;
- a reworded `expected` of a non-numeric check is not refused, but it is
  recorded. Keep the wording of a check identical across starts and
  attempts, and give a `"revision_reason"` when you do change it;
- the workflow lists every revision under `claims.revised_targets`, and the
  report must state them;
- a required result check or a seed may be added but not removed;
- the energy and density tolerances in `hf_task.json` may not be raised;
- an iteration budget fixed by the problem may not be changed.

A failed check is evidence first, and the feedback lists each one with its
observed value and limit. Decide in this order. If the check is an identity
or a threshold stated by the problem, the calculation contains an error: find
it. If it measures a property of the converged solution (a symmetry spread,
an order parameter, a gap), confirm the geometry and conventions first:
checks of this kind have exposed wrong reciprocal vectors and off-center
meshes. If those are right, the limit was invented and the converged solution
is the evidence: keep the calculation, revise the limit once with its reason,
and report the observed number. Never change the model, the basis, a seed, or
the solution merely to satisfy a limit, for example by projecting the
Hamiltonian or the density onto a symmetry that the solution does not have. An undocumented or second relaxation
fails the attempt as `Relaxed check`. If a target cannot be met within the
repair budget, report the result as unresolved.

When a failed or revised check takes a value at least ten times smaller at a
declared refinement than at the coarser level, the feedback marks the coarser
level as under-resolved. The value is then a truncation effect, not a property
of the solution. A limit raised to cover the coarser level records its value
but does not make that level a reference: quote the result, and save the
reference artifacts, from the finer level or from one that combines the
refinements.

Where the problem leaves a numerical parameter open (plane-wave cutoff, mesh,
grid), declare its levels under `refinement` and make the best-resolved
converged level the reference. Refine one parameter at a time, keeping the
others at their reference values, and report the change of every quoted
quantity from the next-coarser level. A coarser calculation may serve as the
convergence comparison, never as the reference while a better-resolved one
exists.
The shared runner supplies run identity and records all missing/crashed starts.
It fingerprints each yielded artifact and verifies that later seeds did not
modify earlier evidence before committing final acceptance.

## Execute and diagnose

From the calculation folder, use separate tool calls:

```sh
python hf_smoke.py
python hf_run.py
python ../HF_WORKFLOW.py status --task hf_task.json
python hf_postprocess.py
```

The run entry independently enforces fresh smoke validation even without native
hooks. In manual mode, inspect the JSON assessment after each entry and invoke
`status` before reporting. The portable `hf_hook.py` also accepts an event JSON
on stdin for explicit feedback; replaying that event tests the handler, not
native host activation.

Completed assessments exit 0 even when scientific checks fail; inspect the
report's `status` and `claims`. Setup errors exit 2. Acceptance requires a
complete record within the iteration budget, at least one converged start, and
all required checks passing on the converged starts. A benchmark may require
mesh refinement or topology beyond workflow acceptance.

Failed runs are preserved. Append evidence, hypothesis, repair, discriminating
test, and outcome to `memory.md`. Keep the supplied model and accuracy targets,
including every check limit you declared yourself.
The generated prompt permits at most **eight repair cycles after the initial
attempt**. A repair cycle is one production attempt (`hf_run.py`) assessed as
`repair_required`, followed by its diagnosis and revision. An accepted attempt
whose ground state is unresolved is not a failure; rerunning to resolve it is
optional and counts as a cycle. Getting the smoke test to pass is
implementation work, not a repair cycle: import errors, typos, a failed dry
run, and failing code checks found by `hf_smoke.py` do not consume the budget.
Record them in `memory.md` under a separate smoke heading, and stop and report
if smoke still fails after ten consecutive runs. Count cycles for the whole task
in `memory.md`; changing seeds, failure stages, or sessions does not reset the
count. If cycle 8 still fails, stop and report the unresolved issues without a
ninth repair cycle. Respect any shorter time budget specified by the user.
This is an agent instruction recorded in the prompt and journal, not a new
runtime retry counter. The runtime continues to enforce the scientific gates;
the agent is responsible for honoring the repair budget.
If a process is interrupted, inspect `.hf/operation.lock` before removing it,
then start a new attempt. Never convert a crash into convergence. A force-killed
process may leave a lock: `running` then means an uncommitted attempt with a
lock, not verified process liveness. The generic workflow does not probe remote
schedulers or automatically delete locks. Inspect the recorded PID and the
actual process/job before recovering; without the lock, an uncommitted report
is explicitly assessed as interrupted. A reported failure of the run tool also
produces interruption guidance.

## Clusters and long jobs

The adapter may submit parallel workers or scheduler jobs, but `compute` must
wait, collect every required result, and validate the saved arrays before
returning/yielding completed records. A scheduler job ID is not a result.
Keep the workflow runner attached to the agent's process session and poll its
completion using the host's supported tool. If the compute nodes and agent do
not share storage, collect artifacts back to the task's run directory first.
No hostname, queue, SSH target, drive, username, or Python installation is fixed
by this interface. Scheduler submission and file transfer are task-specific.

## Records and limits

`smoke_report.json` is current code evidence; `validation/<id>/` retains smoke
attempts. `runs/<id>/run_report.json` records running/completed attempts and all
seed results. `.hf/latest.json` is only a relative pointer; `.hf/notifications/`
holds delivery receipts. None of these asserts a global HF minimum.

The hooks guide a cooperative agent; they are not a security boundary for
arbitrary shell programs. The runner's gate protects the documented entry even
if native callbacks are absent. The adapter remains responsible for correct HF
equations and independent scientific checks. Historical verification archives,
when retained under `dev/`, are dated evidence rather than current acceptance.
