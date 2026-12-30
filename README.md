# SMART

Code for the paper *SMART: Verifiable LLM-Agent Calculations for Interacting Electrons in Low-Dimensional Materials*.
This repository holds the SMART kit: the skills, the workflow checks, the benchmark problems, the runner and the tests.

SMART lets a language-model agent carry out Hartree–Fock (HF) calculations whose results a researcher can check
without repeating them. It has three parts:

- **Skills.** Reference text and tested numerical routines for four HF representations.
- **Workflow.** Checks run by hooks before and after the agent's tool calls. A calculation is accepted only with
  explicit numerical evidence.
- **Runner.** Schedules attempts for Claude Code and Codex and packs what each attempt left.

This is the current version of the kit (`main`): the revised scan rules of Sec. III C and all runner fixes made after
kit 2026.11.28, including the empty-answer fix of 2026-12-16.

## Layout

```
kit/
  SMART/
    HF-bare-problem-set-{codex,claude}/            BARE: seven reduced-size problems
    HF-bare-problem-set-skill-bare-{codex,claude}/ SKILL: same problems, skills available
    HF-bare-problem-set-skill-{codex,claude}/      SMART: skills and workflow hooks
    hartree-fock-kp/  hartree-fock-folded-plane-wave/  projected-hf/  hartree-fock-realspace/   skills
    workflow/  WORKFLOW.md  HF_WORKFLOW.py          checks, hooks, acceptance rules
  smart_local/            runner (smart.py), harness drivers, hook trust
  tests/                  test_gate.py, test_runner_answers.py
```

The problems are smaller than those of Appendix B: EC uses a 40 × 40 scan; MLL 12 × 12 and 18 × 18 meshes (6 × 6 and
9 × 9 reduced); R3G 451 momenta; R5G a 6 × 6 mesh with three bands per flavor; TBG a 12 × 12 mesh. The kit contains no
answer key.

## Running a round

Requirements: macOS, Linux or Windows; Python ≥ 3.10; your own Claude Code and/or Codex login. Each attempt spends
your quota.

```bash
python3 kit/smart_local/smart.py models     # CLI versions and the models this machine can use
python3 kit/smart_local/smart.py start --tester NAME --codex-model MODEL_ID --claude-model MODEL_ID
python3 kit/smart_local/smart.py status
python3 kit/smart_local/smart.py stop
```

With only one subscription, add `--hosts claude` or `--hosts codex`. A round runs the seven problems under BARE,
SKILL and SMART for each tool: 21 attempts per tool, 42 with both, up to seven at a time per tool. When it ends, the
runner writes `kit/results/<tester>_<round>_<stamp>.zip` with `round.json` (models, kit fingerprint, settings),
`state/<attempt>/` (prompts, event log, final answer), `transcripts/`, `cases/` (files the agent wrote, up to 25 MB
each) and `environment/`.

What a round does on the machine:

- It creates `.venv`, `.tools` and, if needed, `.bootstrap` under `kit/smart_local/` (about 1.2 GB): a Python
  environment and pinned Claude Code / Codex CLIs. Nothing is installed system-wide; deleting these folders restores
  the original state.
- The CLIs use the logins in `~/.claude` and `~/.codex`. The 14 case folders that carry hooks are registered as
  trusted in `~/.claude.json` and `~/.codex/config.toml` (the latter is backed up first as `config.toml.before-smart`).
- The sessions are unattended: Claude Code runs in auto permission mode and Codex with full access (no sandbox).
  They can read and write every file the user can.
- A round does not start with less than 4 GB free disk. After packing, intermediate files over 25 MB are deleted
  from the round's folder.
- Transcripts in the results zip contain local paths and the user name.

`kit/smart_local/config.json` holds the CLI versions, effort, time limits and concurrency. Its `upload.host` is a
placeholder.

## Tests

Offline; no model session is started.

```bash
kit/smart_local/.venv/bin/python kit/tests/test_gate.py kit/SMART
SMART_LOCAL_DIR=kit/smart_local kit/smart_local/.venv/bin/python kit/tests/test_runner_answers.py
```

`test_gate.py` exercises the workflow gate with a scripted adapter; `test_runner_answers.py` (8 cases) checks how the
runner decides that a bare or skill case has an answer. Any Python ≥ 3.10 with numpy and scipy works in place of the
kit's `.venv`.

## License

MIT; see [LICENSE](LICENSE).
