# SMART

> This tag, `benchmark-2026.11.27`, is the version used for the 1,050 benchmark attempts of the paper. The current
> version is on `main`.

SMART lets a language-model agent carry out Hartree–Fock (HF) calculations whose results a researcher can check
without repeating them. It has three parts:

- **Skills.** Reference text and tested numerical routines for four HF representations.
- **Workflow.** Checks run by hooks before and after the agent's tool calls. A calculation is accepted only with
  explicit numerical evidence.
- **Runner.** Schedules attempts for Claude Code and Codex and packs what each attempt left.

The problems, skills, checks and hooks (`kit/SMART/`) are byte-identical for all 1,050 attempts. The runner
(`kit/smart_local/*.py`) had small fixes between batches. This tag has the runner of the first Codex batch. Each
`round.json` in the data records a SHA-256 fingerprint of `kit/SMART/` and the runner scripts together:

| Attempts | Fingerprint | Runner |
|---|---|---|
| Batch 1, Codex | `e636e70433f4` | this tag |
| Batch 1, Claude | `cf722409d27a` | revised `harness_drivers.py` |
| Batch 2, Codex | `2156dd499795` | revised `harness_drivers.py` and `trust_hooks.py` |
| Claude attempts rerun after the scheduling defect | `84c8faaf6f5e` | revised `harness_drivers.py` and `smart.py` |

`config.json` holds the limits of the first Codex batch: 40 minutes for BARE and SKILL, 60 for SMART. Batch 2 and part
of the Claude rounds used 90 and 120; each `round.json` records its own.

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
