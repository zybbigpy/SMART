# Projected-HF failure recovery

Preserve the failed inputs, saved density, residual definitions and histories,
measured errors, and package versions. Diagnose the smallest reproducible
case before changing the adapter. Keep the physical model, reference density,
normalization, and accuracy targets fixed unless the user changes the task.

| Failure | Reference | Discriminating check |
| --- | --- | --- |
| Exchange-table mismatch | `interaction-builder.md`, `conventions.md` | Compare actual entries with the declared transfer, Q ordering, units and q=0 prescription. Use a microscopic Wick or validated legacy self-energy reference for other conventions. Never select orientation by the larger exchange-energy score. |
| Hermiticity or energy derivative | `conventions.md`, `validation.md` | Inspect complex off-diagonal indices before hermitizing. Check `rho = U f U^dagger`, the trace, one momentum normalization, and the interaction factor 1/2. At finite T test the derivative of internal E, not F. |
| Legacy self-energy mismatch | `model-adapters.md` | Compare Hartree and Fock elementwise on the same density; use `diagnose_exchange_momentum_orientation` against the independent legacy calculation. |
| Filling or shell instability | `validation.md` | Check the global chemical potential and occupation policy. Distinguish integer filling, explicitly averaged degenerate shells, and finite-temperature occupations. |
| Slow or oscillating SCF | `Solver_Optimization.md`, `validation.md` | Inspect unmixed residuals, final saved-state consistency, mixing, degeneracies, and precision. A small mixed step is not convergence. |
| Topology disagreement | `validation.md` | Check the occupied subspace, gap, boundary sewing, eigenvector convention and Chern sign. |

Record evidence, hypothesis, repair, and the discriminating test in `memory.md`.
Run `python scripts/run_validation.py` after changing bundled code, plus the
model-specific check that failed. Use the installed collection `WORKFLOW.md`
for entry commands and the repair budget. In the current schema-3 workflow,
the agent records and honors the initial attempt plus at most eight repair
cycles; no machine-written `memory.jsonl` or runtime retry counter is supplied.
If unresolved at the limit, preserve the evidence and report the remaining
failure and next diagnostic action. Do not relabel an unresolved run as accepted.
