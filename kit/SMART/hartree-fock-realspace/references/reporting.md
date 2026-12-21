# Reporting and reproducibility

## Required artifacts

Save a machine-readable model contract, solver settings, deterministic seed identifiers, software/code version or hashes, and the exact interaction list. Per start save physical rho, occupations, generating eigensystem and Hamiltonian, rebuilt fields, direct energy components, convergence history, and validation evidence. Include nonconverged and failed runs in the index.

For periodic models state magnetic cell, reciprocal mesh, boundary conditions, gauge, and energy per supercell or per primitive cell. For V save complex bond densities, not only local charges and spins. Include the variational constraints used and separate seeded symmetries from enforced ones.

## Native saved-run format

The bundled JSON runner writes:

| File | Contents |
|---|---|
| `run.json` | Input contract, solver settings, filling, constraint, history, energies, chemical potential, source/configuration hashes, and array hash. |
| `arrays.npz` | Physical rho, eigenvalues/vectors, occupations, generating/rebuilt Hamiltonians, input/output local and V bond fields. |
| `validation.json` | Recomputed checks, measured errors/tolerances, acceptance, provenance, artifact hashes, and diagnostic sections. |
| `recovery_context.md` | Current failed checks and reference sections to read; no automatic repair or host hook. |

See [native status semantics](validation.md#native-statuses-and-exit-codes).
This format differs from the six-file HF artifacts used by some calculation
postprocessors. Supply an explicit exporter for those consumers; renaming the
files or presenting a console summary as a saved run does not establish
compatibility. A custom adapter's source and configuration must be included in
its provenance, not just the generic core.

## Scientific interpretation

Phase diagrams should include the numerical axes, raw labels, order parameters, gaps, residuals, best accepted energies, competing energy differences, and unresolved status. Show unresolved cells distinctly. Smooth/interpolated plotting fields are not raw evidence and must not be used for energy ranking or boundary precision estimates.

Compare a reference figure by recording its actual Hamiltonian, parameters, ensemble, cell size, observables, and definition of each phase. Reproducing one representative band structure does not establish a whole phase diagram. Qualitative phase topology, representative-point agreement, and quantitatively converged boundaries are distinct levels of evidence. State which was achieved and what differs from the reference calculation.

An independent review should check the density/Fourier conventions, interaction derivative, variational sector, classification, and acceptance policy. It should not infer correctness solely from a similar-looking plot. Keep the reference document and numerical comparison outside generic skill instructions so other model applications are not biased toward benchmark-specific answers.
