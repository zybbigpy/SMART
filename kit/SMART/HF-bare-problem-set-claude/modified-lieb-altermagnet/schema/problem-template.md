# <Case Name> Benchmark

## 1. Objective

State the scientific quantity or comparison to be computed. Name the required
physical conclusion without giving its answer.

## 2. Scope and information boundary

State what the agent may read, call, create, and modify. Distinguish supplied
infrastructure from the HF implementation that the agent must produce.

## 3. Supplied infrastructure

List supplied code, datasets, public interfaces, and their responsibilities.
Write `None` when no infrastructure is supplied. Keep all required files
inside the case directory and document paths relative to that directory.

## 4. Fixed physical setup

Give the model, frozen physical parameters, units, filling, temperature, and
geometry.

## 5. Scientific representation

Define basis order, momentum mesh, active and microscopic spaces, density
objects required by the task, candidate orders, and any fixed symmetry
restrictions.

## 6. Interaction and normalization

State the interaction, reference-density prescription, momentum or area
normalization, energy functional to be compared, and zero-momentum convention.

## 7. Required runs

List the runs, initial conditions, parameter points, convergence budget, and
comparisons that must be performed.

## 8. Required artifacts

Define machine-readable arrays, metadata, figures, tables, and reports. State
units and array meanings, but do not include reference numerical answers.

## 9. Acceptance criteria

State observable pass/fail conditions and conditions that require a result to
be withheld or marked inconclusive. Do not reveal hidden evaluator
tolerances unless the tolerance is part of the scientific task.

## 10. Reproduction interface

Give required command names or CLI shapes when supplied infrastructure exists.
Agent-created HF commands may be specified by required behavior rather than a
reference implementation.

## 11. Environment

State the supported runtime, required dependencies, and resource assumptions.
