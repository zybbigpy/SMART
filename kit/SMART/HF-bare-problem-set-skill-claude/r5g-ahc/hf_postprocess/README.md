# R5G AHC postprocessing

This supplied package reads the common six-file HF run artifact. It recomputes
raw spectral and polarization diagnostics from the final density, reconstructs
occupied microscopic wavefunctions using the frozen single-particle cache, and
evaluates density and occupied-bundle topology without classifying the phase.

From this case directory, run:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

The exact-mesh band path is \(\Gamma-K-M-\Gamma\). A path containing \(K\)
requires a square mesh size divisible by six. Topology is reported as
unavailable if the occupied rank changes, a subspace link is singular, or the
saved arrays are incompatible. `maximum_boundary_truncation_loss` must be
reported alongside the Chern estimate because the 19-vector microscopic cutoff
is not closed under reciprocal translation.

The package provides measurements, not acceptance thresholds or an HF solver.
