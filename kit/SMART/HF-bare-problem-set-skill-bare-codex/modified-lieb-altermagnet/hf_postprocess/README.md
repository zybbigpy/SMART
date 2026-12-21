# Modified-Lieb HF postprocessing

This package reads the common six-file HF artifact, recomputes raw particle
number and density checks, evaluates site-resolved spin structure factors, and
plots solver-supplied path spectra and real-space fields. It does not build a
Hubbard potential, perform a self-consistency step, select a seed, or assign a
phase label.

Run from the case directory:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```
