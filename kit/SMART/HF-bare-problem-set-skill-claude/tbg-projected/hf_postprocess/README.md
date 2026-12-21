# Supplied TBG postprocess package

This package loads the common HF artifact, plots exact-mesh bands, and reports
raw Chern-basis order components. It does not contain an HF solver or decide
which branch is the physical winner.

Run from this case directory:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```
