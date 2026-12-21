# Wigner-crystal band postprocessing

This supplied package reads common HF run artifacts and plots the exact saved
mesh path \(\Gamma-M-K-\Gamma\). It never interpolates bands or evaluates an
HF self-energy away from the saved mesh.

The required case-specific arrays are:

```text
k_integer         [Nk,2]
k_vectors_nm_inv  [Nk,2]
mesh_shape        [2]
```

Run from the case directory:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

The plotted energies and the saved path table use the global HF band minimum
as zero, in meV. This package contains no HF interaction or solver.
