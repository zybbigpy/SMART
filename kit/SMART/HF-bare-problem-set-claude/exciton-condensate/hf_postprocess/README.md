# Exciton-condensate band postprocessing

This supplied package plots raw P1-P4 quasiparticle bands from common HF
artifacts. It supports either a radial mesh or an exact Cartesian
\(k_y=0,\ k_x\ge0\) cut:

```text
k_radius_nm_inv   [Nk]
```

or

```text
k_vectors_nm_inv  [Nk,2]
```

Optional `h_diagonal` and `mean_field_hamiltonian` arrays add diagonal-band
overlays and preserve the final order-amplitude data. No smoothing,
interpolation, phase classification, or seed selection is performed.

Run from the case directory:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```
