# Lambda-jellium AHC postprocessing

This supplied package reads the common six-file HF run artifact and produces
band and density figures for each run, plus a Wilson-loop figure when the
occupied bundle is valid. These are recomputed from the saved arrays and the
frozen single-particle cache:

1. **Band dispersion** — the saved mean-field spectrum at the mesh momenta
   lying on $\Gamma-K-M-\Gamma$; every plotted symbol is SCF data and the
   mean field is never re-evaluated off the mesh. In the 60-degree
   $(\mathbf G_1,\mathbf G_2)$ basis $K=(G_1+G_2)/3$ and $M=G_1/2$, so the
   path needs a square mesh size divisible by six.
2. **Real-space density** — $n(\mathbf r)$ from the density Fourier
   components of the saved $\rho$, drawn over the central Wigner-Seitz cell
   and its six neighbors with the cell outlines overlaid.
3. **Wilson loop** — occupied-bundle Wilson-loop phases of loops along
   $\mathbf G_2$, resolved against the transverse momentum
   $k_1 \in [0, |\mathbf G_1|]$, using the supplied microscopic boundary
   sewing; markers only, and the closing point at $k_1 = |\mathbf G_1|$
   repeats the $k_1 = 0$ eigenphases (the two loops are sewing conjugates).
   Computed only when the occupied rank is fixed across the mesh. The
   printed Wilson winding is the occupied-bundle Chern number; the
   19-vector cutoff is not closed under reciprocal translation, so boundary
   links are sewn within the cutoff.

From this case directory, run:

```bash
python -m hf_postprocess.run --config config.json --runs outputs/full/runs
```

The package provides these plots and prints, not acceptance thresholds or an
HF solver.
