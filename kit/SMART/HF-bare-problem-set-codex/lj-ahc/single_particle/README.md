# Supplied lambda-jellium single-particle package

This package contains the frozen lambda-jellium one-body model at the fixed
point rs = 6, lbd = 1: the emergent triangular-lattice geometry, the exact
lower-band spinors, the folded lower-band dispersion, and the cache
generator. It does not contain the two-body problem or anything built from
it.

The cache exposes:

```text
h0                         [Nk,19,19]
psi                        [Nk,38,19]
sewing_x, sewing_y         [38,38]
k_fractional               [Nk,2]
k_vectors                  [Nk,2]
active_g_integer           [19,2]
microscopic_g_integer      [38,2]
microscopic_channel_index  [38]
a_vectors, b_vectors       [2,2]
```

The active order is `a = lower band at k + G_a`, with the 19 shortest
reciprocal vectors sorted by `|G|` (stable). The microscopic order is
`mu = (plane_wave_G, spinor_component)`, G-major: `mu = 2*iG + s`. Energies
are in Rydberg and momenta in 1/a with `a = 1/sqrt(pi rho)`; the emergent
cell area is `A_uc = pi`.

From this case directory, generate a small public cache with:

```bash
python -m single_particle.run_single --config config_smoke.json
```
