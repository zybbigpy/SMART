# Supplied R5G single-particle package

This package contains the fixed zero-pressure five-layer tight-binding model,
the required hopping table, folded-band provider, and cache generator. It does
not contain projected interactions or an HF solver.

The cache exposes:

```text
h0                         [Nk,12,12]
psi                        [Nk,760,12]
sewing_x, sewing_y         [760,760]
k_fractional               [Nk,2]
microscopic_g_integer      [760,2]
microscopic_channel_index  [760]
microscopic_layer_index    [760]
```

The active order is `(valley, physical_spin, projected_conduction_band)`.
The microscopic order is `(valley, G, physical_spin, layer_sublattice)`.
Energies are in eV and momenta are in nm\(^{-1}\).

From this case directory, generate a small public cache with:

```bash
python -m single_particle.run_single --config config_smoke.json
```
