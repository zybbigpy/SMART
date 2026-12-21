# Supplied modified-Lieb single-particle package

This package defines the frozen real-space tight-binding geometry, primitive
and supercell Bloch matrices, reduced-zone meshes, and the equal-width
\(\Gamma-M-X-\Gamma-Y-M-\Gamma\) path. It contains no Hubbard decoupling,
order construction, filling helper, self-consistency loop, or phase
classification.

Run the public interface check from the case directory:

```bash
python -m single_particle.run_single --config config_smoke.json
```
