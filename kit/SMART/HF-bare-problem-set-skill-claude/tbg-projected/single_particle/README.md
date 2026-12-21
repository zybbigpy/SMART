# Supplied TBG single-particle package

This package contains only the BM single-particle calculation, gauge alignment,
Chern-basis utilities, and diagnostic entry points. It contains neither an HF
solver, interaction construction, active-band form-factor generation, nor HF
initial-state helpers. Those are part of the evaluated HF task.

From this case directory, generate the public input cache with:

```bash
python -m single_particle.run_single --config config_smoke.json
```
