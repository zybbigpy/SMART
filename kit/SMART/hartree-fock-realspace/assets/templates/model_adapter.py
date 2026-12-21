"""Two-site periodic chain example for the existing realspace_hf API.

Run from any directory with Python 3.10+ and NumPy:
    python <skill-dir>/assets/templates/model_adapter.py

The declared unit cell has A at 0 and B at a, with length L=2*a. Each cell
has one A--B intracell bond and one B--A(next cell) intercell bond. Hopping
amplitudes multiply c_i^dagger c_j; their Hermitian reverses are added once.
Both U and V are energies, free of mesh weights. The returned model retains
the full (A up, A down, B up, B down) spin space.

This is an adapter example, not a separate solver or production serializer.
Its stdout is a small demonstration summary; use scripts/run_model.py for
the native JSON-input/saved-run workflow, or explicitly save the evidence
required in references/reporting.md for a custom Python adapter.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

# This example imports the bundled core instead of copying solver logic.
SKILL_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILL_DIR / "scripts"))
from realspace_hf import (  # noqa: E402
    HFFields, HFModel, InteractionBond, SCFSettings, embed_spin,
    fields_from_charge_spin, solve, validate_result,
)


def build_model(
    nk: int = 12,
    lattice_spacing: float = 1.0,
    t_intra: complex = -1.0,
    t_inter: complex = -0.7,
    staggered_energy: float = 0.15,
    onsite_u: float | np.ndarray = 1.5,
    v_intra: float = 0.25,
    v_inter: float = 0.15,
) -> HFModel:
    """Construct h0[k,4,4] in the true-position Fourier gauge.

    k uses an equal-weight full mesh of the two-site cell's reduced BZ.
    R is a Cartesian translation, so the intercell entry uses 2*a, not 1.
    One declared two-site cell is also the reporting primitive cell here.
    """
    if isinstance(nk, (bool, np.bool_)) or not isinstance(nk, (int, np.integer)) or nk < 1:
        raise ValueError("nk must be a positive integer")
    if not np.isfinite(lattice_spacing) or lattice_spacing <= 0:
        raise ValueError("lattice_spacing must be finite and positive")
    a = float(lattice_spacing)
    length = 2 * a
    positions = np.array([[0.0], [a]])
    kpoints = (2 * np.pi / length * (np.arange(nk) - nk // 2) / nk)[:, None]
    h = np.zeros((nk, 2, 2), dtype=complex)
    h[:, 0, 0] = staggered_energy
    h[:, 1, 1] = -staggered_energy
    for i, j, translation, amplitude in (
        (0, 1, 0.0, t_intra),
        (1, 0, length, t_inter),
    ):
        displacement = translation + positions[j, 0] - positions[i, 0]
        forward = complex(amplitude) * np.exp(1j * kpoints[:, 0] * displacement)
        h[:, i, j] += forward
        h[:, j, i] += forward.conj()
    return HFModel(
        h0=embed_spin(h),
        kpoints=kpoints,
        positions=positions,
        onsite_u=onsite_u,
        bonds=(
            InteractionBond(0, 1, [0.0], v_intra),
            InteractionBond(1, 0, [length], v_inter),
        ),
        lattice_vectors=np.array([[length]]),
        cells_per_supercell=1,
    )


def initial_fields(
    model: HFModel, electrons_per_supercell: float = 2.0, moment: float = 0.08,
) -> HFFields:
    """A staggered z-spin seed; this does not impose collinearity in SCF.

    Bond fields start at zero and are subsequently rebuilt from the physical
    density by the generic solver. Set moment=0 for the symmetric seed.
    """
    if model.nsite != 2:
        raise ValueError("This example seed is for the declared two-site cell")
    if not np.isfinite(electrons_per_supercell) or not 0 <= electrons_per_supercell <= 4:
        raise ValueError("electrons_per_supercell must lie in [0, 4]")
    per_spin_charge = electrons_per_supercell / 4
    if not np.isfinite(moment) or abs(moment) > min(per_spin_charge, 1 - per_spin_charge):
        raise ValueError("The seed's local occupations must lie in [0, 1]")
    return fields_from_charge_spin(
        model, np.full(2, electrons_per_supercell / 2),
        np.array([[0.0, 0.0, moment], [0.0, 0.0, -moment]]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=12)
    args = parser.parse_args()
    model = build_model(nk=args.nk)
    settings = SCFSettings(max_iterations=1200, mixing="linear", beta=0.3, target_residual=1e-9)
    result = solve(model, 2.0, initial_fields=initial_fields(model), settings=settings)
    validation = validate_result(model, result)
    print(json.dumps({
        "status": validation["status"],
        "scope": "One unrestricted HF start in the declared two-site periodic cell.",
        "nk": model.nk,
        "energy_per_two_site_cell": result.energies["total"],
        "residual": result.residual,
        "iterations": result.iterations,
        "charge": result.charge.tolist(),
        "spin": result.spin.tolist(),
        "validation": validation,
    }, indent=2, allow_nan=False))
    return 0 if validation["accepted"] else (3 if validation["physical_pass"] else 2)


if __name__ == "__main__":
    raise SystemExit(main())
