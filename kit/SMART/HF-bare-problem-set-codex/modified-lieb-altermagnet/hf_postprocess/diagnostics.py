from __future__ import annotations

import numpy as np

from .artifacts import HFRunArtifact


SITE_ARRAYS = (
    "site_cell",
    "site_sublattice",
    "site_positions",
    "site_charge",
    "site_spin",
    "supercell_shape",
)


def spectral_summary(artifact: HFRunArtifact) -> dict[str, float]:
    """Recompute basic final-density checks from a saved run."""
    rho = artifact.rho
    supercell = np.asarray(artifact.extra_arrays["supercell_shape"], dtype=int)
    n_cells = int(np.prod(supercell))
    trace = np.trace(rho, axis1=-2, axis2=-1).real
    return {
        "particles_per_supercell": float(trace.mean()),
        "particles_per_primitive_cell": float(trace.mean() / n_cells),
        "rho_hermiticity_error": float(
            np.max(np.abs(rho - rho.swapaxes(-1, -2).conj()))
        ),
        "rho_projector_error": float(np.max(np.abs(rho @ rho - rho))),
    }


def site_order_summary(extra_arrays: dict[str, np.ndarray]) -> dict[str, object]:
    """Return raw local moments and B/C structure-factor peaks.

    This function deliberately reports measurements without assigning a phase
    name or applying a scientific acceptance threshold.
    """
    missing = [name for name in SITE_ARRAYS if name not in extra_arrays]
    if missing:
        raise ValueError(f"missing site-order arrays: {missing}")

    cell = np.asarray(extra_arrays["site_cell"], dtype=int)
    sublattice = np.asarray(extra_arrays["site_sublattice"], dtype=int)
    charge = np.asarray(extra_arrays["site_charge"], dtype=float)
    spin = np.asarray(extra_arrays["site_spin"], dtype=float)
    Lx, Ly = (int(value) for value in extra_arrays["supercell_shape"])
    n_sites = 3 * Lx * Ly
    if cell.shape != (n_sites, 2):
        raise ValueError("site_cell has incompatible shape")
    if sublattice.shape != (n_sites,):
        raise ValueError("site_sublattice has incompatible shape")
    if charge.shape != (n_sites,) or spin.shape != (n_sites, 3):
        raise ValueError("site_charge or site_spin has incompatible shape")

    qx = 2.0 * np.pi * np.arange(Lx) / Lx
    qy = 2.0 * np.pi * np.arange(Ly) / Ly
    result: dict[str, object] = {
        "charge_per_supercell": float(charge.sum()),
        "net_spin": spin.sum(axis=0).tolist(),
        "maximum_local_spin": float(np.max(np.linalg.norm(spin, axis=1))),
        "local_spin_bound_violation": float(
            np.max(np.maximum(np.linalg.norm(spin, axis=1) - charge / 2.0, 0.0))
        ),
        "sublattices": {},
    }
    for alpha, label in ((0, "A"), (1, "B"), (2, "C")):
        mask = sublattice == alpha
        phase = np.exp(
            1j
            * (
                cell[mask, 0, None, None] * qx[None, :, None]
                + cell[mask, 1, None, None] * qy[None, None, :]
            )
        )
        amplitude = np.einsum("ia,ixy->axy", spin[mask], phase)
        weight = np.sum(np.abs(amplitude) ** 2, axis=0) / (Lx * Ly)
        peak = np.unravel_index(int(np.argmax(weight)), weight.shape)
        result["sublattices"][label] = {
            "charge_mean": float(np.mean(charge[mask])),
            "spin_mean": np.mean(spin[mask], axis=0).tolist(),
            "spin_magnitude_mean": float(np.mean(np.linalg.norm(spin[mask], axis=1))),
            "spin_magnitude_spread": float(np.ptp(np.linalg.norm(spin[mask], axis=1))),
            "peak_q_over_pi": [float(qx[peak[0]] / np.pi), float(qy[peak[1]] / np.pi)],
            "peak_weight": float(weight[peak]),
        }
    return result
