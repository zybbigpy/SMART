from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import bm_continuum as bm
from .gauge_align import align_tbg_gauge


def gen_rlvs(parameters: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m1, m2, b1, b2, _, _ = bm.gen_RLVs(parameters)
    return m1, m2, b1, b2


def flatten_tbg_energies(sp_energy: np.ndarray) -> np.ndarray:
    """Return ``[Nk, valley*band]`` in the order K bands, then K' bands."""

    n1, n2, nvalley, nbands = sp_energy.shape
    if nvalley != 2:
        raise ValueError(f"Unexpected energy shape: {sp_energy.shape}")
    valley_k = sp_energy[:, :, 0, :].reshape(n1 * n2, nbands)
    valley_kp = sp_energy[:, :, 1, :].reshape(n1 * n2, nbands)
    return np.concatenate([valley_k, valley_kp], axis=1)


def generate_single_particle(
    parameters: dict[str, Any],
    outdir: Path,
    *,
    gauge_mode: str = "c2t_tr",
) -> dict[str, Any]:
    """Generate the frozen BM single-particle arrays."""

    outdir.mkdir(parents=True, exist_ok=True)
    coeff, sp_energy = bm.gen_coeff(parameters)
    coeff, sp_energy, gauge_info = align_tbg_gauge(coeff, sp_energy, mode=gauge_mode)
    u_c2t, u_c2, u_c3, symchecks = bm.get_symmetry(parameters, coeff)
    _, _, b1, b2 = gen_rlvs(parameters)

    np.save(outdir / "coeff.npy", coeff)
    np.save(outdir / "sp_energy.npy", sp_energy)
    np.save(outdir / "U_C2T.npy", u_c2t)
    np.save(outdir / "U_C2.npy", u_c2)
    np.save(outdir / "U_C3.npy", u_c3)
    np.save(outdir / "symchecks.npy", symchecks)
    np.save(outdir / "b1.npy", b1)
    np.save(outdir / "b2.npy", b2)

    metadata = {
        "schema": "tbg_single_particle_v1",
        "single_particle": parameters,
        "basis_ordering": (
            "coeff[ik1,ik2,g1,g2,valley,active_band,layer_sublattice]"
        ),
        "energy_unit": "eV",
        "gauge_mode": gauge_mode,
        "gauge_diagnostics": gauge_info,
        "symmetry_checks": {
            "C2T": float(symchecks[0]),
            "C2": float(symchecks[1]),
            "C3": float(symchecks[2]),
        },
        "source": "supplied BM single-particle module",
    }
    (outdir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return metadata


def load_single_particle_cache(
    cache_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    metadata = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    coeff = np.load(cache_dir / "coeff.npy")
    sp_energy = np.load(cache_dir / "sp_energy.npy")
    return metadata, coeff, sp_energy
