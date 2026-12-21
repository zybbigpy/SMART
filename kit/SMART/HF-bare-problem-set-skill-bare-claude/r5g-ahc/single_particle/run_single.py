from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .geometry import SingleParticleConfig, row_major_kmesh
from .provider import build


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the supplied R5G single-particle cache.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    sp_config = SingleParticleConfig.from_dict(config["single_particle"])
    outdir = _resolve(base, config["paths"]["single_cache"])
    if (outdir / "metadata.json").exists() and not args.force:
        print(f"single-particle cache already exists: {outdir}")
        return

    payload = build(sp_config)
    fractional, cartesian = row_major_kmesh(sp_config)
    microscopic_g_integer = np.asarray(
        [label["G"] for label in payload["microscopic_labels"]],
        dtype=int,
    )
    microscopic_layer_index = np.asarray(
        [label["layer"] - 1 for label in payload["microscopic_labels"]],
        dtype=int,
    )
    valley_index = {"K1": 0, "K2": 1}
    spin_index = {"up": 0, "down": 1}
    microscopic_channel_index = np.asarray(
        [
            (
                (valley_index[label["valley"]] * 2 + spin_index[label["physical_spin"]])
                * 10
                + (int(label["orbital"][1:-1]) - 1) * 2
                + (0 if label["sublattice"] == "A" else 1)
            )
            for label in payload["microscopic_labels"]
        ],
        dtype=int,
    )
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outdir / "single_particle.npz",
        h0=payload["h0"],
        psi=payload["psi"],
        sewing_x=payload["sewing_x"],
        sewing_y=payload["sewing_y"],
        k_fractional=fractional,
        k_vectors_nm_inv=cartesian,
        microscopic_g_integer=microscopic_g_integer,
        microscopic_layer_index=microscopic_layer_index,
        microscopic_channel_index=microscopic_channel_index,
        a_vectors_nm=2.0 * np.pi * np.linalg.inv(sp_config.b_vectors_nm_inv).T,
    )
    metadata = {
        "schema": "r5g_single_particle_v1",
        "single_particle": config["single_particle"],
        "active_labels": payload["active_labels"],
        "microscopic_labels": payload["microscopic_labels"],
        "basis_ordering": {
            "active": "(valley, physical_spin, projected_conduction_band)",
            "microscopic": "(valley, plane_wave_G, physical_spin, layer_sublattice)",
        },
        "energy_unit": "eV",
        "momentum_unit": "nm^-1",
        "provider": payload["metadata"],
    }
    (outdir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"cache": str(outdir), "h0_shape": list(payload["h0"].shape)}, indent=2))


if __name__ == "__main__":
    main()
