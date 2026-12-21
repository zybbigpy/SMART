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
    parser = argparse.ArgumentParser(
        description="Generate the supplied lambda-jellium single-particle cache."
    )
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
        [label["plane_wave_G"] for label in payload["microscopic_labels"]],
        dtype=int,
    )
    microscopic_channel_index = np.asarray(
        [label["spinor_component"] for label in payload["microscopic_labels"]],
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
        k_vectors=cartesian,
        active_g_integer=np.asarray(payload["g_integer"], dtype=int),
        microscopic_g_integer=microscopic_g_integer,
        microscopic_channel_index=microscopic_channel_index,
        a_vectors=np.asarray(payload["metadata"]["a_vectors"], dtype=float),
        b_vectors=sp_config.b_vectors,
    )
    metadata = {
        "schema": "lj_single_particle_v1",
        "single_particle": config["single_particle"],
        "active_labels": payload["active_labels"],
        "microscopic_labels": payload["microscopic_labels"],
        "basis_ordering": {
            "active": "a = lower band at k + G_a, G sorted by |G| (stable)",
            "microscopic": "mu = (plane_wave_G, spinor_component), G-major: mu = 2*iG + s",
        },
        "kmesh_ordering": "row-major: k_index = i*n2 + j, k = i*G1/n1 + j*G2/n2",
        "energy_unit": "Ry",
        "momentum_unit": "1/a",
        "provider": payload["metadata"],
    }
    (outdir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"cache": str(outdir), "h0_shape": list(payload["h0"].shape)}, indent=2))


if __name__ == "__main__":
    main()
