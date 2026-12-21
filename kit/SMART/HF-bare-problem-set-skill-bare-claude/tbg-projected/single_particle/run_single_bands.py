from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hf_postprocess.plotting import plot_mesh_bands
from single_particle.tbg_single_particle import (
    flatten_tbg_energies,
    generate_single_particle,
    load_single_particle_cache,
)


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot supplied TBG single-particle bands.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--path", default="K,G,M,Kp")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    cache = _resolve(base, config["paths"]["single_cache"])
    if not (cache / "metadata.json").exists():
        generate_single_particle(
            config["single_particle"],
            cache,
            gauge_mode=config.get("gauge", {}).get("mode", "c2t_tr"),
        )
    _, _, energies = load_single_particle_cache(cache)
    b1 = np.load(cache / "b1.npy")
    b2 = np.load(cache / "b2.npy")
    labels = tuple(value.strip() for value in args.path.split(",") if value.strip())
    figure = _resolve(base, config["paths"]["single_figs"]) / "single_particle_bands.png"
    plot_mesh_bands(
        flatten_tbg_energies(energies),
        int(config["single_particle"]["N1"]),
        int(config["single_particle"]["N2"]),
        figure,
        b1=b1,
        b2=b2,
        labels=labels,
        title="TBG single-particle bands",
    )
    print(f"single-particle bands: {figure}")


if __name__ == "__main__":
    main()
