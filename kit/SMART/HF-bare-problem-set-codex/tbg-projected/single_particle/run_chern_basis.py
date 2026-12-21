from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chern_basis import chern_basis_diagnostics, plot_chern_wilson_loops
from .tbg_single_particle import generate_single_particle, load_single_particle_cache


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the supplied TBG Chern basis.")
    parser.add_argument("--config", default="config.json")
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
    _, coeff, _ = load_single_particle_cache(cache)
    diagnostics = chern_basis_diagnostics(coeff)
    (cache / "chern_basis_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8",
    )
    figure = _resolve(base, config["paths"]["single_figs"]) / "chern_basis_wilson_loops.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot_chern_wilson_loops(coeff, figure)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
