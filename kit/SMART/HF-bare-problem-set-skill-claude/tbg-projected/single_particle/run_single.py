from __future__ import annotations

import argparse
import json
from pathlib import Path

from .tbg_single_particle import generate_single_particle


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the supplied TBG single-particle cache.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config_path = _resolve(base, args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    outdir = _resolve(base, config["paths"]["single_cache"])
    if (outdir / "metadata.json").exists() and not args.force:
        print(f"single-particle cache already exists: {outdir}")
        return
    metadata = generate_single_particle(
        config["single_particle"],
        outdir,
        gauge_mode=config.get("gauge", {}).get("mode", "c2t_tr"),
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

