from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from hf_solver import HFConfig, run_hf


def load_config(path: Path) -> dict:
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("Install PyYAML or use a JSON config file.") from exc
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_model(name: str):
    module = importlib.import_module(f"models.{name}")
    class_name = "".join(part.capitalize() for part in name.split("_")) + "Model"
    if name == "bhz":
        class_name = "BHZModel"
    if name == "graphene":
        class_name = "GrapheneRhombohedralModel"
    return getattr(module, class_name)


def complex_to_json(value):
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag, "abs": abs(value)}
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run generic k.p Hartree-Fock.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--seed", default=None)
    parser.add_argument("--output", default="hf_result.json")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    model_cls = load_model(config["model"])
    model_kwargs = config.get("model_init", {})
    model = model_cls(**model_kwargs)

    hf_config = HFConfig(**config.get("hf", {}))
    if args.seed is not None:
        hf_config.seed_name = args.seed

    result = run_hf(model, config.get("parameters", {}), hf_config)
    payload = {
        "model": model.name,
        "basis": model.basis,
        "converged": result.converged,
        "iterations": result.iterations,
        "energy_per_particle": result.energy_per_particle,
        "metadata": result.metadata,
        "entropy_over_kb_per_particle": result.entropy_over_kb_per_particle,
        "entropy_term_per_particle": result.entropy_term_per_particle,
        "free_energy_per_particle": result.free_energy_per_particle,
        "particle_density": result.particle_density,
        "energy_density": result.energy_density,
        "entropy_term_density": result.entropy_term_density,
        "free_energy_density": result.free_energy_density,
        "chemical_potential": result.chemical_potential,
        "electron_number": result.electron_number,
        "observables": {k: complex_to_json(v) for k, v in result.observables.items()},
        "history": result.history,
    }
    with Path(args.output).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
