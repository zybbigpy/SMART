from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from folded_pw.models.wigner_crystal import WignerCrystalModel, WignerCrystalParams
from folded_pw.solver import electron_count, solve_scf


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a folded plane-wave HF smoke calculation.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    args = parser.parse_args()

    config = load_config(args.config)
    model = WignerCrystalModel(WignerCrystalParams(**config.get("model", {})))
    basis = model.make_basis()
    kmesh = model.kmesh()
    hf_config = config.get("hf", {})
    seed_name = hf_config.get("seed", "wc")
    seed = model.seed_density(seed_name, basis, kmesh)

    result = solve_scf(
        model=model,
        basis=basis,
        kmesh=kmesh,
        filling=float(hf_config.get("filling", 1.0)),
        max_iter=int(hf_config.get("max_iter", 8)),
        mixing=float(hf_config.get("mixing", 0.5)),
        tol=float(hf_config.get("tol", 1e-8)),
        acceleration=str(hf_config.get("acceleration", "none")),
        anderson_history=int(hf_config.get("anderson_history", 6)),
        seed=seed,
        seed_strength=float(hf_config.get("seed_strength", 1e-3)),
    )

    print(f"num_k = {len(kmesh)}")
    print(f"num_G = {basis.num_g}")
    print(f"dim = {basis.dim}")
    print(f"converged = {result.converged}")
    print(f"iterations = {result.iterations}")
    print(f"chemical_potential = {result.chemical_potential:.12g}")
    print(f"electron_count = {electron_count(result.density):.12g}")
    print(f"energy_sum = {result.energy_sum:.12g}")
    print(f"energy_per_particle = {result.energy_per_particle:.12g}")

    output = config.get("output")
    if output:
        out_path = Path(output)
        np.savez(
            out_path,
            kmesh=kmesh,
            g_vectors=basis.g_vectors,
            q_vectors=basis.q_vectors,
            hmf=result.hmf,
            hmf_used=result.hmf_used,
            density=result.density,
            eigenvalues=result.eigenvalues,
            occupations=result.occupations,
            chemical_potential=result.chemical_potential,
            energy_sum=result.energy_sum,
            energy_per_particle=result.energy_per_particle,
        )
        print(f"saved = {out_path}")


if __name__ == "__main__":
    main()
