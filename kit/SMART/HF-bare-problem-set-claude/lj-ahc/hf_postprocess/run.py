from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import load_run
from .density import density_fourier, real_space_density
from .high_symmetry import mesh_band_path
from .plotting import plot_bands, plot_density, plot_wilson_loop
from .topology import (
    chern_number,
    occupied_columns,
    reconstruct_hf_wavefunctions,
    wilson_loop_phases,
)


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot bands, real-space density, and Wilson loops for "
                    "saved lambda-jellium HF runs."
    )
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--n-bands", type=int, default=6,
                        help="Number of lowest HF bands drawn on the mesh path")
    parser.add_argument("--density-grid", type=int, default=401)
    parser.add_argument("--density-half-width", type=float, default=1.65,
                        help="Half-width of the density window in lattice constants")
    args = parser.parse_args()

    base = Path(__file__).resolve().parents[1]
    config = json.loads(_resolve(base, args.config).read_text(encoding="utf-8"))
    runs = _resolve(base, args.runs or config["paths"]["runs"])
    figures = _resolve(base, config["paths"]["postprocess"]) / "figs"
    labels = args.labels or sorted(path.name for path in runs.iterdir() if path.is_dir())
    if not labels:
        raise FileNotFoundError(f"No run directories found below {runs}")

    cache_path = _resolve(base, config["paths"]["single_cache"]) / "single_particle.npz"
    with np.load(cache_path, allow_pickle=False) as arrays:
        cache = {name: np.asarray(arrays[name]) for name in arrays.files}
    n1, n2 = (int(value) for value in config["single_particle"]["mesh_shape"])
    if n1 != n2:
        raise ValueError("The supplied triangular-mesh path requires a square mesh")
    nk = n1
    cell_area = float(abs(np.linalg.det(cache["a_vectors"])))
    lattice_constant = float(np.linalg.norm(cache["a_vectors"][0]))

    for label in labels:
        artifact = load_run(runs / label)
        tag = f"{label} ({'converged' if artifact.metadata.get('converged') else 'not converged'})"

        # 1. band dispersion: the exact mesh spectrum on Gamma-K-M-Gamma
        s, bands, ticks, path_labels = mesh_band_path(
            artifact.eigenvalues, nk, cache["b_vectors"]
        )
        plot_bands(s, bands, ticks, path_labels, artifact.chemical_potential,
                   rf"$\lambda$-jellium HF bands: {label}",
                   figures / f"{label}_hf_bands.png", n_bands=args.n_bands)

        # 2. real-space density with the Wigner-Seitz cells overlaid
        qm, c_q = density_fourier(
            artifact.rho, cache["psi"], cache["active_g_integer"], cell_area
        )
        xs, n_r = real_space_density(
            qm, c_q, cache["b_vectors"],
            half_width=args.density_half_width * lattice_constant,
            grid_size=args.density_grid,
        )
        plot_density(xs, n_r, cache["a_vectors"], lattice_constant,
                     f"HF density: {label}",
                     figures / f"{label}_hf_density.png")

        # 3. occupied-bundle Wilson loops along G2, only for an insulating
        # occupation, resolved against the transverse momentum k1
        try:
            columns, rank = occupied_columns(artifact.eigenvectors, artifact.occupations)
            waves = reconstruct_hf_wavefunctions(cache["psi"], columns)
            waves = waves.reshape(nk, nk, waves.shape[1], rank)
            phases = wilson_loop_phases(
                waves, direction="y",
                sewing_x=cache["sewing_x"], sewing_y=cache["sewing_y"],
            )
            plot_wilson_loop(phases, "Wilson Spectrum",
                             figures / f"{label}_wilson_loop.png")
            chern = chern_number(waves, sewing_x=cache["sewing_x"],
                                 sewing_y=cache["sewing_y"])
            gap = (np.min(artifact.eigenvalues[:, rank])
                   - np.max(artifact.eigenvalues[:, rank - 1])
                   if rank < artifact.eigenvalues.shape[1] else float("nan"))
            print(f"{tag}: rank {rank}, indirect gap {gap:+.5f} Ry, "
                  f"Wilson winding C = {chern:+.3f}")
        except ValueError as error:
            print(f"{tag}: no Wilson loops ({error})")

    print(f"figures: {figures}")


if __name__ == "__main__":
    main()
