from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .tb_model import TBParameters, gamma_centered_mesh, primitive_bloch_h0


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the supplied Lieb-lattice model.")
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = config["single_particle"]
    parameters = TBParameters.from_dict(settings)
    mesh_shape = tuple(int(value) for value in settings["mesh_shape"])
    vectors, _ = gamma_centered_mesh(*mesh_shape)
    matrices = primitive_bloch_h0(vectors, parameters)
    hermiticity = float(np.max(np.abs(matrices - matrices.swapaxes(-1, -2).conj())))
    eigenvalues = np.linalg.eigvalsh(matrices)
    print(f"mesh: {mesh_shape[0]} x {mesh_shape[1]}")
    print(f"matrix shape: {matrices.shape}")
    print(f"Hermiticity error: {hermiticity:.3e}")
    print(f"one-body energy range: [{eigenvalues.min():.8g}, {eigenvalues.max():.8g}]")


if __name__ == "__main__":
    main()
