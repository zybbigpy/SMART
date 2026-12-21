from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lambda_jellium import G1, G2


@dataclass(frozen=True)
class SingleParticleConfig:
    rs: float
    lbd: float
    mesh_shape: tuple[int, int]
    plane_wave_count: int

    @classmethod
    def from_dict(cls, values: dict) -> "SingleParticleConfig":
        data = dict(values)
        data["mesh_shape"] = tuple(int(value) for value in data["mesh_shape"])
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        frozen = {
            "rs": (self.rs, 6.0),
            "lbd": (self.lbd, 1.0),
            "plane_wave_count": (self.plane_wave_count, 19),
        }
        changed = {key: got for key, (got, expected) in frozen.items() if got != expected}
        if changed:
            raise ValueError(
                f"Frozen lambda-jellium single-particle parameters changed: {changed}"
            )
        if min(self.mesh_shape) < 2:
            raise ValueError("mesh_shape entries must be at least 2")

    @property
    def b_vectors(self) -> np.ndarray:
        """Emergent reciprocal vectors [2, 2] in units of 1/a."""
        return np.array([G1, G2])


def row_major_kmesh(
    config: SingleParticleConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Row-major mini-BZ mesh: k_index = i*n2 + j, k = i*G1/n1 + j*G2/n2."""
    n1, n2 = config.mesh_shape
    fractional = np.array(
        [(i / n1, j / n2) for i in range(n1) for j in range(n2)],
        dtype=float,
    )
    return fractional, fractional @ config.b_vectors
