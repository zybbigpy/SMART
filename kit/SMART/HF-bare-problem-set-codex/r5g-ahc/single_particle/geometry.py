from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SingleParticleConfig:
    layer_count: int
    pressure_gpa: float
    displacement_u_ev: float
    v_moire_ev: float
    density_nm2: float
    mesh_shape: tuple[int, int]
    plane_wave_shells: int
    conduction_bands: int

    @classmethod
    def from_dict(cls, values: dict) -> "SingleParticleConfig":
        data = dict(values)
        data["mesh_shape"] = tuple(int(value) for value in data["mesh_shape"])
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        frozen = {
            "layer_count": (self.layer_count, 5),
            "pressure_gpa": (self.pressure_gpa, 0.0),
            "displacement_u_ev": (self.displacement_u_ev, 0.035),
            "v_moire_ev": (self.v_moire_ev, 0.0),
            "density_nm2": (self.density_nm2, 0.01),
            "plane_wave_shells": (self.plane_wave_shells, 2),
            "conduction_bands": (self.conduction_bands, 3),
        }
        changed = {key: got for key, (got, expected) in frozen.items() if got != expected}
        if changed:
            raise ValueError(f"Frozen R5G single-particle parameters changed: {changed}")
        if min(self.mesh_shape) < 2:
            raise ValueError("mesh_shape entries must be at least 2")

    @property
    def b_vectors_nm_inv(self) -> np.ndarray:
        ls = np.sqrt(2.0 / (np.sqrt(3.0) * self.density_nm2))
        a = np.array([[ls, 0.0], [0.5 * ls, 0.5 * np.sqrt(3.0) * ls]])
        return 2.0 * np.pi * np.linalg.inv(a).T


def hex_shell_indices(max_shell: int = 2) -> list[tuple[int, int]]:
    indices = []
    for m in range(-max_shell, max_shell + 1):
        for n in range(-max_shell, max_shell + 1):
            if max(abs(m), abs(n), abs(m - n)) <= max_shell:
                indices.append((m, n))
    indices.sort(
        key=lambda item: (
            max(abs(item[0]), abs(item[1]), abs(item[0] - item[1])),
            item,
        )
    )
    return indices


def reciprocal_vectors(
    indices: list[tuple[int, int]],
    b_vectors: np.ndarray,
) -> np.ndarray:
    return np.asarray(indices, dtype=float) @ np.asarray(b_vectors, dtype=float)


def row_major_kmesh(
    config: SingleParticleConfig,
) -> tuple[np.ndarray, np.ndarray]:
    n1, n2 = config.mesh_shape
    fractional = np.array(
        [(i / n1, j / n2) for i in range(n1) for j in range(n2)],
        dtype=float,
    )
    return fractional, fractional @ config.b_vectors_nm_inv

