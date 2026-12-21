from __future__ import annotations

import numpy as np


sigma_0 = np.eye(2, dtype=complex)
sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)

s0 = sigma_0
sx = sigma_x
sy = sigma_y
sz = sigma_z


class BHZModel:
    name = "bhz"
    dim = 4
    basis = ["E_up", "H_up", "E_down", "H_down"]

    def h0(self, k: np.ndarray, params: dict) -> np.ndarray:
        kx, ky = k
        a = float(params.get("A", 1.0))
        b = float(params.get("B", -1.0))
        d = float(params.get("D", 0.0))
        m = float(params.get("M", -0.1))
        c = float(params.get("C", 0.0))
        k2 = kx * kx + ky * ky

        eps = c - d * k2
        mass = m - b * k2
        h_up = eps * sigma_0 + a * kx * sigma_x + a * ky * sigma_y + mass * sigma_z
        h_down = eps * sigma_0 - a * kx * sigma_x + a * ky * sigma_y + mass * sigma_z
        return np.block(
            [
                [h_up, np.zeros((2, 2), dtype=complex)],
                [np.zeros((2, 2), dtype=complex), h_down],
            ]
        )

    def kmesh(self, params: dict) -> np.ndarray:
        mesh = params.get("mesh", {})
        nk = int(mesh.get("nk", 41))
        cutoff = float(mesh.get("cutoff", 0.2))
        grid = np.linspace(-cutoff, cutoff, nk)
        return np.array([[kx, ky] for kx in grid for ky in grid], dtype=float)

    def kmesh_weights(self, params: dict) -> np.ndarray:
        mesh = params.get("mesh", {})
        nk = int(mesh.get("nk", 41))
        cutoff = float(mesh.get("cutoff", 0.2))
        if nk < 2 or not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("Use nk >= 2 and a finite positive cutoff")
        dk = 2 * cutoff / (nk - 1)
        return np.full(len(self.kmesh(params)), dk**2 / (2 * np.pi)**2)

    def cnp_electrons(self, num_k: int, params: dict) -> int:
        return 2 * num_k

    def seed_orders(self, params: dict) -> dict[str, np.ndarray]:
        return {
            "symmetric": np.zeros((4, 4), dtype=complex),
            "spin_z": np.kron(sz, sigma_0),
            "orbital_z": np.kron(s0, sigma_z),
            "spin_orbital_z": np.kron(sz, sigma_z),
        }

    def observables(self, params: dict) -> dict[str, np.ndarray]:
        return {
            "spin_z": np.kron(sz, sigma_0),
            "orbital_z": np.kron(s0, sigma_z),
            "spin_orbital_z": np.kron(sz, sigma_z),
        }
