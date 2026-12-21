from __future__ import annotations

import numpy as np


class WTe2Model:
    name = "wte2"

    def __init__(self, basis: list[str] | None = None):
        self.basis = basis or ["orb1_up", "orb2_up", "orb1_down", "orb2_down"]
        self.dim = len(self.basis)

    def h0(self, k: np.ndarray, params: dict) -> np.ndarray:
        raise NotImplementedError(
            "Insert the selected WTe2 k.p Hamiltonian here and document the basis convention."
        )

    def kmesh(self, params: dict) -> np.ndarray:
        mesh = params.get("mesh", {})
        nkx = int(mesh.get("nkx", mesh.get("nk", 51)))
        nky = int(mesh.get("nky", mesh.get("nk", 51)))
        cutoff_x = float(mesh.get("cutoff_x", 0.1))
        cutoff_y = float(mesh.get("cutoff_y", 0.05))
        kx_grid = np.linspace(-cutoff_x, cutoff_x, nkx)
        ky_grid = np.linspace(-cutoff_y, cutoff_y, nky)
        return np.array([[kx, ky] for kx in kx_grid for ky in ky_grid], dtype=float)

    def kmesh_weights(self, params: dict) -> np.ndarray:
        mesh = params.get("mesh", {})
        nx, ny = int(mesh.get("nkx", mesh.get("nk", 51))), int(mesh.get("nky", mesh.get("nk", 51)))
        cx, cy = float(mesh.get("cutoff_x", 0.1)), float(mesh.get("cutoff_y", 0.05))
        if min(nx, ny) < 2 or not np.all(np.isfinite([cx, cy])) or min(cx, cy) <= 0:
            raise ValueError("Use nkx,nky >= 2 and finite positive cutoffs")
        weight = (2 * cx / (nx - 1)) * (2 * cy / (ny - 1)) / (2 * np.pi)**2
        return np.full(len(self.kmesh(params)), weight)

    def cnp_electrons(self, num_k: int, params: dict) -> int:
        return self.dim // 2 * num_k

    def seed_orders(self, params: dict) -> dict[str, np.ndarray]:
        zero = np.zeros((self.dim, self.dim), dtype=complex)
        return {"symmetric": zero}

    def observables(self, params: dict) -> dict[str, np.ndarray]:
        return {"charge": np.eye(self.dim, dtype=complex)}
