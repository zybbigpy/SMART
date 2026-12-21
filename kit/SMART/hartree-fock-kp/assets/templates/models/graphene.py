from __future__ import annotations

import numpy as np


sigma_0 = np.eye(2, dtype=complex)
sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)


def block_diag(*blocks: np.ndarray) -> np.ndarray:
    size = sum(block.shape[0] for block in blocks)
    out = np.zeros((size, size), dtype=complex)
    cursor = 0
    for block in blocks:
        n = block.shape[0]
        out[cursor : cursor + n, cursor : cursor + n] = block
        cursor += n
    return out


class GrapheneRhombohedralModel:
    name = "rhombohedral_graphene"

    def __init__(self, layers: int = 3):
        self.layers = layers
        self.dim = 8 * layers
        self.basis = self._basis()
        self.a = 2.46
        self.k_point = np.array([4.0 * np.pi / (3.0 * self.a), 0.0])

    def _basis(self) -> list[str]:
        labels = []
        for spin in ["up", "down"]:
            for valley in ["K", "Kp"]:
                for layer in range(1, self.layers + 1):
                    labels.extend([f"{valley}_{spin}_A{layer}", f"{valley}_{spin}_B{layer}"])
        return labels

    def swmc_params(self, params: dict) -> dict:
        defaults = {
            "gamma0": 3.1,
            "gamma1": 0.38,
            "gamma2": -0.015,
            "gamma3": -0.29,
            "gamma4": -0.141,
            "delta": -0.0105,
            "U2": -0.0023,
        }
        defaults.update(params.get("swmc", {}))
        return defaults

    def fq(self, kx: float, ky: float) -> complex:
        a = self.a
        return np.exp(1j * ky * a / np.sqrt(3.0)) + 2.0 * np.exp(
            -1j * ky * a / (2.0 * np.sqrt(3.0))
        ) * np.cos(kx * a / 2.0)

    def n_layer_hamiltonian(self, k: np.ndarray, valley: int, u_field: float, params: dict) -> np.ndarray:
        p = self.swmc_params(params)
        qx, qy = k + valley * self.k_point
        f_val = self.fq(qx, qy)
        f_conj = np.conjugate(f_val)
        n_layer = self.layers
        h = np.zeros((2 * n_layer, 2 * n_layer), dtype=complex)
        layer_potentials = np.linspace(u_field / 2.0, -u_field / 2.0, n_layer)

        for layer in range(n_layer):
            i_a = 2 * layer
            i_b = 2 * layer + 1
            delta_a = p["delta"] if layer > 0 else 0.0
            delta_b = p["delta"] if layer < n_layer - 1 else 0.0
            if layer > 0:
                delta_a += p["U2"]
            if layer < n_layer - 1:
                delta_b += p["U2"]

            h[i_a, i_a] = layer_potentials[layer] + delta_a
            h[i_b, i_b] = layer_potentials[layer] + delta_b
            h[i_a, i_b] = -p["gamma0"] * f_val
            h[i_b, i_a] = -p["gamma0"] * f_conj

            if layer < n_layer - 1:
                j_a = 2 * (layer + 1)
                j_b = 2 * (layer + 1) + 1
                h[i_b, j_a] = p["gamma1"]
                h[j_a, i_b] = p["gamma1"]
                h[i_a, j_b] = -p["gamma3"] * f_conj
                h[j_b, i_a] = np.conjugate(h[i_a, j_b])
                h[i_a, j_a] = -p["gamma4"] * f_val
                h[j_a, i_a] = np.conjugate(h[i_a, j_a])
                h[i_b, j_b] = -p["gamma4"] * f_val
                h[j_b, i_b] = np.conjugate(h[i_b, j_b])
        return h

    def h0(self, k: np.ndarray, params: dict) -> np.ndarray:
        u_field = float(params.get("U_field", params.get("U_eV", 0.0)))
        h_k = self.n_layer_hamiltonian(k, valley=1, u_field=u_field, params=params)
        h_kp = self.n_layer_hamiltonian(k, valley=-1, u_field=u_field, params=params)
        return block_diag(h_k, h_kp, h_k.copy(), h_kp.copy())

    def kmesh(self, params: dict) -> np.ndarray:
        mesh = params.get("mesh", {})
        nk = int(mesh.get("nk", 31))
        cutoff = float(mesh.get("cutoff", 0.18 / self.a))
        grid = np.linspace(-cutoff, cutoff, nk)
        points = []
        for kx in grid:
            for ky in grid:
                if np.linalg.norm([kx, ky]) <= cutoff:
                    points.append([kx, ky])
        return np.array(points, dtype=float)

    def kmesh_weights(self, params: dict) -> np.ndarray:
        mesh = params.get("mesh", {})
        nk = int(mesh.get("nk", 31))
        cutoff = float(mesh.get("cutoff", 0.18 / self.a))
        if nk < 2 or not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("Use nk >= 2 and a finite positive cutoff")
        dk = 2 * cutoff / (nk - 1)
        # Disk-mask boundary error is assessed by mesh/cutoff refinement.
        return np.full(len(self.kmesh(params)), dk**2 / (2 * np.pi)**2)

    def cnp_electrons(self, num_k: int, params: dict) -> int:
        return 4 * self.layers * num_k

    def seed_orders(self, params: dict) -> dict[str, np.ndarray]:
        s0, sz = sigma_0, sigma_z
        tau0, taux, tauz = sigma_0, sigma_x, sigma_z
        internal = np.eye(2 * self.layers, dtype=complex)
        zero = np.zeros((2, 2), dtype=complex)
        return {
            "symmetric": np.kron(zero, np.kron(zero, internal)),
            "vp": np.kron(s0, np.kron(tauz, internal)),
            "sp": np.kron(sz, np.kron(tau0, internal)),
            "svl": np.kron(sz, np.kron(tauz, internal)),
            "ivc_ss": np.kron(s0, np.kron(taux, internal)),
            "ivc_st": np.kron(sz, np.kron(taux, internal)),
        }

    def observables(self, params: dict) -> dict[str, np.ndarray]:
        return self.seed_orders(params)

    def enforce_density_symmetry(self, density: np.ndarray, kmesh: np.ndarray, params: dict) -> np.ndarray:
        return density
