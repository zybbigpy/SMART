from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..lattice import FoldedBasis, hex_g_list, make_folded_basis, parallelogram_kmesh, reciprocal_lattice_2d


Array = np.ndarray


PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


@dataclass
class WignerCrystalParams:
    """Minimal parameters for a full plane-wave density-wave example."""

    ls_angstrom: float = 100.0
    epsilon: float = 4.0
    effective_mass: float = 1.3
    g_shell: int = 1
    nk: int = 2
    internal_dim: int = 2
    screening_length: float = 400.0
    q0_value: float = 0.0
    seed_potential: float = 0.1
    wc_rescale_ls: bool = True


class WignerCrystalModel:
    """Small full plane-wave model with parabolic blocks and WC seed order."""

    hbar2_over_2m_eva2 = 3.8097
    ev_joule = 1.60217733e-19
    eps0_si = 8.854187817e-12

    def __init__(self, params: WignerCrystalParams):
        self.params = params
        self.ls = params.ls_angstrom / np.sqrt(2.0) if params.wc_rescale_ls else params.ls_angstrom
        gmag = 4.0 * np.pi / (np.sqrt(3.0) * self.ls)
        self.g1 = gmag * np.array([0.5, np.sqrt(3.0) / 2.0])
        self.g2 = gmag * np.array([0.5, -np.sqrt(3.0) / 2.0])
        self.g3 = -(self.g1 + self.g2)
        self.l1, self.l2 = reciprocal_lattice_2d(self.g1, self.g2)
        self.cell_area = np.sqrt(3.0) * self.ls**2 / 2.0
        self.u0 = 0.5 * self.ev_joule / self.eps0_si / params.epsilon * 1.0e10 / self.cell_area

    def make_basis(self) -> FoldedBasis:
        # hex_g_list expects the 60-degree pair whose first shell includes g1, g2, and -(g1+g2).
        g_vectors, g_coeffs = hex_g_list(self.params.g_shell, self.g1, -self.g2)
        return make_folded_basis(
            g_vectors=g_vectors,
            internal_dim=self.params.internal_dim,
            # q_vectors default: all distinct G_i - G_j (exact truncated-basis contraction).
            g_coeffs=g_coeffs,
        )

    def kmesh(self) -> Array:
        return parallelogram_kmesh(self.params.nk, self.params.nk, self.g1, self.g2)

    def h0_internal(self, k_plus_g: Array) -> Array:
        kinetic = self.hbar2_over_2m_eva2 / self.params.effective_mass * float(np.dot(k_plus_g, k_plus_g))
        return kinetic * np.eye(self.params.internal_dim, dtype=complex)

    def h0(self, k: Array, basis: FoldedBasis) -> Array:
        h = np.zeros((basis.dim, basis.dim), dtype=complex)
        for ig, gvec in enumerate(basis.g_vectors):
            block = self.h0_internal(k + gvec)
            start = ig * basis.internal_dim
            stop = start + basis.internal_dim
            h[start:stop, start:stop] = block
        return h

    def coulomb(self, q: Array) -> float:
        norm_q = float(np.linalg.norm(q))
        if norm_q < 1e-12:
            return float(self.params.q0_value)
        return float(np.tanh(norm_q * self.params.screening_length) / norm_q * self.u0)

    def wc_order_matrix(self, basis: FoldedBasis) -> Array:
        if basis.internal_dim != 2:
            raise ValueError("The example WC seed uses a two-component internal basis.")
        h = np.zeros((basis.dim, basis.dim), dtype=complex)
        first_harmonics = [self.g1, self.g2, self.g3]
        for i, gi in enumerate(basis.g_vectors):
            for j, gj in enumerate(basis.g_vectors):
                diff = gi - gj
                if any(np.allclose(diff, g, atol=1e-9) for g in first_harmonics):
                    block = self.params.seed_potential * PAULI_Z
                elif any(np.allclose(diff, -g, atol=1e-9) for g in first_harmonics):
                    block = self.params.seed_potential * PAULI_Z
                else:
                    continue
                row = i * basis.internal_dim
                col = j * basis.internal_dim
                h[row : row + basis.internal_dim, col : col + basis.internal_dim] = block
        return 0.5 * (h + h.conj().T)

    def metadata(self) -> dict[str, float]:
        return {
            "ls_angstrom": float(self.ls),
            "cell_area_angstrom2": float(self.cell_area),
            "epsilon": float(self.params.epsilon),
            "effective_mass": float(self.params.effective_mass),
        }

    def seed_density(self, name: str, basis: FoldedBasis, kmesh: Array) -> Array | None:
        if name.lower() in {"none", "symmetric", "fl"}:
            return None
        if name.lower() in {"wc", "wigner", "wigner-crystal"}:
            seed = self.wc_order_matrix(basis)
            return np.broadcast_to(seed, (len(kmesh), basis.dim, basis.dim)).copy()
        raise ValueError(f"Unknown seed '{name}'.")
