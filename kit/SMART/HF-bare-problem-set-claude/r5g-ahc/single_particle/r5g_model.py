from __future__ import annotations

import numpy as np


LAYER_COUNT = 5
SUBLATTICES_PER_LAYER = 2
N_ORBITALS = LAYER_COUNT * SUBLATTICES_PER_LAYER
BASIS_LABELS = tuple(
    f"L{layer}{sublattice}"
    for layer in range(1, LAYER_COUNT + 1)
    for sublattice in ("A", "B")
)
DFIELD_ORBITAL_WEIGHTS = np.repeat(
    np.arange(LAYER_COUNT, dtype=float) - (LAYER_COUNT - 1) / 2,
    SUBLATTICES_PER_LAYER,
)


class R5GStructure:
    """Minimal five-layer ABC lattice data required by the tight-binding model."""

    def __init__(
        self,
        *,
        layer_count: int = LAYER_COUNT,
        pressure_gpa: float = 0.0,
        lattice_constant_angstrom: float = 2.47,
    ) -> None:
        if int(layer_count) != LAYER_COUNT:
            raise ValueError(f"R5G requires exactly {LAYER_COUNT} layers")
        if not np.isclose(float(pressure_gpa), 0.0):
            raise ValueError("The supplied hopping table is fixed to zero pressure")

        self.num_layers = LAYER_COUNT
        self.norbits = N_ORBITALS
        a = float(lattice_constant_angstrom)
        self.Lm1 = np.array([0.0, -a])
        self.Lm2 = np.array([0.5 * np.sqrt(3.0) * a, 0.5 * a])

        real_lattice = np.stack([self.Lm1, self.Lm2])
        reciprocal = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        g1, g2 = reciprocal
        self.high_symm_pnts = {
            "k1": (g1 + g2) / 3.0,
            "k2": (2.0 * g1 - g2) / 3.0,
        }


def validate_hopping_data(hopping_data: np.ndarray) -> None:
    if hopping_data.ndim != 2 or hopping_data.shape[1] != 6:
        raise ValueError(
            "Hopping data must have columns [m, n, Rx, Ry, Rz, hopping]"
        )
    orbital_indices = hopping_data[:, :2]
    if not np.allclose(orbital_indices, np.rint(orbital_indices)):
        raise ValueError("Hopping-table orbital indices must be integers")
    if np.any(orbital_indices < 0) or np.any(orbital_indices >= N_ORBITALS):
        raise ValueError(
            f"Hopping-table orbital indices must lie in [0, {N_ORBITALS})"
        )


def validate_hamiltonian(hamiltonian: np.ndarray) -> None:
    if hamiltonian.shape != (N_ORBITALS, N_ORBITALS):
        raise ValueError(
            f"Expected a {(N_ORBITALS, N_ORBITALS)} Hamiltonian, "
            f"received {hamiltonian.shape}"
        )
    if not np.allclose(hamiltonian, hamiltonian.conj().T):
        raise ValueError("The single-particle Hamiltonian is not Hermitian")
