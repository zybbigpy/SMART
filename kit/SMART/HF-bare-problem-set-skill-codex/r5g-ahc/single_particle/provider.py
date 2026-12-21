"""R5G single-particle provider for the bare benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
HOPPING_TABLE = ROOT / "data" / "sk-5L-0GPa-HmnR.npy"

from .geometry import (
    hex_shell_indices,
    reciprocal_vectors,
    row_major_kmesh,
)
from .r5g_model import (
    BASIS_LABELS,
    DFIELD_ORBITAL_WEIGHTS,
    N_ORBITALS,
    R5GStructure,
    validate_hamiltonian,
    validate_hopping_data,
)


def _add_dfield(dfield: float) -> np.ndarray:
    return np.diag(DFIELD_ORBITAL_WEIGHTS * dfield).astype(np.complex128)


def _add_isp(norbits: int, nlayers: int, dfield: float) -> np.ndarray:
    visp = 5e-3 * dfield
    isp = np.zeros((norbits, norbits), dtype=np.complex128)
    for layer in range(nlayers):
        value = visp * (nlayers - (layer + 1) / 2)
        isp[2 * layer, 2 * layer] = value
        isp[2 * layer + 1, 2 * layer + 1] = value
    return isp


def _add_t2(norbits: int, nlayers: int) -> np.ndarray:
    t2 = -7e-3
    matrix = np.zeros((norbits, norbits), dtype=np.complex128)
    for layer in range(nlayers - 2):
        matrix[2 * layer + 1, 2 * layer + 4] = t2
        matrix[2 * layer + 4, 2 * layer + 1] = t2
    return matrix


def _make_hamk_tb(graphene, kvec_ang_inv: np.ndarray, hmn_r: np.ndarray, onsite: np.ndarray) -> np.ndarray:
    hamk = np.zeros((graphene.norbits, graphene.norbits), dtype=np.complex128)
    for data in hmn_r:
        m = int(data[0])
        n = int(data[1])
        x = data[2]
        y = data[3]
        hopping = data[5]
        r_vec = x * graphene.Lm1 + y * graphene.Lm2
        hamk[m, n] += np.exp(1j * np.dot(kvec_ang_inv, r_vec)) * hopping
    hamk += onsite
    validate_hamiltonian(hamk)
    return hamk


def _microscopic_labels(g_indices: list[tuple[int, int]]) -> list[dict]:
    labels = []
    for valley in ("K1", "K2"):
        for g in g_indices:
            for spin in ("up", "down"):
                for orbital, name in enumerate(BASIS_LABELS):
                    labels.append(
                        {
                            "valley": valley,
                            "G": tuple(int(x) for x in g),
                            "physical_spin": spin,
                            "layer": orbital // 2 + 1,
                            "sublattice": name[-1],
                            "orbital": name,
                        }
                    )
    return labels


def _active_labels(conduction_bands: int) -> list[dict]:
    labels = []
    for valley in ("K1", "K2"):
        for spin in ("up", "down"):
            for band in range(conduction_bands):
                labels.append(
                    {
                        "valley": valley,
                        "physical_spin": spin,
                        "projected_conduction_band": band,
                    }
                )
    return labels


def _sewing_matrix(g_indices: list[tuple[int, int]], shift: tuple[int, int]) -> np.ndarray:
    """Boundary sewing for the folded microscopic G basis.

    The finite 19-vector cutoff is not closed under reciprocal translations;
    rows whose shifted source lies outside the cutoff remain zero.
    """

    labels = _microscopic_labels(g_indices)
    lookup = {
        (label["valley"], label["G"], label["physical_spin"], label["orbital"]): idx
        for idx, label in enumerate(labels)
    }
    sewing = np.zeros((len(labels), len(labels)), dtype=complex)
    for row, label in enumerate(labels):
        source_g = (label["G"][0] + shift[0], label["G"][1] + shift[1])
        source = lookup.get(
            (
                label["valley"],
                source_g,
                label["physical_spin"],
                label["orbital"],
            )
        )
        if source is not None:
            sewing[row, source] = 1.0
    return sewing


def _folded_valley_eigensystem(
    graphene,
    valley_center: np.ndarray,
    mini_k_ang_inv: np.ndarray,
    g_cart_ang_inv: np.ndarray,
    hmn_r: np.ndarray,
    onsite: np.ndarray,
    conduction_bands: int,
) -> tuple[np.ndarray, np.ndarray]:
    blocks = []
    for g_vec in g_cart_ang_inv:
        blocks.append(_make_hamk_tb(graphene, valley_center + mini_k_ang_inv + g_vec, hmn_r, onsite))
    h_folded = np.zeros((len(blocks) * N_ORBITALS, len(blocks) * N_ORBITALS), dtype=np.complex128)
    for index, block in enumerate(blocks):
        start = index * N_ORBITALS
        h_folded[start : start + N_ORBITALS, start : start + N_ORBITALS] = block
    energies, vectors = np.linalg.eigh(h_folded)
    conduction_start = len(blocks) * (N_ORBITALS // 2)
    selected = slice(conduction_start, conduction_start + conduction_bands)
    return energies[selected], vectors[:, selected]


def build(config, *, k_fractional=None):
    """Return the folded single-particle Hamiltonian and Bloch states."""

    graphene = R5GStructure(
        layer_count=config.layer_count,
        pressure_gpa=config.pressure_gpa,
    )
    hmn_r = np.load(HOPPING_TABLE)
    validate_hopping_data(hmn_r)
    onsite = (
        _add_dfield(config.displacement_u_ev)
        + _add_isp(graphene.norbits, graphene.num_layers, config.displacement_u_ev)
        + _add_t2(graphene.norbits, graphene.num_layers)
    )
    g_indices = hex_shell_indices(2)
    nb = int(config.conduction_bands)
    g_cart_ang_inv = 0.1 * reciprocal_vectors(g_indices, config.b_vectors_nm_inv)
    if k_fractional is None:
        k_fractional, mini_k_cart_nm_inv = row_major_kmesh(config)
    else:
        k_fractional = np.asarray(k_fractional, dtype=float)
        mini_k_cart_nm_inv = k_fractional @ config.b_vectors_nm_inv
    mini_k_cart_ang_inv = 0.1 * mini_k_cart_nm_inv
    valley_centers = {
        "K1": graphene.high_symm_pnts["k1"],
        "K2": graphene.high_symm_pnts["k2"],
    }
    nk = len(mini_k_cart_ang_inv)
    active = _active_labels(nb)
    micro = _microscopic_labels(g_indices)
    h0 = np.zeros((nk, len(active), len(active)), dtype=np.complex128)
    psi = np.zeros((nk, len(micro), len(active)), dtype=np.complex128)
    valley_index = {"K1": 0, "K2": 1}
    for ik, mini_k in enumerate(mini_k_cart_ang_inv):
        for valley, center in valley_centers.items():
            energies, vectors = _folded_valley_eigensystem(
                graphene, center, mini_k, g_cart_ang_inv, hmn_r, onsite, nb
            )
            valley_id = valley_index[valley]
            for spin in range(2):
                a0 = (valley_id * 2 + spin) * nb
                h0[ik, a0 : a0 + nb, a0 : a0 + nb] = np.diag(energies)
                for g_index in range(len(g_indices)):
                    source = slice(g_index * N_ORBITALS, (g_index + 1) * N_ORBITALS)
                    m0 = ((valley_id * len(g_indices) + g_index) * 2 + spin) * N_ORBITALS
                    psi[ik, m0 : m0 + N_ORBITALS, a0 : a0 + nb] = vectors[source]
    return {
        "h0": h0,
        "psi": psi,
        "active_labels": active,
        "microscopic_labels": micro,
        "sewing_x": _sewing_matrix(g_indices, (1, 0)),
        "sewing_y": _sewing_matrix(g_indices, (0, 1)),
        "metadata": {
            "single_particle_source": "single_particle/r5g_model.py",
            "hopping_table": "single_particle/data/sk-5L-0GPa-HmnR.npy",
            "folded_plane_waves": len(g_indices),
            "physical_spins": 2,
            "graphene_k_unit": "1/angstrom",
            "mini_k_converted_from_nm^-1_to_angstrom^-1": True,
            "valley_centers": {key: value.tolist() for key, value in valley_centers.items()},
            "conduction_selection": f"global folded eigenvalue indices 95:{95 + nb} per valley",
        },
    }
