"""lambda-jellium single-particle provider for the bare benchmark."""

from __future__ import annotations

import numpy as np

from .geometry import SingleParticleConfig, row_major_kmesh
from .lambda_jellium import (
    A1,
    A2,
    A_UC,
    L,
    g_vectors,
    h0,
    m_coordinates,
    psi,
)

SPINOR_COMPONENTS = 2


def _active_labels(g_integer: np.ndarray) -> list[dict]:
    return [
        {
            "band": "lower",
            "plane_wave_G": (int(m1), int(m2)),
        }
        for m1, m2 in g_integer
    ]


def _microscopic_labels(g_integer: np.ndarray) -> list[dict]:
    labels = []
    for m1, m2 in g_integer:
        for component in range(SPINOR_COMPONENTS):
            labels.append(
                {
                    "plane_wave_G": (int(m1), int(m2)),
                    "spinor_component": component,
                }
            )
    return labels


def _sewing_matrix(g_integer: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """Boundary sewing for the folded microscopic (G, spinor) basis.

    sewing[row, source] = 1 when G_source = G_row + shift, tensored with the
    identity on the spinor component.  The finite 19-vector cutoff is not
    closed under reciprocal translations; rows whose shifted source lies
    outside the cutoff remain zero.
    """
    lookup = {tuple(int(x) for x in g): index for index, g in enumerate(g_integer)}
    count = len(g_integer)
    sewing_g = np.zeros((count, count), dtype=complex)
    for row, g in enumerate(g_integer):
        source = lookup.get((int(g[0]) + shift[0], int(g[1]) + shift[1]))
        if source is not None:
            sewing_g[row, source] = 1.0
    return np.kron(sewing_g, np.eye(SPINOR_COMPONENTS))


def build(config: SingleParticleConfig, *, k_fractional=None) -> dict:
    """Return the folded lower-band Hamiltonian and Bloch states."""

    gs = g_vectors(n_pw=config.plane_wave_count)
    g_integer = m_coordinates(gs)
    if k_fractional is None:
        k_fractional, k_cartesian = row_major_kmesh(config)
    else:
        k_fractional = np.asarray(k_fractional, dtype=float)
        k_cartesian = k_fractional @ config.b_vectors

    nk = len(k_cartesian)
    na = len(gs)
    h0_array = np.zeros((nk, na, na), dtype=complex)
    psi_array = np.zeros((nk, SPINOR_COMPONENTS * na, na), dtype=complex)
    for ik, k in enumerate(k_cartesian):
        h0_array[ik] = h0(k, gs, config.rs)
        psi_array[ik] = psi(k, gs, config.lbd)

    return {
        "h0": h0_array,
        "psi": psi_array,
        "active_labels": _active_labels(g_integer),
        "microscopic_labels": _microscopic_labels(g_integer),
        "sewing_x": _sewing_matrix(g_integer, (1, 0)),
        "sewing_y": _sewing_matrix(g_integer, (0, 1)),
        "g_integer": g_integer,
        "metadata": {
            "single_particle_source": "single_particle/lambda_jellium.py",
            "plane_wave_count": int(na),
            "spinor_components": SPINOR_COMPONENTS,
            "length_unit": "a = 1/sqrt(pi rho)",
            "energy_unit": "Ry",
            "cell_area": float(A_UC),
            "lattice_constant": float(L),
            "a_vectors": [A1.tolist(), A2.tolist()],
            "dispersion": "|k+G|^2 / rs^2 (the Delta-part is exactly flat at zero)",
            "spinor_gauge": "phi_q = (1, lbd*(qx + i qy)) / sqrt(1 + lbd^2 q^2)",
        },
    }
