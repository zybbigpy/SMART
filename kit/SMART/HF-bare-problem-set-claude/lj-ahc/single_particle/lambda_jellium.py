"""lambda-jellium single-particle model.

Soejima, Dong, Vishwanath & Parker, "lambda-Jellium Model for the Anomalous
Hall Crystal", PRL 135, 186505 (2025) / arXiv:2503.12704.

Continuum two-band one-body Hamiltonian (Eq. (4) of the paper) in jellium
units: length in a = 1/sqrt(pi rho), energy in Rydberg, so the density is
rho = 1/pi and k_F = 2.  At momentum q the kinetic matrix is

    h(q) = Delta * [[lbd^2 q^2, -lbd conj(q)], [-lbd q, 1]] + (q^2/rs^2) 1_2,

with q = q_x + i q_y.  Its lower band is exact for every Delta, with spinor
(Eq. (3))

    phi_q = (1, lbd q)^T / sqrt(1 + lbd^2 |q|^2),

energy q^2/rs^2 and Berry curvature Omega(q) = 2 lbd^2/(1 + lbd^2 q^2)^2.
Taking Delta -> infinity keeps only this lower band.  Two dimensionless
parameters: rs (scales the dispersion) and lbd (lambda, concentration of
Berry curvature; lbd = 0 is the standard spinless 2DEG).

Crystal setup: emergent triangular lattice with one electron per unit cell,
A_uc = pi.  Plane-wave set {k + G} truncated to the n_pw = 19 shortest G
(generated from |m1|, |m2| <= nG = 3; the 19 form the closed shells
|G|/|g1| in {0, 1, sqrt(3), 2}).  Per mini-BZ momentum k there are
2 x 19 = 38 microscopic (plane wave, spinor) states and 19 lower-band
states.

This module contains only the frozen one-body model and geometry.  The
many-body problem posed on top of it is defined by `problem.md` and is not
part of this package.
"""

from __future__ import annotations

import numpy as np

# ------------- triangular lattice, one electron per unit cell -------------
# Conventions of the paper's SM (App. B.1.1), with a = 1.

L = np.sqrt(2.0 * np.pi / np.sqrt(3.0))            # lattice constant
A1 = L * np.array([0.5, -np.sqrt(3.0) / 2.0])
A2 = L * np.array([0.5, np.sqrt(3.0) / 2.0])
G1 = (2.0 * np.pi / L) * np.array([1.0, -1.0 / np.sqrt(3.0)])
G2 = (2.0 * np.pi / L) * np.array([1.0, 1.0 / np.sqrt(3.0)])
A_UC = A1[0] * A2[1] - A1[1] * A2[0]               # = pi (density 1/pi)


def g_vectors(nG: int = 3, n_pw: int = 19) -> np.ndarray:
    """The n_pw shortest reciprocal vectors m1*G1 + m2*G2 with |m1|,|m2| <= nG.

    Returns [n_pw, 2], sorted by |G| with a stable sort.  Raises if n_pw
    would cut a shell of equal |G| in half (for nG=3, n_pw=19 the cut is
    between closed shells).
    """
    m = np.arange(-nG, nG + 1)
    m1, m2 = np.meshgrid(m, m, indexing="ij")
    g = m1.reshape(-1, 1) * G1 + m2.reshape(-1, 1) * G2
    norm2 = np.sum(g * g, axis=1)
    order = np.argsort(norm2, kind="stable")
    if norm2[order[n_pw]] - norm2[order[n_pw - 1]] < 1e-9:
        raise ValueError("n_pw cuts a |G| shell; use a closed-shell count")
    return g[order[:n_pw]]


def m_coordinates(vectors: np.ndarray) -> np.ndarray:
    """Integer (m1, m2) with v = m1*G1 + m2*G2; exact for lattice vectors."""
    basis = np.array([G1, G2]).T
    return np.rint(np.linalg.solve(basis, np.asarray(vectors).T)).astype(int).T


# ------------------------- single-particle model --------------------------

def spinor(q: np.ndarray, lbd: float) -> np.ndarray:
    """Lower-band spinor phi_q = (1, lbd*(qx + i qy)) / sqrt(1 + lbd^2 q^2).

    q has shape [..., 2]; returns [..., 2].  Smooth for all q, phi_0 = (1, 0).
    """
    q = np.asarray(q, dtype=float)
    qc = q[..., 0] + 1j * q[..., 1]
    norm = np.sqrt(1.0 + lbd**2 * np.abs(qc) ** 2)
    return np.stack([np.ones_like(qc), lbd * qc], axis=-1) / norm[..., None]


def h_two_band(q: np.ndarray, lbd: float, rs: float, Delta: float) -> np.ndarray:
    """Full 2x2 kinetic Hamiltonian at momentum q (before Delta -> infinity),

        Delta * [[lbd^2 q^2, -lbd conj(q)], [-lbd q, 1]] + (q^2/rs^2) * 1_2.

    phi_q is its lower eigenvector with eigenvalue exactly q^2/rs^2.
    """
    q = np.asarray(q, dtype=float)
    qc = q[..., 0] + 1j * q[..., 1]
    q2 = np.abs(qc) ** 2
    h = np.empty(q.shape[:-1] + (2, 2), dtype=complex)
    h[..., 0, 0] = Delta * lbd**2 * q2 + q2 / rs**2
    h[..., 0, 1] = -Delta * lbd * np.conj(qc)
    h[..., 1, 0] = -Delta * lbd * qc
    h[..., 1, 1] = Delta + q2 / rs**2
    return h


def berry_curvature(q: np.ndarray, lbd: float) -> np.ndarray:
    """Lower-band Berry curvature Omega(q) = 2 lbd^2 / (1 + lbd^2 q^2)^2."""
    q2 = np.sum(np.asarray(q, dtype=float) ** 2, axis=-1)
    return 2.0 * lbd**2 / (1.0 + lbd**2 * q2) ** 2


# ----------------------- lower-band folded quantities ----------------------

def h0(k: np.ndarray, gs: np.ndarray, rs: float) -> np.ndarray:
    """Folded lower-band kinetic Hamiltonian at mini-BZ momentum k.

    The Delta-part is exactly flat at zero in the lower band, so only the
    jellium dispersion survives: diag(|k+G_a|^2 / rs^2).  Shape
    [n_pw, n_pw], complex.
    """
    kg = k + gs
    return np.diag(np.sum(kg * kg, axis=1) / rs**2).astype(complex)


def psi(k: np.ndarray, gs: np.ndarray, lbd: float) -> np.ndarray:
    """Lower-band Bloch columns at mini-BZ momentum k, shape [2*n_pw, n_pw].

    Column a is the lower-band state at plane wave k + G_a in the
    microscopic basis mu = (G, spinor), flattened G-major:
        psi[2*i + s, a] = delta_{i a} * phi_{k+G_a}[s].
    Columns are orthonormal.
    """
    ph = spinor(k + gs, lbd)                       # [n_pw, 2]
    out = np.zeros((2 * len(gs), len(gs)), dtype=complex)
    for a in range(len(gs)):
        out[2 * a : 2 * a + 2, a] = ph[a]
    return out
