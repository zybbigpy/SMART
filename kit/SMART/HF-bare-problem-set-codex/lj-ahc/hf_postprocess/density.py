from __future__ import annotations

import numpy as np


def q_set(g_integer: np.ndarray) -> np.ndarray:
    """All distinct transfers Q = G_a - G_b as integer m-pairs, [Nq, 2]."""
    m = [tuple(int(x) for x in row) for row in np.asarray(g_integer, dtype=int)]
    diffs = {(ma[0] - mb[0], ma[1] - mb[1]) for ma in m for mb in m}
    return np.array(sorted(diffs), dtype=int)


def g_translations(qm: np.ndarray, g_integer: np.ndarray) -> np.ndarray:
    """G-level translation masks t[Q,j,i] = 1 when G_j = G_i + Q."""
    m = np.asarray(g_integer, dtype=int)
    index = {tuple(mi): i for i, mi in enumerate(m)}
    t = np.zeros((len(qm), len(m), len(m)))
    for iq, q in enumerate(np.asarray(qm, dtype=int)):
        for i, mi in enumerate(m):
            j = index.get((mi[0] + q[0], mi[1] + q[1]))
            if j is not None:
                t[iq, j, i] = 1.0
    return t


def spinor_overlaps(active_wavefunctions: np.ndarray) -> np.ndarray:
    """so[p,a,b] = phi_{k_p+G_a}^dag phi_{k_p+G_b} from the cache columns.

    The frozen cache stores psi[p, 2*a + s, a] = phi_{k_p+G_a}[s], so the
    two-component spinor of active state a sits in its own G-major row block.
    """
    psi = np.asarray(active_wavefunctions, dtype=complex)
    na = psi.shape[2]
    if psi.shape[1] != 2 * na:
        raise ValueError("cache psi must have the (G, spinor) G-major layout")
    a_index = np.arange(na)
    ph = np.stack([psi[:, 2 * a_index, a_index], psi[:, 2 * a_index + 1, a_index]], axis=-1)
    return np.einsum("pas,pbs->pab", ph.conj(), ph, optimize=True)


def density_fourier(
    rho: np.ndarray,
    active_wavefunctions: np.ndarray,
    g_integer: np.ndarray,
    cell_area: float,
) -> tuple[np.ndarray, np.ndarray]:
    """N_Q = sum_p Tr(Fd[p,Q] rho[p]) and density Fourier c_Q = N_Q/(Nk A_uc).

    Recomputed from the saved physical density and the frozen single-particle
    cache; reported observables are never reused.  c_0 A_uc is the electron
    number per emergent cell and n(r) = sum_Q Re[c_Q exp(i Q.r)].
    """
    qm = q_set(g_integer)
    tg = g_translations(qm, g_integer)
    so = spinor_overlaps(active_wavefunctions)
    n_q = np.einsum("qab,pab,pba->q", tg, so, np.asarray(rho, dtype=complex),
                    optimize=True)
    return qm, n_q / (rho.shape[0] * cell_area)


def real_space_density(
    qm: np.ndarray,
    c_q: np.ndarray,
    b_vectors: np.ndarray,
    *,
    half_width: float,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """n(r) on a centered square window of half-width in units of a."""
    b = np.asarray(b_vectors, dtype=float)
    qs = np.asarray(qm, dtype=float) @ b
    xs = np.linspace(-half_width, half_width, grid_size)
    x, y = np.meshgrid(xs, xs, indexing="xy")
    n_r = np.zeros_like(x)
    for q, c in zip(qs, c_q):
        n_r += np.real(c * np.exp(1j * (q[0] * x + q[1] * y)))
    return xs, n_r
