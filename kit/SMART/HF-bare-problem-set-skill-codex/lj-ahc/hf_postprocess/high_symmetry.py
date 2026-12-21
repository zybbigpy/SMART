from __future__ import annotations

import numpy as np


def mesh_band_path(
    eigenvalues: np.ndarray,
    nk: int,
    b_vectors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[float], list[str]]:
    """Mesh momenta on Gamma-K-M-Gamma with their saved HF eigenvalues.

    The converged mean field is a single-particle Hamiltonian defined on the
    mesh; the plotted bands are exactly its saved spectrum there and the mean
    field is never re-evaluated off the mesh.  In the 60-degree
    (G1, G2) basis K = (G1 + G2)/3 and M = G1/2, so the path needs nk
    divisible by 6.  The abscissa is the physical path length in 1/a.
    """
    if nk % 6:
        raise ValueError("Gamma-K-M-Gamma needs nk divisible by 6")
    g1, g2 = np.asarray(b_vectors, dtype=float)
    corners = [(0, 0), (nk // 3, nk // 3), (nk // 2, 0), (0, 0)]
    labels = [r"$\Gamma$", "K", "M", r"$\Gamma$"]
    s, evals, ticks, s0 = [], [], [0.0], 0.0
    for (i1, j1), (i2, j2) in zip(corners[:-1], corners[1:]):
        di, dj = i2 - i1, j2 - j1
        g = int(np.gcd(abs(di), abs(dj)))
        length = np.linalg.norm((di * g1 + dj * g2) / (g * nk))
        for t in range(g):
            i, j = i1 + t * di // g, j1 + t * dj // g
            s.append(s0 + t * length)
            evals.append(eigenvalues[(i % nk) * nk + (j % nk)])
        s0 += g * length
        ticks.append(s0)
    s.append(s0)
    evals.append(eigenvalues[0])
    return np.array(s), np.array(evals), ticks, labels
