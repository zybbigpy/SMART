from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class FoldedBasis:
    """Plane-wave basis |G_i, mu> with translation matrices T_Q."""

    g_vectors: Array
    internal_dim: int
    translations: Array
    q_vectors: Array
    g_coeffs: Array | None = None

    @property
    def num_g(self) -> int:
        return int(self.g_vectors.shape[0])

    @property
    def dim(self) -> int:
        return self.num_g * int(self.internal_dim)

    def flat_index(self, g_index: int, internal_index: int) -> int:
        return int(g_index) * int(self.internal_dim) + int(internal_index)


def cross2(a: Array, b: Array) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(a[0] * b[1] - a[1] * b[0])


def reciprocal_lattice_2d(a1: Array, a2: Array) -> tuple[Array, Array]:
    """Return reciprocal vectors b_i with a_i dot b_j = 2*pi delta_ij."""

    a1 = np.asarray(a1, dtype=float)
    a2 = np.asarray(a2, dtype=float)
    area = cross2(a1, a2)
    if abs(area) < 1e-14:
        raise ValueError("Direct lattice vectors are nearly collinear.")
    b1 = 2.0 * np.pi * np.array([a2[1], -a2[0]]) / area
    b2 = 2.0 * np.pi * np.array([-a1[1], a1[0]]) / area
    return b1, b2


def hex_g_list(shell: int, b1: Array, b2: Array) -> tuple[Array, Array]:
    """Return triangular/hexagonal reciprocal vectors up to a shell cutoff.

    The shell convention assumes the input primitive pair is the 60-degree
    pair whose first shell is +/-b1, +/-b2, and +/-(b1-b2). If a triangular
    real-space primitive gives reciprocal vectors b1,b2 at 120 degrees, call
    this as hex_g_list(shell, b1, -b2) or use triangular_reciprocal_shell.

    The shell condition max(|m|, |n|, |m+n|) <= shell gives 1, 7, 19, ...
    vectors for shell 0, 1, 2, ... . The first vector is always zero.
    """

    if shell < 0:
        raise ValueError("shell must be non-negative")
    b1 = np.asarray(b1, dtype=float)
    b2 = np.asarray(b2, dtype=float)
    coeffs: list[tuple[int, int]] = []
    for m in range(-shell, shell + 1):
        for n in range(-shell, shell + 1):
            if max(abs(m), abs(n), abs(m + n)) <= shell:
                coeffs.append((m, n))

    def sort_key(c: tuple[int, int]) -> tuple[float, int, int]:
        vec = c[0] * b1 + c[1] * b2
        return (float(np.dot(vec, vec)), c[0], c[1])

    coeffs = sorted(coeffs, key=sort_key)
    g_vectors = np.array([m * b1 + n * b2 for m, n in coeffs], dtype=float)
    g_coeffs = np.array(coeffs, dtype=int)
    return g_vectors, g_coeffs


def triangular_reciprocal_shell(shell: int, a1: Array, a2: Array) -> tuple[Array, Array, Array, Array]:
    """Return a triangular reciprocal shell from direct-space primitives.

    For the common direct lattice a1=(1,0), a2=(1/2,sqrt(3)/2),
    reciprocal_lattice_2d returns a 120-degree pair b1,b2. The hex shell uses
    the 60-degree pair g1=b1, g2=-b2.
    """

    b1, b2 = reciprocal_lattice_2d(a1, a2)
    g1 = b1
    g2 = -b2
    g_vectors, g_coeffs = hex_g_list(shell, g1, g2)
    return g_vectors, g_coeffs, g1, g2


def parallelogram_kmesh(n1: int, n2: int, b1: Array, b2: Array, centered: bool = False) -> Array:
    """Uniform folded kmesh in the parallelogram spanned by b1 and b2."""

    if n1 <= 0 or n2 <= 0:
        raise ValueError("n1 and n2 must be positive")
    b1 = np.asarray(b1, dtype=float)
    b2 = np.asarray(b2, dtype=float)
    points = []
    for i in range(n1):
        for j in range(n2):
            x = i / n1
            y = j / n2
            if centered:
                x -= 0.5
                y -= 0.5
            points.append(x * b1 + y * b2)
    return np.array(points, dtype=float)


def _find_vector_index(vectors: Array, target: Array, tol: float) -> int | None:
    delta = vectors - target[None, :]
    dist = np.linalg.norm(delta, axis=1)
    idx = int(np.argmin(dist))
    if dist[idx] <= tol:
        return idx
    return None


def g_difference_vectors(g_vectors: Array, tol: float = 1e-9) -> Array:
    """Return the distinct differences G_i - G_j of a retained G-list.

    This is the default Q set. The exact Hartree/Fock contraction in a
    truncated plane-wave basis needs every Q = G_i - G_j (Hartree couples
    G_i to G_j through n_Q; Fock needs rho_{G+Q,G'+Q} for every such Q).
    Restricting Q to the G-list itself is an extra interaction truncation.
    Duplicates are merged with a scale-relative tolerance; the set is closed
    under Q -> -Q, sorted by |Q|, and starts with Q = 0.
    """

    g_vectors = np.asarray(g_vectors, dtype=float)
    scale = max(1.0, float(np.max(np.linalg.norm(g_vectors, axis=1))))
    search_tol = tol * scale
    diffs = (g_vectors[:, None, :] - g_vectors[None, :, :]).reshape(-1, g_vectors.shape[1])
    norms = np.linalg.norm(diffs, axis=1)
    order = np.argsort(norms, kind="stable")
    kept: list[Array] = []
    kept_norms: list[float] = []
    for idx in order:
        vec, nrm = diffs[idx], norms[idx]
        duplicate = False
        for jdx in range(len(kept) - 1, -1, -1):
            if nrm - kept_norms[jdx] > search_tol:
                break
            if np.linalg.norm(kept[jdx] - vec) <= search_tol:
                duplicate = True
                break
        if not duplicate:
            kept.append(vec)
            kept_norms.append(float(nrm))
    q_vectors = np.array(kept, dtype=float)
    for qvec in q_vectors:
        if np.min(np.linalg.norm(q_vectors + qvec[None, :], axis=1)) > search_tol:
            raise ValueError("G-difference set is not closed under Q -> -Q.")
    return q_vectors


def make_translation_matrices(
    g_vectors: Array,
    internal_dim: int,
    q_vectors: Array | None = None,
    tol: float = 1e-9,
) -> Array:
    """Build T_Q with (T_Q)_{out,in} = delta_{G_out,G_in+Q}.

    The default Q set is all distinct differences G_i - G_j.
    """

    g_vectors = np.asarray(g_vectors, dtype=float)
    if q_vectors is None:
        q_vectors = g_difference_vectors(g_vectors, tol=tol)
    q_vectors = np.asarray(q_vectors, dtype=float)
    num_g = int(g_vectors.shape[0])
    dim = num_g * int(internal_dim)
    translations = np.zeros((len(q_vectors), dim, dim), dtype=complex)

    scale = max(1.0, float(np.max(np.linalg.norm(g_vectors, axis=1))))
    search_tol = tol * scale
    for iq, qvec in enumerate(q_vectors):
        for gin, gvec in enumerate(g_vectors):
            gout = _find_vector_index(g_vectors, gvec + qvec, search_tol)
            if gout is None:
                continue
            for mu in range(internal_dim):
                row = gout * internal_dim + mu
                col = gin * internal_dim + mu
                translations[iq, row, col] = 1.0
    return translations


def make_folded_basis(
    g_vectors: Array,
    internal_dim: int,
    q_vectors: Array | None = None,
    g_coeffs: Array | None = None,
    tol: float = 1e-9,
) -> FoldedBasis:
    """Construct a FoldedBasis and its dense translation matrices.

    By default q_vectors are all distinct differences G_i - G_j, which the
    exact truncated-basis Hartree/Fock contraction requires. Passing the
    G-list itself is an interaction truncation that must be declared.
    """

    g_vectors = np.asarray(g_vectors, dtype=float)
    if q_vectors is None:
        q_vectors = g_difference_vectors(g_vectors, tol=tol)
    q_vectors = np.asarray(q_vectors, dtype=float)
    translations = make_translation_matrices(g_vectors, internal_dim, q_vectors, tol=tol)
    return FoldedBasis(
        g_vectors=g_vectors,
        internal_dim=int(internal_dim),
        translations=translations,
        q_vectors=q_vectors,
        g_coeffs=None if g_coeffs is None else np.asarray(g_coeffs),
    )


def validate_translation_convention(basis: FoldedBasis, tol: float = 1e-9) -> float:
    """Return the largest error in the declared G -> G + Q convention."""

    max_error = 0.0
    for iq, qvec in enumerate(basis.q_vectors):
        t_q = basis.translations[iq]
        for gin, gvec in enumerate(basis.g_vectors):
            for mu in range(basis.internal_dim):
                col = gin * basis.internal_dim + mu
                rows = np.flatnonzero(np.abs(t_q[:, col]) > 0.5)
                if len(rows) == 0:
                    continue
                if len(rows) > 1:
                    raise ValueError("Translation column maps to more than one output state.")
                gout = int(rows[0]) // basis.internal_dim
                error = float(np.linalg.norm(basis.g_vectors[gout] - (gvec + qvec)))
                max_error = max(max_error, error)
    if max_error > tol * max(1.0, float(np.max(np.linalg.norm(basis.g_vectors, axis=1)))):
        raise ValueError(f"Translation convention error too large: {max_error}")
    return max_error
