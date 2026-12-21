from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .lattice import FoldedBasis


Array = np.ndarray


class FoldedPWModel(Protocol):
    def h0(self, k: Array, basis: FoldedBasis) -> Array:
        ...

    def coulomb(self, q: Array) -> float:
        """Per-cell coupling V_bare(q)/A_uc. solve_scf supplies 1/Nk."""
        ...


@dataclass
class HFResult:
    h0: Array
    hmf: Array
    hartree: Array
    fock: Array
    density: Array
    eigenvalues: Array
    occupations: Array
    chemical_potential: float
    total_electrons: float
    energy_sum: float
    energy_per_particle: float
    converged: bool
    iterations: int
    history: list[dict[str, float]]
    hmf_used: Array | None = None  # Generates density/eigenvalues; hmf is rebuilt.


def hermitize(mat: Array) -> Array:
    return 0.5 * (mat + mat.conj().T)


def hermitize_stack(mats: Array) -> Array:
    return 0.5 * (mats + np.swapaxes(mats.conj(), -1, -2))


def diagonalize_stack(hams: Array) -> tuple[Array, Array]:
    evals = []
    evecs = []
    for ik, ham in enumerate(hams):
        vals, vecs = np.linalg.eigh(hermitize(ham))
        assert_eigenvector_normalization(vecs, label=f"np.linalg.eigh(H[{ik}])")
        evals.append(vals)
        evecs.append(vecs)
    return np.array(evals), np.array(evecs)


def assert_eigenvector_normalization(
    evecs: Array,
    atol: float = 1e-10,
    *,
    label: str = "np.linalg.eigh eigenvectors",
) -> None:
    """Require normalized eigenvectors before constructing density matrices."""

    evecs = np.asarray(evecs)
    if evecs.ndim == 2:
        evecs = evecs[None, ...]
    for ik in range(len(evecs)):
        if not np.all(np.isfinite(evecs[ik])):
            raise ValueError(
                f"{label} contains non-finite values at k-index {ik}. The current "
                "NumPy/LAPACK environment is not trustworthy for Hartree-Fock "
                "density construction."
            )
        overlap = np.einsum("ia,ib->ab", evecs[ik].conj(), evecs[ik], optimize=True)
        err = float(np.max(np.abs(overlap - np.eye(overlap.shape[0]))))
        if not np.isfinite(err) or err > atol:
            raise ValueError(
                f"{label} failed U^dagger U = I normalization at k-index {ik}: "
                f"max error {err:.3e}. The current NumPy/LAPACK environment is "
                "not trustworthy for Hartree-Fock density construction."
            )


def occupations_zero_temperature(
    evals: Array,
    total_electrons: float,
    degeneracy_tol: float = 1e-10,
) -> tuple[Array, float]:
    """Globally fill states, fractionally filling a degenerate boundary."""

    flat = np.asarray(evals, dtype=float).reshape(-1)
    nstates = flat.size
    if total_electrons < -1e-12 or total_electrons > nstates + 1e-12:
        raise ValueError(f"total_electrons={total_electrons} outside [0, {nstates}]")
    if total_electrons <= 1e-12:
        return np.zeros_like(evals, dtype=float), float(np.min(flat))
    if total_electrons >= nstates - 1e-12:
        return np.ones_like(evals, dtype=float), float(np.max(flat))

    order = np.argsort(flat)
    sorted_vals = flat[order]
    boundary_index = int(np.floor(total_electrons - 1e-12))
    boundary_energy = sorted_vals[boundary_index]
    below = flat < boundary_energy - degeneracy_tol
    degenerate = np.abs(flat - boundary_energy) <= degeneracy_tol
    remaining = float(total_electrons - np.count_nonzero(below))
    deg_count = int(np.count_nonzero(degenerate))
    if deg_count == 0:
        raise RuntimeError("Degenerate boundary detection failed.")
    occ_flat = np.zeros_like(flat, dtype=float)
    occ_flat[below] = 1.0
    occ_flat[degenerate] = remaining / deg_count

    next_index = min(boundary_index + 1, nstates - 1)
    mu = 0.5 * (boundary_energy + sorted_vals[next_index])
    return occ_flat.reshape(evals.shape), float(mu)


def density_from_eigh(evecs: Array, occupations: Array) -> Array:
    """Build rho = U occ U^dagger using the hartree-fock-kp convention."""

    evecs = np.asarray(evecs)
    occupations = np.asarray(occupations, dtype=float)
    if evecs.ndim == 2:
        return (evecs * occupations[None, :]) @ evecs.conj().T
    return np.array([density_from_eigh(u, f) for u, f in zip(evecs, occupations)])


def density_from_hamiltonian(
    hams: Array,
    total_electrons: float,
    degeneracy_tol: float = 1e-10,
) -> tuple[Array, float, Array, Array, Array]:
    evals, evecs = diagonalize_stack(hams)
    occ, mu = occupations_zero_temperature(evals, total_electrons, degeneracy_tol)
    rho = density_from_eigh(evecs, occ)
    return hermitize_stack(rho), mu, evals, evecs, occ


def assert_density_convention(evecs: Array, occupations: Array, rho: Array, atol: float = 1e-8) -> None:
    """Check rho @ u = u for occupied states and rho @ u = 0 for empty states."""

    for alpha, occ in enumerate(np.asarray(occupations)):
        if occ > 1.0 - atol:
            lhs = rho @ evecs[:, alpha]
            if not np.allclose(lhs, evecs[:, alpha], atol=atol):
                raise AssertionError("Density does not project onto an occupied eigenvector.")
        elif occ < atol:
            lhs = rho @ evecs[:, alpha]
            if not np.allclose(lhs, 0.0, atol=atol):
                raise AssertionError("Density has weight on an empty eigenvector.")


def electron_count(rho: Array) -> float:
    return float(np.real(np.trace(rho, axis1=-2, axis2=-1).sum()))


def density_fourier_components(density: Array, basis: FoldedBasis, norm: float = 1.0) -> Array:
    """Return n_Q = norm * sum_k Tr[rho(k) T_Q] in the standard convention."""

    return norm * np.einsum("kab,Qba->Q", density, basis.translations, optimize=True)


def trace_contract(left: Array, right: Array) -> complex:
    """Return sum_k Tr[left(k) right(k)] for standard rho convention."""

    return np.einsum("kmn,knm->", left, right, optimize=True)


def build_h0(model: FoldedPWModel, basis: FoldedBasis, kmesh: Array) -> Array:
    h0 = np.array([model.h0(k, basis) for k in kmesh], dtype=complex)
    if h0.shape != (len(kmesh), basis.dim, basis.dim):
        raise ValueError(f"H0 shape {h0.shape} does not match {(len(kmesh), basis.dim, basis.dim)}")
    return hermitize_stack(h0)


def build_vq_tensor(model: FoldedPWModel, basis: FoldedBasis, kmesh: Array) -> Array:
    nk = len(kmesh)
    nq = len(basis.q_vectors)
    vq = np.zeros((nk, nk, nq), dtype=float)
    for ik, k in enumerate(kmesh):
        for ip, p in enumerate(kmesh):
            for iq, q in enumerate(basis.q_vectors):
                vq[ik, ip, iq] = model.coulomb(p - k + q)
    return vq


def build_vq_hartree(model: FoldedPWModel, basis: FoldedBasis) -> Array:
    return np.array([model.coulomb(q) for q in basis.q_vectors], dtype=float)


def make_hartree(density: Array, basis: FoldedBasis, vq_hartree: Array, norm: float) -> tuple[Array, Array]:
    """Hartree term using n_Q = sum_k Tr[rho(k) T_Q]."""

    translations = basis.translations
    n_q = density_fourier_components(density, basis, norm=1.0)
    tdag = np.swapaxes(translations.conj(), -1, -2)
    h0 = np.einsum("Q,Q,Qab->ab", vq_hartree, n_q, tdag, optimize=True)
    hartree = np.broadcast_to(norm * h0, density.shape).copy()
    return hermitize_stack(hartree), norm * n_q


def translation_index_maps(basis: FoldedBasis) -> list[tuple[Array, Array]]:
    """Return sparse maps for T_Q with T_Q[out, in] = 1.

    Each pair is `(in_indices, out_indices)` for the nonzero entries of one
    translation matrix. The dense translation matrices remain the reference
    convention; these maps only avoid multiplying by their zero entries.
    """

    maps: list[tuple[Array, Array]] = []
    for t_q in basis.translations:
        out, inn = np.nonzero(np.abs(t_q) > 0.5)
        order = np.argsort(inn)
        maps.append((inn[order].astype(int), out[order].astype(int)))
    return maps


def make_hartree_sparse(density: Array, basis: FoldedBasis, vq_hartree: Array, norm: float) -> tuple[Array, Array]:
    """Sparse equivalent of `make_hartree`.

    Implements `H_H = norm sum_Q V(Q) n_Q T_Q^dagger` using the nonzero
    `G -> G + Q` translation map. Validate against `make_hartree` on a small
    system before relying on this optimized path.
    """

    n_q = density_fourier_components(density, basis, norm=1.0)
    h0 = np.zeros(density.shape[-2:], dtype=complex)
    for iq, (inn, out) in enumerate(translation_index_maps(basis)):
        if len(inn) == 0:
            continue
        h0[inn, out] += norm * vq_hartree[iq] * n_q[iq]
    hartree = np.broadcast_to(hermitize(h0), density.shape).copy()
    return hermitize_stack(hartree), norm * n_q


def make_fock(density: Array, basis: FoldedBasis, vq_tensor: Array, norm: float) -> Array:
    """Fock term: -norm sum_{p,Q} V(k,p,Q) T_Q^dagger rho(p) T_Q."""

    translations = basis.translations
    tdag = np.swapaxes(translations.conj(), -1, -2)
    fock = -norm * np.einsum(
        "kpQ,Qam,pmn,Qnb->kab",
        vq_tensor,
        tdag,
        density,
        translations,
        optimize=True,
    )
    return hermitize_stack(fock)


def make_fock_sparse(density: Array, basis: FoldedBasis, vq_tensor: Array, norm: float) -> Array:
    """Sparse equivalent of `make_fock`.

    Since `T_Q |G> = |G+Q>`, the block
    `(T_Q^dagger rho(p) T_Q)[G,G']` is `rho(p)[G+Q,G'+Q]` when both shifted
    basis states are inside the retained cutoff, and zero otherwise.
    """

    fock = np.zeros_like(density)
    for iq, (inn, out) in enumerate(translation_index_maps(basis)):
        if len(inn) == 0:
            continue
        shifted_density = density[:, out[:, None], out[None, :]]
        contribution = np.einsum("kp,pab->kab", vq_tensor[:, :, iq], shifted_density, optimize=True)
        fock[:, inn[:, None], inn[None, :]] -= norm * contribution
    return hermitize_stack(fock)


def dense_sparse_interaction_error(
    density: Array,
    basis: FoldedBasis,
    vq_hartree: Array,
    vq_tensor: Array,
    norm: float,
) -> dict[str, float]:
    """Return max-norm differences between dense and sparse interactions."""

    h_dense, n_dense = make_hartree(density, basis, vq_hartree, norm)
    h_sparse, n_sparse = make_hartree_sparse(density, basis, vq_hartree, norm)
    f_dense = make_fock(density, basis, vq_tensor, norm)
    f_sparse = make_fock_sparse(density, basis, vq_tensor, norm)
    return {
        "hartree_max_abs_diff": float(np.max(np.abs(h_dense - h_sparse))),
        "fock_max_abs_diff": float(np.max(np.abs(f_dense - f_sparse))),
        "nq_max_abs_diff": float(np.max(np.abs(n_dense - n_sparse))),
    }


def hf_energy(h0: Array, hint: Array, density: Array, outer_weight: float = 1.0) -> float:
    """Compute outer_weight * sum_k Tr[rho(k) (H0(k) + 1/2 Hint(k))]."""

    energy = trace_contract(density, h0 + 0.5 * hint)
    return float(np.real(outer_weight * energy))


def _prepare_seed(seed: Array, nk: int, dim: int) -> Array:
    seed = np.asarray(seed, dtype=complex)
    if seed.shape == (dim, dim):
        seed = np.broadcast_to(seed, (nk, dim, dim)).copy()
    if seed.shape != (nk, dim, dim):
        raise ValueError(f"seed shape {seed.shape} does not match {(nk, dim, dim)}")
    seed = hermitize_stack(seed)
    eye = np.eye(dim, dtype=complex)
    traces = np.trace(seed, axis1=-2, axis2=-1) / dim
    return seed - traces[:, None, None] * eye[None, :, :]


def anderson_mix(inputs: list, residuals: list, beta: float):
    """Anderson (Pulay) extrapolation of the fixed-point iteration x -> x + r(x).

    ``inputs`` are the last iterates, oldest first, and ``residuals`` their residuals
    r_i = F(x_i) - x_i. Returns the next input. The coefficients are real, so Hermitian
    inputs give a Hermitian result. With a single stored iterate this is plain mixing
    x + beta * r.
    """
    x, r = inputs[-1], residuals[-1]
    new = x + beta * r
    m = len(inputs) - 1
    if m < 1:
        return new
    dx = [inputs[i + 1] - inputs[i] for i in range(m)]
    dr = [residuals[i + 1] - residuals[i] for i in range(m)]
    gram = np.array([[float(np.vdot(a, b).real) for b in dr] for a in dr])
    scale = float(np.trace(gram)) / m
    if not scale > 0.0:
        return new
    rhs = np.array([float(np.vdot(a, r).real) for a in dr])
    gamma = np.linalg.lstsq(gram + 1.0e-12 * scale * np.eye(m), rhs, rcond=1.0e-10)[0]
    for g, a, b in zip(gamma, dx, dr):
        new = new - g * (a + beta * b)
    return new


def solve_scf(
    model: FoldedPWModel,
    basis: FoldedBasis,
    kmesh: Array,
    filling: float,
    max_iter: int = 50,
    mixing: float = 0.5,
    tol: float = 1e-8,
    seed: Array | None = None,
    seed_strength: float = 1e-3,
    degeneracy_tol: float = 1e-10,
    interaction_backend: str = "dense",
    acceleration: str = "none",
    anderson_history: int = 6,
) -> HFResult:
    """Run a small, readable folded plane-wave HF self-consistency loop.

    ``acceleration="anderson"`` extrapolates the mean-field Hamiltonian from the last
    ``anderson_history`` iterates, with ``mixing`` as the damping. Every density is still rebuilt
    from a Hermitian Hamiltonian, so it stays a physical projector. The default "none" is
    linear mixing of the density.
    """

    if not (0.0 < mixing <= 1.0):
        raise ValueError("mixing must be in (0, 1].")
    if acceleration not in {"none", "anderson"} or anderson_history < 1:
        raise ValueError("acceleration must be 'none' or 'anderson' and anderson_history >= 1.")
    if interaction_backend not in {"dense", "sparse"}:
        raise ValueError("interaction_backend must be 'dense' or 'sparse'.")
    kmesh = np.asarray(kmesh, dtype=float)
    nk = len(kmesh)
    total_electrons = float(filling * nk)
    norm = 1.0 / nk

    h0 = build_h0(model, basis, kmesh)
    vq_tensor = build_vq_tensor(model, basis, kmesh)
    vq_hartree = build_vq_hartree(model, basis)
    density, mu, evals, evecs, occupations = density_from_hamiltonian(
        h0, total_electrons, degeneracy_tol
    )

    if seed is not None and abs(seed_strength) > 0:
        density = hermitize_stack(density + seed_strength * _prepare_seed(seed, nk, basis.dim))

    converged = False
    history: list[dict[str, float]] = []
    previous_energy: float | None = None
    hartree = np.zeros_like(h0)
    fock = np.zeros_like(h0)
    hmf = h0.copy()
    field_inputs: list[Array] = []
    field_residuals: list[Array] = []
    field_input: Array | None = None  # the Hamiltonian whose occupied states are `density`
    best_delta, previous_delta, falling = np.inf, np.inf, 0

    for iteration in range(1, max_iter + 1):
        if interaction_backend == "sparse":
            hartree, _ = make_hartree_sparse(density, basis, vq_hartree, norm)
            fock = make_fock_sparse(density, basis, vq_tensor, norm)
        else:
            hartree, _ = make_hartree(density, basis, vq_hartree, norm)
            fock = make_fock(density, basis, vq_tensor, norm)
        hint = hartree + fock
        hmf = hermitize_stack(h0 + hint)
        new_density, mu, evals, evecs, occupations = density_from_hamiltonian(
            hmf, total_electrons, degeneracy_tol
        )
        density_delta = float(np.max(np.abs(new_density - density)))
        # Evaluate E[rho_in] with fields built from that same rho_in.
        diagnostic_energy = hf_energy(h0, hint, density, outer_weight=1.0)
        energy_delta = np.inf if previous_energy is None else abs(diagnostic_energy - previous_energy)
        history.append(
            {
                "iteration": float(iteration),
                "energy_sum": float(diagnostic_energy),
                "energy_delta": float(energy_delta),
                "density_delta": density_delta,
                "chemical_potential": float(mu),
                "electron_count": electron_count(new_density),
            }
        )
        if density_delta < tol and energy_delta < tol:
            density = new_density
            converged = True
            break
        if acceleration == "anderson":
            if field_input is None:
                field_input = hmf  # the seeded density has no parent Hamiltonian: one plain step
            else:
                field_inputs = (field_inputs + [field_input])[-(anderson_history + 1):]
                field_residuals = (field_residuals + [hmf - field_input])[-(anderson_history + 1):]
                falling = falling + 1 if density_delta < previous_delta else 0
                previous_delta = density_delta
                if density_delta > 3.0 * best_delta:
                    falling = 0  # the extrapolation left the basin
                best_delta = min(best_delta, density_delta)
                if falling < 3:
                    # Extrapolate only while the plain iteration is contracting. Near the
                    # uniform saddle point the residual first grows as the crystal develops;
                    # accelerating there would pull the solution back to the uniform state.
                    field_inputs, field_residuals = field_inputs[-1:], field_residuals[-1:]
                field_input = hermitize_stack(anderson_mix(field_inputs, field_residuals, mixing))
            density, mu, evals, evecs, occupations = density_from_hamiltonian(
                field_input, total_electrons, degeneracy_tol
            )
        else:
            density = hermitize_stack(mixing * new_density + (1.0 - mixing) * density)
        previous_energy = diagnostic_energy

    # Rebuild the final physical density and final interaction before reporting.
    if interaction_backend == "sparse":
        hartree, _ = make_hartree_sparse(density, basis, vq_hartree, norm)
        fock = make_fock_sparse(density, basis, vq_tensor, norm)
    else:
        hartree, _ = make_hartree(density, basis, vq_hartree, norm)
        fock = make_fock(density, basis, vq_tensor, norm)
    hmf = hermitize_stack(h0 + hartree + fock)
    hmf_used = hmf.copy()
    density, mu, evals, evecs, occupations = density_from_hamiltonian(
        hmf, total_electrons, degeneracy_tol
    )
    if interaction_backend == "sparse":
        hartree, _ = make_hartree_sparse(density, basis, vq_hartree, norm)
        fock = make_fock_sparse(density, basis, vq_tensor, norm)
    else:
        hartree, _ = make_hartree(density, basis, vq_hartree, norm)
        fock = make_fock(density, basis, vq_tensor, norm)
    hmf = hermitize_stack(h0 + hartree + fock)
    energy_sum = hf_energy(h0, hartree + fock, density, outer_weight=1.0)
    energy_per_particle = energy_sum / total_electrons if total_electrons else np.nan

    return HFResult(
        h0=h0,
        hmf=hmf,
        hartree=hartree,
        fock=fock,
        density=density,
        eigenvalues=evals,
        occupations=occupations,
        chemical_potential=float(mu),
        total_electrons=total_electrons,
        energy_sum=float(energy_sum),
        energy_per_particle=float(energy_per_particle),
        converged=converged,
        iterations=len(history),
        history=history,
        hmf_used=hmf_used,
    )
