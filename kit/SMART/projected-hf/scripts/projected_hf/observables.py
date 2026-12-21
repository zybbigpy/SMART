"""Generic projected-HF observables."""

from __future__ import annotations

import numpy as np

from .conventions import adjoint, hermiticity_error, trace_pair


Array = np.ndarray


def expectation(rho: Array, operator: Array, *, per_cell: bool = True) -> complex:
    rho = np.asarray(rho)
    operator = np.asarray(operator, dtype=complex)
    if operator.ndim == 2:
        operator = np.broadcast_to(operator, rho.shape)
    if operator.shape != rho.shape:
        raise ValueError(f"operator shape {operator.shape} != rho shape {rho.shape}")
    value = trace_pair(operator, rho)
    return value / rho.shape[0] if per_cell else value


def particle_number(rho: Array) -> float:
    return float(np.real(np.einsum("kaa->", np.asarray(rho))))


def density_diagnostics(rho: Array) -> dict[str, float]:
    rho = np.asarray(rho)
    idempotency = np.linalg.norm(rho @ rho - rho) / max(1, rho.shape[0])
    values = np.linalg.eigvalsh(0.5 * (rho + adjoint(rho)))
    return {
        "particle_number": particle_number(rho),
        "hermiticity_error": hermiticity_error(rho),
        "idempotency_error": float(idempotency),
        "minimum_occupation_eigenvalue": float(np.min(values)),
        "maximum_occupation_eigenvalue": float(np.max(values)),
    }


def commutator_norm(hamiltonian: Array, rho: Array) -> float:
    commutator = hamiltonian @ rho - rho @ hamiltonian
    return float(np.linalg.norm(commutator) / max(1, rho.shape[0]))


def spectral_gap(eigenvalues: Array, n_particles: int) -> float:
    flat = np.sort(np.asarray(eigenvalues, dtype=float).ravel())
    if not 0 < n_particles < flat.size:
        return float("nan")
    return float(flat[n_particles] - flat[n_particles - 1])


def indirect_gap(eigenvalues: Array, occupied_counts: Array) -> float:
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    occupied_counts = np.asarray(occupied_counts, dtype=int)
    if occupied_counts.shape != (eigenvalues.shape[0],):
        raise ValueError("occupied_counts must have one value per k")
    valence = []
    conduction = []
    for k, count in enumerate(occupied_counts):
        if count > 0:
            valence.append(eigenvalues[k, count - 1])
        if count < eigenvalues.shape[1]:
            conduction.append(eigenvalues[k, count])
    if not valence or not conduction:
        return float("nan")
    return float(np.min(conduction) - np.max(valence))


def energy_components(
    h0: Array,
    rho: Array,
    sigma_h: Array,
    sigma_f: Array,
    *,
    interaction_density: Array | None = None,
) -> dict[str, float]:
    """Return one-body, Hartree, Fock, and total energies per momentum cell."""

    rho = np.asarray(rho)
    delta = rho if interaction_density is None else np.asarray(interaction_density)
    nk = rho.shape[0]
    e0 = float(np.real(trace_pair(h0, rho)) / nk)
    eh = float(0.5 * np.real(trace_pair(sigma_h, delta)) / nk)
    ef = float(-0.5 * np.real(trace_pair(sigma_f, delta)) / nk)
    return {"total": e0 + eh + ef, "one_body": e0, "hartree": eh, "fock": ef}


def microscopic_density_matrix(psi: Array, rho: Array) -> Array:
    """Return ``gamma[k,mu,nu] = psi rho psi^dagger``."""

    return np.einsum(
        "kma,kab,knb->kmn",
        np.asarray(psi),
        np.asarray(rho),
        np.asarray(psi).conj(),
        optimize=True,
    )


def density_from_orbitals(orbitals: Array, rho: Array) -> Array:
    """Evaluate density on points where ``orbitals[k,r,a]`` are active orbitals."""

    orbitals = np.asarray(orbitals)
    rho = np.asarray(rho)
    if orbitals.ndim != 3 or orbitals.shape[0] != rho.shape[0] or orbitals.shape[2] != rho.shape[1]:
        raise ValueError("orbitals must have shape [Nk,Npoint,Na] compatible with rho")
    return np.einsum("kra,kba,krb->r", orbitals.conj(), rho, orbitals, optimize=True).real / rho.shape[0]
