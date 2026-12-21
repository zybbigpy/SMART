"""Generic initial density matrices and symmetry actions."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Sequence

import numpy as np

from .conventions import validate_eigh_eigenvectors
from .occupations import FermiDirac, ZeroTemperature


Array = np.ndarray


def density_from_eigensystem(eigenvectors: Array, occupations: Array) -> Array:
    return np.einsum(
        "kan,kn,kbn->kab",
        np.asarray(eigenvectors),
        np.asarray(occupations),
        np.asarray(eigenvectors).conj(),
        optimize=True,
    )


def finite_temperature_density_from_eigensystem(
    eigenvalues: Array,
    eigenvectors: Array,
    n_particles: float,
    *,
    temperature_kelvin: float = 2.0e-3,
    boltzmann: float | None = None,
) -> tuple[Array, float, Array]:
    """Return finite-temperature ``rho = U f_T U^dagger``.

    Energies are assumed to be in eV when ``boltzmann`` is left as ``None``;
    this uses the legacy R5G convention ``k_B T = 0.0259 eV * T/300 K``.
    """

    occupation_policy = (
        FermiDirac.kelvin(n_particles, temperature_kelvin)
        if boltzmann is None
        else FermiDirac(n_particles, temperature_kelvin, boltzmann=boltzmann)
    )
    occupation = occupation_policy(eigenvalues)
    rho = density_from_eigensystem(eigenvectors, occupation.occupations)
    return rho, occupation.chemical_potential, occupation.occupations


def finite_temperature_density(
    hamiltonian: Array,
    n_particles: float,
    *,
    temperature_kelvin: float = 2.0e-3,
    boltzmann: float | None = None,
) -> tuple[Array, float, Array, Array]:
    """Diagonalize ``hamiltonian`` and build its finite-temperature density."""

    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(hamiltonian))
    validate_eigh_eigenvectors(eigenvectors, label="np.linalg.eigh(hamiltonian)")
    rho, chemical_potential, occupations = finite_temperature_density_from_eigensystem(
        eigenvalues,
        eigenvectors,
        n_particles,
        temperature_kelvin=temperature_kelvin,
        boltzmann=boltzmann,
    )
    return rho, chemical_potential, occupations, eigenvalues


def aufbau_projector(h0: Array, n_particles: int) -> Array:
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(h0))
    validate_eigh_eigenvectors(eigenvectors, label="np.linalg.eigh(h0)")
    occ = ZeroTemperature(n_particles)(eigenvalues).occupations
    return density_from_eigensystem(eigenvectors, occ)


def random_fixed_rank(nk: int, nactive: int, n_particles: int, *, seed: int | None = None) -> Array:
    """Generate Haar-random per-k projectors with a fixed global particle number."""

    if not 0 <= n_particles <= nk * nactive:
        raise ValueError("n_particles is incompatible with nk*nactive")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(nk * nactive, size=n_particles, replace=False)
    ranks = np.bincount(chosen // nactive, minlength=nk)
    rho = np.zeros((nk, nactive, nactive), dtype=complex)
    for k, rank in enumerate(ranks):
        z = rng.normal(size=(nactive, nactive)) + 1j * rng.normal(size=(nactive, nactive))
        q, _ = np.linalg.qr(z)
        rho[k] = q[:, :rank] @ q[:, :rank].conj().T
    return rho


def from_seed_operator(operator: Array, rank: int | Sequence[int], *, lowest: bool = True) -> Array:
    """Fill eigenvectors of a Hermitian seed operator at every k."""

    operator = np.asarray(operator, dtype=complex)
    if operator.ndim == 2:
        operator = operator[None, ...]
    if operator.ndim != 3 or operator.shape[-1] != operator.shape[-2]:
        raise ValueError("operator must have shape [Na,Na] or [Nk,Na,Na]")
    nk, nactive, _ = operator.shape
    ranks = np.full(nk, int(rank), dtype=int) if np.isscalar(rank) else np.asarray(rank, dtype=int)
    if ranks.shape != (nk,) or np.any(ranks < 0) or np.any(ranks > nactive):
        raise ValueError("rank must provide one valid rank per k")
    rho = np.zeros_like(operator)
    for k in range(nk):
        values, vectors = np.linalg.eigh(operator[k])
        validate_eigh_eigenvectors(vectors, label=f"np.linalg.eigh(seed_operator[{k}])")
        order = np.argsort(values)
        if not lowest:
            order = order[::-1]
        selected = vectors[:, order[: ranks[k]]]
        rho[k] = selected @ selected.conj().T
    return rho


def project_to_fixed_rank(density: Array, rank: int | Sequence[int]) -> Array:
    """Project a Hermitian density to the nearest fixed-rank projector per k."""

    density = np.asarray(density, dtype=complex)
    if density.ndim != 3 or density.shape[-1] != density.shape[-2]:
        raise ValueError("density must have shape [Nk,Na,Na]")
    nk, nactive, _ = density.shape
    ranks = np.full(nk, int(rank), dtype=int) if np.isscalar(rank) else np.asarray(rank, dtype=int)
    if ranks.shape != (nk,) or np.any(ranks < 0) or np.any(ranks > nactive):
        raise ValueError("rank must provide one valid rank per k")
    result = np.zeros_like(density)
    for k in range(nk):
        hermitian = 0.5 * (density[k] + density[k].conj().T)
        values, vectors = np.linalg.eigh(hermitian)
        validate_eigh_eigenvectors(vectors, label=f"np.linalg.eigh(density[{k}])")
        selected = vectors[:, np.argsort(values)[-ranks[k] :]] if ranks[k] else vectors[:, :0]
        result[k] = selected @ selected.conj().T
    return result


def sector_projector(
    nk: int,
    block_sizes: Sequence[int],
    occupied_ranks: Sequence[int],
    *,
    rotations: Sequence[Array | None] | None = None,
) -> Array:
    """Construct a block-diagonal projector for an explicitly restricted ansatz."""

    if len(block_sizes) != len(occupied_ranks):
        raise ValueError("block_sizes and occupied_ranks must have equal length")
    if rotations is None:
        rotations = [None] * len(block_sizes)
    if len(rotations) != len(block_sizes):
        raise ValueError("rotations must provide one entry per block")
    nactive = int(sum(block_sizes))
    rho = np.zeros((nk, nactive, nactive), dtype=complex)
    start = 0
    for size, rank, rotation in zip(block_sizes, occupied_ranks, rotations):
        if not 0 <= rank <= size:
            raise ValueError(f"Invalid rank {rank} for block size {size}")
        basis = np.eye(size, dtype=complex) if rotation is None else np.asarray(rotation, dtype=complex)
        if basis.shape != (size, size):
            raise ValueError("Each rotation must be square with the block size")
        vectors = basis[:, :rank]
        block = vectors @ vectors.conj().T
        rho[:, start : start + size, start : start + size] = block
        start += size
    return rho


@dataclass(frozen=True)
class SymmetryAction:
    unitaries: Array
    k_map: Array | None = None
    antiunitary: bool = False

    def transform(self, rho: Array) -> Array:
        rho = np.asarray(rho)
        nk = rho.shape[0]
        unitary = np.asarray(self.unitaries, dtype=complex)
        if unitary.ndim == 2:
            unitary = np.broadcast_to(unitary, rho.shape)
        if unitary.shape != rho.shape:
            raise ValueError(f"Symmetry unitaries shape {unitary.shape} != rho shape {rho.shape}")
        k_map = np.arange(nk) if self.k_map is None else np.asarray(self.k_map, dtype=int)
        if k_map.shape != (nk,):
            raise ValueError("k_map must have shape [Nk]")
        source = rho[k_map]
        if self.antiunitary:
            source = source.conj()
        return unitary @ source @ np.swapaxes(unitary.conj(), -1, -2)


def symmetrize_density(rho: Array, actions: Iterable[SymmetryAction]) -> Array:
    actions = list(actions)
    if not actions:
        return np.asarray(rho).copy()
    total = np.asarray(rho, dtype=complex).copy()
    for action in actions:
        total += action.transform(rho)
    return total / (len(actions) + 1)


def symmetry_constrained_projector(
    seed: Array,
    rank: int | Sequence[int],
    actions: Iterable[SymmetryAction],
    *,
    maximum_iterations: int = 100,
    tolerance: float = 1e-10,
) -> Array:
    """Alternate symmetry averaging and rank projection to construct a seed.

    Alternating projections need not converge for incompatible constraints. Raise
    rather than silently returning a projector that violates the requested symmetry.
    """

    actions = list(actions)
    projector = project_to_fixed_rank(np.asarray(seed), rank)
    for _ in range(maximum_iterations):
        symmetrized = symmetrize_density(projector, actions)
        updated = project_to_fixed_rank(symmetrized, rank)
        difference = np.linalg.norm(updated - projector) / max(1, projector.shape[0])
        projector = updated
        symmetry_error = np.linalg.norm(symmetrize_density(projector, actions) - projector)
        if difference <= tolerance and symmetry_error <= tolerance:
            return projector
    raise RuntimeError(
        "Symmetry and rank projections did not converge; constraints may be incompatible"
    )


def pauli() -> dict[str, Array]:
    return {
        "0": np.eye(2, dtype=complex),
        "x": np.array([[0, 1], [1, 0]], dtype=complex),
        "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "z": np.array([[1, 0], [0, -1]], dtype=complex),
    }


def kronecker_operator(*operators: Array) -> Array:
    result = np.array([[1.0]], dtype=complex)
    for operator in operators:
        result = np.kron(result, np.asarray(operator, dtype=complex))
    return result


def coherent_flavor_operator(
    nflavor: int,
    flavor_a: int,
    flavor_b: int,
    *,
    phase: complex = 1.0,
) -> Array:
    """Return a Hermitian operator that seeds coherence between two flavors."""

    if flavor_a == flavor_b:
        raise ValueError("Choose two distinct flavors for a coherence operator")
    if not (0 <= flavor_a < nflavor and 0 <= flavor_b < nflavor):
        raise ValueError("Flavor index outside the requested flavor space")
    if abs(phase) == 0:
        raise ValueError("phase must be nonzero")
    phase = phase / abs(phase)
    operator = np.zeros((nflavor, nflavor), dtype=complex)
    operator[flavor_a, flavor_b] = phase
    operator[flavor_b, flavor_a] = phase.conjugate()
    return operator


def pauli_seed(
    labels: Sequence[str],
    rank: int,
    *,
    nk: int = 1,
    lowest: bool = True,
) -> Array:
    """Construct a projector from a tensor product of Pauli generators."""

    matrices = pauli()
    try:
        operator = kronecker_operator(*(matrices[label] for label in labels))
    except KeyError as exc:
        raise ValueError(f"Unknown Pauli label {exc.args[0]!r}; use 0, x, y, or z") from exc
    operator = np.broadcast_to(operator, (nk, *operator.shape)).copy()
    return from_seed_operator(operator, rank, lowest=lowest)
