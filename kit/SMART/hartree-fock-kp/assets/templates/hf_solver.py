from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np


Array = np.ndarray
BOLTZMANN_EV_PER_K = 0.0259 / 300.0

# Density matrix convention used everywhere in this template:
#   density[k, m, n] = rho_mn(k) = < c_n^dagger(k) c_m(k) >
# If H(k) u_alpha = eps_alpha u_alpha and eigenvectors are columns of U,
#   rho(k) = U diag(occ) U^dagger.
# With this convention <O> = sum_k Tr[rho(k) O] and the simple Fock term is
#   H_F(k)_{mn} = -sum_k' w_k' V(k'-k) rho_{mn}(k').
# vq contains w_k' exactly once. The supplied templates use uniform weights;
# their filling convention counts states in a finite box, with w = 1/S.
# Adapters should state whether interactions use this actual density or a
# relative density: density - reference_density.


class KPModel(Protocol):
    name: str
    dim: int
    basis: list[str]

    def h0(self, k: Array, params: dict) -> Array:
        ...

    def kmesh(self, params: dict) -> Array:
        ...

    def cnp_electrons(self, num_k: int, params: dict) -> int:
        ...

    def seed_orders(self, params: dict) -> dict[str, Array]:
        ...

    def observables(self, params: dict) -> dict[str, Array]:
        ...

    # Optional adapter hooks:
    #   kmesh_weights(params) -> uniform positive w_k = Delta k/(2 pi)^2
    # Required unless interaction.weight_absorbed=True is explicitly declared.
    #   reference_density(kmesh, params) -> Array
    #   density_usage(params) -> dict describing actual vs relative density use
    #   hartree(rho_int, kmesh, params) -> Array, using the same density as Fock


@dataclass
class HFConfig:
    target_electrons: int | None = None
    filling: int = 0
    max_iter: int = 100
    mixing: float = 0.7
    # "none": linear mixing of the density. "anderson": Anderson acceleration of the
    # mean-field Hamiltonian, with `mixing` as its damping and `history` stored iterates.
    acceleration: str = "none"
    history: int = 6
    seed_name: str = "symmetric"
    seed_amplitude: float = 0.02
    convergence_energy: float = 1.0e-8
    convergence_density: float = 1.0e-7
    occupation: str = "global_degenerate"
    degeneracy_tolerance: float = 1.0e-10
    temperature_K: float = 1.0e-3
    q0_value: float = 0.0
    interaction: dict = field(default_factory=dict)
    observable_normalization: str = "electrons"  # "electrons" | "doping" | "none"


@dataclass
class HFResult:
    converged: bool
    iterations: int
    energy_per_particle: float
    chemical_potential: float
    density: Array
    h0: Array
    hmf: Array
    eigenvalues: Array
    observables: dict[str, complex]
    electron_number: float
    history: list[dict]
    metadata: dict = field(default_factory=dict)
    hmf_used: Array | None = None  # Generates density/eigenvalues; hmf is rebuilt.
    entropy_over_kb_per_particle: float | None = None
    entropy_term_per_particle: float | None = None  # TS/N, same units as energy_per_particle.
    free_energy_per_particle: float | None = None
    energy_density: float | None = None
    entropy_term_density: float | None = None
    free_energy_density: float | None = None
    particle_density: float | None = None


def assert_hermitian(name: str, matrix: Array, atol: float = 1.0e-10) -> None:
    if not np.allclose(matrix, matrix.conj().T, atol=atol):
        raise ValueError(f"{name} is not Hermitian")


def diagonalize_all(hamk: Array) -> tuple[Array, Array]:
    evals = []
    evecs = []
    for ik, hk in enumerate(hamk):
        e, v = np.linalg.eigh(hk)
        assert_eigenvector_normalization(v[None, ...], label=f"np.linalg.eigh(H[{ik}])")
        evals.append(e)
        evecs.append(v)
    return np.asarray(evals), np.asarray(evecs)


def assert_eigenvector_normalization(
    evecs: Array,
    atol: float = 1.0e-10,
    *,
    label: str = "np.linalg.eigh eigenvectors",
) -> None:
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


def density_from_occupations(evecs: Array, occs: Array) -> Array:
    """Build rho_mn=<c_n^dagger c_m> as U occ U^dagger."""
    num_k, dim, _ = evecs.shape
    rho = np.zeros((num_k, dim, dim), dtype=np.complex128)
    for ik in range(num_k):
        rho[ik] = evecs[ik] @ np.diag(occs[ik]) @ evecs[ik].conj().T
    return rho


def assert_density_projector_convention(evecs: Array, density: Array, occs: Array, atol: float = 1.0e-8) -> None:
    """Verify that fully occupied/empty eigenvectors act as right eigenvectors of rho."""
    for ik in range(min(len(evecs), 5)):
        filled = np.where(occs[ik] > 1.0 - atol)[0]
        empty = np.where(occs[ik] < atol)[0]
        for band in filled[:3]:
            vec = evecs[ik, :, band]
            if not np.allclose(density[ik] @ vec, vec, atol=atol):
                raise ValueError("density convention check failed for an occupied eigenvector")
        for band in empty[:3]:
            vec = evecs[ik, :, band]
            if not np.allclose(density[ik] @ vec, 0.0 * vec, atol=atol):
                raise ValueError("density convention check failed for an empty eigenvector")


def density_global_degenerate(hamk: Array, target_electrons: int, eps_g: float) -> tuple[Array, float, Array]:
    energies, states = diagonalize_all(hamk)
    assert_eigenvector_normalization(states)
    flat = energies.reshape(-1)
    order = np.argsort(flat)
    sorted_e = flat[order]

    if target_electrons <= 0 or target_electrons > flat.size:
        raise ValueError("target_electrons must be between 1 and the total number of states")

    fermi_energy = sorted_e[target_electrons - 1]
    spread = sorted_e[-1] - sorted_e[0]
    lo = fermi_energy - eps_g * spread
    hi = fermi_energy + eps_g * spread

    occ_flat = np.zeros_like(flat, dtype=float)
    occ_flat[flat < lo] = 1.0
    window = (flat >= lo) & (flat <= hi)
    occupied_before_window = int(np.sum(occ_flat))
    window_count = int(np.sum(window))
    frac = (target_electrons - occupied_before_window) / window_count if window_count else 0.0
    occ_flat[window] = frac

    occs = occ_flat.reshape(energies.shape)
    rho = density_from_occupations(states, occs)
    assert_density_projector_convention(states, rho, occs)
    return rho, float(fermi_energy), energies


def fermi_function(energies: Array, mu: float, temperature_K: float) -> Array:
    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError("fermi_function requires a finite positive temperature_K")
    kt = BOLTZMANN_EV_PER_K * temperature_K
    x = np.clip((energies - mu) / kt, -100.0, 100.0)
    return 1.0 / (np.exp(x) + 1.0)


def density_finite_temperature(hamk: Array, target_electrons: int, temperature_K: float) -> tuple[Array, float, Array]:
    if not np.isfinite(temperature_K) or temperature_K < 0:
        raise ValueError("temperature_K must be finite and nonnegative")
    if temperature_K == 0:
        return density_global_degenerate(hamk, target_electrons, 0.0)
    energies, states = diagonalize_all(hamk)
    assert_eigenvector_normalization(states)
    if not 0 <= target_electrons <= energies.size:
        raise ValueError("target_electrons is outside the available states")
    span = max(1.0, 50.0 * BOLTZMANN_EV_PER_K * temperature_K)
    lo = float(np.min(energies) - span)
    hi = float(np.max(energies) + span)
    if target_electrons in (0, energies.size):
        occs = np.full_like(energies, float(target_electrons == energies.size))
        return density_from_occupations(states, occs), hi if target_electrons else lo, energies
    mu = 0.5 * (lo + hi)
    for _ in range(200):
        mu = 0.5 * (lo + hi)
        occ = fermi_function(energies, mu, temperature_K)
        diff = float(np.sum(occ) - target_electrons)
        if abs(diff) < 1.0e-9:
            break
        if diff > 0:
            hi = mu
        else:
            lo = mu
    occs = fermi_function(energies, mu, temperature_K)
    rho = density_from_occupations(states, occs)
    assert_density_projector_convention(states, rho, occs)
    return rho, float(mu), energies


def screened_coulomb(q: Array, params: dict, q0_value: float = 0.0) -> float:
    norm_q = float(np.linalg.norm(q))
    if norm_q < 1.0e-14:
        return q0_value
    strength = float(params.get("strength", 1.0))
    gate_distance = float(params.get("gate_distance", 500.0))
    return strength * np.tanh(norm_q * gate_distance) / norm_q


def make_vq_tensor(
    kmesh: Array,
    interaction_fn: Callable[[Array], float],
    weights: Array | None = None,
) -> Array:
    """Return vq[k,p] = w_p V(p-k); None means V already contains the weight."""
    num_k = len(kmesh)
    w = np.ones(num_k) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (num_k,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError(f"weights must be finite and positive with shape ({num_k},)")
    vq = np.zeros((num_k, num_k), dtype=float)
    for ik, k in enumerate(kmesh):
        for jk, kp in enumerate(kmesh):
            vq[ik, jk] = w[jk] * interaction_fn(kp - k)
    return vq


def resolve_kmesh_weights(model: KPModel, params: dict, num_k: int) -> tuple[Array | None, str]:
    """Resolve one weight placement; the SCF filling currently needs uniform weights."""
    absorbed = params.get("interaction", {}).get("weight_absorbed", False)
    if not isinstance(absorbed, bool):
        raise ValueError("interaction.weight_absorbed must be a boolean")
    has_weights = callable(getattr(model, "kmesh_weights", None))
    if absorbed:
        if has_weights:
            raise ValueError("Choose either kmesh_weights or weight_absorbed, not both")
        return None, "absorbed_in_interaction_tensor"
    if not has_weights:
        raise ValueError("Provide kmesh_weights(params), or explicitly declare interaction.weight_absorbed=True")
    w = np.asarray(model.kmesh_weights(params), dtype=float)
    if w.shape != (num_k,) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError(f"kmesh_weights must be finite and positive with shape ({num_k},)")
    if not np.allclose(w, w[0], rtol=1e-12, atol=0):
        raise ValueError("Nonuniform quadrature requires weighted filling and energy extensions; this template uses uniform weights")
    return w, "explicit_in_sum"


def entropy_over_kb(density: Array) -> float:
    """S/k_B of the actual density, with 0 log 0 = 0 and no flavor multiplier."""
    rho = np.asarray(density)
    if not np.all(np.isfinite(rho)) or not np.allclose(rho, rho.conj().swapaxes(-1, -2), atol=1e-10, rtol=0):
        raise ValueError("Entropy requires a finite Hermitian actual density")
    f = np.linalg.eigvalsh(rho)
    if np.any(f < -1e-10) or np.any(f > 1 + 1e-10):
        raise ValueError("Entropy requires density eigenvalues in [0,1]; use a physical seed and convex mixing")
    f = np.clip(f, 0, 1)  # Roundoff only; substantial violations raise above.
    interior = (f > 0) & (f < 1)
    x = f[interior]
    return float(-np.sum(x * np.log(x) + (1 - x) * np.log1p(-x)))


def make_fock(density: Array, vq: Array) -> Array:
    """Compute H_F(k)_{mn} = -sum_p V(k,p) rho_{mn}(p).

    With density[p, m, n] = rho_mn(p), the (m, n) element of the Fock matrix is
    -sum_p V(k, p) density[p, m, n], i.e. the output subscripts must be "kmn".
    Using "knm" would store the transpose (=conjugate) of the Fock matrix, which
    is wrong whenever H0 or the order parameter has imaginary off-diagonal parts.
    """
    return -np.einsum("kp,pmn->kmn", vq, density, optimize="greedy")


def energy_per_particle(density: Array, h0: Array, hmf: Array, electron_number: int) -> float:
    # E = sum_k Tr[ 1/2 (H0 + H_MF) rho ] is a genuine matrix trace, so the
    # contraction must be "knm,kmn->" (Tr[A rho]), not "knm,knm->"
    # (which is Tr[A rho^T] and gives the wrong sign on imaginary parts).
    total = np.einsum("knm,kmn->", 0.5 * (h0 + hmf), density)
    return float(np.real(total) / electron_number)


def make_density(hamk: Array, target_electrons: int, cfg: HFConfig) -> tuple[Array, float, Array]:
    if cfg.occupation == "finite_temperature":
        return density_finite_temperature(hamk, target_electrons, cfg.temperature_K)
    if cfg.occupation == "global_degenerate":
        return density_global_degenerate(hamk, target_electrons, cfg.degeneracy_tolerance)
    raise ValueError(f"unknown occupation mode: {cfg.occupation}")


def measure_observables(density: Array, observables: dict[str, Array], norm: float) -> dict[str, complex]:
    out = {}
    denom = norm if abs(norm) > 1.0e-14 else 1.0
    for name, mat in observables.items():
        out[name] = np.einsum("knm,mn->", density, mat) / denom
    return out


def observable_norm(cfg: HFConfig, target: int) -> float:
    """Use one declared normalization across a filling scan."""
    if cfg.observable_normalization == "electrons":
        return float(target)
    if cfg.observable_normalization == "doping":
        if cfg.filling == 0:
            raise ValueError("observable_normalization='doping' is undefined at filling=0")
        return float(abs(cfg.filling))
    if cfg.observable_normalization == "none":
        return 1.0
    raise ValueError(f"unknown observable_normalization: {cfg.observable_normalization}")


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


def run_hf(model: KPModel, params: dict, cfg: HFConfig) -> HFResult:
    if not 0 < cfg.mixing <= 1 or cfg.max_iter < 1:
        raise ValueError("Use 0 < mixing <= 1 and max_iter >= 1")
    if cfg.acceleration not in ("none", "anderson") or cfg.history < 1:
        raise ValueError("Use acceleration 'none' or 'anderson' and history >= 1")
    thermal = cfg.occupation == "finite_temperature"
    if thermal and (not np.isfinite(cfg.temperature_K) or cfg.temperature_K < 0):
        raise ValueError("temperature_K must be finite and nonnegative")
    kt = BOLTZMANN_EV_PER_K * cfg.temperature_K if thermal else 0.0
    kmesh = model.kmesh(params)
    num_k = len(kmesh)
    h0 = np.asarray([model.h0(k, params) for k in kmesh], dtype=np.complex128)
    for ik, hk in enumerate(h0[: min(num_k, 10)]):
        assert_hermitian(f"H0[{ik}]", hk)

    target = cfg.target_electrons
    if target is None:
        target = model.cnp_electrons(num_k, params) + cfg.filling
    if target <= 0:
        raise ValueError("A positive target is required for energy per particle")
    norm = observable_norm(cfg, target)

    density, mu, energies = make_density(h0, target, cfg)
    orders = model.seed_orders(params)
    seed = orders.get(cfg.seed_name)
    if seed is not None:
        assert_hermitian(f"seed order {cfg.seed_name}", seed)
        if kt > 0:
            # Seed the Hamiltonian so the entropy is evaluated on a physical density.
            density, mu, energies = make_density(h0 + cfg.seed_amplitude * seed[None, :, :], target, cfg)
        else:
            density = density + cfg.seed_amplitude * seed[None, :, :]

    interaction_params = cfg.interaction or params.get("interaction", {})
    effective_params = {**params, "interaction": interaction_params}
    if hasattr(model, "interaction"):
        interaction_fn = lambda q: model.interaction(q, effective_params)
    else:
        interaction_fn = lambda q: screened_coulomb(q, interaction_params, cfg.q0_value)
    weights, weight_placement = resolve_kmesh_weights(model, effective_params, num_k)
    vq = make_vq_tensor(kmesh, interaction_fn, weights)

    usage = dict(model.density_usage(params)) if hasattr(model, "density_usage") else {}
    usage.setdefault("fock", "actual")
    usage.setdefault("hartree", usage["fock"])
    usage.setdefault("filling", "actual")
    usage.setdefault("observables", "actual")
    for key in ("fock", "hartree", "observables"):
        if usage[key] not in ("actual", "delta"):
            raise ValueError(f"unsupported density_usage[{key!r}]: {usage[key]!r}")
    if usage["filling"] != "actual":
        raise ValueError("Filling must use the actual density")
    if hasattr(model, "hartree") and usage["hartree"] != usage["fock"]:
        raise ValueError("Separate Hartree/Fock reference choices require an extended energy functional")
    rho_ref = None
    if hasattr(model, "reference_density"):
        rho_ref = np.asarray(model.reference_density(kmesh, params), dtype=np.complex128)
        if rho_ref.shape != h0.shape or not np.all(np.isfinite(rho_ref)):
            raise ValueError(f"reference_density must be finite with shape {h0.shape}")
        for ik, rho_k in enumerate(rho_ref):
            assert_hermitian(f"reference_density[{ik}]", rho_k)
    if (usage["fock"] == "delta" or usage["observables"] == "delta") and rho_ref is None:
        raise ValueError("density_usage requests 'delta' but reference_density is missing")

    def interaction_density(rho: Array) -> Array:
        return rho - rho_ref if usage["fock"] == "delta" else rho

    def mean_field(rho: Array) -> Array:
        rho_int = interaction_density(rho)
        hint = make_fock(rho_int, vq)
        if hasattr(model, "hartree"):
            hartree = np.asarray(model.hartree(rho_int, kmesh, effective_params), dtype=np.complex128)
            if hartree.shape != h0.shape or not np.all(np.isfinite(hartree)):
                raise ValueError(f"hartree must be finite with shape {h0.shape}")
            for ik, hk in enumerate(hartree):
                assert_hermitian(f"Hartree[{ik}]", hk)
            hint = hint + hartree
        return h0 + hint

    old_energy = np.inf
    old_internal_energy = np.inf
    hmf = h0.copy()
    history: list[dict] = []
    converged = False
    # Anderson acceleration extrapolates the mean-field Hamiltonian, never the density:
    # every density is then rebuilt from a Hermitian Hamiltonian, so it stays physical
    # (occupations in [0, 1]) and the energy and entropy below remain well defined.
    field_inputs: list[Array] = []
    field_residuals: list[Array] = []
    field_input: Array | None = None  # the Hamiltonian whose occupied states are `density`
    best_delta, previous_delta, falling = np.inf, np.inf, 0

    for iteration in range(cfg.max_iter):
        hmf = mean_field(density)
        new_density, mu, energies = make_density(hmf, target, cfg)
        if hasattr(model, "enforce_density_symmetry"):
            new_density = model.enforce_density_symmetry(new_density, kmesh, params)

        energy = energy_per_particle(interaction_density(density), h0, hmf, target)
        entropy = entropy_over_kb(density) / target if kt > 0 else None
        entropy_term = kt * entropy if kt > 0 else 0.0
        free_energy = energy - entropy_term
        density_delta = float(np.linalg.norm(new_density - density) / max(1, num_k))
        has_old_energy = np.isfinite(old_energy)
        energy_delta = abs(free_energy - old_energy) if has_old_energy else np.inf
        history.append(
            {
                "iteration": iteration,
                "energy_per_particle": energy,
                "entropy_over_kb_per_particle": entropy,
                "entropy_term_per_particle": entropy_term,
                "free_energy_per_particle": free_energy,
                "internal_energy_delta": abs(energy - old_internal_energy) if has_old_energy else None,
                "free_energy_delta": energy_delta if has_old_energy else None,
                "energy_delta": energy_delta if has_old_energy else None,
                "density_delta": density_delta,
                "chemical_potential": mu,
            }
        )

        if has_old_energy and energy_delta < cfg.convergence_energy and density_delta < cfg.convergence_density:
            density = new_density
            converged = True
            break

        if cfg.acceleration == "anderson":
            if field_input is None:
                field_input = hmf  # the seed density has no parent Hamiltonian: one plain step
            else:
                field_inputs = (field_inputs + [field_input])[-(cfg.history + 1):]
                field_residuals = (field_residuals + [hmf - field_input])[-(cfg.history + 1):]
                falling = falling + 1 if density_delta < previous_delta else 0
                previous_delta = density_delta
                if density_delta > 3.0 * best_delta:
                    falling = 0  # the extrapolation left the basin
                best_delta = min(best_delta, density_delta)
                if falling < 3:
                    # Extrapolate only while the plain iteration is contracting. Near a
                    # symmetric saddle point the residual first grows as the ordered state
                    # develops; accelerating there would pull the solution back to the saddle.
                    field_inputs, field_residuals = field_inputs[-1:], field_residuals[-1:]
                field_input = anderson_mix(field_inputs, field_residuals, cfg.mixing)
                field_input = 0.5 * (field_input + np.swapaxes(field_input.conj(), -1, -2))
            density, mu, energies = make_density(field_input, target, cfg)
            if hasattr(model, "enforce_density_symmetry"):
                density = model.enforce_density_symmetry(density, kmesh, params)
        else:
            density = cfg.mixing * new_density + (1.0 - cfg.mixing) * density
        old_energy = free_energy
        old_internal_energy = energy

    # Rebuild the final physical density from the final mean-field Hamiltonian
    # before reporting/ranking, then recompute the interaction and energy.
    hmf_used = mean_field(density)
    density, mu, energies = make_density(hmf_used, target, cfg)
    hmf = mean_field(density)
    final_energy = energy_per_particle(interaction_density(density), h0, hmf, target)
    final_entropy = entropy_over_kb(density) / target
    final_entropy_term = kt * final_entropy
    final_free_energy = final_energy - final_entropy_term

    obs_density = density - rho_ref if usage["observables"] == "delta" else density
    obs = measure_observables(obs_density, model.observables(params), norm=norm)
    electrons = float(np.real(np.einsum("knn->", density)))
    return HFResult(
        converged=converged,
        iterations=len(history),
        energy_per_particle=float(final_energy),
        chemical_potential=float(mu),
        density=density,
        h0=h0,
        hmf=hmf,
        eigenvalues=energies,
        observables=obs,
        electron_number=electrons,
        history=history,
        metadata={
            "density_usage": usage,
            "hartree_included": hasattr(model, "hartree"),
            "observable_normalization": cfg.observable_normalization,
            "observable_norm_value": norm,
            "energy_quantity": "internal_energy_per_target_electron",
            "energy_formula": "sum_k Tr[rho_int (H0 + H_int[rho_int]/2)] / N_target",
            "density_used_in_energy": usage["fock"],
            "entropy_term_included": False,
            "free_energy_formula": "F = E - kBT * S_over_kB (entropy of actual rho)",
            "ranking_quantity": "free_energy_per_particle" if kt > 0 else "energy_per_particle",
            "convergence_quantity": "free_energy_per_particle" if kt > 0 else "energy_per_particle",
            "thermal_energy_ev": kt,
            "weight_placement": weight_placement,
            "uniform_k_weight": None if weights is None else float(weights[0]),
            "normalization": "per actual target electron; uniform k weight cancels in E/N and TS/N",
            "density_outputs_available": weights is not None,
            "eigensystem_hamiltonian": "hmf_used",
        },
        hmf_used=hmf_used,
        entropy_over_kb_per_particle=final_entropy,
        entropy_term_per_particle=final_entropy_term,
        free_energy_per_particle=final_free_energy,
        particle_density=None if weights is None else float(weights[0] * electrons),
        energy_density=None if weights is None else float(weights[0] * target * final_energy),
        entropy_term_density=None if weights is None else float(weights[0] * target * final_entropy_term),
        free_energy_density=None if weights is None else float(weights[0] * target * final_free_energy),
    )
