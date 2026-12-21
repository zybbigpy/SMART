from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


SKILL_DIR = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = SKILL_DIR / "assets" / "templates"
sys.path.insert(0, str(TEMPLATE_DIR))

from folded_pw.lattice import (  # noqa: E402
    hex_g_list,
    make_folded_basis,
    reciprocal_lattice_2d,
    triangular_reciprocal_shell,
    validate_translation_convention,
)
from folded_pw.models.wigner_crystal import WignerCrystalModel, WignerCrystalParams  # noqa: E402
from folded_pw.solver import (  # noqa: E402
    assert_density_convention,
    assert_eigenvector_normalization,
    build_vq_hartree,
    build_vq_tensor,
    dense_sparse_interaction_error,
    density_fourier_components,
    density_from_eigh,
    density_from_hamiltonian,
    electron_count,
    solve_scf,
)


def check_numpy_eigh_normalization() -> None:
    matrix = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    _, vectors = np.linalg.eigh(matrix)
    assert_eigenvector_normalization(vectors, label="np.linalg.eigh sanity check")


def check_hex_shell_primitive_convention() -> None:
    a1 = np.array([1.0, 0.0])
    a2 = np.array([0.5, np.sqrt(3.0) / 2.0])
    b1, b2 = reciprocal_lattice_2d(a1, a2)
    helper_g, helper_coeffs, g1, g2 = triangular_reciprocal_shell(1, a1, a2)
    manual_g, manual_coeffs = hex_g_list(1, b1, -b2)

    if not np.allclose(g1, b1) or not np.allclose(g2, -b2):
        raise AssertionError("triangular_reciprocal_shell should use g1=b1 and g2=-b2.")
    if not np.allclose(helper_g, manual_g) or not np.array_equal(helper_coeffs, manual_coeffs):
        raise AssertionError("triangular_reciprocal_shell disagrees with hex_g_list(shell, b1, -b2).")

    norms = np.sort(np.linalg.norm(helper_g, axis=1))
    first_shell_norm = np.linalg.norm(g1)
    if len(norms) != 7 or not np.allclose(norms[1:], first_shell_norm):
        raise AssertionError("The triangular first shell should contain six equal-length vectors.")


def check_real_space_density_fourier_sign() -> None:
    q = np.array([1.3, 0.0])
    g_vectors = np.array([[0.0, 0.0], q, -q])
    basis = make_folded_basis(g_vectors, internal_dim=1, q_vectors=g_vectors)
    phi = 0.37

    state = np.zeros(3, dtype=complex)
    state[0] = 1.0 / np.sqrt(2.0)
    state[1] = np.exp(1j * phi) / np.sqrt(2.0)
    rho = np.outer(state, state.conj())[None, :, :]
    n_q = density_fourier_components(rho, basis)

    if not np.allclose(n_q[0], 1.0):
        raise AssertionError("The Q=0 Fourier density should be the particle number.")
    if not np.allclose(n_q[1], 0.5 * np.exp(-1j * phi)):
        raise AssertionError("n_Q should multiply exp(-i Q.r), giving exp(-i phi)/2.")
    if not np.allclose(n_q[2], 0.5 * np.exp(1j * phi)):
        raise AssertionError("n_-Q should multiply exp(+i Q.r), giving exp(+i phi)/2.")

    x = np.array([0.23, 0.0])
    reconstructed = n_q[0] + n_q[1] * np.exp(-1j * np.dot(q, x)) + n_q[2] * np.exp(1j * np.dot(q, x))
    analytic = abs((1.0 + np.exp(1j * (phi + np.dot(q, x)))) / np.sqrt(2.0)) ** 2
    if not np.allclose(np.real(reconstructed), analytic):
        raise AssertionError("Real-space density reconstruction has the wrong Fourier sign.")


def check_interaction_area() -> None:
    length = 4.0  # Angstrom
    area = np.sqrt(3.) * length**2 / 2.
    for n in (2, 3):
        params = WignerCrystalParams(ls_angstrom=length, wc_rescale_ls=False, nk=n,
                                     internal_dim=1, g_shell=0, q0_value=6. / area)
        model = WignerCrystalModel(params)
        k = model.kmesh()
        result = solve_scf(model, model.make_basis(), k, filling=1.)
        # The full band has rho(p)=1. Sum bare Fourier values independently.
        q = np.linalg.norm(k - k[0], axis=1)
        q = q[q > 0]
        prefactor = 0.5 * model.ev_joule * 1.e10 / (model.eps0_si * params.epsilon)
        bare_sum = 6. + prefactor * np.sum(np.tanh(q * params.screening_length) / q)
        np.testing.assert_allclose(result.hartree, 6. / area)
        np.testing.assert_allclose(result.fock[0], -bare_sum / (len(k) * area))


def main() -> None:
    check_numpy_eigh_normalization()
    check_hex_shell_primitive_convention()
    check_real_space_density_fourier_sign()
    check_interaction_area()

    params = WignerCrystalParams(ls_angstrom=90.0, g_shell=1, nk=2, q0_value=0.0)
    model = WignerCrystalModel(params)
    basis = model.make_basis()
    kmesh = model.kmesh()
    validate_translation_convention(basis)

    h0 = np.array([model.h0(k, basis) for k in kmesh])
    rho, _, evals, evecs, occ = density_from_hamiltonian(h0, total_electrons=len(kmesh))
    assert abs(electron_count(rho) - len(kmesh)) < 1e-8
    assert_density_convention(evecs[0], occ[0], rho[0])
    n_q = density_fourier_components(rho, basis)
    if abs(n_q[0] - electron_count(rho)) > 1e-8:
        raise AssertionError("The Q=0 density Fourier component should equal electron count.")

    vq_hartree = build_vq_hartree(model, basis)
    vq_tensor = build_vq_tensor(model, basis, kmesh)
    sparse_error = dense_sparse_interaction_error(rho, basis, vq_hartree, vq_tensor, norm=1.0 / len(kmesh))
    if sparse_error["hartree_max_abs_diff"] > 1e-12:
        raise AssertionError(f"Sparse Hartree disagrees with dense reference: {sparse_error}")
    if sparse_error["fock_max_abs_diff"] > 1e-12:
        raise AssertionError(f"Sparse Fock disagrees with dense reference: {sparse_error}")
    if sparse_error["nq_max_abs_diff"] > 1e-12:
        raise AssertionError(f"Sparse density Fourier components disagree: {sparse_error}")

    rho_direct = density_from_eigh(evecs[0], occ[0])
    if not np.allclose(rho_direct, rho[0]):
        raise AssertionError("Density construction is not consistent.")

    seed = model.seed_density("wc", basis, kmesh)
    result = solve_scf(
        model=model,
        basis=basis,
        kmesh=kmesh,
        filling=1.0,
        max_iter=2,
        mixing=0.7,
        seed=seed,
        seed_strength=1e-4,
        interaction_backend="sparse",
    )
    if not np.isfinite(result.energy_per_particle):
        raise AssertionError("Energy is not finite.")
    if abs(electron_count(result.density) - result.total_electrons) > 1e-7:
        raise AssertionError("Final electron count is wrong.")
    if np.max(np.abs(result.hmf - np.swapaxes(result.hmf.conj(), -1, -2))) > 1e-8:
        raise AssertionError("Final mean-field Hamiltonian is not Hermitian.")

    print("smoke_test_templates.py: ok")


if __name__ == "__main__":
    main()
