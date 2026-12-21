from __future__ import annotations

import numpy as np

from single_particle.chern_basis import full_chern_to_bm_unitaries


def _pauli() -> dict[str, np.ndarray]:
    identity = np.eye(2, dtype=complex)
    return {
        "0": identity,
        "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex),
        "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex),
        "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex),
    }


def density_bm_to_chern(
    rho_bm: np.ndarray,
    coeff: np.ndarray,
    n1: int,
    n2: int,
) -> np.ndarray:
    rho = np.asarray(rho_bm)
    if rho.shape != (n1 * n2, 8, 8):
        raise ValueError("TBG rho must have shape [N1*N2,8,8]")
    structured = rho.reshape(n1, n2, 2, 4, 2, 4)
    unitary, _ = full_chern_to_bm_unitaries(coeff)
    result = np.empty((n1, n2, 2, 4, 4), dtype=complex)
    for spin in range(2):
        block = structured[:, :, spin, :, spin, :]
        result[:, :, spin] = np.einsum(
            "ijAa,ijAB,ijBb->ijab",
            np.conj(unitary),
            block,
            unitary,
            optimize=True,
        )
    return result


def raw_order_components(rho_bm: np.ndarray, coeff: np.ndarray, n1: int, n2: int) -> dict:
    rho_chern = density_bm_to_chern(rho_bm, coeff, n1, n2)
    pauli = _pauli()
    operators = {
        "tau_x_sigma_x": np.kron(pauli["x"], pauli["x"]),
        "tau_y_sigma_x": np.kron(pauli["y"], pauli["x"]),
        "tau_x_sigma_y": np.kron(pauli["x"], pauli["y"]),
        "tau_y_sigma_y": np.kron(pauli["y"], pauli["y"]),
        "tau_z": np.kron(pauli["z"], pauli["0"]),
        "sigma_z": np.kron(pauli["0"], pauli["z"]),
        "tau_z_sigma_z": np.kron(pauli["z"], pauli["z"]),
    }
    output = {}
    for name, operator in operators.items():
        local = np.einsum("ijsab,ba->ijs", rho_chern, operator, optimize=True)
        output[name] = {
            "global_real": float(np.mean(local).real),
            "global_imag": float(np.mean(local).imag),
            "mean_abs": float(np.mean(np.abs(local))),
            "rms_abs": float(np.sqrt(np.mean(np.abs(local) ** 2))),
            "max_abs": float(np.max(np.abs(local))),
        }
    output["particle_number"] = float(np.trace(rho_bm, axis1=-2, axis2=-1).real.sum())
    output["hermiticity_error"] = float(
        np.max(np.abs(rho_bm - np.swapaxes(rho_bm.conj(), -1, -2)))
    )
    return output
