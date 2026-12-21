from __future__ import annotations

import numpy as np


SUBLATTICE_MASS = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)


def chern_band_unitary(valley: int = 0) -> np.ndarray:
    """Return band-basis columns for the constant-rotation Chern basis.

    The input BM active band order is `[lower, upper]`.  The columns are the
    Chern-basis states `[C+, C-]`, chosen so that the K valley has Chern
    approximately `[+1, -1]` after the C2T gauge fix.  For the time-reversed
    valley we use the conjugate convention, giving K' Chern `[-1, +1]`.
    """
    u = np.array(
        [
            [1.0, 1.0],
            [-1.0j, 1.0j],
        ],
        dtype=complex,
    ) / np.sqrt(2.0)
    return u if valley == 0 else np.conj(u)


def apply_constant_chern_basis_to_coeff(coeff: np.ndarray) -> np.ndarray:
    """Transform active-band index with the constant Chern rotation."""
    out = coeff.copy()
    for valley in range(2):
        unitary = chern_band_unitary(valley)
        # coeff_chern[..., c] = sum_b coeff_bm[..., b] U[b, c]
        out[:, :, :, :, valley, :, :] = np.einsum(
            "kKgGbs,bc->kKgGcs",
            coeff[:, :, :, :, valley, :, :],
            unitary,
            optimize=True,
        )
    return out


def projected_sublattice_unitaries(coeff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chern-basis unitaries from diagonalizing projected sublattice mass.

    The returned unitary has shape `[k1, k2, valley, bm_band, chern_band]`.
    Eigenvalues are sorted ascending; for the TBG convention here this gives
    K-valley Chern `[+1, -1]` and K'-valley Chern `[-1, +1]`.
    """
    if coeff.shape[5] != 2:
        raise ValueError("projected_sublattice_unitaries currently expects exactly two active BM bands.")
    if coeff.shape[6] != 4:
        raise ValueError("TBG coefficients must use species order [1A, 1B, 2A, 2B].")

    n1, n2, _, _, nvalley, nbands, _ = coeff.shape
    unitary = np.zeros((n1, n2, nvalley, nbands, nbands), dtype=complex)
    evals = np.zeros((n1, n2, nvalley, nbands), dtype=float)
    for valley in range(nvalley):
        coeff_v = coeff[:, :, :, :, valley, :, :]
        projected = np.einsum(
            "ijxyas,st,ijxybt->ijab",
            np.conj(coeff_v),
            SUBLATTICE_MASS,
            coeff_v,
            optimize=True,
        )
        w, v = np.linalg.eigh(projected)
        evals[:, :, valley, :] = w
        unitary[:, :, valley, :, :] = v
    return unitary, evals


def full_chern_to_bm_unitaries(coeff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Block-diagonal k-dependent Chern-to-BM unitaries and sublattice eigenvalues."""
    small_u, evals = projected_sublattice_unitaries(coeff)
    n1, n2 = coeff.shape[:2]
    full_u = np.zeros((n1, n2, 4, 4), dtype=complex)
    full_u[:, :, :2, :2] = small_u[:, :, 0]
    full_u[:, :, 2:, 2:] = small_u[:, :, 1]
    return full_u, evals


def apply_chern_basis_to_coeff(coeff: np.ndarray, method: str = "projected_sublattice") -> np.ndarray:
    """Transform coeff active-band index from BM band basis to Chern basis."""
    if method == "constant_rotation":
        return apply_constant_chern_basis_to_coeff(coeff)
    if method != "projected_sublattice":
        raise ValueError("method must be 'projected_sublattice' or 'constant_rotation'.")

    unitary, _ = projected_sublattice_unitaries(coeff)
    out = coeff.copy()
    for valley in range(coeff.shape[4]):
        out[:, :, :, :, valley, :, :] = np.einsum(
            "ijxybs,ijbc->ijxycs",
            coeff[:, :, :, :, valley, :, :],
            unitary[:, :, valley, :, :],
            optimize=True,
        )
    return out


def chern_basis_gaps(coeff: np.ndarray) -> dict[str, float]:
    _, evals = projected_sublattice_unitaries(coeff)
    return {
        "projected_sublattice_gap_min_K": float(np.min(evals[:, :, 0, 1] - evals[:, :, 0, 0])),
        "projected_sublattice_gap_min_Kp": float(np.min(evals[:, :, 1, 1] - evals[:, :, 1, 0])),
    }


def _overlap_shift(coeff_band: np.ndarray, dk1: int, dk2: int) -> np.ndarray:
    """Overlap <u(k)|u(k+dk)> using the periodic-gauge G shift at boundaries."""
    n1, n2, ng1d, ng2d, nspecies = coeff_band.shape
    ng1 = ng1d // 2
    ng2 = ng2d // 2
    link = np.zeros((n1, n2), dtype=complex)
    for ik1 in range(n1):
        for ik2 in range(n2):
            kp1_raw = ik1 + dk1
            kp2_raw = ik2 + dk2
            kp1 = kp1_raw % n1
            kp2 = kp2_raw % n2
            gshift1 = kp1_raw // n1
            gshift2 = kp2_raw // n2
            total = 0.0j
            for g1 in range(-ng1, ng1):
                gp1 = g1 + gshift1
                if not (-ng1 <= gp1 < ng1):
                    continue
                for g2 in range(-ng2, ng2):
                    gp2 = g2 + gshift2
                    if not (-ng2 <= gp2 < ng2):
                        continue
                    total += np.vdot(
                        coeff_band[ik1, ik2, g1 + ng1, g2 + ng2, :],
                        coeff_band[kp1, kp2, gp1 + ng1, gp2 + ng2, :],
                    )
            link[ik1, ik2] = total / abs(total) if abs(total) > 1e-14 else 1.0
    return link


def link_variables(coeff_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _overlap_shift(coeff_band, 1, 0), _overlap_shift(coeff_band, 0, 1)


def berry_flux_grid(coeff_band: np.ndarray) -> np.ndarray:
    ux, uy = link_variables(coeff_band)
    flux = np.zeros_like(ux, dtype=float)
    n1, n2 = ux.shape
    for ik1 in range(n1):
        for ik2 in range(n2):
            phase = (
                ux[ik1, ik2]
                * uy[(ik1 + 1) % n1, ik2]
                * np.conj(ux[ik1, (ik2 + 1) % n2])
                * np.conj(uy[ik1, ik2])
            )
            flux[ik1, ik2] = np.angle(phase)
    return flux


def fukui_chern(coeff_band: np.ndarray) -> float:
    """Fukui lattice Chern number for one isolated band on the full k mesh."""
    flux = berry_flux_grid(coeff_band)
    return float(np.sum(flux) / (2.0 * np.pi))


def wilson_loop_phase(coeff_band: np.ndarray, direction: str = "k2") -> np.ndarray:
    """Continuous Wilson-loop phase inferred from Berry flux.

    `direction="k2"` returns a phase for each k1 by multiplying all k2 links.
    The phase is made continuous by accumulating plaquette flux, matching the
    lattice Berry-curvature calculation.  The returned array includes the final
    periodic endpoint, so its total winding equals the Fukui Chern number.
    """
    ux, uy = link_variables(coeff_band)
    if direction == "k2":
        loop0 = np.prod(uy[0, :])
        row_flux = np.sum(berry_flux_grid(coeff_band), axis=1)
        phase = np.zeros(len(row_flux) + 1, dtype=float)
        phase[0] = np.angle(loop0)
        for i, flux in enumerate(row_flux):
            phase[i + 1] = phase[i] + flux
        return phase
    elif direction == "k1":
        loop0 = np.prod(ux[:, 0])
        col_flux = -np.sum(berry_flux_grid(coeff_band), axis=0)
        phase = np.zeros(len(col_flux) + 1, dtype=float)
        phase[0] = np.angle(loop0)
        for i, flux in enumerate(col_flux):
            phase[i + 1] = phase[i] + flux
        return phase
    else:
        raise ValueError("direction must be 'k1' or 'k2'.")


def wilson_loop_phase_wrapped(coeff_band: np.ndarray, direction: str = "k2") -> np.ndarray:
    """R5G-style Wilson-loop phase displayed in [-pi, pi].

    The final point repeats the periodic endpoint, matching R5G's `nk+1`
    plotting convention.
    """
    ux, uy = link_variables(coeff_band)
    if direction == "k2":
        loop = np.prod(uy, axis=1)
    elif direction == "k1":
        loop = np.prod(ux, axis=0)
    else:
        raise ValueError("direction must be 'k1' or 'k2'.")
    return np.concatenate([np.angle(loop), [np.angle(loop[0])]])


def wilson_winding(coeff_band: np.ndarray, direction: str = "k2") -> float:
    phases = wilson_loop_phase(coeff_band, direction=direction)
    if len(phases) < 2:
        return 0.0
    return float((phases[-1] - phases[0]) / (2.0 * np.pi))


def chern_basis_diagnostics(coeff: np.ndarray) -> dict[str, float]:
    coeff_chern = apply_chern_basis_to_coeff(coeff)
    out: dict[str, float] = chern_basis_gaps(coeff)
    for valley_name, valley in [("K", 0), ("Kp", 1)]:
        for chern_name, band in [("Cp", 0), ("Cm", 1)]:
            coeff_band = coeff_chern[:, :, :, :, valley, band, :]
            wrapped = wilson_loop_phase_wrapped(coeff_band, "k2")
            out[f"chern_{valley_name}_{chern_name}"] = fukui_chern(coeff_band)
            out[f"wilson_winding_k2_{valley_name}_{chern_name}"] = wilson_winding(coeff_band, "k2")
            out[f"wilson_phase_wrapped_min_{valley_name}_{chern_name}"] = float(np.min(wrapped))
            out[f"wilson_phase_wrapped_max_{valley_name}_{chern_name}"] = float(np.max(wrapped))
    return out


def plot_chern_wilson_loops(coeff: np.ndarray, outpath) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outpath.parent.mkdir(parents=True, exist_ok=True)
    coeff_chern = apply_chern_basis_to_coeff(coeff)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    x = None
    for valley_name, valley, marker in [("K", 0, "o"), ("K'", 1, "s")]:
        for chern_name, band, color in [("C+", 0, "#C44E52"), ("C-", 1, "#4C72B0")]:
            phase = wilson_loop_phase_wrapped(coeff_chern[:, :, :, :, valley, band, :], "k2")
            if x is None:
                x = np.linspace(0.0, 1.0, len(phase))
            ax.plot(
                x,
                phase,
                marker=marker,
                lw=0,
                ls="None",
                color=color,
                label=f"{valley_name} {chern_name}",
                alpha=0.72,
            )
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel("WCC")
    ax.set_title("Chern-basis Wilson loops")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-3.5, 3.5)
    ax.set_yticks([-np.pi, 0.0, np.pi])
    ax.set_yticklabels((r"$-\pi$", r"$0$", r"$\pi$"))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(outpath, dpi=240)
    plt.close(fig)
