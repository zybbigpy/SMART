from __future__ import annotations

import numpy as np


def c2t_overlap(coeff: np.ndarray) -> np.ndarray:
    """Return C2T representation in the active K-valley band basis."""
    n1, n2, ng1d, ng2d, _, nbands, nspecies = coeff.shape
    if nspecies != 4:
        raise ValueError(f"Expected 4 layer/sublattice species, got {nspecies}.")

    coeff_k = coeff[:, :, :, :, 0, :, :].reshape(n1, n2, ng1d, ng2d, nbands, 2, 2)
    coeff_c2t = np.zeros_like(coeff_k, dtype=complex)
    coeff_c2t[..., 0] = np.conj(coeff_k[..., 1])
    coeff_c2t[..., 1] = np.conj(coeff_k[..., 0])
    return np.einsum("kKgGals,kKgGbls->kKab", np.conj(coeff_k), coeff_c2t, optimize=True)


def fix_c2t_band_phases(coeff: np.ndarray) -> np.ndarray:
    """Apply the same diagonal C2T phase convention as the TBG single-particle code."""
    out = coeff.copy()
    u_c2t = c2t_overlap(out)
    n1, n2, _, _, _, nbands, _ = out.shape

    for ik1 in range(n1):
        for ik2 in range(n2):
            for band in range(nbands):
                phase = -np.angle(u_c2t[ik1, ik2, band, band])
                out[ik1, ik2, :, :, 0, band, :] *= np.exp(-0.5j * phase)
    return out


def regenerate_time_reversed_valley(
    coeff: np.ndarray,
    sp_energy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Regenerate K' from K using spinless time reversal."""
    out = coeff.copy()
    energies = None if sp_energy is None else sp_energy.copy()

    n1, n2, ng1d, ng2d, _, _, _ = out.shape
    ng1 = ng1d // 2
    ng2 = ng2d // 2
    out[:, :, :, :, 1, :, :] = 0.0

    for ik1 in range(n1):
        for ik2 in range(n2):
            src_k1 = (-ik1) % n1
            src_k2 = (-ik2) % n2
            if energies is not None:
                energies[ik1, ik2, 1, :] = energies[src_k1, src_k2, 0, :]
            for g1 in range(-ng1, ng1):
                for g2 in range(-ng2, ng2):
                    gp1 = -g1 + (-ik1) // n1
                    gp2 = -g2 + (-ik2) // n2
                    if -ng1 <= gp1 < ng1 and -ng2 <= gp2 < ng2:
                        out[ik1, ik2, g1 + ng1, g2 + ng2, 1, :, :] = np.conj(
                            out[src_k1, src_k2, gp1 + ng1, gp2 + ng2, 0, :, :]
                        )
    return out, energies


def parallel_transport_u1(coeff: np.ndarray, tau: int = 0, atol: float = 1e-14) -> np.ndarray:
    """Smooth each active band with a simple snake-path U(1) parallel transport."""
    out = coeff.copy()
    n1, n2, _, _, _, nbands, _ = out.shape
    path: list[tuple[int, int]] = []
    for ik1 in range(n1):
        row = range(n2) if ik1 % 2 == 0 else range(n2 - 1, -1, -1)
        path.extend((ik1, ik2) for ik2 in row)

    for band in range(nbands):
        prev = out[path[0][0], path[0][1], :, :, tau, band, :].reshape(-1)
        for ik1, ik2 in path[1:]:
            cur = out[ik1, ik2, :, :, tau, band, :].reshape(-1)
            overlap = np.vdot(prev, cur)
            if abs(overlap) > atol:
                out[ik1, ik2, :, :, tau, band, :] *= np.exp(-1j * np.angle(overlap))
            prev = out[ik1, ik2, :, :, tau, band, :].reshape(-1)
    return out


def align_tbg_gauge(
    coeff: np.ndarray,
    sp_energy: np.ndarray,
    mode: str = "c2t_tr",
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Align active-band gauge and return diagnostics.

    Modes:
      - `none`: leave coefficients untouched, only report diagnostics.
      - `c2t_tr`: enforce C2T diagonal phases in K and rebuild K' by TR.
      - `parallel_transport`: additionally smooth K-valley U(1) phases along a snake path.
    """
    if mode not in {"none", "c2t_tr", "parallel_transport"}:
        raise ValueError(f"Unknown gauge mode {mode!r}.")

    out = coeff.copy()
    energies = sp_energy.copy()
    if mode in {"c2t_tr", "parallel_transport"}:
        out = fix_c2t_band_phases(out)
    if mode == "parallel_transport":
        out = parallel_transport_u1(out, tau=0)
        out = fix_c2t_band_phases(out)
    if mode in {"c2t_tr", "parallel_transport"}:
        out, energies = regenerate_time_reversed_valley(out, energies)

    return out, energies, gauge_diagnostics(out)


def gauge_diagnostics(coeff: np.ndarray) -> dict[str, float]:
    """Compute lightweight diagnostics for phase, C2T, TR, and neighbor overlaps."""
    n1, n2, _, _, _, nbands, _ = coeff.shape
    u = c2t_overlap(coeff)
    ident = np.broadcast_to(np.eye(nbands), u.shape)
    c2t_unitarity_error = np.max(np.abs(np.einsum("...ab,...cb->...ac", u, np.conj(u)) - ident))
    c2t_diag_phase_max = np.max(np.abs(np.angle(np.diagonal(u, axis1=-2, axis2=-1))))

    tr_coeff, _ = regenerate_time_reversed_valley(coeff)
    tr_error = np.max(np.abs(tr_coeff[:, :, :, :, 1, :, :] - coeff[:, :, :, :, 1, :, :]))

    overlaps = []
    for band in range(nbands):
        for ik1 in range(n1):
            for ik2 in range(n2):
                here = coeff[ik1, ik2, :, :, 0, band, :].reshape(-1)
                right = coeff[(ik1 + 1) % n1, ik2, :, :, 0, band, :].reshape(-1)
                up = coeff[ik1, (ik2 + 1) % n2, :, :, 0, band, :].reshape(-1)
                overlaps.append(abs(np.vdot(here, right)))
                overlaps.append(abs(np.vdot(here, up)))
    overlaps_arr = np.asarray(overlaps)
    return {
        "c2t_unitarity_error": float(c2t_unitarity_error),
        "c2t_diag_phase_max": float(c2t_diag_phase_max),
        "tr_reconstruction_error": float(tr_error),
        "neighbor_overlap_min": float(np.min(overlaps_arr)),
        "neighbor_overlap_median": float(np.median(overlaps_arr)),
    }
