from __future__ import annotations

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#2563eb"
GRAY = "#6b7280"


def plot_bands(
    s: np.ndarray,
    bands: np.ndarray,
    ticks: list[float],
    labels: list[str],
    mu: float,
    title: str,
    out: Path,
    n_bands: int = 6,
) -> None:
    """HF bands on the exact mesh path: framed axes, no grid, Fermi level
    dashed; every plotted symbol is saved SCF data."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=200)
    shown = bands[:, :n_bands]
    ax.plot(s, shown, color=BLUE, lw=1.0)
    ax.plot(s, shown, "o", color=BLUE, ms=4.0)
    ax.axhline(mu, color=GRAY, lw=1.0, ls="--")
    ax.text(s[-1], mu, r"  $E_F$", color=GRAY, va="center", fontsize=9)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(s[0], s[-1])
    pad = 0.05 * (shown.max() - shown.min())
    ax.set_ylim(shown.min() - pad, shown.max() + pad)
    ax.set_ylabel(r"$E$  [Ry]")
    ax.set_title(title, fontsize=10)
    ax.grid(False)                     # framed axes, no interior grid
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_density(
    xs: np.ndarray,
    n_r: np.ndarray,
    a_vectors: np.ndarray,
    lattice_constant: float,
    title: str,
    out: Path,
) -> None:
    """n(r) heat map over ~7 Wigner-Seitz cells, cells outlined solid."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    a1, a2 = np.asarray(a_vectors, dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
    image = ax.imshow(n_r, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]],
                      cmap="inferno")
    angles = np.pi / 6.0 + np.arange(7) * np.pi / 3.0        # closed hexagon
    verts = (lattice_constant / np.sqrt(3.0)) * np.stack(
        [np.cos(angles), np.sin(angles)], axis=1
    )
    for site in (0.0 * a1, a1, -a1, a2, -a2, a1 + a2, -(a1 + a2)):
        ax.plot(verts[:, 0] + site[0], verts[:, 1] + site[1], color="white", lw=1.2)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(xs[0], xs[-1])
    ax.set_xlabel(r"$x$  [$a$]")
    ax.set_ylabel(r"$y$  [$a$]")
    ax.set_title(title, fontsize=10)
    fig.colorbar(image, ax=ax, label=r"$n(\mathbf{r})$  [$1/a^2$]")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_wilson_loop(
    phases: np.ndarray,
    title: str,
    out: Path,
) -> None:
    """Occupied-bundle Wilson loops along G2 against the transverse momentum.

    Row i of ``phases`` holds the loop eigenphases at transverse momentum
    k1 = (i/N1) G1, i = 0..N1-1.  The loop based at k1 = G1 is the sewing
    conjugate of the loop at k1 = 0, so its eigenphases repeat the first row;
    that closing point is drawn at k1/|G1| = 1 to complete the period.
    Markers only, no connecting lines: phases live on (-pi, pi] and a Chern
    number |C| appears as a net winding across the panel.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    phases = np.asarray(phases)
    closed = np.vstack([phases, phases[:1]])
    coordinate = np.arange(len(closed), dtype=float) / len(phases)
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=200)
    ax.plot(coordinate, closed, "o", color=BLUE, ms=4.0, clip_on=False)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([-np.pi, 0.0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    ax.set_xlabel(r"$k_1/|G_1|$")
    ax.set_ylabel("Wilson-loop phase")
    ax.set_title(title, fontsize=10)
    ax.grid(False)                     # framed axes, no interior grid
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
