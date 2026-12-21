from __future__ import annotations

from pathlib import Path

import numpy as np

from .topology import reconstruct_microscopic


def _difference_sort_key(value: tuple[int, int]) -> tuple[int, float]:
    m, n = value
    shell = max(abs(m), abs(n), abs(m - n))
    angle = float(np.arctan2(np.sqrt(3.0) * n, 2.0 * m - n))
    return shell, angle


def occupied_density_fourier(
    active_wavefunctions: np.ndarray,
    hf_eigenvectors: np.ndarray,
    occupations: np.ndarray,
    microscopic_g_integer: np.ndarray,
    microscopic_channel_index: np.ndarray,
    microscopic_layer_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Return layer density coefficients in the supplied envelope basis."""

    microscopic = reconstruct_microscopic(active_wavefunctions, hf_eigenvectors)
    occupation = np.asarray(occupations, dtype=float)
    g_labels = np.asarray(microscopic_g_integer, dtype=int)
    channel_labels = np.asarray(microscopic_channel_index, dtype=int)
    layer_labels = np.asarray(microscopic_layer_index, dtype=int)
    nmicro = microscopic.shape[1]
    if any(array.shape[0] != nmicro for array in (g_labels, channel_labels, layer_labels)):
        raise ValueError("Microscopic labels do not match active_wavefunctions")

    g_values = sorted({tuple(value) for value in g_labels.tolist()}, key=_difference_sort_key)
    channels = sorted(set(channel_labels.tolist()))
    g_lookup = {value: index for index, value in enumerate(g_values)}
    channel_lookup = {value: index for index, value in enumerate(channels)}
    ordered = np.full((len(g_values), len(channels)), -1, dtype=int)
    channel_layer = np.full(len(channels), -1, dtype=int)
    for micro_index, (g_value, channel, layer) in enumerate(
        zip(g_labels, channel_labels, layer_labels)
    ):
        ig = g_lookup[tuple(g_value)]
        ic = channel_lookup[int(channel)]
        if ordered[ig, ic] != -1:
            raise ValueError("Microscopic (G, channel) labels are not unique")
        ordered[ig, ic] = micro_index
        if channel_layer[ic] not in (-1, int(layer)):
            raise ValueError("A microscopic channel maps to more than one layer")
        channel_layer[ic] = int(layer)
    if np.any(ordered < 0):
        raise ValueError("Microscopic basis does not form a complete G-by-channel product")

    wave = microscopic[:, ordered, :]
    differences = sorted(
        {
            (out[0] - incoming[0], out[1] - incoming[1])
            for out in g_values
            for incoming in g_values
        },
        key=_difference_sort_key,
    )
    difference_lookup = {value: index for index, value in enumerate(differences)}
    layer_count = int(np.max(layer_labels)) + 1
    coefficients = np.zeros((len(differences), layer_count), dtype=complex)
    for gout, out_value in enumerate(g_values):
        outgoing = wave[:, gout]
        for gin, in_value in enumerate(g_values):
            incoming = wave[:, gin]
            q_value = (out_value[0] - in_value[0], out_value[1] - in_value[1])
            channel_density = np.einsum(
                "kcn,kn,kcn->c",
                outgoing.conj(),
                occupation,
                incoming,
                optimize=True,
            ) / microscopic.shape[0]
            for layer in range(layer_count):
                coefficients[difference_lookup[q_value], layer] += channel_density[
                    channel_layer == layer
                ].sum()

    zero = difference_lookup[(0, 0)]
    hermiticity_error = 0.0
    for q_value, index in difference_lookup.items():
        reverse = difference_lookup[(-q_value[0], -q_value[1])]
        hermiticity_error = max(
            hermiticity_error,
            float(np.max(np.abs(coefficients[index] - coefficients[reverse].conj()))),
        )
    return (
        np.asarray(differences, dtype=int),
        coefficients,
        {
            "electrons_per_cell": float(coefficients[zero].real.sum()),
            "fourier_hermiticity_error": hermiticity_error,
        },
    )


def real_space_density(
    q_integer: np.ndarray,
    layer_density_fourier: np.ndarray,
    *,
    grid_size: int = 181,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    coordinate = np.linspace(0.0, 1.0, grid_size)
    u, v = np.meshgrid(coordinate, coordinate, indexing="ij")
    phase = np.exp(
        -2.0j
        * np.pi
        * (
            q_integer[:, 0, None, None] * u[None]
            + q_integer[:, 1, None, None] * v[None]
        )
    )
    complex_density = np.einsum(
        "qL,quv->Luv", layer_density_fourier, phase, optimize=True
    )
    return u, v, complex_density.real, float(np.max(np.abs(complex_density.imag)))


def plot_density(
    layer_density_nm2: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    a_vectors_nm: np.ndarray,
    outdir: Path,
    *,
    label: str,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    a1, a2 = np.asarray(a_vectors_nm)
    x = a1[0] * u + a2[0] * v
    y = a1[1] * u + a2[1] * v
    outline = np.asarray([[0.0, 0.0], a1, a1 + a2, a2, [0.0, 0.0]])
    total = layer_density_nm2.sum(axis=0)

    def decorate(axis) -> None:
        axis.plot(outline[:, 0], outline[:, 1], color="white", linewidth=0.8)
        axis.set_aspect("equal")
        axis.set_xlabel("x [nm]")
        axis.set_ylabel("y [nm]")

    total_path = outdir / f"{label}_occupied_density.png"
    figure, axis = plt.subplots(figsize=(5.2, 4.5), constrained_layout=True)
    image = axis.pcolormesh(x, y, total, shading="auto", cmap="magma")
    decorate(axis)
    axis.set_title(f"{label}: total occupied density")
    figure.colorbar(image, ax=axis, label="electrons nm$^{-2}$")
    figure.savefig(total_path, dpi=220)
    plt.close(figure)

    layer_path = outdir / f"{label}_occupied_density_layers.png"
    figure, axes = plt.subplots(2, 3, figsize=(10.8, 7.0), constrained_layout=True)
    for layer, axis in enumerate(axes.flat[: len(layer_density_nm2)]):
        image = axis.pcolormesh(x, y, layer_density_nm2[layer], shading="auto", cmap="magma")
        decorate(axis)
        axis.set_title(f"Layer {layer + 1}")
        figure.colorbar(image, ax=axis, label="electrons nm$^{-2}$")
    axis = axes.flat[-1]
    image = axis.pcolormesh(x, y, total, shading="auto", cmap="magma")
    decorate(axis)
    axis.set_title("Total")
    figure.colorbar(image, ax=axis, label="electrons nm$^{-2}$")
    figure.suptitle(f"{label}: layer-resolved occupied density")
    figure.savefig(layer_path, dpi=200)
    plt.close(figure)
    return {"total_density_figure": str(total_path), "layer_density_figure": str(layer_path)}
