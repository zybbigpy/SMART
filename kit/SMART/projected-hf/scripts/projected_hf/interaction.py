"""Build complete derivative-ready projected Hartree and Fock kernels with JAX."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .conventions import InteractionKernels


Array = np.ndarray


@jax.jit
def _canonical_hartree(psi, vertices, vd):
    """Compile the canonical Hartree equations without changing their indices."""

    form_direct = jnp.einsum(
        "kma,Aqmn,knb->kqAab", psi.conj(), vertices, psi, optimize=True
    )
    return jnp.einsum(
        "qAB,kqAab,pqBdc->kpabcd",
        vd,
        form_direct,
        form_direct.conj(),
        optimize=True,
    )


@jax.jit
def _canonical_fock(psi, vertices, vx):
    """Compile the canonical Fock equations without changing their indices."""

    form_exchange = jnp.einsum(
        "kma,Aqmn,pnd->kpqAad", psi.conj(), vertices, psi, optimize=True
    )
    return jnp.einsum(
        "qkpAB,kpqAad,kpqBbc->kpabcd",
        vx,
        form_exchange,
        form_exchange.conj(),
        optimize=True,
    )


def _validated_inputs(
    psi: Array,
    vertices: Array,
    coupling_direct: Array | None = None,
    coupling_exchange: Array | None = None,
) -> tuple[Array, Array, Array | None, Array | None, int, int, int]:
    """Validate and cast canonical builder inputs to the project's JAX precision."""

    psi = np.asarray(psi, dtype=np.complex64)
    vertices = np.asarray(vertices, dtype=np.complex64)
    vd = None if coupling_direct is None else np.asarray(coupling_direct, dtype=np.complex64)
    vx = None if coupling_exchange is None else np.asarray(coupling_exchange, dtype=np.complex64)
    if psi.ndim != 3:
        raise ValueError(f"psi must have shape [Nk,Nmicro,Na], got {psi.shape}")
    nk, nmicro, nactive = psi.shape
    if vertices.ndim != 4 or vertices.shape[2:] != (nmicro, nmicro):
        raise ValueError("vertices must have shape [Nchannel,Nq,Nmicro,Nmicro]")
    nchannel, nq = vertices.shape[:2]
    if vd is not None and vd.shape != (nq, nchannel, nchannel):
        raise ValueError("coupling_direct has incompatible shape")
    if vx is not None and vx.shape != (nq, nk, nk, nchannel, nchannel):
        raise ValueError("coupling_exchange has incompatible shape")
    return psi, vertices, vd, vx, nk, nactive, nq


def build_hartree_from_vertices_jax(
    psi: Array,
    vertices: Array,
    coupling_direct: Array,
) -> Array:
    """Materialize the complete canonical KH with JIT-compiled JAX einsum."""

    psi, vertices, vd, _, _, _, _ = _validated_inputs(
        psi, vertices, coupling_direct=coupling_direct
    )
    return np.asarray(
        _canonical_hartree(jnp.asarray(psi), jnp.asarray(vertices), jnp.asarray(vd))
    )


def build_fock_from_vertices_jax(
    psi: Array,
    vertices: Array,
    coupling_exchange: Array,
) -> Array:
    """Materialize the complete canonical KF with JIT-compiled JAX einsum."""

    psi, vertices, _, vx, _, _, _ = _validated_inputs(
        psi, vertices, coupling_exchange=coupling_exchange
    )
    return np.asarray(
        _canonical_fock(jnp.asarray(psi), jnp.asarray(vertices), jnp.asarray(vx))
    )


def build_from_vertices(
    psi: Array,
    vertices: Array,
    coupling_direct: Array,
    coupling_exchange: Array,
    *,
    metadata: dict[str, Any] | None = None,
) -> InteractionKernels:
    """Project channel-resolved density interactions into the active space.

    Parameters
    ----------
    psi
        Active Bloch columns with shape ``[Nk,Nmicro,Na]``.
    vertices
        Microscopic density vertices ``Gamma[A,Q]`` with shape
        ``[Nchannel,Nq,Nmicro,Nmicro]``.
    coupling_direct
        Direct coupling ``V[Q,A,B]``. It contains no ``1/Nk`` factor.
    coupling_exchange
        Transfer-dependent coupling ``V[Q,k,p,A,B]``. It contains no ``1/Nk``
        factor. Momentum folding belongs in the model adapter.

    Returns
    -------
    InteractionKernels
        ``KH`` and ``KF`` in the common derivative-ready convention.
    """

    psi, vertices, vd, vx, nk, nactive, nq = _validated_inputs(
        psi, vertices, coupling_direct, coupling_exchange
    )

    # Build sequentially to control peak construction memory. Both complete
    # six-index arrays are still mandatory outputs and no term is contracted
    # with rho on the fly.
    kh = build_hartree_from_vertices_jax(psi, vertices, vd)
    kf = build_fock_from_vertices_jax(psi, vertices, vx)

    info = dict(metadata or {})
    info.update({
        "builder": "projected_hf canonical channel_vertices_v1 equations",
        "backend": "jax.numpy.einsum",
        "jax_version": jax.__version__,
        "jax_enable_x64": bool(jax.config.x64_enabled),
        "dtype": "complex64",
        "interaction_storage": "complete_explicit_dense_kernels",
        "all_declared_q_included": True,
        "nk": nk,
        "nactive": nactive,
        "nq": nq,
        "nchannel": int(vertices.shape[0]),
        "contains_k_normalization": False,
    })
    return InteractionKernels(kh=kh, kf=kf, metadata=info)


def build_density_density(
    psi: Array,
    trans: Array,
    v_direct: Array,
    v_exchange: Array,
    *,
    metadata: dict[str, Any] | None = None,
) -> InteractionKernels:
    """Convenience builder for a scalar density vertex.

    ``trans[Q,m,n]`` acts on the complete microscopic basis. If the physical
    translation acts only on plane waves, the model adapter must tensor it with
    identities on layer, orbital, and physical-spin spaces before calling this
    function.
    """

    psi = np.asarray(psi)
    trans = np.asarray(trans)
    if trans.ndim != 3:
        raise ValueError(f"trans must have shape [Nq,Nmicro,Nmicro], got {trans.shape}")
    nk = int(psi.shape[0])
    nq = int(trans.shape[0])
    vd = np.asarray(v_direct)
    vx = np.asarray(v_exchange)
    if vd.shape != (nq,):
        raise ValueError(f"v_direct must have shape {(nq,)}, got {vd.shape}")
    if vx.shape != (nq, nk, nk):
        raise ValueError(f"v_exchange must have shape {(nq, nk, nk)}, got {vx.shape}")
    return build_from_vertices(
        psi,
        trans[None, ...],
        vd[:, None, None],
        vx[..., None, None],
        metadata=metadata,
    )


def canonical_coupling_tables(
    kpoints: Array,
    q_vectors: Array,
    interaction: Any,
    *,
    unit_cell_area: float | None = None,
    q0_value: float | None = None,
    zero_tolerance: float = 1e-12,
) -> tuple[Array, Array]:
    """Direct and exchange tables oriented for the canonical builder.

    Returns ``coupling_direct[Q,...] = V(Q)`` and
    ``coupling_exchange[Q,k,p,...] = V(k - p + Q)``, the transfer carried by
    ``X[k,p,Q] = <psi[k]|Gamma[Q]|psi[p]>`` for Bloch states
    ``sum_G c_k(G) exp(i(k+G).r)`` and ``trans[Q,j,i] = 1`` when
    ``G_j = G_i + Q``. Adapters with that basis should call this instead of
    writing the transfer by hand.

    Parameters
    ----------
    kpoints
        ``[Nk,d]`` Cartesian momenta of the ``psi`` rows, in the same units
        and with the same origin used to build ``psi``.
    q_vectors
        ``[Nq,d]`` Cartesian transfer vectors in the order of the ``Q`` axis
        of ``trans`` or ``vertices``.
    interaction
        Callable on transfer vectors ``[...,d]`` returning ``[...]`` for one
        density channel or ``[...,Nchannel,Nchannel]``. For an isotropic
        interaction pass ``lambda q: V(np.linalg.norm(q, axis=-1))``. It must
        contain no ``1/Nk``.
    unit_cell_area
        For bare 2D Fourier interactions (energy times area), divide both tables
        by this real-space cell area. Omit for per-cell couplings. The solver
        supplies the remaining 1/Nk. q0_value uses the input interaction units.
    q0_value
        If given, replaces the value at every zero transfer (Hartree ``Q=0``
        and the exchange ``k=p, Q=0`` self term). If ``None`` the callable's
        own value is used, so it must be finite there.
    zero_tolerance
        Relative tolerance, scaled by the largest transfer norm, for zero.

    The tables can be passed to ``build_density_density`` (scalar output) or
    ``build_from_vertices`` (channel output). A basis written as
    ``exp(i(k-G).r)`` or the opposite translation reverses the transfer; such
    an adapter must derive its own table instead of using this helper.
    """

    kpoints = np.asarray(kpoints, dtype=float)
    q_vectors = np.asarray(q_vectors, dtype=float)
    if kpoints.ndim != 2 or q_vectors.ndim != 2 or kpoints.shape[1] != q_vectors.shape[1]:
        raise ValueError(
            f"kpoints [Nk,d] and q_vectors [Nq,d] must share d, got {kpoints.shape} and {q_vectors.shape}"
        )
    nk, nq = kpoints.shape[0], q_vectors.shape[0]
    if nk == 0 or nq == 0 or kpoints.shape[1] == 0:
        raise ValueError("momentum and transfer arrays must be nonempty")
    if not (np.all(np.isfinite(kpoints)) and np.all(np.isfinite(q_vectors))):
        raise ValueError("momenta and transfers must be finite")
    if not np.isfinite(zero_tolerance) or zero_tolerance < 0:
        raise ValueError("zero_tolerance must be finite and nonnegative")
    transfer = (
        kpoints[None, :, None, :] - kpoints[None, None, :, :] + q_vectors[:, None, None, :]
    )  # [Q,k,p,d] = k - p + Q
    direct = np.asarray(interaction(q_vectors))
    exchange = np.asarray(interaction(transfer))
    if direct.shape[:1] != (nq,) or exchange.shape[:3] != (nq, nk, nk):
        raise ValueError(
            "interaction must map [...,d] to [...] or [...,Nchannel,Nchannel]; got "
            f"{direct.shape} for Q and {exchange.shape} for k-p+Q"
        )
    if direct.shape[1:] != exchange.shape[3:]:
        raise ValueError(f"channel shapes differ: {direct.shape[1:]} vs {exchange.shape[3:]}")
    if q0_value is not None:
        scale = max(1.0, float(np.max(np.linalg.norm(transfer, axis=-1))))
        zero_q = np.linalg.norm(q_vectors, axis=-1) <= zero_tolerance * scale
        zero_t = np.linalg.norm(transfer, axis=-1) <= zero_tolerance * scale
        direct = direct.astype(np.result_type(direct, q0_value), copy=True)
        exchange = exchange.astype(np.result_type(exchange, q0_value), copy=True)
        direct[zero_q] = q0_value
        exchange[zero_t] = q0_value
    if unit_cell_area is not None:
        area = np.asarray(unit_cell_area)
        if area.ndim or area.dtype.kind not in "iuf" or not np.isfinite(area) or area <= 0:
            raise ValueError("unit_cell_area must be a finite positive real scalar")
        direct, exchange = direct / float(area), exchange / float(area)
    if not (np.all(np.isfinite(direct)) and np.all(np.isfinite(exchange))):
        raise ValueError("interaction is not finite on every transfer; pass q0_value for q = 0")
    return direct, exchange



class ExchangeOrientationError(ValueError):
    """An exchange table disagrees with the explicitly declared transfer."""


def verify_exchange_orientation(
    coupling_exchange: Array,
    *,
    kpoints: Array,
    q_vectors: Array,
    interaction: Any,
    unit_cell_area: float | None = None,
    q0_value: float | None = None,
    zero_tolerance: float = 1e-12,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict[str, Any]:
    """Compare a table directly with V(k-p+Q) in the canonical convention.

    This requires the adapter's declared Cartesian momenta, Q ordering,
    interaction and q=0 prescription, with the same units/normalization as
    the table. Scalar and channel-resolved (including complex/signed) tables
    are supported. The result says nothing about whether those declarations
    describe the intended physical model; retain independent Wick or legacy
    self-energy tests.

    No exchange-energy score or assumption about which projected states have
    the largest overlaps enters this check. General builders do not call it
    automatically: their raw arrays carry no momentum geometry. Other Fourier
    conventions require an independently derived reference instead.
    """
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol >= 0 and atol >= 0):
        raise ValueError("rtol and atol must be finite and nonnegative")
    _, expected = canonical_coupling_tables(
        kpoints, q_vectors, interaction, q0_value=q0_value,
        zero_tolerance=zero_tolerance, unit_cell_area=unit_cell_area,
    )
    actual = np.asarray(coupling_exchange)
    if actual.shape != expected.shape:
        raise ExchangeOrientationError(
            f"exchange table shape {actual.shape} differs from declared {expected.shape}"
        )
    if not np.all(np.isfinite(actual)):
        raise ExchangeOrientationError("exchange table contains non-finite values")
    error = np.abs(actual - expected)
    limit = atol + rtol * np.abs(expected)
    if np.any(error > limit):
        index = np.unravel_index(np.argmax(error - limit), error.shape)
        raise ExchangeOrientationError(
            f"exchange table disagrees with declared V(k-p+Q) at {index}: "
            f"error {error[index]:.6g} exceeds {limit[index]:.6g}; check momentum "
            "orientation, Q ordering, units, normalization, and the q=0 prescription"
        )
    return {"status": "passed", "method": "declared_transfer_comparison",
            "transfer": "k-p+Q", "max_absolute_error": float(np.max(error)),
            "rtol": float(rtol), "atol": float(atol)}
