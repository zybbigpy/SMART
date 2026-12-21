"""Standard schema for mapping a microscopic model into projected HF."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Protocol

import numpy as np

from .conventions import InteractionKernels, hermiticity_error
from .interaction import build_from_vertices
from .solver import HFProblem


Array = np.ndarray


REQUIRED_ADAPTER_METADATA = (
    "model_name",
    "basis_ordering",
    "kmesh_shape",
    "kmesh_ordering",
    "active_labels",
    "microscopic_labels",
    "fourier_convention",
    "translation_convention",
    "interaction_normalization",
    "energy_unit",
    "rho_reference_definition",
    "symmetry_restrictions",
    "seed_type",
)


@dataclass(frozen=True)
class AdapterMetadata:
    """Human-readable convention record required from every model adapter."""

    model_name: str
    basis_ordering: Mapping[str, Any]
    kmesh_shape: Sequence[int]
    kmesh_ordering: str
    active_labels: Sequence[Any]
    microscopic_labels: Sequence[Any]
    fourier_convention: str
    translation_convention: str
    interaction_normalization: str
    energy_unit: str
    rho_reference_definition: str
    symmetry_restrictions: Any
    seed_type: str
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        extra = data.pop("extra")
        data.update(extra)
        return data


class ModelAdapter(Protocol):
    """Minimal protocol for reusable model adapters."""

    def build(self) -> "AdapterResult":
        """Return canonical projected-HF arrays and convention metadata."""


def metadata_dict(metadata: Mapping[str, Any] | AdapterMetadata) -> dict[str, Any]:
    if isinstance(metadata, AdapterMetadata):
        return metadata.as_dict()
    if is_dataclass(metadata):
        return asdict(metadata)  # type: ignore[arg-type]
    return dict(metadata)


def validate_adapter_metadata(metadata: Mapping[str, Any] | AdapterMetadata) -> dict[str, Any]:
    """Return a plain metadata dict after checking required convention fields."""

    data = metadata_dict(metadata)
    missing = [key for key in REQUIRED_ADAPTER_METADATA if key not in data]
    if missing:
        raise ValueError(f"Adapter metadata is missing required fields: {missing}")
    empty = []
    for key in REQUIRED_ADAPTER_METADATA:
        value = data[key]
        if value is None:
            empty.append(key)
        elif isinstance(value, str) and value == "":
            empty.append(key)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 0:
            empty.append(key)
        elif isinstance(value, Mapping) and len(value) == 0:
            empty.append(key)
    if empty:
        raise ValueError(f"Adapter metadata has empty required fields: {empty}")
    return data


@dataclass(frozen=True)
class AdapterResult:
    """Canonical output of a model adapter before self-consistency.

    Provide either complete dense kernels or channel vertices with couplings.
    Vertices are compiled into complete dense KH and KF before SCF.
    """

    h0: Array
    psi: Array
    metadata: Mapping[str, Any] | AdapterMetadata
    vertices: Array | None = None
    coupling_direct: Array | None = None
    coupling_exchange: Array | None = None
    kernels: InteractionKernels | None = None
    rho_reference: Array | None = None
    orthonormality_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        h0 = np.asarray(self.h0)
        psi = np.asarray(self.psi)
        if h0.ndim != 3 or h0.shape[-1] != h0.shape[-2]:
            raise ValueError(f"h0 must have shape [Nk,Na,Na], got {h0.shape}")
        if psi.ndim != 3:
            raise ValueError(f"psi must have shape [Nk,Nmicro,Na], got {psi.shape}")
        if psi.shape[0] != h0.shape[0] or psi.shape[2] != h0.shape[1]:
            raise ValueError(
                f"psi shape {psi.shape} is incompatible with h0 shape {h0.shape}"
            )
        if hermiticity_error(h0) > 1e-10:
            raise ValueError("h0 must be Hermitian")
        overlap = np.swapaxes(psi.conj(), -1, -2) @ psi
        identity = np.eye(h0.shape[1], dtype=complex)
        if np.max(np.abs(overlap - identity[None, ...])) > self.orthonormality_tolerance:
            raise ValueError("psi columns are not orthonormal within tolerance")
        if self.rho_reference is not None and np.asarray(self.rho_reference).shape != h0.shape:
            raise ValueError("rho_reference must have the same shape as h0")
        if self.kernels is not None:
            if self.kernels.nk != h0.shape[0] or self.kernels.nactive != h0.shape[1]:
                raise ValueError("kernels are incompatible with h0")
        validate_adapter_metadata(self.metadata)
        has_vertices = any(
            item is not None
            for item in (self.vertices, self.coupling_direct, self.coupling_exchange)
        )
        if has_vertices and not all(
            item is not None
            for item in (self.vertices, self.coupling_direct, self.coupling_exchange)
        ):
            raise ValueError(
                "vertices, coupling_direct, and coupling_exchange must be provided together"
            )
        if self.kernels is None and not has_vertices:
            raise ValueError("AdapterResult needs complete kernels or vertex couplings")

    @property
    def nk(self) -> int:
        return int(np.asarray(self.h0).shape[0])

    @property
    def nactive(self) -> int:
        return int(np.asarray(self.h0).shape[1])

    @property
    def nmicro(self) -> int:
        return int(np.asarray(self.psi).shape[1])

    def convention_metadata(self) -> dict[str, Any]:
        return validate_adapter_metadata(self.metadata)

    def build_kernels(self, *, metadata: Mapping[str, Any] | None = None) -> InteractionKernels:
        """Return complete derivative-ready kernels, building them with JAX if needed."""

        if self.kernels is not None:
            return self.kernels
        if self.vertices is None or self.coupling_direct is None or self.coupling_exchange is None:
            raise ValueError("No complete kernels or vertex couplings are available")
        kernel_metadata = self.convention_metadata()
        if metadata:
            kernel_metadata.update(dict(metadata))
        return build_from_vertices(
            self.psi,
            self.vertices,
            self.coupling_direct,
            self.coupling_exchange,
            metadata=kernel_metadata,
        )

    def as_hf_problem(
        self,
        occupation_policy: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
        thermal_energy: float | None = None,
    ) -> HFProblem:
        """Construct an explicit-kernel HFProblem with adapter metadata attached."""

        problem_metadata = self.convention_metadata()
        if metadata:
            problem_metadata.update(dict(metadata))
        return HFProblem(
            np.asarray(self.h0),
            self.build_kernels(),
            occupation_policy,
            rho_reference=self.rho_reference,
            metadata=problem_metadata,
            thermal_energy=thermal_energy,
        )
