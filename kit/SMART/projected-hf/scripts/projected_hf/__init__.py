"""Convention-first projected Hartree-Fock reference implementation."""

from .adapter import (
    AdapterMetadata,
    AdapterResult,
    ModelAdapter,
    REQUIRED_ADAPTER_METADATA,
    validate_adapter_metadata,
)
from .conventions import InteractionKernels, contract_kernel, validate_problem_shapes
from .initial_projectors import (
    SymmetryAction,
    aufbau_projector,
    coherent_flavor_operator,
    from_seed_operator,
    finite_temperature_density,
    finite_temperature_density_from_eigensystem,
    pauli_seed,
    project_to_fixed_rank,
    random_fixed_rank,
    sector_projector,
    symmetry_constrained_projector,
    symmetrize_density,
)
from .interaction import (
    ExchangeOrientationError,
    canonical_coupling_tables,
    build_density_density,
    build_fock_from_vertices_jax,
    build_from_vertices,
    build_hartree_from_vertices_jax,
    verify_exchange_orientation,
)
from .legacy_check import (
    ExchangeOrientationDiagnosis,
    SelfEnergyComparison,
    compare_self_energy,
    diagnose_exchange_momentum_orientation,
)
from .mixing import (
    AndersonMixing,
    DIISMixing,
    EnergyGridMixing,
    LinearMixing,
    NoMixing,
    QuadraticOptimalMixing,
)
from .occupations import BOLTZMANN_EV_PER_K, FermiDirac, ZeroTemperature
from .results import HFRunArtifact, load_hf_run, save_hf_run
from .solver import HFProblem, HFResult, ProjectedHFSolver
from .thermodynamics import entropy_over_kb

__version__ = "0.2.0"

__all__ = [
    "AdapterMetadata",
    "AdapterResult",
    "BOLTZMANN_EV_PER_K",
    "AndersonMixing",
    "DIISMixing",
    "EnergyGridMixing",
    "ExchangeOrientationDiagnosis",
    "ExchangeOrientationError",
    "FermiDirac",
    "HFProblem",
    "HFResult",
    "HFRunArtifact",
    "InteractionKernels",
    "LinearMixing",
    "ModelAdapter",
    "NoMixing",
    "ProjectedHFSolver",
    "QuadraticOptimalMixing",
    "REQUIRED_ADAPTER_METADATA",
    "SelfEnergyComparison",
    "SymmetryAction",
    "ZeroTemperature",
    "aufbau_projector",
    "build_density_density",
    "build_fock_from_vertices_jax",
    "build_from_vertices",
    "build_hartree_from_vertices_jax",
    "canonical_coupling_tables",
    "coherent_flavor_operator",
    "compare_self_energy",
    "contract_kernel",
    "diagnose_exchange_momentum_orientation",
    "finite_temperature_density",
    "finite_temperature_density_from_eigensystem",
    "entropy_over_kb",
    "from_seed_operator",
    "pauli_seed",
    "project_to_fixed_rank",
    "random_fixed_rank",
    "sector_projector",
    "load_hf_run",
    "save_hf_run",
    "symmetry_constrained_projector",
    "symmetrize_density",
    "validate_adapter_metadata",
    "validate_problem_shapes",
    "verify_exchange_orientation",
]
