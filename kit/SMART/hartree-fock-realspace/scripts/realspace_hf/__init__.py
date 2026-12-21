"""Number-conserving spinful real-space/supercell Hartree--Fock.

Use the accompanying skill for model specification, convergence policy and
physical validation. All energies and particle numbers refer to one supercell.
"""

from .core import (
    PAULI, HFModel, HFFields, InteractionBond, SCFSettings, SCFResult, ValidationPolicy,
    embed_spin, fields_from_charge_spin, fields_from_density,
    fields_from_eigensystem, charge_spin, mean_field, energy_components,
    occupations_fixed_number, solve, validate_result,
)

__all__ = [
    "PAULI", "HFModel", "HFFields", "InteractionBond", "SCFSettings",
    "SCFResult", "ValidationPolicy", "embed_spin", "fields_from_charge_spin", "fields_from_density",
    "fields_from_eigensystem", "charge_spin", "mean_field", "energy_components",
    "occupations_fixed_number", "solve", "validate_result",
]
