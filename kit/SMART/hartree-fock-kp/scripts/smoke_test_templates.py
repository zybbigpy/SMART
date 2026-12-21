#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


SKILL_DIR = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = SKILL_DIR / "assets" / "templates"
sys.path.insert(0, str(TEMPLATE_DIR))

from hf_solver import (  # noqa: E402
    BOLTZMANN_EV_PER_K,
    HFConfig,
    assert_eigenvector_normalization,
    energy_per_particle,
    make_fock,
    run_hf,
)
from models.bhz import BHZModel  # noqa: E402


def check_numpy_eigh_normalization() -> None:
    matrix = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    _, vectors = np.linalg.eigh(matrix)
    assert_eigenvector_normalization(vectors, label="np.linalg.eigh sanity check")


def main() -> None:
    check_numpy_eigh_normalization()
    if not np.isclose(BOLTZMANN_EV_PER_K, 0.0259 / 300.0):
        raise AssertionError("finite-temperature k_B convention is not legacy-compatible.")

    model = BHZModel()
    params = {"mesh": {"nk": 3, "cutoff": 0.05}, "interaction": {"strength": 0.03}}
    config = HFConfig(max_iter=3, mixing=0.6, seed_amplitude=0.0, filling=0)
    result = run_hf(model, params, config)

    if abs(result.electron_number - model.cnp_electrons(len(model.kmesh(params)), params)) > 1e-8:
        raise AssertionError("Final physical density has the wrong electron number.")
    if not np.isfinite(result.energy_per_particle):
        raise AssertionError("Final energy is not finite.")

    final_fock = make_fock(result.density, make_vq_tensor_for_result(model, params))
    final_energy = energy_per_particle(result.density, result.h0, result.h0 + final_fock, int(result.electron_number))
    if abs(final_energy - result.energy_per_particle) > 1e-10:
        raise AssertionError("Reported energy is not computed from the final rebuilt density.")

    from test_weights_and_thermodynamics import WeightsAndThermodynamics
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WeightsAndThermodynamics)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("Weight/free-energy checks failed")

    print("smoke_test_templates.py: ok")


def make_vq_tensor_for_result(model: BHZModel, params: dict) -> np.ndarray:
    from hf_solver import make_vq_tensor, screened_coulomb

    kmesh = model.kmesh(params)
    interaction_params = params.get("interaction", {})
    return make_vq_tensor(
        kmesh,
        lambda q: screened_coulomb(q, interaction_params, q0_value=0.0),
        model.kmesh_weights(params),
    )


if __name__ == "__main__":
    main()
