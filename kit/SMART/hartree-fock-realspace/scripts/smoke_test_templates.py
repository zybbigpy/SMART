"""Check the periodic-chain adapter with independent small-system oracles.

    python scripts/smoke_test_templates.py --output <review-dir>/template_checks.json

The finite ring below is only an independent test representation. Production
SCF uses the bundled realspace_hf solver. Passing this smoke test does not
establish a ground state or cell/mesh convergence for a scientific task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

import numpy as np

SKILL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL_DIR / "assets" / "templates"))
from model_adapter import build_model, initial_fields  # noqa: E402
from realspace_hf import SCFSettings, energy_components, mean_field, solve, validate_result  # noqa: E402


def require_close(actual, expected, tolerance=1e-10):
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    if not np.isfinite(error) or error > tolerance:
        raise AssertionError(f"maximum error {error} exceeds {tolerance}")
    return error


def test_analytic_bands():
    """Closed dispersion for a staggered/dimerized chain, with spin doubling."""
    t1, t2, delta, a = -1.1, -0.7, 0.17, 1.3
    model = build_model(nk=11, lattice_spacing=a, t_intra=t1, t_inter=t2,
                        staggered_energy=delta, onsite_u=0.0, v_intra=0.0, v_inter=0.0)
    radius = np.sqrt(delta**2 + t1**2 + t2**2 + 2*t1*t2*np.cos(model.kpoints[:, 0]*2*a))
    exact = np.stack([-radius, -radius, radius, radius], axis=1)
    error = require_close(np.linalg.eigvalsh(model.h0), exact)
    return {"max_band_error": error, "tolerance": 1e-10, "nk": model.nk}


def test_periodic_v_against_finite_ring():
    """Unfold the mesh to a ring and evaluate Wick energy without bond phases.

    Seven cells avoid small-torus bond aliases. The spinful random densities
    test complex off-diagonal exchange. The ring has exactly two V pairs per
    cell, independently enumerated in real space.
    """
    nc, a = 7, 1.2
    t1, t2, delta = -1.0 + 0.19j, -0.6 - 0.11j, 0.21
    onsite = np.array([1.4, 2.1])
    v1, v2 = 0.37, 0.23
    model = build_model(nk=nc, lattice_spacing=a, t_intra=t1, t_inter=t2,
                        staggered_energy=delta, onsite_u=onsite, v_intra=v1, v_inter=v2)
    size = 4 * nc
    h_ring = np.zeros((size, size), dtype=complex)
    pairs = []
    for cell in range(nc):
        sites = (2*cell, 2*cell+1)
        for site, epsilon in zip(sites, (delta, -delta)):
            h_ring[2*site:2*site+2, 2*site:2*site+2] = epsilon * np.eye(2)
        for i, j, hopping, interaction in (
            (2*cell, 2*cell+1, t1, v1),
            (2*cell+1, 2*((cell+1) % nc), t2, v2),
        ):
            si, sj = slice(2*i, 2*i+2), slice(2*j, 2*j+2)
            h_ring[si, sj] += hopping * np.eye(2)
            h_ring[sj, si] += hopping.conjugate() * np.eye(2)
            pairs.append((i, j, interaction))

    # c_(cell,i) = sum_k exp(+ik*(cell*L+tau_i)) c_(k,i)/sqrt(Nk).
    transform = np.zeros((size, size), dtype=complex)
    for cell in range(nc):
        for kidx, kval in enumerate(model.kpoints[:, 0]):
            for i in range(2):
                phase = np.exp(1j*kval*(cell*2*a + i*a))/np.sqrt(nc)
                for spin in range(2):
                    transform[4*cell+2*i+spin, 4*kidx+2*i+spin] = phase

    def unfold(blocks):
        diagonal_blocks = np.zeros((size, size), dtype=complex)
        for kidx, block in enumerate(blocks):
            diagonal_blocks[4*kidx:4*kidx+4, 4*kidx:4*kidx+4] = block
        return transform @ diagonal_blocks @ transform.conj().T

    def ring_energy(density):
        kinetic = float(np.trace(h_ring @ density).real / nc)
        charge = np.array([np.trace(density[2*i:2*i+2, 2*i:2*i+2]).real for i in range(2*nc)])
        eu = 0.0
        for i in range(2*nc):
            up, down = 2*i, 2*i+1
            eu += onsite[i % 2] * (density[up, up]*density[down, down]
                                    - density[up, down]*density[down, up]).real
        ev = 0.0
        for i, j, interaction in pairs:
            block = density[2*i:2*i+2, 2*j:2*j+2]
            ev += interaction * (charge[i]*charge[j] - np.sum(np.abs(block)**2))
        return np.array([kinetic, eu/nc, ev/nc])

    unitary_error = require_close(transform.conj().T @ transform, np.eye(size))
    hopping_error = require_close(unfold(model.h0), h_ring)
    rng = np.random.default_rng(271828)
    z = rng.normal(size=model.h0.shape) + 1j*rng.normal(size=model.h0.shape)
    vectors = np.linalg.qr(z)[0]
    occupations = rng.uniform(0.15, 0.85, size=(nc, 4))
    rho = (vectors * occupations[:, None, :]) @ vectors.conj().swapaxes(-1, -2)
    direct = ring_energy(unfold(rho))
    core = energy_components(model, rho)
    energy_error = require_close([core["kinetic"], core["onsite"], core["nonlocal_interaction"]], direct)
    z = rng.normal(size=model.h0.shape) + 1j*rng.normal(size=model.h0.shape)
    direction = (z + z.conj().swapaxes(-1, -2)) / 2
    direction /= np.max(np.abs(direction))
    eps = 1e-5
    derivative_fd = float((ring_energy(unfold(rho + eps*direction)).sum()
                           - ring_energy(unfold(rho - eps*direction)).sum()) / (2*eps))
    derivative_hf = float(np.einsum("kab,kba->", mean_field(model, rho), direction).real / nc)
    derivative_error = require_close(derivative_hf, derivative_fd, tolerance=1e-8)
    return {"ring_cells": nc, "v_pairs": len(pairs), "unitarity_error": unitary_error,
            "hopping_error": hopping_error, "max_energy_component_error": energy_error,
            "ring_energy_components_per_cell": direct.tolist(),
            "finite_difference_derivative": derivative_fd, "hf_derivative": derivative_hf,
            "derivative_error": derivative_error, "derivative_tolerance": 1e-8,
            "algebraic_tolerance": 1e-10}


def test_example_scf():
    model = build_model()
    settings = SCFSettings(max_iterations=1200, mixing="linear", beta=0.3, target_residual=1e-9)
    result = solve(model, 2.0, initial_fields=initial_fields(model), settings=settings)
    report = validate_result(model, result)
    if not report["accepted"]:
        raise AssertionError(json.dumps(report, allow_nan=False))
    return {"energy_per_two_site_cell": result.energies["total"],
            "residual": result.residual, "residual_tolerance": settings.target_residual,
            "iterations": result.iterations, "validation": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"suite": "realspace_adapter_template", "status": "pass", "checks": []}
    for test in (test_analytic_bands, test_periodic_v_against_finite_ring, test_example_scf):
        try:
            details = test()
            report["checks"].append({"name": test.__name__, "status": "pass", "details": details})
        except Exception as exc:
            report["status"] = "fail"
            report["checks"].append({"name": test.__name__, "status": "fail",
                                     "error": str(exc), "traceback": traceback.format_exc()})
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
