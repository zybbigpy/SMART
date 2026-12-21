#!/usr/bin/env python3
"""Deterministic validation suite for the bundled projected_hf package."""

from __future__ import annotations

import itertools
import tempfile
import unittest

try:
    import jax
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        "JAX and NumPy are required. Activate an environment that provides both, "
        "for example with conda activate base."
    ) from exc

from projected_hf.adapter import AdapterMetadata, AdapterResult, validate_adapter_metadata
from projected_hf.conventions import (
    InteractionKernels,
    contract_kernel,
    kernel_hermiticity_error,
    kernel_pair_error,
    trace_pair,
    validate_density,
    validate_eigh_eigenvectors,
)
from projected_hf.convergence import ConvergencePolicy
from projected_hf.initial_projectors import (
    SymmetryAction,
    aufbau_projector,
    coherent_flavor_operator,
    finite_temperature_density,
    finite_temperature_density_from_eigensystem,
    pauli,
    random_fixed_rank,
    symmetry_constrained_projector,
)
from projected_hf.interaction import (
    ExchangeOrientationError,
    verify_exchange_orientation,
    build_density_density,
    build_from_vertices,
    canonical_coupling_tables,
)
from projected_hf.legacy_check import (
    SelfEnergyComparison,
    compare_self_energy,
    diagnose_exchange_momentum_orientation,
)
from projected_hf.mixing import DIISMixing, LinearMixing, NoMixing
from projected_hf.observables import density_diagnostics, density_from_orbitals, energy_components
from projected_hf.occupations import FermiDirac, ZeroTemperature
from projected_hf.results import load_hf_run, save_hf_run
from projected_hf.solver import HFProblem, ProjectedHFSolver
from projected_hf.solver_fast import SingleContractionSolver
from projected_hf.topology import chern_number, wilson_loop_phases
from test_thermodynamics import ProjectedThermodynamicsValidation


def random_unitary(rng: np.random.Generator, size: int) -> np.ndarray:
    z = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    q, r = np.linalg.qr(z)
    phases = np.diag(r)
    phases = np.where(np.abs(phases) > 0, phases / np.abs(phases), 1.0)
    return q * phases.conj()


class ProjectedHFValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(20260710)

    def test_numpy_eigh_returns_normalized_vectors(self) -> None:
        matrix = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        _, vectors = np.linalg.eigh(matrix)
        validate_eigh_eigenvectors(vectors, label="np.linalg.eigh sanity check")

    def test_single_precision_hamiltonian_gets_double_precision_eigensystem(self) -> None:
        """Regress the complex64 input that failed the strict normalization gate."""
        rng = np.random.default_rng(12)
        x = (rng.normal(size=(2, 4, 4)) + 1j*rng.normal(size=(2, 4, 4))).astype(np.complex64)
        complex_h0 = (x + x.conj().swapaxes(-1, -2)) / 2
        zero = np.zeros((2, 2, 4, 4, 4, 4), dtype=np.complex64)
        for h0 in (complex_h0, complex_h0.real.copy()):
            reference_h0 = h0.astype(np.complex128)
            expected_values = np.linalg.eigvalsh(reference_h0)
            for policy in (ZeroTemperature(4), FermiDirac(4, 1e-5), FermiDirac(4, .15)):
                results = []
                for solver_type in (ProjectedHFSolver, SingleContractionSolver):
                    with self.subTest(dtype=h0.dtype, policy=policy, solver=solver_type.__name__):
                        problem = HFProblem(h0, InteractionKernels(zero, zero), policy)
                        solver = solver_type(problem, mixing=NoMixing())
                        result = solver.solve(np.broadcast_to(.5*np.eye(4), h0.shape))
                        results.append(result)
                        self.assertTrue(result.converged)
                        self.assertEqual(result.eigenvectors.dtype, np.dtype(np.complex128))
                        self.assertEqual(result.eigenvalues.dtype, np.dtype(np.float64))
                        validate_eigh_eigenvectors(result.eigenvectors)  # Unchanged 1e-10 gate.
                        np.testing.assert_allclose(result.eigenvalues, expected_values, atol=1e-12, rtol=0)
                        np.testing.assert_allclose(reference_h0 @ result.eigenvectors,
                                                   result.eigenvectors * result.eigenvalues[:, None, :],
                                                   atol=1e-12, rtol=0)
                        self.assertAlmostEqual(np.trace(result.rho, axis1=1, axis2=2).real.sum(), 4., places=10)
                        self.assertTrue(np.isfinite(result.thermodynamics["free_energy"]))
                        # Promotion must not change stored inputs or kernel precision.
                        self.assertEqual(problem.h0.dtype, h0.dtype)
                        self.assertEqual(problem.kernels.kh.dtype, np.dtype(np.complex64))
                        self.assertEqual(problem.kernels.kf.dtype, np.dtype(np.complex64))
                        bad_vectors = result.eigenvectors.copy()
                        bad_vectors[:, :, 0] *= 1.001
                        with self.assertRaisesRegex(ValueError, "normalization"):
                            validate_eigh_eigenvectors(bad_vectors)
                if len(results) == 2:
                    np.testing.assert_allclose(results[0].rho, results[1].rho, atol=1e-12, rtol=0)

    def test_density_validation_rejects_nonfinite_values(self) -> None:
        finite = np.array([[[0.5, 0.25j], [-0.25j, 0.5]]])
        validate_density(finite)
        for value in (float("nan"), float("inf"), -float("inf"), complex(0, float("nan"))):
            with self.subTest(value=value):
                invalid = finite.copy()
                invalid[0, 0, 0] = value
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    validate_density(invalid)

    def test_legacy_comparison_rejects_nonfinite_errors(self) -> None:
        self.assertTrue(SelfEnergyComparison(0.0, 1e-7).matches)
        self.assertFalse(SelfEnergyComparison(0.0, 1e-3).matches)
        for value in (float("nan"), float("inf"), -float("inf")):
            for field in ("hartree", "fock", "tolerance"):
                with self.subTest(value=value, field=field):
                    values = {"hartree": 0.0, "fock": 0.0, "tolerance": 1e-5}
                    values[field] = value
                    self.assertFalse(SelfEnergyComparison(**{
                        "max_hartree_error": values["hartree"],
                        "max_fock_error": values["fock"],
                        "tolerance": values["tolerance"],
                    }).matches)

    def scalar_kernels(self, nk: int = 2, nactive: int = 2, strength: float = 1.3):
        psi = np.broadcast_to(np.eye(nactive, dtype=complex), (nk, nactive, nactive)).copy()
        trans = np.eye(nactive, dtype=complex)[None, ...]
        vd = np.array([strength])
        vx = np.full((1, nk, nk), strength)
        return psi, build_density_density(psi, trans, vd, vx)

    def adapter_metadata(self) -> AdapterMetadata:
        return AdapterMetadata(
            model_name="validation_scalar",
            basis_ordering={
                "microscopic": "mu=(orbital)",
                "active": "a=(active_orbital)",
            },
            kmesh_shape=(2,),
            kmesh_ordering="row-major validation mesh",
            active_labels=["a0", "a1"],
            microscopic_labels=["mu0", "mu1"],
            fourier_convention="trans[Q,j,i]=1 when G_j=G_i+Q",
            translation_convention="identity scalar density vertex",
            interaction_normalization="KH/KF contain no 1/Nk",
            energy_unit="validation energy",
            rho_reference_definition="none",
            symmetry_restrictions="none",
            seed_type="validation fixed-rank projector",
        )

    def test_adapter_result_schema_builds_hf_problem(self) -> None:
        nk, nactive = 2, 2
        h0 = np.array([np.diag([-0.2, 0.1]), np.diag([-0.1, 0.2])], dtype=complex)
        psi = np.broadcast_to(np.eye(nactive, dtype=complex), (nk, nactive, nactive)).copy()
        vertices = np.eye(nactive, dtype=complex)[None, None, ...]
        direct = np.array([[[0.4]]])
        exchange = np.full((1, nk, nk, 1, 1), 0.4)
        adapter = AdapterResult(
            h0=h0,
            psi=psi,
            vertices=vertices,
            coupling_direct=direct,
            coupling_exchange=exchange,
            metadata=self.adapter_metadata(),
        )
        problem = adapter.as_hf_problem(ZeroTemperature(2))
        self.assertEqual(problem.metadata["model_name"], "validation_scalar")
        self.assertEqual(problem.kernels.kh.shape, (2, 2, 2, 2, 2, 2))

    def test_adapter_metadata_requires_conventions(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            validate_adapter_metadata({"model_name": "incomplete"})

    def test_scalar_kernel_index_convention(self) -> None:
        _, kernels = self.scalar_kernels()
        identity = np.eye(2)
        expected_h = 1.3 * np.einsum("ab,cd->abcd", identity, identity)
        expected_f = 1.3 * np.einsum("ad,bc->abcd", identity, identity)
        for k in range(2):
            for p in range(2):
                self.assertTrue(np.allclose(kernels.kh[k, p], expected_h))
                self.assertTrue(np.allclose(kernels.kf[k, p], expected_f))
        self.assertLess(kernel_pair_error(kernels.kh), 1e-12)
        self.assertLess(kernel_pair_error(kernels.kf), 1e-12)

    def test_complex_form_factor_kernel_symmetries(self) -> None:
        nk, nmicro, nactive = 3, 7, 2
        psi = np.empty((nk, nmicro, nactive), dtype=complex)
        for k in range(nk):
            psi[k] = random_unitary(self.rng, nmicro)[:, :nactive]
        vertices = np.eye(nmicro, dtype=complex)[None, None, ...]
        kernels = build_density_density(
            psi,
            vertices[0],
            np.array([0.0]),
            np.ones((1, nk, nk)),
        )
        self.assertLess(kernel_pair_error(kernels.kf), 1e-6)
        self.assertLess(kernel_hermiticity_error(kernels.kf), 1e-6)

    def test_continuum_interaction_area(self) -> None:
        # A single occupied momentum isolates the coefficient of a single summand.
        for n in (2, 3):
            nk = n**2
            k = np.indices((n, n)).reshape(2, nk).T * (2*np.pi / (n*np.sqrt(2.5)))
            q = np.zeros((1, 2))
            def bare(t):
                return np.where(np.linalg.norm(t, axis=-1) == 0, 0., 6.)
            options = dict(unit_cell_area=2.5, q0_value=6.)
            vd, vx = canonical_coupling_tables(k, q, bare, **options)
            verify_exchange_orientation(vx, kpoints=k, q_vectors=q, interaction=bare, **options)
            psi = np.ones((nk, 1, 1))
            kernels = build_density_density(psi, np.ones((1, 1, 1)), vd, vx)
            rho = np.zeros_like(psi)
            rho[0] = 1.
            solver = ProjectedHFSolver(HFProblem(np.zeros_like(rho), kernels, ZeroTemperature(1)))
            _, hartree, exchange = solver.mean_field(rho)
            for field in (hartree, exchange):  # Solver returns positive exchange before subtraction.
                np.testing.assert_allclose(field, 6. / (nk * 2.5), rtol=1e-6)
        for area in (0., -1., np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "unit_cell_area"):
                canonical_coupling_tables(k, q, bare, unit_cell_area=area)

    def test_mean_field_matches_scalar_analytic_result(self) -> None:
        _, kernels = self.scalar_kernels()
        rho = np.array(
            [
                [[0.8, 0.1j], [-0.1j, 0.2]],
                [[0.4, 0.05], [0.05, 0.6]],
            ],
            dtype=complex,
        )
        problem = HFProblem(np.zeros_like(rho), kernels, ZeroTemperature(2))
        solver = ProjectedHFSolver(problem)
        _, sigma_h, sigma_f = solver.mean_field(rho)
        total_trace = sum(np.trace(r) for r in rho)
        expected_h = 1.3 * total_trace / 2 * np.eye(2)
        expected_f = 1.3 * np.sum(rho, axis=0) / 2
        self.assertTrue(np.allclose(sigma_h, expected_h[None, ...]))
        self.assertTrue(np.allclose(sigma_f, expected_f[None, ...]))

    def test_jax_builds_and_contracts_complete_explicit_kernels(self) -> None:
        nk, nmicro, nactive, nq, nchannel = 2, 3, 2, 2, 2
        psi = np.array(
            [random_unitary(self.rng, nmicro)[:, :nactive] for _ in range(nk)],
            dtype=np.complex64,
        )
        vertices = (
            self.rng.normal(size=(nchannel, nq, nmicro, nmicro))
            + 1j * self.rng.normal(size=(nchannel, nq, nmicro, nmicro))
        ).astype(np.complex64)
        direct = (
            self.rng.normal(size=(nq, nchannel, nchannel))
            + 1j * self.rng.normal(size=(nq, nchannel, nchannel))
        ).astype(np.complex64)
        exchange = (
            self.rng.normal(size=(nq, nk, nk, nchannel, nchannel))
            + 1j * self.rng.normal(size=(nq, nk, nk, nchannel, nchannel))
        ).astype(np.complex64)

        kernels = build_from_vertices(psi, vertices, direct, exchange)
        form_direct = np.einsum(
            "kma,Aqmn,knb->kqAab", psi.conj(), vertices, psi, optimize=True
        )
        expected_h = np.einsum(
            "qAB,kqAab,pqBdc->kpabcd",
            direct,
            form_direct,
            form_direct.conj(),
            optimize=True,
        )
        form_exchange = np.einsum(
            "kma,Aqmn,pnd->kpqAad", psi.conj(), vertices, psi, optimize=True
        )
        expected_f = np.einsum(
            "qkpAB,kpqAad,kpqBbc->kpabcd",
            exchange,
            form_exchange,
            form_exchange.conj(),
            optimize=True,
        )

        complete_shape = (nk, nk, nactive, nactive, nactive, nactive)
        self.assertEqual(kernels.kh.shape, complete_shape)
        self.assertEqual(kernels.kf.shape, complete_shape)
        self.assertEqual(kernels.metadata["backend"], "jax.numpy.einsum")
        self.assertEqual(
            kernels.metadata["interaction_storage"],
            "complete_explicit_dense_kernels",
        )
        self.assertTrue(kernels.metadata["all_declared_q_included"])
        self.assertEqual(kernels.metadata["jax_version"], jax.__version__)
        self.assertTrue(np.allclose(kernels.kh, expected_h, rtol=2e-5, atol=2e-5))
        self.assertTrue(np.allclose(kernels.kf, expected_f, rtol=2e-5, atol=2e-5))

        rho = (
            self.rng.normal(size=(nk, nactive, nactive))
            + 1j * self.rng.normal(size=(nk, nactive, nactive))
        ).astype(np.complex64)
        expected_sigma = np.einsum(
            "kpabcd,pdc->kab", expected_f, rho, optimize=True
        )
        self.assertTrue(
            np.allclose(
                contract_kernel(kernels.kf, rho),
                expected_sigma,
                rtol=2e-5,
                atol=2e-5,
            )
        )

    def test_energy_directional_derivative(self) -> None:
        _, kernels = self.scalar_kernels(nk=2, nactive=2, strength=0.7)
        raw_h = self.rng.normal(size=(2, 2, 2)) + 1j * self.rng.normal(size=(2, 2, 2))
        h0 = 0.5 * (raw_h + np.swapaxes(raw_h.conj(), -1, -2))
        raw_rho = self.rng.normal(size=(2, 2, 2)) + 1j * self.rng.normal(size=(2, 2, 2))
        rho = 0.5 * (raw_rho + np.swapaxes(raw_rho.conj(), -1, -2))
        raw_direction = self.rng.normal(size=(2, 2, 2)) + 1j * self.rng.normal(size=(2, 2, 2))
        direction = 0.5 * (raw_direction + np.swapaxes(raw_direction.conj(), -1, -2))
        solver = ProjectedHFSolver(HFProblem(h0, kernels, ZeroTemperature(2)))
        # The required production backend is complex64. For this exactly
        # quadratic functional, a larger centered-difference step avoids
        # subtractive roundoff without introducing truncation error.
        eps = 1e-1
        numerical = (
            solver.energy_components(rho + eps * direction)["total"]
            - solver.energy_components(rho - eps * direction)["total"]
        ) / (2 * eps)
        sigma, _, _ = solver.mean_field(rho)
        analytic = np.real(trace_pair(h0 + sigma, direction)) / 2
        self.assertLess(abs(numerical - analytic), 1e-5)

    def test_active_basis_covariance(self) -> None:
        nk = 2
        nactive = 2
        psi, kernels = self.scalar_kernels(nk=nk, nactive=nactive, strength=0.4)
        h0 = np.array([np.diag([0.1, 0.8]), np.diag([0.2, 0.7])], dtype=complex)
        rho = random_fixed_rank(nk, nactive, 2, seed=17)
        solver = ProjectedHFSolver(HFProblem(h0, kernels, ZeroTemperature(2)))
        energy = solver.energy_components(rho)["total"]

        rotations = np.array([random_unitary(self.rng, nactive) for _ in range(nk)])
        psi_rot = psi @ rotations
        kernels_rot = build_density_density(
            psi_rot,
            np.eye(nactive, dtype=complex)[None, ...],
            np.array([0.4]),
            np.full((1, nk, nk), 0.4),
        )
        h0_rot = np.swapaxes(rotations.conj(), -1, -2) @ h0 @ rotations
        rho_rot = np.swapaxes(rotations.conj(), -1, -2) @ rho @ rotations
        solver_rot = ProjectedHFSolver(HFProblem(h0_rot, kernels_rot, ZeroTemperature(2)))
        self.assertAlmostEqual(energy, solver_rot.energy_components(rho_rot)["total"], places=10)

    def test_complex_hartree_active_basis_covariance(self) -> None:
        nk, nmicro, nactive = 2, 4, 2
        psi = np.array(
            [random_unitary(self.rng, nmicro)[:, :nactive] for _ in range(nk)]
        )
        raw_vertex = self.rng.normal(size=(nmicro, nmicro)) + 1j * self.rng.normal(
            size=(nmicro, nmicro)
        )
        vertex = 0.5 * (raw_vertex + raw_vertex.conj().T)
        vertices = vertex[None, None, ...]
        direct = np.ones((1, 1, 1))
        exchange = np.zeros((1, nk, nk, 1, 1))
        kernels = build_from_vertices(psi, vertices, direct, exchange)
        raw_h0 = self.rng.normal(size=(nk, nactive, nactive)) + 1j * self.rng.normal(
            size=(nk, nactive, nactive)
        )
        h0 = 0.5 * (raw_h0 + np.swapaxes(raw_h0.conj(), -1, -2))
        raw_rho = self.rng.normal(size=(nk, nactive, nactive)) + 1j * self.rng.normal(
            size=(nk, nactive, nactive)
        )
        rho = 0.5 * (raw_rho + np.swapaxes(raw_rho.conj(), -1, -2))
        energy = ProjectedHFSolver(HFProblem(h0, kernels, ZeroTemperature(2))).energy_components(rho)[
            "total"
        ]

        rotations = np.array([random_unitary(self.rng, nactive) for _ in range(nk)])
        rotated_kernels = build_from_vertices(
            psi @ rotations, vertices, direct, exchange
        )
        rotated_h0 = np.swapaxes(rotations.conj(), -1, -2) @ h0 @ rotations
        rotated_rho = np.swapaxes(rotations.conj(), -1, -2) @ rho @ rotations
        rotated_energy = ProjectedHFSolver(
            HFProblem(rotated_h0, rotated_kernels, ZeroTemperature(2))
        ).energy_components(rotated_rho)["total"]
        self.assertLess(abs(energy - rotated_energy), 2e-6)

    def test_graphene_like_global_su2_invariance(self) -> None:
        orbital = np.diag([-0.3, 0.4])
        h0_one = np.kron(orbital, np.eye(2))
        h0 = h0_one[None, ...]
        psi = np.eye(4, dtype=complex)[None, ...]
        kernels = build_density_density(
            psi,
            np.eye(4, dtype=complex)[None, ...],
            np.array([0.8]),
            np.ones((1, 1, 1)) * 0.8,
        )
        rho = random_fixed_rank(1, 4, 2, seed=23)
        solver = ProjectedHFSolver(HFProblem(h0, kernels, ZeroTemperature(2)))
        spin_rotation = random_unitary(self.rng, 2)
        rotation = np.kron(np.eye(2), spin_rotation)[None, ...]
        rho_rot = rotation @ rho @ np.swapaxes(rotation.conj(), -1, -2)
        self.assertLess(
            abs(
                solver.energy_components(rho)["total"]
                - solver.energy_components(rho_rot)["total"]
            ),
            1e-6,
        )

    def test_bhz_like_blocks_are_not_su2(self) -> None:
        sz = pauli()["z"]
        sx = pauli()["x"]
        h0 = sz[None, ...]
        rho = np.array([[[1.0, 0.0], [0.0, 0.0]]], dtype=complex)
        rotation = (np.eye(2) - 1j * sx) / np.sqrt(2)
        rho_rot = rotation[None, ...] @ rho @ rotation.conj().T[None, ...]
        zero = np.zeros((1, 1, 2, 2, 2, 2), dtype=complex)
        solver = ProjectedHFSolver(
            HFProblem(h0, InteractionKernels(zero, zero), ZeroTemperature(1))
        )
        self.assertGreater(
            abs(
                solver.energy_components(rho)["total"]
                - solver.energy_components(rho_rot)["total"]
            ),
            0.5,
        )

    def test_diis_mixing_matches_linear_mixing_fixed_point(self) -> None:
        h0 = np.array([np.diag([-0.2, 0.3]), np.diag([-0.1, 0.4])], dtype=complex)
        _, kernels = self.scalar_kernels(nk=2, nactive=2, strength=0.5)
        rho0 = random_fixed_rank(2, 2, 2, seed=41)
        convergence = ConvergencePolicy(
            density_tolerance=1e-11, energy_tolerance=1e-12, maximum_iterations=500
        )

        linear_result = ProjectedHFSolver(
            HFProblem(h0, kernels, ZeroTemperature(2)),
            mixing=LinearMixing(0.3),
            convergence=convergence,
        ).solve(rho0)
        diis_result = ProjectedHFSolver(
            HFProblem(h0, kernels, ZeroTemperature(2)),
            mixing=DIISMixing(history=6),
            convergence=convergence,
        ).solve(rho0)

        self.assertTrue(linear_result.converged)
        self.assertTrue(diis_result.converged)
        self.assertTrue(np.allclose(linear_result.rho, diis_result.rho, atol=1e-6))
        # DIIS is the point of adding it: it should reach the same fixed point
        # in materially fewer iterations than slow linear mixing here.
        self.assertLess(len(diis_result.history), len(linear_result.history))

    def test_diis_mixing_reset_gives_reproducible_runs(self) -> None:
        h0 = np.array([np.diag([-0.2, 0.3]), np.diag([-0.1, 0.4])], dtype=complex)
        _, kernels = self.scalar_kernels(nk=2, nactive=2, strength=0.5)
        rho0 = random_fixed_rank(2, 2, 2, seed=41)
        mixing = DIISMixing(history=6)
        problem_factory = lambda: HFProblem(h0, kernels, ZeroTemperature(2))
        convergence = ConvergencePolicy(
            density_tolerance=1e-11, energy_tolerance=1e-12, maximum_iterations=500
        )

        first = ProjectedHFSolver(problem_factory(), mixing=mixing, convergence=convergence).solve(rho0)
        # Reusing the same (stateful) mixing instance for a second, independent
        # solve() must not leak DIIS history from the first run.
        second = ProjectedHFSolver(problem_factory(), mixing=mixing, convergence=convergence).solve(rho0)

        self.assertEqual(len(first.history), len(second.history))
        self.assertTrue(np.allclose(first.rho, second.rho))

    def test_compare_self_energy_identifies_correct_adapter(self) -> None:
        _, kernels = self.scalar_kernels(nk=2, nactive=2, strength=0.6)
        rho = random_fixed_rank(2, 2, 2, seed=5)

        def legacy_sigma_h(legacy_rho):
            return contract_kernel(kernels.kh, np.swapaxes(legacy_rho, -1, -2))

        def legacy_sigma_f(legacy_rho):
            return contract_kernel(kernels.kf, np.swapaxes(legacy_rho, -1, -2))

        comparison = compare_self_energy(
            kernels,
            rho,
            legacy_sigma_h,
            legacy_sigma_f,
            rho_transform=lambda r: np.swapaxes(r, -1, -2),
        )
        self.assertTrue(comparison.matches)

    def test_diagnose_exchange_momentum_orientation_detects_swap(self) -> None:
        nk, nmicro, nactive = 3, 4, 2
        psi = np.array([random_unitary(self.rng, nmicro)[:, :nactive] for _ in range(nk)])
        vertices = np.eye(nmicro, dtype=complex)[None, None, ...]
        coupling_direct = np.zeros((1, 1, 1))
        coupling_exchange = self.rng.normal(size=(1, nk, nk, 1, 1)) + 1j * self.rng.normal(
            size=(1, nk, nk, 1, 1)
        )
        # Simulate a legacy code whose exchange form factor puts bra/ket at the
        # opposite momentum order from build_from_vertices's convention: its
        # self-energy is what you get from the *swapped* coupling table.
        swapped_kernels = build_from_vertices(
            psi, vertices, coupling_direct, np.swapaxes(coupling_exchange, 1, 2)
        )
        raw = self.rng.normal(size=(nk, nactive, nactive)) + 1j * self.rng.normal(
            size=(nk, nactive, nactive)
        )
        rho = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))

        def legacy_sigma_f(legacy_rho):
            return contract_kernel(swapped_kernels.kf, legacy_rho)

        diagnosis = diagnose_exchange_momentum_orientation(
            psi, vertices, coupling_direct, coupling_exchange, rho, legacy_sigma_f
        )
        self.assertFalse(diagnosis.as_given_matches)
        self.assertTrue(diagnosis.swap_recommended)
        self.assertLess(diagnosis.momentum_swapped_error, 1e-10)
        self.assertGreater(diagnosis.as_given_error, 1e-6)
        self.assertFalse(diagnosis.ambiguous)

    def test_reverse_bra_legacy_formula_maps_to_swapped_coupling(self) -> None:
        """Regress the common extended-zone legacy einsum, not a mock kernel."""

        nk, ng, nactive = 3, 3, 2
        k_values = np.array([-0.45, -0.05, 0.35])
        g_values = np.array([-1.0, 0.0, 1.0])
        q_values = g_values.copy()
        psi = np.array(
            [random_unitary(self.rng, ng)[:, :nactive] for _ in range(nk)]
        )

        vertices = np.zeros((1, len(q_values), ng, ng), dtype=complex)
        for q_index, q_value in enumerate(q_values):
            for g_out, out_value in enumerate(g_values):
                for g_in, in_value in enumerate(g_values):
                    if np.isclose(out_value, in_value + q_value):
                        vertices[0, q_index, g_out, g_in] = 1.0

        coupling_direct = np.zeros((len(q_values), 1, 1))
        coupling_exchange = np.empty((len(q_values), nk, nk, 1, 1))
        for q_index, q_value in enumerate(q_values):
            for k_index, k_value in enumerate(k_values):
                for p_index, p_value in enumerate(k_values):
                    transfer = p_value - k_value + q_value
                    coupling_exchange[q_index, k_index, p_index, 0, 0] = (
                        0.0 if np.isclose(transfer, 0.0) else 1.0 / (0.3 + transfer**2)
                    )

        # This is the legacy ordering used by the pressure-graphene code:
        # L_old[k,p,Q,a,b] = <psi[p,a]|Gamma[Q]|psi[k,b]>.
        legacy_form = np.einsum(
            "pia,kjb,qij->kpqab",
            psi.conj(),
            psi,
            vertices[0],
            optimize=True,
        )
        legacy_kernel = np.einsum(
            "qkp,kpqab,kpqcd->kpabcd",
            coupling_exchange[..., 0, 0],
            legacy_form,
            legacy_form.conj(),
            optimize=True,
        )

        raw = self.rng.normal(size=(nk, nactive, nactive)) + 1j * self.rng.normal(
            size=(nk, nactive, nactive)
        )
        rho = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2))

        def legacy_sigma_f(legacy_rho):
            return np.einsum(
                "ksabcd,sac->kdb", legacy_kernel, legacy_rho, optimize=True
            )

        diagnosis = diagnose_exchange_momentum_orientation(
            psi,
            vertices,
            coupling_direct,
            coupling_exchange,
            rho,
            legacy_sigma_f,
            rho_transform=lambda value: np.swapaxes(value, -1, -2),
        )
        self.assertFalse(diagnosis.as_given_matches)
        self.assertTrue(diagnosis.swap_recommended)
        self.assertLess(diagnosis.momentum_swapped_error, 1e-5)
        self.assertGreater(diagnosis.as_given_error, 1e-6)
        self.assertFalse(diagnosis.ambiguous)

    def test_noninteracting_solver(self) -> None:
        h0 = np.array(
            [np.diag([-1.0, 0.5]), np.diag([-0.7, 1.0])], dtype=complex
        )
        zero = np.zeros((2, 2, 2, 2, 2, 2), dtype=complex)
        problem = HFProblem(h0, InteractionKernels(zero, zero), ZeroTemperature(2))
        result = ProjectedHFSolver(
            problem,
            mixing=NoMixing(),
            convergence=ConvergencePolicy(
                density_tolerance=1e-12,
                energy_tolerance=1e-12,
                minimum_iterations=2,
                maximum_iterations=5,
            ),
        ).solve(random_fixed_rank(2, 2, 2, seed=9))
        self.assertTrue(result.converged)
        self.assertTrue(np.allclose(result.rho, aufbau_projector(h0, 2)))
        diagnostics = density_diagnostics(result.rho)
        self.assertAlmostEqual(diagnostics["particle_number"], 2.0)
        self.assertLess(diagnostics["idempotency_error"], 1e-12)

    def test_default_convergence_policy_reaches_its_own_tolerance(self) -> None:
        """Regress the complex64 precision floor against the shipped defaults.

        Earlier defaults (density_tolerance=1e-8, energy_tolerance=1e-10) were
        tighter than the complex64 JAX backend's own per-iteration self-energy
        noise floor (measured around 1e-8 to 1e-9, worst case ~6e-9 on random
        test problems). A genuinely converged, non-trivial problem could
        oscillate at that floor forever and report converged=False. This uses
        a random multi-channel kernel -- not the trivial scalar_kernels()
        helper, whose identity/scalar inputs are exactly float32-representable
        and would not exercise that floor -- with the solver's bare *default*
        ConvergencePolicy (no explicit tolerance override, only the iteration
        cap raised).
        """

        rng = np.random.default_rng(4242)
        nk, nmicro, nactive, nq, nchannel = 3, 5, 2, 3, 2
        psi = np.array([random_unitary(rng, nmicro)[:, :nactive] for _ in range(nk)])
        vertices = rng.normal(size=(nchannel, nq, nmicro, nmicro)) + 1j * rng.normal(
            size=(nchannel, nq, nmicro, nmicro)
        )
        vertices = 0.5 * (vertices + np.conj(np.swapaxes(vertices, -1, -2)))
        direct = rng.normal(size=(nq, nchannel, nchannel)) * 0.3
        exchange = rng.normal(size=(nq, nk, nk, nchannel, nchannel)) * 0.3
        kernels = build_from_vertices(psi, vertices, direct, exchange)
        h0 = np.array(
            [np.diag(rng.normal(size=nactive) * 0.7) for _ in range(nk)], dtype=complex
        )
        problem = HFProblem(h0, kernels, ZeroTemperature(2))
        solver = ProjectedHFSolver(problem, convergence=ConvergencePolicy(maximum_iterations=500))
        result = solver.solve(random_fixed_rank(nk, nactive, 2, seed=0))
        self.assertTrue(result.converged)

    def test_hf_run_artifact_schema_roundtrip(self) -> None:
        h0 = np.array(
            [np.diag([-1.0, 0.5]), np.diag([-0.7, 1.0])], dtype=complex
        )
        zero = np.zeros((2, 2, 2, 2, 2, 2), dtype=complex)
        result = ProjectedHFSolver(
            HFProblem(h0, InteractionKernels(zero, zero), ZeroTemperature(2)),
            mixing=NoMixing(),
            convergence=ConvergencePolicy(maximum_iterations=3),
        ).solve(random_fixed_rank(2, 2, 2, seed=11))
        with tempfile.TemporaryDirectory() as temporary:
            paths = save_hf_run(
                result,
                temporary,
                metadata={"run_label": "validation"},
                observables={"gap": result.diagnostics["spectral_gap"]},
                arrays={"h0": h0},
            )
            self.assertTrue(paths["rho"].exists())
            self.assertTrue(paths["bands"].exists())
            self.assertTrue(paths["metadata"].exists())
            self.assertTrue(paths["history"].exists())
            self.assertTrue(paths["observables"].exists())
            self.assertTrue(paths["extra_arrays"].exists())
            loaded = load_hf_run(temporary)
            self.assertEqual(loaded["metadata"]["schema_version"], "projected_hf_run_v1")
            self.assertEqual(loaded["metadata"]["metadata"]["run_label"], "validation")
            self.assertEqual(len(loaded["history"]), len(result.history))
            self.assertTrue(np.allclose(loaded["rho"]["rho"], result.rho))
            self.assertTrue(np.allclose(loaded["bands"]["eigenvalues"], result.eigenvalues))
            self.assertTrue(np.allclose(loaded["extra_arrays"]["h0"], h0))

    def test_fermi_dirac_particle_number(self) -> None:
        eigenvalues = np.array([[-1.0, 0.0], [0.3, 1.2]])
        result = FermiDirac(1.7, temperature=0.08)(eigenvalues)
        self.assertAlmostEqual(float(np.sum(result.occupations)), 1.7, places=10)
        self.assertTrue(np.all((result.occupations >= 0) & (result.occupations <= 1)))

    def test_finite_temperature_density_averages_degenerate_shell(self) -> None:
        h0 = np.zeros((1, 2, 2), dtype=complex)
        rho, mu, occupations, eigenvalues = finite_temperature_density(
            h0,
            1.0,
            temperature_kelvin=2.0e-3,
        )
        self.assertTrue(np.allclose(eigenvalues, 0.0))
        self.assertAlmostEqual(mu, 0.0, places=12)
        self.assertTrue(np.allclose(occupations, 0.5))
        self.assertTrue(np.allclose(rho[0], 0.5 * np.eye(2)))
        self.assertAlmostEqual(float(np.trace(rho[0]).real), 1.0)

    def test_fermi_dirac_kelvin_handles_empty_and_full_fillings(self) -> None:
        eigenvalues = np.array([[-0.2, 0.3], [0.1, 0.4]])
        empty = FermiDirac.kelvin(0.0, temperature_kelvin=2.0e-3)(eigenvalues)
        full = FermiDirac.kelvin(float(eigenvalues.size), temperature_kelvin=2.0e-3)(
            eigenvalues
        )
        self.assertTrue(np.allclose(empty.occupations, 0.0))
        self.assertTrue(np.allclose(full.occupations, 1.0))

    def test_finite_temperature_density_from_eigensystem_matches_canonical_orientation(self) -> None:
        eigenvalues = np.array([[0.0, 0.0]])
        rotation = np.array(
            [[[1.0, 1.0], [1.0, -1.0]]],
            dtype=complex,
        ) / np.sqrt(2.0)
        rho, _, occupations = finite_temperature_density_from_eigensystem(
            eigenvalues,
            rotation,
            1.0,
            temperature_kelvin=2.0e-3,
        )
        expected = np.einsum("kan,kn,kbn->kab", rotation, occupations, rotation.conj())
        self.assertTrue(np.allclose(rho, expected))

    def test_trivial_topology(self) -> None:
        wave = np.ones((4, 5, 1, 1), dtype=complex)
        self.assertAlmostEqual(chern_number(wave), 0.0, places=12)
        phases = wilson_loop_phases(wave, direction="y")
        self.assertTrue(np.allclose(phases, 0.0))

    def test_real_space_density_uses_canonical_rho_orientation(self) -> None:
        orbitals = np.array([[[1.0, 1.0j], [0.3j, -0.7]]], dtype=complex)
        rho = np.array([[[0.7, 0.2j], [-0.2j, 0.3]]], dtype=complex)
        measured = density_from_orbitals(orbitals, rho)
        expected = np.array(
            [
                sum(
                    orbitals[0, r, a].conjugate()
                    * rho[0, b, a]
                    * orbitals[0, r, b]
                    for a in range(2)
                    for b in range(2)
                ).real
                for r in range(2)
            ]
        )
        self.assertTrue(np.allclose(measured, expected))

    def test_coherent_flavor_and_symmetry_constrained_seeds(self) -> None:
        operator = coherent_flavor_operator(2, 0, 1, phase=1j)
        self.assertTrue(np.allclose(operator, operator.conj().T))
        plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)
        seed = (plus[:, None] @ plus.conj()[None, :])[None, ...]
        action = SymmetryAction(pauli()["x"])
        constrained = symmetry_constrained_projector(seed, 1, [action])
        self.assertTrue(np.allclose(constrained, seed))

    def test_topology_is_invariant_under_local_u1_gauge(self) -> None:
        phases = self.rng.uniform(-np.pi, np.pi, size=(4, 5))
        wave = np.exp(1j * phases)[..., None, None]
        self.assertAlmostEqual(chern_number(wave), 0.0, places=12)

    def test_chern_sign_on_qwz_reference(self) -> None:
        """FHS sign: QWZ lower band (m=1) gives +1; Berry integral of curl(i<u|grad u>) gives -1."""

        sx = np.array([[0, 1], [1, 0]], dtype=complex)
        sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sz = np.diag([1.0, -1.0]).astype(complex)
        mesh = 24
        wave = np.zeros((mesh, mesh, 2, 1), dtype=complex)
        for i in range(mesh):
            for j in range(mesh):
                kx, ky = 2 * np.pi * i / mesh, 2 * np.pi * j / mesh
                h = np.sin(kx) * sx + np.sin(ky) * sy + (1.0 + np.cos(kx) + np.cos(ky)) * sz
                _, vectors = np.linalg.eigh(h)
                wave[i, j, :, 0] = vectors[:, 0]
        self.assertAlmostEqual(chern_number(wave), 1.0, places=8)
        # Conjugated columns (what eigenvectors of rho^T give) flip the sign.
        self.assertAlmostEqual(chern_number(wave.conj()), -1.0, places=8)

    def test_zero_temperature_degenerate_shell_option(self) -> None:
        eigenvalues = np.array([[-1.0, 0.0, 0.0, 2.0]])
        integer = ZeroTemperature(2)(eigenvalues).occupations
        self.assertTrue(np.allclose(integer, [[1.0, 1.0, 0.0, 0.0]]))
        shell = ZeroTemperature(2, degeneracy_tolerance=1e-12)(eigenvalues).occupations
        self.assertTrue(np.allclose(shell, [[1.0, 0.5, 0.5, 0.0]]))
        self.assertAlmostEqual(float(shell.sum()), 2.0, places=14)
        lifted = np.array([[-1.0, 0.0, 0.1, 2.0]])
        self.assertTrue(
            np.allclose(ZeroTemperature(2, degeneracy_tolerance=1e-12)(lifted).occupations, [[1, 1, 0, 0]])
        )
        for invalid in (-1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                ZeroTemperature(2, degeneracy_tolerance=invalid)(eigenvalues)

    def test_orientation_uses_declared_transfer_not_exchange_score(self) -> None:
        """A correct table can score lower than the physically reversed table."""
        k = np.array([[-.2], [.2]])
        q = np.array([[0.], [1.], [-1.]])
        g = np.array([0., 1.])
        trans = np.array([np.isclose(g[:, None], g[None, :] + Q) for Q in q[:, 0]], complex)
        psi = np.array([[[1.], [0.]], [[0.], [1.]]], complex)
        interaction = lambda t: 1/(1+np.sum(t*t, axis=-1))
        direct, correct = canonical_coupling_tables(k, q, interaction)
        wrong = correct.swapaxes(1, 2)
        overlap = np.einsum("kma,qmn,pnd->qkpad", psi.conj(), trans, psi)
        weight = np.sum(np.abs(overlap)**2, axis=(-1, -2))
        self.assertGreater(np.sum(wrong*weight), 1.01*np.sum(correct*weight))
        evidence = verify_exchange_orientation(correct, kpoints=k, q_vectors=q, interaction=interaction)
        self.assertEqual(evidence["method"], "declared_transfer_comparison")
        kernels = build_density_density(psi, trans, direct, correct,
                                       metadata={"exchange_orientation": evidence})
        rho = np.ones((2, 1, 1))
        sigma_f = contract_kernel(kernels.kf, rho)/2
        # Each occupied microscopic plane wave scatters with its actual k+G.
        physical = k[:, 0] + g
        expected = np.array([sum(1/(1+(x-y)**2) for y in physical)/2 for x in physical])
        np.testing.assert_allclose(sigma_f[:, 0, 0], expected, atol=1e-7)
        with self.assertRaises(ExchangeOrientationError):
            verify_exchange_orientation(wrong, kpoints=k, q_vectors=q, interaction=interaction)

    def test_orientation_validation_handles_channels_and_bad_evidence(self) -> None:
        k = np.array([[-.2], [.2]])
        q = np.array([[0.], [1.], [-1.]])
        channel = np.array([[1., .2j], [-.2j, -.4]])
        interaction = lambda t: (1/(1+np.sum(t*t, axis=-1)))[..., None, None]*channel
        _, table = canonical_coupling_tables(k, q, interaction, q0_value=0.)
        args = dict(kpoints=k, q_vectors=q, interaction=interaction, q0_value=0.)
        self.assertEqual(verify_exchange_orientation(table.astype(np.complex64), **args)["status"], "passed")
        invalid = table.copy()
        invalid[0, 0, 0, 0, 0] = np.nan
        for value in (table.swapaxes(1, 2), table[:-1], invalid):
            with self.assertRaises(ExchangeOrientationError):
                verify_exchange_orientation(value, **args)
        with self.assertRaises(ValueError):
            verify_exchange_orientation(table, rtol=np.inf, **args)

    def test_commutator_checks_input_density_in_both_solvers(self) -> None:
        h = np.array([[[-1., 0.], [0., 1.]]], complex)
        zero = np.zeros((1, 1, 2, 2, 2, 2), complex)
        problem = HFProblem(h, InteractionKernels(zero, zero), ZeroTemperature(1))
        rho = np.array([[[.5, .5j], [-.5j, .5]]])
        expected = np.linalg.norm(h@rho-rho@h)
        for solver_type in (ProjectedHFSolver, SingleContractionSolver):
            result = solver_type(problem, mixing=NoMixing(),
                                 convergence=ConvergencePolicy(maximum_iterations=1)).solve(rho)
            self.assertGreater(result.history[0].commutator_norm, 1.)
            self.assertAlmostEqual(result.history[0].commutator_norm, expected)
            self.assertAlmostEqual(result.diagnostics["final_commutator_norm"], 0.)

    def test_fast_and_stock_solver_histories_match_after_commutator_fix(self) -> None:
        h = np.array([[[-.5, .13j], [-.13j, .5]], [[-.3, .17], [.17, .3]]])
        _, kernels = self.scalar_kernels(strength=.2)
        problem = HFProblem(h, kernels, ZeroTemperature(2))
        rho = random_fixed_rank(2, 2, 2, seed=42)
        results = [solver_type(problem, mixing=LinearMixing(.4),
                               convergence=ConvergencePolicy(maximum_iterations=20)).solve(rho)
                   for solver_type in (ProjectedHFSolver, SingleContractionSolver)]
        np.testing.assert_allclose(results[0].rho, results[1].rho, atol=1e-12)
        for first, second in zip(results[0].history, results[1].history):
            self.assertEqual(vars(first), vars(second))
        self.assertEqual(len(results[0].history), len(results[1].history))

    def test_canonical_coupling_tables_orientation_and_q0(self) -> None:
        """The helper returns V(Q) and V(k-p+Q), handles channels, and guards q = 0."""

        kpts = np.array([[0.0, 0.0], [0.3, 0.1], [0.1, -0.2]])
        qs = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])

        def radial(t):
            return 1.0 / (np.linalg.norm(t, axis=-1) + 0.5)

        vd, vx = canonical_coupling_tables(kpts, qs, radial)
        self.assertEqual(vd.shape, (3,))
        self.assertEqual(vx.shape, (3, 3, 3))
        for iq in range(3):
            self.assertAlmostEqual(vd[iq], radial(qs[iq]), places=14)
            for ik in range(3):
                for ip in range(3):
                    self.assertAlmostEqual(vx[iq, ik, ip], radial(kpts[ik] - kpts[ip] + qs[iq]), places=14)
        self.assertGreater(np.max(np.abs(vx - np.swapaxes(vx, 1, 2))), 1e-2)

        def layered(t):
            r = np.linalg.norm(t, axis=-1)[..., None, None]
            return np.exp(-r * np.array([[0.0, 1.0], [1.0, 0.0]])) / (r + 0.5)

        vd2, vx2 = canonical_coupling_tables(kpts, qs, layered)
        self.assertEqual(vd2.shape, (3, 2, 2))
        self.assertEqual(vx2.shape, (3, 3, 3, 2, 2))

        def coulomb(t):
            with np.errstate(divide="ignore"):
                return 1.0 / np.linalg.norm(t, axis=-1)

        with self.assertRaises(ValueError):
            canonical_coupling_tables(kpts, qs, coulomb)
        vd3, vx3 = canonical_coupling_tables(kpts, qs, coulomb, q0_value=0.0)
        self.assertEqual(vd3[0], 0.0)
        self.assertTrue(np.all(np.diagonal(vx3[0]) == 0.0))
        self.assertTrue(np.all(np.isfinite(vx3)))

    def test_kernels_match_dense_wick_reference(self) -> None:
        """Independent second-quantized check of KH/KF, energies, and dE/drho.

        A time-reversal-breaking plane-wave model is projected onto three bands.
        The reference vertex W[I,J,K,L] = (1/Nk) sum_t V(t) <I|e^{itr}|J><K|e^{-itr}|L>
        is built over the full (k,band) space, and Wick's theorem with
        rho[J,I] = <c^dagger_I c_J> gives SigmaH, SigmaF, and the energy. rho^T,
        a transposed output, and the reversed V(p-k+Q) table are negative controls.
        """

        rng = np.random.default_rng(7)
        nmesh, norb, nactive, recip = 3, 2, 3, 2 * np.pi
        gs = [np.array(g) for g in itertools.product(range(-1, 2), repeat=2)]
        ng = len(gs)
        nmicro = ng * norb
        kpts = [recip * np.array([i / nmesh, j / nmesh]) for i in range(nmesh) for j in range(nmesh)]
        nk = len(kpts)
        sx = np.array([[0, 1], [1, 0]], dtype=complex)
        sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sz = np.diag([1.0, -1.0]).astype(complex)
        pot = {}
        for g in itertools.product(range(-2, 3), repeat=2):
            if g == (0, 0) or (-g[0], -g[1]) in pot:
                continue
            m = 0.8 * (rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
            pot[g] = m
            pot[(-g[0], -g[1])] = m.conj().T

        def bloch(k):
            h = np.zeros((nmicro, nmicro), dtype=complex)
            for i, gi in enumerate(gs):
                kg = k + recip * gi
                h[2 * i:2 * i + 2, 2 * i:2 * i + 2] = (
                    0.05 * (kg @ kg) * np.eye(2) + 0.6 * (kg[0] * sx + kg[1] * sy) + 0.7 * sz
                )
                for j, gj in enumerate(gs):
                    d = tuple(int(x) for x in gi - gj)
                    if d in pot:
                        h[2 * i:2 * i + 2, 2 * j:2 * j + 2] += pot[d]
            return h

        psi = np.zeros((nk, nmicro, nactive), dtype=complex)
        energies = np.zeros((nk, nactive))
        for ik, k in enumerate(kpts):
            w, v = np.linalg.eigh(bloch(k))
            validate_eigh_eigenvectors(v)
            psi[ik] = v[:, 4:4 + nactive] * np.exp(1j * rng.uniform(0, 2 * np.pi, nactive))
            energies[ik] = w[4:4 + nactive]
        h0 = np.array([np.diag(e) for e in energies]).astype(complex)

        def coulomb(q):
            q2 = float(q @ q)
            return 0.0 if q2 < 1e-12 else 3.0 / np.sqrt(q2 + 1.0)

        # Dense reference over I=(k,a).
        ni = nk * nactive
        blocks = {}
        for ik, k in enumerate(kpts):
            for ip, p in enumerate(kpts):
                for i, gi in enumerate(gs):
                    for j, gj in enumerate(gs):
                        t = (k + recip * gi) - (p + recip * gj)
                        key = tuple(np.round(t / recip * nmesh).astype(int))
                        mat = blocks.setdefault(key, np.zeros((ni, ni), dtype=complex))
                        for o in range(norb):
                            mat[ik * nactive:(ik + 1) * nactive, ip * nactive:(ip + 1) * nactive] += np.outer(
                                psi[ik, 2 * i + o].conj(), psi[ip, 2 * j + o]
                            )
        vertex = np.zeros((ni, ni, ni, ni), dtype=complex)
        for key, a_t in blocks.items():
            minus = (-key[0], -key[1])
            v_t = coulomb(np.array(key) * recip / nmesh)
            if minus in blocks and v_t != 0.0:
                vertex += v_t * np.einsum("IJ,KL->IJKL", a_t, blocks[minus])
        vertex /= nk

        def full(rho_k):
            out = np.zeros((ni, ni), dtype=complex)
            for ik in range(nk):
                out[ik * nactive:(ik + 1) * nactive, ik * nactive:(ik + 1) * nactive] = rho_k[ik]
            return out

        def diag_blocks(mat):
            return np.array([mat[i * nactive:(i + 1) * nactive, i * nactive:(i + 1) * nactive] for i in range(nk)])

        raw = rng.normal(size=(nk, nactive, nactive)) + 1j * rng.normal(size=(nk, nactive, nactive))
        rho = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2))
        big = full(rho)
        sigma_h_ref = diag_blocks(np.einsum("IJKL,LK->IJ", vertex, big))
        sigma_f_ref = diag_blocks(np.einsum("IJKL,JK->IL", vertex, big))
        e_h_ref = float(np.real(0.5 * np.einsum("IJKL,JI,LK->", vertex, big, big))) / nk
        e_f_ref = float(np.real(-0.5 * np.einsum("IJKL,LI,JK->", vertex, big, big))) / nk

        # Skill builder.
        qs = [np.array(q) for q in itertools.product(range(-2, 3), repeat=2)]
        trans = np.zeros((len(qs), nmicro, nmicro), dtype=complex)
        for iq, q in enumerate(qs):
            for i, gi in enumerate(gs):
                for j, gj in enumerate(gs):
                    if np.all(gj == gi + q):
                        trans[iq, 2 * j:2 * j + 2, 2 * i:2 * i + 2] = np.eye(2)
        v_direct = np.array([coulomb(recip * q) for q in qs])
        v_exchange = np.array(
            [[[coulomb(kpts[ik] - kpts[ip] + recip * q) for ip in range(nk)] for ik in range(nk)] for q in qs]
        )
        helper_direct, helper_exchange = canonical_coupling_tables(
            np.array(kpts), recip * np.array(qs, dtype=float),
            lambda t: 3.0 / np.sqrt(np.einsum("...i,...i->...", t, t) + 1.0), q0_value=0.0,
        )
        self.assertLess(np.max(np.abs(helper_direct - v_direct)), 1e-12)
        self.assertLess(np.max(np.abs(helper_exchange - v_exchange)), 1e-12)
        kernels = build_density_density(psi, trans, v_direct, v_exchange)
        reference = dict(kpoints=np.array(kpts), q_vectors=recip*np.array(qs),
                         interaction=lambda t: 3.0/np.sqrt(np.sum(t*t, axis=-1)+1.0), q0_value=0.0)
        self.assertEqual(verify_exchange_orientation(v_exchange, **reference)["status"], "passed")
        with self.assertRaises(ExchangeOrientationError):
            verify_exchange_orientation(np.swapaxes(v_exchange, 1, 2), **reference)
        sigma_h = contract_kernel(kernels.kh, rho) / nk
        sigma_f = contract_kernel(kernels.kf, rho) / nk
        self.assertLess(np.max(np.abs(sigma_h - sigma_h_ref)), 2e-6)
        self.assertLess(np.max(np.abs(sigma_f - sigma_f_ref)), 2e-6)
        energies_skill = energy_components(h0, rho, sigma_h, sigma_f)
        self.assertAlmostEqual(energies_skill["hartree"], e_h_ref, delta=1e-6)
        self.assertAlmostEqual(energies_skill["fock"], e_f_ref, delta=1e-6)

        # Negative controls must fail by O(0.1).
        self.assertGreater(np.max(np.abs(contract_kernel(kernels.kh, np.swapaxes(rho, 1, 2)) / nk - sigma_h_ref)), 1e-2)
        self.assertGreater(np.max(np.abs(contract_kernel(kernels.kf, np.swapaxes(rho, 1, 2)) / nk - sigma_f_ref)), 1e-2)
        self.assertGreater(np.max(np.abs(np.swapaxes(sigma_f, 1, 2) - sigma_f_ref)), 1e-2)
        reversed_kernels = build_density_density(
            psi, trans, v_direct, np.swapaxes(v_exchange, 1, 2)
        )
        self.assertGreater(np.max(np.abs(contract_kernel(reversed_kernels.kf, rho) / nk - sigma_f_ref)), 1e-2)

        # Finite-difference energy derivative of the exact Wick energy equals Tr(hMF D)/Nk.
        h_mf = h0 + sigma_h - sigma_f

        def wick_total(r):
            b = full(r)
            e_int = 0.5 * np.einsum("IJKL,JI,LK->", vertex, b, b) - 0.5 * np.einsum("IJKL,LI,JK->", vertex, b, b)
            return float(np.real(np.einsum("kab,kba->", h0, r) + e_int)) / nk

        direction = rng.normal(size=rho.shape) + 1j * rng.normal(size=rho.shape)
        direction = 0.5 * (direction + np.swapaxes(direction.conj(), -1, -2))
        step = 1e-4
        finite = (wick_total(rho + step * direction) - wick_total(rho - step * direction)) / (2 * step)
        linear = float(np.real(trace_pair(h_mf, direction))) / nk
        self.assertAlmostEqual(finite, linear, delta=1e-5)
        transposed = float(np.real(np.einsum("kab,kab->", h_mf, direction))) / nk
        self.assertGreater(abs(finite - transposed), 1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
