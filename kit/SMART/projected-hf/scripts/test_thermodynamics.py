"""Analytic and independent finite-temperature checks for both solver paths."""
import tempfile
import unittest
import numpy as np

from projected_hf.conventions import InteractionKernels
from projected_hf.convergence import ConvergencePolicy
from projected_hf.interaction import build_density_density
from projected_hf.mixing import EnergyGridMixing, LinearMixing, NoMixing, QuadraticOptimalMixing
from projected_hf.occupations import FermiDirac, ZeroTemperature
from projected_hf.results import save_hf_run, load_hf_run
from projected_hf.solver import HFProblem, ProjectedHFSolver
from projected_hf.solver_fast import SingleContractionSolver
from projected_hf.thermodynamics import entropy_over_kb, NonphysicalDensityError


SOLVERS = (ProjectedHFSolver, SingleContractionSolver)


def zero_problem(h0, temperature=.08):
    n, dim, _ = h0.shape
    z = np.zeros((n,n,dim,dim,dim,dim), complex)
    return HFProblem(h0, InteractionKernels(z,z), FermiDirac(n, temperature))


class ProjectedThermodynamicsValidation(unittest.TestCase):
    def test_entropy_endpoints_and_gauge(self):
        rho = np.array([np.diag([0.,.5,1.]), np.diag([.5,.5,.5])])
        expected = 2*np.log(2)
        self.assertAlmostEqual(entropy_over_kb(rho), expected, places=14)
        rng = np.random.default_rng(45)
        u, _ = np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
        self.assertAlmostEqual(entropy_over_kb(u@rho@u.conj().T), expected, places=12)
        for bad in (np.diag([-.01, 1.01])[None], np.full((1,2,2), np.nan)):
            with self.assertRaises(NonphysicalDensityError): entropy_over_kb(bad)

    def test_analytic_noninteracting_partition_free_energy(self):
        h0 = np.array([[[-.2,.15j],[-.15j,.2]]])
        kt, a = .08, .25
        for solver_type in SOLVERS:
            result = solver_type(zero_problem(h0, kt), mixing=NoMixing()).solve(.5*np.eye(2)[None])
            self.assertTrue(result.converged)
            self.assertAlmostEqual(result.thermodynamics["internal_energy"], -a*np.tanh(a/(2*kt)), places=11)
            expected = -2*kt*np.log(2*np.cosh(a/(2*kt)))
            self.assertAlmostEqual(result.thermodynamics["free_energy"], expected, places=11)
            self.assertEqual(result.metadata["ranking_quantity"], "free_energy")

    def test_mixed_density_entropy_does_not_use_rebuilt_occupations(self):
        h0 = np.array([[[-.2,0.],[0.,.2]]])
        results = []
        for solver_type in SOLVERS:
            solver = solver_type(zero_problem(h0), mixing=LinearMixing(.2),
                                 convergence=ConvergencePolicy(maximum_iterations=1))
            result = solver.solve(.5*np.eye(2)[None]); results.append(result)
            actual_s = entropy_over_kb(result.rho)
            f = result.occupations
            wrong_s = -np.sum(f*np.log(f)+(1-f)*np.log1p(-f))
            self.assertGreater(abs(actual_s-wrong_s), .1)
            self.assertAlmostEqual(result.thermodynamics["entropy_over_kb"], actual_s, places=14)
            self.assertAlmostEqual(result.history[0].free_energy,
                                   solver.energy_components(result.rho)["total"]-.08*actual_s, places=14)
        np.testing.assert_allclose(results[0].rho, results[1].rho, atol=1e-14)
        self.assertEqual(vars(results[0].history[0]), vars(results[1].history[0]))

    def test_free_energy_drives_mixing_and_stopping(self):
        problem = zero_problem(np.zeros((1,2,2)))
        initial = np.diag([.9,.1])[None]
        for solver_type in SOLVERS:
            # All candidates have E=0. Minimizing E would pick alpha=0;
            # minimizing F correctly selects the maximum-entropy density.
            result = solver_type(problem, mixing=EnergyGridMixing(points=5),
                                 convergence=ConvergencePolicy(maximum_iterations=1)).solve(initial)
            np.testing.assert_allclose(result.rho, .5*np.eye(2)[None], atol=1e-14)
            self.assertEqual(result.history[0].alpha, 1.)
            partial = solver_type(problem, mixing=LinearMixing(.4),
                        convergence=ConvergencePolicy(density_tolerance=10., energy_tolerance=1e-12,
                                                      maximum_iterations=3)).solve(initial)
            self.assertFalse(partial.converged)
            self.assertEqual(partial.history[1].internal_energy_change, 0.)
            self.assertGreater(partial.history[1].energy_change, 1e-6)
            for old, new in zip(partial.history, partial.history[1:]):
                self.assertAlmostEqual(new.energy_change, abs(new.free_energy-old.free_energy), places=14)

    def test_interacting_reference_partition_and_saved_evidence(self):
        n = 2
        h0 = np.array([[[-.3,.06j],[-.06j,.25]], [[-.2,.08],[.08,.3]]])
        psi = np.broadcast_to(np.eye(2), (n,2,2)).copy()
        kernels = build_density_density(psi, np.eye(2)[None], np.array([.17]), np.full((1,n,n),.17))
        reference = np.broadcast_to(np.diag([.4,.3]), h0.shape).copy()
        problem = HFProblem(h0, kernels, FermiDirac(n, .12), rho_reference=reference)
        results = []
        for solver_type in SOLVERS:
            solver = solver_type(problem, mixing=LinearMixing(.5),
                                convergence=ConvergencePolicy(density_tolerance=1e-7, energy_tolerance=1e-10))
            result = solver.solve(.5*np.broadcast_to(np.eye(2),h0.shape)); results.append(result)
            self.assertTrue(result.converged)
            e = result.thermodynamics["internal_energy"]
            band = np.sum(result.eigenvalues*result.occupations)/n
            correction = e-band
            omega = -.12*np.logaddexp(0., -(result.eigenvalues-result.chemical_potential)/.12).sum()/n
            partition_f = omega+result.chemical_potential*(np.trace(result.rho,axis1=1,axis2=2).real.sum()/n)+correction
            self.assertAlmostEqual(result.thermodynamics["free_energy"], partition_f, delta=2e-7)
            self.assertGreater(abs(correction), 1e-3)
            with tempfile.TemporaryDirectory() as directory:
                save_hf_run(result,directory)
                saved = load_hf_run(directory)
                self.assertEqual(saved["metadata"]["thermodynamics"],result.thermodynamics)
                self.assertAlmostEqual(saved["metadata"]["thermodynamics"]["entropy_over_kb"],
                                       entropy_over_kb(saved["rho"]["rho"]), places=14)
        np.testing.assert_allclose(results[0].rho,results[1].rho,atol=1e-12)
        for a,b in zip(results[0].history,results[1].history): self.assertEqual(vars(a),vars(b))

    def test_internal_energy_derivative_is_separate_from_free_energy(self):
        h0 = np.diag([-.2,.3])[None]
        solver = ProjectedHFSolver(zero_problem(h0,.15))
        rho = np.diag([.3,.7])[None]; d = np.diag([.1,-.1])[None]; step=1e-5
        de = (solver.energy_components(rho+step*d)["total"]-solver.energy_components(rho-step*d)["total"])/(2*step)
        df = (solver.scf_objective(rho+step*d)-solver.scf_objective(rho-step*d))/(2*step)
        self.assertAlmostEqual(de,np.trace(h0[0]@d[0]).real,places=10)
        self.assertGreater(abs(df-de),.02)

    def test_temperature_contract_and_nonphysical_candidates(self):
        h0=np.zeros((1,2,2)); z=np.zeros((1,1,2,2,2,2))
        for policy in (FermiDirac(1,-1),FermiDirac(1,np.nan),FermiDirac(1,1,boltzmann=0)):
            with self.assertRaises(ValueError): HFProblem(h0,InteractionKernels(z,z),policy)
        with self.assertRaises(ValueError):
            HFProblem(h0,InteractionKernels(z,z),FermiDirac(1,.1),thermal_energy=.2)
        for solver_type in SOLVERS:
            with self.assertRaisesRegex(ValueError,"not quadratic"):
                solver_type(zero_problem(h0),mixing=QuadraticOptimalMixing())
            solver=solver_type(zero_problem(h0))
            bad=np.diag([-.1,1.1])[None]
            self.assertEqual(solver.scf_objective(bad),float("inf"))
            with self.assertRaises(NonphysicalDensityError): solver.solve(bad)

    def test_zero_temperature_and_low_temperature_limit(self):
        h0=np.diag([-.2,.3])[None]; z=np.zeros((1,1,2,2,2,2))
        for solver_type in SOLVERS:
            for policy in (ZeroTemperature(1),FermiDirac(1,1e-5)):
                result=solver_type(HFProblem(h0,InteractionKernels(z,z),policy),mixing=NoMixing()).solve(.5*np.eye(2)[None])
                self.assertAlmostEqual(result.thermodynamics["free_energy"],-.2,places=12)
                self.assertAlmostEqual(result.thermodynamics["entropy_term"],0.,places=12)


if __name__ == "__main__": unittest.main(verbosity=2)
