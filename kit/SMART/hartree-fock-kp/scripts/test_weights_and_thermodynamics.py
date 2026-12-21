"""Analytic normalization and thermodynamics checks for the k.p template."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets/templates"))
from hf_solver import (BOLTZMANN_EV_PER_K, HFConfig, density_finite_temperature,
                       entropy_over_kb, make_fock, make_vq_tensor, run_hf)
from models.bhz import BHZModel
from models.graphene import GrapheneRhombohedralModel
from models.wte2 import WTe2Model


class Toy:
    strength = 0.0
    def kmesh(self, params): return np.array([[0., 0.]])
    def kmesh_weights(self, params): return np.array([0.2])
    def h0(self, k, params): return np.array([[-.2, .15j], [-.15j, .2]])
    def cnp_electrons(self, n, params): return n
    def seed_orders(self, params): return {"polarized": np.diag([1., -1.])}
    def observables(self, params): return {"number": np.eye(2)}
    def interaction(self, q, params): return self.strength


def thermal_config(**kwargs):
    options = dict(occupation="finite_temperature", temperature_K=.08/BOLTZMANN_EV_PER_K,
                   max_iter=100, convergence_energy=1e-12, convergence_density=1e-11,
                   seed_amplitude=0.)
    options.update(kwargs)
    return HFConfig(**options)


class WeightsAndThermodynamics(unittest.TestCase):
    def test_adapter_cell_measures(self):
        cases = [(BHZModel(), {"mesh": {"nk": 5, "cutoff": .2}}, .1**2),
                 (GrapheneRhombohedralModel(), {"mesh": {"nk": 5, "cutoff": .2}}, .1**2),
                 (WTe2Model(), {"mesh": {"nkx": 5, "nky": 3, "cutoff_x": .2, "cutoff_y": .05}}, .1*.05)]
        for model, params, area in cases:
            w = model.kmesh_weights(params)
            self.assertEqual(len(w), len(model.kmesh(params)))
            np.testing.assert_allclose(w, area/(2*np.pi)**2, rtol=1e-14)

    def test_full_bz_exchange_area(self):
        # Midpoints of a square BZ for a real-space cell of area 4.
        for n in (2, 3):
            params = {"mesh": {"nk": n, "cutoff": np.pi / 2 * (1 - 1/n)}}
            model = BHZModel()
            k = model.kmesh(params)
            rho = np.zeros((len(k), 1, 1))
            rho[0] = 1.
            vq = make_vq_tensor(k, lambda q: 6., model.kmesh_weights(params))
            np.testing.assert_allclose(make_fock(rho, vq), -6. / (n**2 * 4.))

    def test_fock_refines_to_continuum_integral(self):
        # Constant interaction and constant density: integral over a square is analytic.
        errors = []
        target = -.7 * .5 * (.4**2)/(2*np.pi)**2
        for n in (9, 17, 33):
            params = {"mesh": {"nk": n, "cutoff": .2}}
            model = BHZModel(); k = model.kmesh(params); w = model.kmesh_weights(params)
            rho = np.broadcast_to(.5*np.eye(2), (len(k), 2, 2))
            sigma = make_fock(rho, make_vq_tensor(k, lambda q: .7, w))
            errors.append(abs(sigma[0, 0, 0]-target))
        self.assertLess(errors[1], .55*errors[0])
        self.assertLess(errors[2], .55*errors[1])
        self.assertLess(errors[2]/abs(target), .065)

    def test_explicit_and_absorbed_weights_agree(self):
        class Explicit(Toy): strength = .4
        class Absorbed(Explicit):
            kmesh_weights = None
            def interaction(self, q, params): return .2*self.strength
        explicit = run_hf(Explicit(), {}, thermal_config())
        absorbed = run_hf(Absorbed(), {"interaction": {"weight_absorbed": True}}, thermal_config())
        np.testing.assert_allclose(explicit.density, absorbed.density, atol=1e-12)
        self.assertAlmostEqual(explicit.free_energy_per_particle, absorbed.free_energy_per_particle, places=12)
        self.assertAlmostEqual(explicit.free_energy_density,
                               explicit.particle_density*explicit.free_energy_per_particle, places=12)
        self.assertIsNone(absorbed.energy_density)

    def test_invalid_or_ambiguous_weight_placement(self):
        class Missing(Toy): kmesh_weights = None
        with self.assertRaisesRegex(ValueError, "Provide kmesh_weights"):
            run_hf(Missing(), {}, thermal_config())
        with self.assertRaisesRegex(ValueError, "not both"):
            run_hf(Toy(), {"interaction": {"weight_absorbed": True}}, thermal_config())
        for weights in ([0.], [-1.], [np.nan], [.2, .3]):
            class Invalid(Toy):
                def kmesh_weights(self, params): return np.array(weights)
            with self.assertRaises(ValueError): run_hf(Invalid(), {}, thermal_config())
        class Nonuniform(Toy):
            def kmesh(self, params): return np.array([[0.,0.],[.1,0.]])
            def kmesh_weights(self, params): return np.array([.2,.3])
        with self.assertRaisesRegex(ValueError, "Nonuniform"):
            run_hf(Nonuniform(), {}, thermal_config())

    def test_entropy_endpoints_and_basis_covariance(self):
        rho = np.diag([0., .5, 1.])[None].astype(complex)
        self.assertAlmostEqual(entropy_over_kb(rho), np.log(2), places=14)
        rng = np.random.default_rng(90)
        u, _ = np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
        self.assertAlmostEqual(entropy_over_kb(u@rho@u.conj().T), np.log(2), places=12)
        for bad in (np.diag([-.01, 1.01])[None], np.full((1,2,2), np.nan)):
            with self.assertRaises(ValueError): entropy_over_kb(bad)

    def test_noninteracting_analytic_free_energy(self):
        result = run_hf(Toy(), {}, thermal_config())
        a, kt = .25, .08
        expected_e = -a*np.tanh(a/(2*kt))
        expected_f = -2*kt*np.log(2*np.cosh(a/(2*kt)))
        self.assertAlmostEqual(result.energy_per_particle, expected_e, places=11)
        self.assertAlmostEqual(result.free_energy_per_particle, expected_f, places=11)
        self.assertAlmostEqual(result.entropy_term_per_particle, expected_e-expected_f, places=11)
        self.assertTrue(result.converged)
        self.assertEqual(result.metadata["ranking_quantity"], "free_energy_per_particle")

    def test_interacting_reference_partition_identity(self):
        class Referenced(Toy):
            strength = .4
            def reference_density(self, k, params): return np.array([[[.35, .04j],[-.04j,.45]]])
            def density_usage(self, params): return {"fock":"delta"}
        model = Referenced(); cfg = thermal_config()
        result = run_hf(model, {}, cfg)
        self.assertTrue(result.converged)
        kt = BOLTZMANN_EV_PER_K*cfg.temperature_K
        band = np.trace(result.hmf_used[0]@result.density[0]).real
        correction = result.energy_per_particle-band  # N=1; includes the reference convention.
        omega = -kt*np.logaddexp(0., -(result.eigenvalues-result.chemical_potential)/kt).sum()
        via_partition = omega+result.chemical_potential*result.electron_number+correction
        self.assertAlmostEqual(result.free_energy_per_particle, via_partition, places=10)
        self.assertGreater(abs(correction), 1e-4)  # Omitting double counting must be detectable.
        ref = model.reference_density(model.kmesh({}), {})
        def energy(rho):
            delta = rho-ref
            sigma = -.2*model.strength*delta
            return np.trace(delta[0]@(result.h0[0]+.5*sigma[0])).real
        direction = np.array([[[.2,.1+.07j],[.1-.07j,-.1]]])
        step = 1e-5
        fd = (energy(result.density+step*direction)-energy(result.density-step*direction))/(2*step)
        analytic = np.trace(result.hmf[0]@direction[0]).real
        self.assertAlmostEqual(fd, analytic, places=9)  # dE/drho, never dF/drho=hMF.

    def test_free_energy_controls_stopping(self):
        class Flat(Toy):
            def h0(self, k, params): return np.zeros((2,2))
        result = run_hf(Flat(), {}, thermal_config(max_iter=3, mixing=.4,
                        seed_name="polarized", seed_amplitude=.2, convergence_density=10.))
        self.assertFalse(result.converged)
        self.assertEqual(result.history[1]["internal_energy_delta"], 0.)
        self.assertGreater(result.history[1]["energy_delta"], 1e-6)
        for old, new in zip(result.history, result.history[1:]):
            self.assertAlmostEqual(new["energy_delta"], abs(new["free_energy_per_particle"]-old["free_energy_per_particle"]))

    def test_zero_temperature_and_thermal_edge_fillings(self):
        class Flat(Toy):
            def h0(self, k, params): return np.zeros((2,2))
        result = run_hf(Flat(), {}, HFConfig(seed_amplitude=0.))
        self.assertEqual(result.free_energy_per_particle, result.energy_per_particle)
        self.assertEqual(result.entropy_term_per_particle, 0.)
        self.assertAlmostEqual(result.entropy_over_kb_per_particle, 2*np.log(2))
        h = Toy().h0(None, {})[None]
        for count in (0, 2):
            rho, _, _ = density_finite_temperature(h, count, 10000.)
            self.assertAlmostEqual(np.trace(rho[0]).real, count)
        with self.assertRaises(ValueError): run_hf(Toy(), {}, thermal_config(temperature_K=-1.))


if __name__ == "__main__": unittest.main(verbosity=2)
