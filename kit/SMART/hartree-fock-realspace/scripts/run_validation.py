"""Independent executable checks for the generic real-space HF implementation.

Usage: python scripts/run_validation.py [--output path.json]
The tiny problems here test implementation identities, not benchmark phase-map
convergence. A failed check gives a nonzero exit status for a hook/runner.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import traceback
from copy import deepcopy
import numpy as np

from realspace_hf import (
    HFModel, HFFields, InteractionBond, SCFSettings, ValidationPolicy, PAULI,
    embed_spin, fields_from_charge_spin, fields_from_density,
    fields_from_eigensystem, mean_field, energy_components,
    occupations_fixed_number, solve, validate_result,
)

RNG = np.random.default_rng(781029)


def close(actual, expected, tolerance=1e-10):
    error = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
    assert error < tolerance, (error,tolerance)
    return error


def random_density(nk, size):
    z = RNG.normal(size=(nk,size,size))+1j*RNG.normal(size=(nk,size,size))
    _,u = np.linalg.eigh(z+z.conj().swapaxes(-1,-2))
    f = RNG.uniform(.15,.85,(nk,size))
    return (u*f[:,None,:])@u.conj().swapaxes(-1,-2)


def periodic_model():
    k = np.asarray([[x,y] for x in (-np.pi,-np.pi/3,np.pi/3) for y in (-np.pi,0)])
    pos = np.asarray([[0.,0.],[.35,.2]])
    h = np.zeros((len(k),2,2),complex)
    h[:,0,0] = -.4+np.cos(k[:,0])*.1
    h[:,1,1] = .7
    delta = pos[1]-pos[0]
    h[:,0,1] = -.8*np.exp(1j*(k@delta))+.17j*np.exp(1j*(k@(delta+np.array([1,0]))))
    h[:,1,0] = h[:,0,1].conj()
    return HFModel(embed_spin(h),k,pos,onsite_u=[2.3,1.1],
                   bonds=[InteractionBond(0,1,(0.,0.),.7),
                          InteractionBond(0,1,(1.,0.),-.2),
                          InteractionBond(0,0,(0.,1.),.35),
                          InteractionBond(1,0,(3.,-2.),.09)],
                   lattice_vectors=np.eye(2))


def test_wick_against_many_body_fock_space():
    """Independent 16-dimensional Fock-space expectation of a complex Slater state."""
    size = 4
    z = RNG.normal(size=(size,size))+1j*RNG.normal(size=(size,size))
    u,_ = np.linalg.qr(z)
    occupied = u[:,:2]
    state = np.zeros(2**size,complex)
    for sites in itertools.combinations(range(size),2):
        state[sum(1 << i for i in sites)] = np.linalg.det(occupied[list(sites)])
    close(np.vdot(state,state),1)
    annihilate = []
    for mode in range(size):
        a = np.zeros((2**size,2**size),complex)
        for bitstate in range(2**size):
            if bitstate & (1 << mode):
                sign = (-1)**((bitstate & ((1 << mode)-1)).bit_count())
                a[bitstate ^ (1 << mode),bitstate] = sign
        annihilate.append(a)
    number = [a.conj().T@a for a in annihilate]
    h0 = np.array([[.1,.03j,-1+.2j,.15j],[-.03j,.1,-.21,-1+.2j],
                   [-1-.2j,-.21,.3,.02j],[-.15j,-1-.2j,-.02j,.3]])
    us, v = np.array([2.1,3.7]),.8
    h_many = sum(h0[a,b]*annihilate[a].conj().T@annihilate[b]
                 for a in range(size) for b in range(size))
    h_many += us[0]*number[0]@number[1]+us[1]*number[2]@number[3]
    h_many += v*(number[0]+number[1])@(number[2]+number[3])
    rho = occupied@occupied.conj().T
    from_fock = np.array([[np.vdot(state,annihilate[b].conj().T@annihilate[a]@state)
                          for b in range(size)] for a in range(size)])
    close(rho,from_fock)
    model = HFModel(h0[None],np.zeros((1,1)),np.array([[0.],[.5]]),us,
                     [InteractionBond(0,1,(0.,),v)])
    energy = energy_components(model,rho[None])["total"]
    expected = np.vdot(state,h_many@state)
    error = close(energy,expected)
    # A complex cross-spin exchange block must survive; this catches a scalar-bond implementation.
    block = fields_from_density(model,rho[None]).bonds[0]
    assert np.max(np.abs(block.imag)) > 1e-3 and abs(block[0,1]) > 1e-3
    return {"energy_error":error,"complex_spin_bond":True}


def test_variational_derivative_and_pair_counting():
    model = periodic_model()
    rho = random_density(model.nk,2*model.nsite)
    z = RNG.normal(size=rho.shape)+1j*RNG.normal(size=rho.shape)
    direction = (z+z.conj().swapaxes(-1,-2))/5
    epsilon = 1e-5
    plus = energy_components(model,rho+epsilon*direction)["total"]
    minus = energy_components(model,rho-epsilon*direction)["total"]
    numerical = (plus-minus)/(2*epsilon)
    analytic = np.einsum("kab,kba->",mean_field(model,rho),direction).real/model.nk
    error = close(numerical,analytic,2e-9)
    # A same-orbital intercell pair contributes 2 V n to local Hartree.
    simple = HFModel(np.zeros((3,2,2)),np.array([[-2.],[0.],[2.]]),np.zeros((1,1)),
                     0,[InteractionBond(0,0,(1.,),.7)],lattice_vectors=np.eye(1))
    fields = HFFields(np.array([np.diag([.3,.6])]),np.zeros((1,2,2),complex))
    close(mean_field(simple,fields),np.broadcast_to(2*.7*.9*np.eye(2),(3,2,2)))
    return {"complex_density_derivative_error":error,"same_site_intercell_endpoints":2}


def test_spin_rotation_covariance():
    model = periodic_model()
    rho = random_density(model.nk,4)
    axis = np.array([.2,-.3,.7]);axis /= np.linalg.norm(axis)
    angle = .73
    rot = np.cos(angle/2)*np.eye(2)-1j*np.sin(angle/2)*np.einsum("c,cst->st",axis,PAULI)
    big = np.kron(np.eye(model.nsite),rot)
    rotated = big@rho@big.conj().T
    error = close(mean_field(model,rotated),big@mean_field(model,rho)@big.conj().T)
    close(energy_components(model,rotated)["total"],energy_components(model,rho)["total"])
    return {"hamiltonian_covariance_error":error}


def test_bloch_gauge_covariance():
    model = periodic_model()
    rho = random_density(model.nk,4)
    reciprocal = np.array([2*np.pi,-4*np.pi])
    phase = np.repeat(np.exp(1j*model.positions@reciprocal),2)
    transformed_h0 = phase.conj()[None,:,None]*model.h0*phase[None,None,:]
    transformed_rho = phase.conj()[None,:,None]*rho*phase[None,None,:]
    shifted = HFModel(transformed_h0,model.kpoints+reciprocal,model.positions,
                      model.onsite_u,model.bonds,lattice_vectors=model.lattice_vectors)
    error = close(fields_from_density(shifted,transformed_rho).bonds,
                  fields_from_density(model,rho).bonds)
    close(energy_components(shifted,transformed_rho)["total"],energy_components(model,rho)["total"])
    close(mean_field(shifted,transformed_rho),phase.conj()[None,:,None]*mean_field(model,rho)*phase[None,None,:])
    return {"bond_invariance_error":error}


def test_density_convention_and_fast_local_path():
    model = periodic_model()
    rho = random_density(model.nk,4)
    f,u = np.linalg.eigh(rho)
    direct = fields_from_density(model,rho)
    fast = fields_from_eigensystem(model,u,f)
    local_error = close(direct.local,fast.local)
    bond_error = close(direct.bonds,fast.bonds)
    n=np.trace(direct.local,axis1=1,axis2=2).real
    # Independent onsite spin identity also regresses the prior onsite-only solver.
    spin = np.array([[block[0,1].real,-block[0,1].imag,
                      (block[0,0]-block[1,1]).real/2] for block in direct.local])
    onsite = np.sum(model.onsite_u*(n*n/4-np.sum(spin*spin,axis=1)))
    close(energy_components(model,rho)["onsite"],onsite)
    return {"local_error":local_error,"bond_error":bond_error}


def test_noninteracting_and_filling():
    k = np.array([[-2.],[0.],[2.]])
    h = np.zeros((3,2,2),complex)
    h[:,0,1] = -1+.2j
    h[:,1,0] = -1-.2j
    model = HFModel(embed_spin(h),k,np.array([[0.],[.5]]))
    result = solve(model,1.7)
    assert result.converged and result.iterations == 1
    assert result.diagnostics["physical_pass"]
    close(result.charge.sum(),1.7)
    close(result.energy,-1.7*np.sqrt(1.04))
    equal = np.ones((3,4))
    f,_ = occupations_fixed_number(equal,1.7)
    close(f,np.full((3,4),1.7/4))
    f,_ = occupations_fixed_number(np.array([[-1.,0.,0.,2.]]),2.,temperature=.1)
    close(f.sum(),2.,1e-10)
    return {"particle_number_error":abs(result.charge.sum()-1.7),"iterations":result.iterations}


def test_onsite_hubbard_dimer_analytic():
    model = HFModel(embed_spin(np.array([[[0.,-1.],[-1.,0.]]])),np.zeros((1,1)),
                    np.array([[0.],[1.]]),onsite_u=6.)
    spin = np.array([[0.,0.,.4],[0.,0.,-.4]])
    result = solve(model,2.,initial_fields=fields_from_charge_spin(model,np.ones(2),spin),
                   settings=SCFSettings(target_residual=1e-10,mixing="anderson",beta=.5))
    assert result.converged and result.diagnostics["accepted"]
    e_error = close(result.energy,-1/3,1e-9)
    close(result.spin[:,2],[np.sqrt(1-1/9)/2,-np.sqrt(1-1/9)/2],1e-9)
    return {"analytic_energy_error":e_error,"scf_residual":result.residual}


def test_unconverged_is_review_and_energy_is_physical():
    model = periodic_model()
    seed = random_density(model.nk,4)
    result = solve(model,2.,initial_density=seed,settings=SCFSettings(max_iterations=1,target_residual=1e-14))
    assert not result.converged and result.residual > 1e-5
    assert result.diagnostics["physical_pass"] and result.diagnostics["status"] == "needs_review"
    close(result.energy,energy_components(model,result.rho)["total"])
    # The *same-rho* band/DC identity is exact even when SCF is not converged.
    reb = np.einsum("kab,kba->",result.hamiltonian_rebuilt,result.rho).real/model.nk
    close(result.energy,reb-result.energies["interaction"])
    # Explicit tolerance overrides are recorded and do not mutate solver status.
    policy = ValidationPolicy(scf_tolerance=2.,rationale="Synthetic policy test only.")
    relaxed = validate_result(model,result,policy)
    assert relaxed["status"] == "pass" and not result.converged
    result.rho[0,0,1] += .01j
    try:
        bad = validate_result(model,result)
    except ValueError:
        # Validation must produce a machine-readable fail even for corrupt rho.
        raise AssertionError("validator raised instead of returning structural failure")
    assert bad["status"] == "fail"
    return {"unconverged_residual":result.residual,"physical_energy_consistent":True}


def test_invalid_inputs_and_restricted_sectors():
    def raises(call):
        try:
            call()
        except ValueError:
            return
        raise AssertionError("invalid input was accepted")
    h = np.zeros((1,4,4),complex); k=np.zeros((1,1)); p=np.array([[0.],[.5]])
    raises(lambda: HFModel(h,k,p,bonds=[InteractionBond(0,1,[0.],1),InteractionBond(1,0,[0.],1)]))
    raises(lambda: HFModel(h,k,p,bonds=[InteractionBond(0,0,[0.],1)]))
    raises(lambda: HFModel(h,k,p,bonds=[InteractionBond(0,1,[0.],1j)]))
    raises(lambda: HFModel(h,k,p,bonds=[InteractionBond(0,1,[.5],1)],lattice_vectors=np.eye(1)))
    h[0,0,1]=1
    raises(lambda: HFModel(h,k,p))
    h[0,1,0]=1
    m=HFModel(h,k,p)
    raises(lambda: solve(m,2,constraint="collinear"))
    h[:] = 0
    m=HFModel(h,k,p,onsite_u=-1.)
    result=solve(m,2,constraint="nonmagnetic")
    assert result.diagnostics["physical_pass"]
    close(result.spin,0)
    return {"rejected_invalid_cases":6,"attractive_normal_hf_supported":True}


def test_validator_corrupt_evidence_and_untrusted_flags():
    model = periodic_model()
    result = solve(model,2.,initial_density=random_density(model.nk,4),
                   settings=SCFSettings(max_iterations=1,target_residual=1e-14))
    mutations = {
        "nan_energy": lambda r:r.energies.update(total=float("nan")),
        "wrong_target": lambda r:setattr(r,"electrons_per_supercell",1.5),
        "stale_density": lambda r:r.rho.__setitem__((0,0,0),r.rho[0,0,0]+.1),
        "invalid_occupation": lambda r:r.occupations.__setitem__((0,0),1.2),
        "missing_eigensystem": lambda r:setattr(r,"eigenvectors",None),
        "missing_input_fields": lambda r:setattr(r,"input_fields",None),
        "stale_rebuilt_hamiltonian": lambda r:r.hamiltonian_rebuilt.__setitem__((0,0,0),r.hamiltonian_rebuilt[0,0,0]+.1),
        "invented_convergence": lambda r:(setattr(r,"converged",True),setattr(r,"residual",0.),r.diagnostics.update(accepted=True)),
    }
    details={}
    for name,mutation in mutations.items():
        altered=deepcopy(result)
        mutation(altered)
        report=validate_result(model,altered)
        assert report["status"] == "fail",(name,report)
        details[name]=report["failed_checks"]
    return details


def test_equilibrium_filling_and_thermodynamic_evidence():
    """Analytic thermal dimer and an excited projector with identical local fields."""
    model=HFModel(embed_spin(np.array([[[0.,-1.],[-1.,0.]]])),
                  np.zeros((1,1)),np.array([[0.],[.5]]))
    ground=solve(model,2)
    excited=deepcopy(ground)
    excited.occupations=1-excited.occupations
    excited.rho=(excited.eigenvectors*excited.occupations[:,None,:])@excited.eigenvectors.conj().swapaxes(-1,-2)
    excited.fields=fields_from_density(model,excited.rho)
    excited.energies.update(energy_components(model,excited.rho))
    excited.energies["free_energy"]=excited.energies["total"]
    close(excited.fields.local,ground.fields.local)
    verdict=validate_result(model,excited)
    assert verdict["status"]=="fail" and "occupation_consistency" in verdict["failed_checks"],verdict
    close(verdict["scf_residual"],0)
    errors=[]
    for temperature in (.17,.7):
        thermal=solve(model,2,settings=SCFSettings(temperature=temperature))
        p=1/(1+np.exp(-1/temperature))
        errors.append(close(thermal.occupations,[[p,p,1-p,1-p]]))
        errors.append(close(thermal.energies["total"],-2*np.tanh(1/(2*temperature))))
        errors.append(close(thermal.energies["entropy"],-4*(p*np.log(p)+(1-p)*np.log1p(-p))))
        errors.append(close(thermal.energies["free_energy"],-4*temperature*np.log(2*np.cosh(1/(2*temperature)))))
        assert validate_result(model,thermal)["status"]=="pass"
    mutations={"free_energy":("energy_consistency",lambda r:r.energies.update(free_energy=r.energies["free_energy"]+1)),
               "kinetic":("energy_consistency",lambda r:r.energies.update(kinetic=r.energies["kinetic"]+1)),
               "entropy":("entropy_consistency",lambda r:r.energies.update(entropy=r.energies["entropy"]+1)),
               "missing_free_energy":("required_evidence",lambda r:r.energies.pop("free_energy"))}
    for name,(check,mutate) in mutations.items():
        altered=deepcopy(thermal);mutate(altered)
        verdict=validate_result(model,altered)
        assert verdict["status"]=="fail" and check in verdict["failed_checks"],(name,verdict)
    return {"thermal_analytic_error":max(errors),"excited_same_local_fields_rejected":True,
            "thermodynamic_corruptions_rejected":len(mutations)}


def test_invalid_numerical_policy():
    model=HFModel(np.zeros((1,2,2)),np.zeros((1,1)),np.zeros((1,1)))
    bad=[dict(max_iterations=2.5),dict(max_iterations=True),dict(max_iterations=0),
         dict(target_residual=float("nan")),dict(target_residual=float("inf")),
         dict(beta=float("nan")),dict(beta=1.1),dict(history=2.5),dict(anderson_start=-1),
         dict(anderson_max_step=float("inf")),dict(degeneracy_tolerance=float("nan")),
         dict(temperature=-1),dict(temperature=float("nan")),dict(energy_tolerance=float("nan")),
         dict(eigenvector_tolerance=0),dict(mixing="unknown")]
    for options in bad:
        try:
            solve(model,1,settings=SCFSettings(**options))
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid SCF configuration accepted: {options}")
    return {"rejected_policies":len(bad)}


def test_chemical_potential_evidence():
    """Check mu against filling, including the freedom to move it inside a gap."""
    model = HFModel(embed_spin(np.array([[[0.,-1.],[-1.,0.]]])),
                    np.zeros((1,1)),np.array([[0.],[1.]]))
    ground = solve(model,2)
    thermal = solve(model,2,settings=SCFSettings(temperature=.2))
    for result in (ground,thermal):
        altered = deepcopy(result)
        altered.mu = float("nan")
        report = validate_result(model,altered)
        assert report["status"] == "fail" and "finite_values" in report["failed_checks"]
        altered.mu = 100.
        report = validate_result(model,altered)
        assert report["status"] == "fail" and "chemical_potential_consistency" in report["failed_checks"]
    for mu in (-.8,0.,.8):
        altered = deepcopy(ground)
        altered.mu = mu
        assert validate_result(model,altered)["status"] == "pass"
    for filling in (0.,.5,2.,4.):
        for temperature in (0.,.2):
            result = solve(model,filling,settings=SCFSettings(temperature=temperature))
            assert validate_result(model,result)["status"] == "pass"
    return {"invalid_mu_rejected":4,"gap_mu_values_accepted":3,
            "endpoint_and_fractional_filling_cases":8}


def test_model_policy_and_constraint_evidence():
    """NaN thresholds and changed ansatz labels must not bypass validation."""
    bad_h = np.array([[[0.,1.],[0.,0.]]],complex)
    for tolerance in (float("nan"),float("inf"),0.,-1.,True):
        try:
            HFModel(bad_h,np.zeros((1,1)),np.zeros((1,1)),
                    hermiticity_tolerance=tolerance)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid model Hermiticity tolerance was accepted")
    transverse = HFModel(np.array([[[0.,1.],[1.,0.]]],complex),
                         np.zeros((1,1)),np.zeros((1,1)))
    result = solve(transverse,1)
    result.constraint = "collinear"
    report = validate_result(transverse,result)
    assert report["status"] == "fail" and "symmetry_constraints" in report["failed_checks"]
    hubbard = HFModel(np.zeros((1,2,2)),np.zeros((1,1)),np.zeros((1,1)),onsite_u=2.)
    seed = fields_from_charge_spin(hubbard,np.ones(1),np.array([[.5,0.,0.]]))
    result = solve(hubbard,1,initial_fields=seed)
    assert result.diagnostics["accepted"]
    for constraint in ("collinear","nonmagnetic"):
        altered = deepcopy(result)
        altered.constraint = constraint
        report = validate_result(hubbard,altered)
        assert report["status"] == "fail" and "symmetry_constraints" in report["failed_checks"]
        valid = solve(hubbard,1,constraint=constraint)
        assert valid.diagnostics["accepted"]
    altered = deepcopy(result)
    altered.settings.eigenvector_tolerance = float("nan")
    report = validate_result(hubbard,altered)
    assert report["status"] == "fail" and "numerical_policy" in report["failed_checks"]
    return {"invalid_model_tolerances_rejected":5,"false_constraint_labels_rejected":3,
            "valid_restricted_states_accepted":2,"invalid_saved_policy_rejected":True}


TESTS = [test_wick_against_many_body_fock_space,test_variational_derivative_and_pair_counting,
         test_spin_rotation_covariance,test_bloch_gauge_covariance,
         test_density_convention_and_fast_local_path,test_noninteracting_and_filling,
         test_onsite_hubbard_dimer_analytic,test_unconverged_is_review_and_energy_is_physical,
         test_invalid_inputs_and_restricted_sectors,test_validator_corrupt_evidence_and_untrusted_flags,
         test_invalid_numerical_policy,test_equilibrium_filling_and_thermodynamic_evidence,
         test_chemical_potential_evidence,test_model_policy_and_constraint_evidence]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report={"suite":"general_realspace_hf","status":"pass","checks":[]}
    for test in TESTS:
        try:
            details=test()
            report["checks"].append({"name":test.__name__,"status":"pass","details":details})
        except Exception as exc:
            report["status"]="fail"
            report["checks"].append({"name":test.__name__,"status":"fail","error":str(exc),
                                      "traceback":traceback.format_exc()})
    text=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n",encoding="utf-8")
    print(text)
    return 0 if report["status"]=="pass" else 1


if __name__ == "__main__":
    sys.exit(main())
