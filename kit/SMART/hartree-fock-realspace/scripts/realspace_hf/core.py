"""General onsite-U plus arbitrary pair-V normal Hartree--Fock implementation.

Basis: site-major, spin-interleaved (i up, i down). Bloch convention:
    h_ij(k) = sum_R t_ij(R) exp(+i k . (R + tau_j - tau_i))
    rho_ab(k) = <c_b^dagger c_a> = (u f u^dagger)_ab.
InteractionBond.R is a CARTESIAN supercell translation, not a cell index.
Each unordered translational pair orbit appears ONCE. In particular i=j with
R != 0 is a valid intercell pair; it has two Hartree endpoints and two Fock
orientations. Equal k-point weights are assumed. A single k=(0,...,0) and
R=0 bonds gives an ordinary finite cluster. Anomalous pairing is out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import warnings
import numpy as np

PAULI = np.asarray([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
                    [[1, 0], [0, -1]]], dtype=complex)
I2 = np.eye(2, dtype=complex)


@dataclass(frozen=True)
class InteractionBond:
    """One unordered pair: site i in cell 0 and site j in cell R.

    The reverse (j,i,-R) must not also be supplied. Real values may have either
    sign. Conversion from integer translations is the model adapter's job.
    """
    i: int
    j: int
    R: Sequence[float]
    value: float


@dataclass
class HFModel:
    h0: np.ndarray
    kpoints: np.ndarray
    positions: np.ndarray
    onsite_u: float | np.ndarray = 0.0
    bonds: Sequence[InteractionBond] = ()
    cells_per_supercell: int = 1
    hermiticity_tolerance: float = 1e-10
    # Optional geometry allows checking that bond R really is a lattice vector.
    # Rows are Cartesian supercell lattice vectors.
    lattice_vectors: np.ndarray | None = None

    def __post_init__(self):
        if (isinstance(self.hermiticity_tolerance, (bool, np.bool_)) or
                not np.isfinite(self.hermiticity_tolerance) or self.hermiticity_tolerance <= 0):
            raise ValueError("hermiticity_tolerance must be finite and positive")
        self.h0 = np.asarray(self.h0, dtype=complex).copy()
        self.kpoints = np.asarray(self.kpoints, dtype=float).copy()
        self.positions = np.asarray(self.positions, dtype=float).copy()
        if self.positions.ndim != 2 or len(self.positions) == 0:
            raise ValueError("positions must have shape (nsite,dimension)")
        self.nsite, self.dimension = self.positions.shape
        if self.kpoints.ndim != 2 or self.kpoints.shape[1] != self.dimension:
            raise ValueError("kpoints must have shape (nk,dimension)")
        self.nk = len(self.kpoints)
        if self.nk < 1 or self.h0.shape != (self.nk, 2*self.nsite, 2*self.nsite):
            raise ValueError("h0 must have shape (nk,2*nsite,2*nsite)")
        if not all(np.all(np.isfinite(x)) for x in
                   (self.h0, self.kpoints, self.positions)):
            raise ValueError("Model arrays contain NaN or infinity")
        if np.max(np.abs(self.h0-self.h0.conj().swapaxes(-1,-2))) > self.hermiticity_tolerance:
            raise ValueError("h0 is not Hermitian; fix input rather than symmetrizing it")
        u = np.asarray(self.onsite_u)
        if np.iscomplexobj(u) and np.any(u.imag != 0):
            raise ValueError("onsite_u must be real")
        self.onsite_u = np.broadcast_to(u.real, (self.nsite,)).astype(float).copy()
        if not np.all(np.isfinite(self.onsite_u)):
            raise ValueError("onsite_u contains NaN or infinity")
        if int(self.cells_per_supercell) != self.cells_per_supercell or self.cells_per_supercell < 1:
            raise ValueError("cells_per_supercell must be a positive integer")
        self.bonds = tuple(self.bonds)
        self.bond_phases = np.empty((len(self.bonds), self.nk), dtype=complex)
        self.active_local = self.onsite_u != 0
        seen = set()
        if self.lattice_vectors is not None:
            self.lattice_vectors = np.asarray(self.lattice_vectors, dtype=float)
            if self.lattice_vectors.shape != (self.dimension, self.dimension):
                raise ValueError("lattice_vectors must be a square array of row vectors")
            if not np.all(np.isfinite(self.lattice_vectors)):
                raise ValueError("lattice_vectors must be finite")
            if np.linalg.matrix_rank(self.lattice_vectors) != self.dimension:
                raise ValueError("lattice_vectors must be linearly independent")
        for bidx, bond in enumerate(self.bonds):
            i, j = bond.i, bond.j
            if not isinstance(i, (int,np.integer)) or not isinstance(j, (int,np.integer)):
                raise ValueError("Interaction site indices must be integers")
            if not (0 <= i < self.nsite and 0 <= j < self.nsite):
                raise ValueError("Interaction site index out of range")
            r = np.asarray(bond.R, dtype=float)
            if r.shape != (self.dimension,) or not np.all(np.isfinite(r)):
                raise ValueError("Each bond R must be a finite Cartesian displacement")
            if i == j and np.linalg.norm(r) < 1e-12:
                raise ValueError("Onsite pair in V list; use onsite_u instead")
            if not np.isreal(bond.value) or not np.isfinite(bond.value):
                raise ValueError("Pair interaction must be real and finite")
            if self.lattice_vectors is not None:
                coefficients = np.linalg.solve(self.lattice_vectors.T, r)
                if not np.allclose(coefficients, np.rint(coefficients), atol=1e-10, rtol=0):
                    raise ValueError("Bond R is not a supercell lattice translation")
            # Quantization is only for duplicate detection, never for the physics.
            key = (i,j,*np.round(r,12))
            reverse = (j,i,*np.round(-r,12))
            canonical = min(key,reverse)
            if canonical in seen:
                raise ValueError("Duplicate/reversed interaction pair; supply each pair once")
            seen.add(canonical)
            self.bond_phases[bidx] = np.exp(1j*(self.kpoints@(r+self.positions[j]-self.positions[i])))
            if bond.value != 0:
                self.active_local[i] = self.active_local[j] = True
        if self.lattice_vectors is None and any(np.linalg.norm(np.asarray(b.R, float)) > 1e-12 for b in self.bonds):
            warnings.warn("lattice_vectors not supplied: nonzero bond R vectors cannot be checked "
                          "to be integer supercell translations; pass lattice_vectors to enable the check",
                          UserWarning, stacklevel=2)


@dataclass
class HFFields:
    """Local D_ii and D_ij(R)=<c^dagger_(R,j) c_(0,i)> spin blocks."""
    local: np.ndarray
    bonds: np.ndarray = field(default_factory=lambda: np.zeros((0,2,2),complex))

    def copy(self):
        return HFFields(self.local.copy(), self.bonds.copy())


def embed_spin(spinless_h0: np.ndarray) -> np.ndarray:
    """Embed a spin-independent h0 with site-major spin-interleaved order."""
    h = np.asarray(spinless_h0)
    if h.ndim != 3 or h.shape[-1] != h.shape[-2]:
        raise ValueError("spinless_h0 must have shape (nk,nsite,nsite)")
    return np.einsum("kij,st->kisjt",h,I2).reshape(len(h),2*h.shape[1],2*h.shape[1])


def fields_from_charge_spin(model: HFModel, charge: np.ndarray, spin: np.ndarray) -> HFFields:
    charge = np.asarray(charge, dtype=float)
    spin = np.asarray(spin, dtype=float)
    if charge.shape != (model.nsite,) or spin.shape != (model.nsite,3):
        raise ValueError("charge and spin shapes must be (nsite,) and (nsite,3)")
    return HFFields(charge[:,None,None]*I2/2+np.einsum("ic,cst->ist",spin,PAULI),
                    np.zeros((len(model.bonds),2,2),complex))


def charge_spin(fields: HFFields) -> tuple[np.ndarray,np.ndarray]:
    return (np.trace(fields.local,axis1=1,axis2=2).real,
            .5*np.einsum("cst,its->ic",PAULI,fields.local).real)


def _check_fields(model: HFModel, fields: HFFields):
    if fields.local.shape != (model.nsite,2,2) or fields.bonds.shape != (len(model.bonds),2,2):
        raise ValueError("HFFields shapes do not match model")
    if not np.all(np.isfinite(fields.local)) or not np.all(np.isfinite(fields.bonds)):
        raise ValueError("HFFields contain NaN or infinity")
    if np.max(np.abs(fields.local-fields.local.conj().swapaxes(-1,-2))) > 1e-10:
        raise ValueError("Local density blocks must be Hermitian")


def fields_from_density(model: HFModel, rho: np.ndarray) -> HFFields:
    rho = np.asarray(rho, dtype=complex)
    if rho.shape != model.h0.shape:
        raise ValueError("rho shape does not match h0")
    if not np.all(np.isfinite(rho)):
        raise ValueError("rho contains NaN or infinity")
    if np.max(np.abs(rho-rho.conj().swapaxes(-1,-2))) > 1e-10:
        raise ValueError("rho must be Hermitian")
    blocks = rho.reshape(model.nk,model.nsite,2,model.nsite,2)
    local = blocks[:,np.arange(model.nsite),:,np.arange(model.nsite),:].mean(axis=1)
    # Advanced indexing moves the site axis ahead of the k axis above.
    bonds = np.zeros((len(model.bonds),2,2),complex)
    for bidx,b in enumerate(model.bonds):
        bonds[bidx] = np.einsum("k,kst->st",model.bond_phases[bidx].conj(),blocks[:,b.i,:,b.j,:])/model.nk
    return HFFields(local,bonds)


def fields_from_eigensystem(model: HFModel, vectors: np.ndarray, occupations: np.ndarray) -> HFFields:
    """Avoid a full rho(k) stack inside local-only SCF iterations."""
    u = vectors.reshape(model.nk,model.nsite,2,2*model.nsite)
    local = np.einsum("kian,kn,kibn->iab",u,occupations,u.conj(),optimize=True)/model.nk
    bonds = np.zeros((len(model.bonds),2,2),complex)
    for bidx,b in enumerate(model.bonds):
        bonds[bidx] = np.einsum("k,kan,kn,kbn->ab",model.bond_phases[bidx].conj(),
                               u[:,b.i],occupations,u[:,b.j].conj(),optimize=True)/model.nk
    return HFFields(local,bonds)


def mean_field(model: HFModel, fields_or_density: HFFields | np.ndarray) -> np.ndarray:
    fields = fields_or_density if isinstance(fields_or_density,HFFields) else fields_from_density(model,fields_or_density)
    _check_fields(model,fields)
    n,_ = charge_spin(fields)
    local = model.onsite_u[:,None,None]*(n[:,None,None]*I2-fields.local)
    h = model.h0.copy()
    for bidx,b in enumerate(model.bonds):
        v = float(b.value)
        local[b.i] += v*n[b.j]*I2
        local[b.j] += v*n[b.i]*I2
        exchange = -v*model.bond_phases[bidx,:,None,None]*fields.bonds[bidx]
        si,sj = slice(2*b.i,2*b.i+2),slice(2*b.j,2*b.j+2)
        h[:,si,sj] += exchange
        h[:,sj,si] += exchange.conj().swapaxes(-1,-2)
    blocks = h.reshape(model.nk,model.nsite,2,model.nsite,2)
    for i in range(model.nsite):
        blocks[:,i,:,i,:] += local[i]
    return h


def _interaction_energy(model: HFModel, fields: HFFields) -> tuple[float,float]:
    n,_ = charge_spin(fields)
    onsite = .5*np.sum(model.onsite_u*(n*n-np.einsum("iab,iba->i",fields.local,fields.local).real))
    nonlocal_energy = sum(float(b.value)*(n[b.i]*n[b.j]-np.vdot(fields.bonds[ix],fields.bonds[ix]).real)
                          for ix,b in enumerate(model.bonds))
    return float(onsite),float(nonlocal_energy)


def _sigma_expectation(model: HFModel, source: HFFields, target: HFFields) -> float:
    """Tr Sigma[source] rho[target], per cell, without constructing rho(k)."""
    ns,_ = charge_spin(source)
    nt,_ = charge_spin(target)
    value = np.sum(model.onsite_u*(ns*nt-np.einsum("iab,iba->i",source.local,target.local).real))
    for ix,b in enumerate(model.bonds):
        value += float(b.value)*(ns[b.i]*nt[b.j]+ns[b.j]*nt[b.i]
                                -2*np.vdot(source.bonds[ix],target.bonds[ix]).real)
    return float(value)


def energy_components(model: HFModel, rho: np.ndarray) -> dict[str,float]:
    """Physical Wick-functional energy of this rho, valid even away from SCF."""
    fields = fields_from_density(model,rho)
    kinetic = float(np.einsum("kab,kba->",model.h0,rho).real/model.nk)
    onsite,nonlocal_energy = _interaction_energy(model,fields)
    interaction = onsite+nonlocal_energy
    sigma_rho = _sigma_expectation(model,fields,fields)
    return dict(kinetic=kinetic,onsite=onsite,nonlocal_interaction=nonlocal_energy,
                interaction=interaction,total=kinetic+interaction,
                sigma_trace=sigma_rho,half_sigma_identity_error=abs(interaction-.5*sigma_rho))


def occupations_fixed_number(eigenvalues: np.ndarray, electrons_per_supercell: float,
                             degeneracy_tolerance: float=1e-10,
                             temperature: float=0.0) -> tuple[np.ndarray,float]:
    """Canonical filling, equal k weights. T is in the same energy units as h0.

    At T=0 a shell whose *full span* is within degeneracy_tolerance receives
    equal occupations. Fractional target counts represent an ensemble; they
    are never silently rounded. At T>0 the chemical potential is bisected.
    """
    e = np.asarray(eigenvalues,dtype=float)
    if e.ndim != 2 or not np.all(np.isfinite(e)):
        raise ValueError("eigenvalues must be a finite (nk,nband) array")
    if not np.isfinite(electrons_per_supercell) or not 0 <= electrons_per_supercell <= e.shape[1]:
        raise ValueError("Target filling is outside [0,2*nsite]")
    if not np.isfinite(temperature) or not np.isfinite(degeneracy_tolerance) or temperature < 0 or degeneracy_tolerance < 0:
        raise ValueError("Temperature and degeneracy tolerance must be nonnegative")
    target = float(electrons_per_supercell*len(e))
    if target == 0:
        return np.zeros_like(e),float(e.min()-max(1.,temperature*40))
    if target == e.size:
        return np.ones_like(e),float(e.max()+max(1.,temperature*40))
    if temperature > 0:
        lo,hi = float(e.min()-max(1.,temperature*100)),float(e.max()+max(1.,temperature*100))
        for _ in range(200):
            mu = (lo+hi)/2
            x = np.clip((e-mu)/temperature,-700,700)
            f = 1/(1+np.exp(x))
            if f.sum() > target:
                hi = mu
            else:
                lo = mu
            if abs(float(f.sum())-target) <= 1e-12*max(1.,target):
                break
        if abs(float(f.sum())-target) > 1e-10*max(1.,target):
            raise RuntimeError("Finite-temperature filling bisection did not attain target")
        return f,float(mu)
    order = np.argsort(e,axis=None,kind="stable")
    sorted_e = e.ravel()[order]
    fflat = np.zeros(e.size)
    filled = int(np.floor(target))
    fraction = target-filled
    if fraction == 0 and sorted_e[filled]-sorted_e[filled-1] > degeneracy_tolerance:
        fflat[order[:filled]] = 1
        return fflat.reshape(e.shape),float((sorted_e[filled]+sorted_e[filled-1])/2)
    pivot = min(filled,e.size-1)
    # Keep the entire shell span bounded, not a chain of pairwise close levels.
    left = pivot
    while left > 0 and sorted_e[pivot]-sorted_e[left-1] <= degeneracy_tolerance:
        left -= 1
    right = pivot+1
    while right < e.size and sorted_e[right]-sorted_e[left] <= degeneracy_tolerance:
        right += 1
    fflat[order[:left]] = 1
    fflat[order[left:right]] = (target-left)/(right-left)
    if np.any(fflat < -1e-12) or np.any(fflat > 1+1e-12):
        raise RuntimeError("Invalid Fermi-shell occupations")
    return fflat.reshape(e.shape),float(sorted_e[left:right].mean())


@dataclass
class SCFSettings:
    max_iterations: int = 1000
    target_residual: float = 1e-8
    energy_tolerance: float | None = None
    mixing: str = "linear"
    beta: float = 0.3
    history: int = 8
    anderson_start: int = 10
    anderson_max_step: float = 1.0
    degeneracy_tolerance: float = 1e-10
    temperature: float = 0.0
    eigenvector_tolerance: float = 1e-9

    def validate(self):
        for name,minimum in (("max_iterations",1),("history",1),("anderson_start",0)):
            value = getattr(self,name)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("target_residual","beta","anderson_max_step","eigenvector_tolerance"):
            value = getattr(self,name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.beta > 1 or self.mixing not in ("linear","anderson"):
            raise ValueError("beta must be <=1 and mixing must be linear or anderson")
        for name in ("degeneracy_tolerance","temperature"):
            value = getattr(self,name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.energy_tolerance is not None and (not np.isfinite(self.energy_tolerance) or self.energy_tolerance <= 0):
            raise ValueError("energy_tolerance must be finite and positive")


def _checked_eigh(h: np.ndarray, tolerance: float):
    """Check eigenvectors before they are allowed to construct a density."""
    values,vectors = np.linalg.eigh(h)
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(vectors)):
        raise RuntimeError("Eigensystem contains NaN or infinity")
    gram = vectors.conj().swapaxes(-1,-2)@vectors
    norm_error = float(np.max(np.abs(gram-np.eye(h.shape[-1]))))
    scale = max(1.,float(np.max(np.abs(h))))
    eigen_error = float(np.max(np.abs(h@vectors-vectors*values[:,None,:])))/scale
    if norm_error > tolerance or eigen_error > tolerance:
        raise RuntimeError(f"Eigensystem validation failed: orthogonality={norm_error:g}, scaled equation={eigen_error:g}")
    return values,vectors


@dataclass
class SCFResult:
    converged: bool
    status: str
    iterations: int
    residual: float
    history: list[dict[str,float]]
    rho: np.ndarray
    fields: HFFields
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    occupations: np.ndarray
    mu: float
    hamiltonian_used: np.ndarray
    hamiltonian_rebuilt: np.ndarray
    energies: dict[str,float]
    electrons_per_supercell: float
    settings: SCFSettings
    constraint: str | None
    input_fields: HFFields | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def energy(self):
        return self.energies["total"]

    @property
    def charge(self):
        return charge_spin(self.fields)[0]

    @property
    def spin(self):
        return charge_spin(self.fields)[1]

    def energy_per_cell(self, model: HFModel):
        return self.energy/model.cells_per_supercell


def _project(fields: HFFields, constraint: str | None) -> HFFields:
    if constraint is None:
        return fields.copy()
    out = fields.copy()
    if constraint == "collinear":
        out.local[:,0,1] = out.local[:,1,0] = 0
        out.bonds[:,0,1] = out.bonds[:,1,0] = 0
    elif constraint == "nonmagnetic":
        out.local = np.trace(out.local,axis1=1,axis2=2)[:,None,None]*I2/2
        out.bonds = np.trace(out.bonds,axis1=1,axis2=2)[:,None,None]*I2/2
    else:
        raise ValueError("constraint must be None, 'collinear', or 'nonmagnetic'")
    return out


def _pack(model: HFModel, fields: HFFields) -> np.ndarray:
    n,s = charge_spin(fields)
    return np.concatenate((n[model.active_local],s[model.active_local].ravel(),
                           fields.bonds.real.ravel(),fields.bonds.imag.ravel()))


def _unpack(model: HFModel, vector: np.ndarray, fallback: HFFields) -> HFFields:
    n,s = charge_spin(fallback)
    count = int(model.active_local.sum())
    n[model.active_local] = vector[:count]
    s[model.active_local] = vector[count:4*count].reshape(count,3)
    out = fields_from_charge_spin(model,n,s)
    nb = len(model.bonds)*4
    out.bonds = (vector[4*count:4*count+nb]+1j*vector[4*count+nb:]).reshape(-1,2,2)
    return out


def _constraint_compatible(model: HFModel, constraint: str | None):
    if constraint is None:
        return
    # A spin-restricted ansatz is meaningful here only if h0 preserves it.
    if constraint not in ("collinear","nonmagnetic"):
        raise ValueError("Unknown constraint")
    blocks = model.h0.reshape(model.nk,model.nsite,2,model.nsite,2)
    if max(np.max(np.abs(blocks[:,:,0,:,1])),np.max(np.abs(blocks[:,:,1,:,0]))) > 1e-10:
        raise ValueError("Spin-restricted ansatz is incompatible with spin-mixing h0")
    if constraint == "nonmagnetic" and np.max(np.abs(blocks[:,:,0,:,0]-blocks[:,:,1,:,1])) > 1e-10:
        raise ValueError("Nonmagnetic ansatz requires spin-independent h0")


def solve(model: HFModel, electrons_per_supercell: float,
          initial_density: np.ndarray | None=None, initial_fields: HFFields | None=None,
          settings: SCFSettings | None=None, constraint: str | None=None) -> SCFResult:
    """Self-consistent normal HF; no claim of global minimum or physical phase.

    Residual is max absolute change in active local n,S and real/imaginary bond
    elements. The final check applies the SCF map once more to physical rho.
    Status uses exactly the caller's tolerances, without automatic relaxation.
    Energy is the direct output-density functional, not a mixed-field DC sum.
    At T>0 compare Helmholtz free energies, also returned in energies.
    """
    cfg = settings or SCFSettings()
    cfg.validate()
    _constraint_compatible(model,constraint)
    if initial_density is not None and initial_fields is not None:
        raise ValueError("Supply initial_density OR initial_fields, not both")
    if initial_density is not None:
        fields = fields_from_density(model,initial_density)
    elif initial_fields is not None:
        fields = initial_fields.copy()
    else:
        fields = fields_from_charge_spin(model,np.full(model.nsite,electrons_per_supercell/model.nsite),np.zeros((model.nsite,3)))
    _check_fields(model,fields)
    fields = _project(fields,constraint)
    old_x,old_r = [],[]
    history = []
    previous_energy = None
    energy_ok = cfg.energy_tolerance is None
    for iteration in range(1,cfg.max_iterations+1):
        h = mean_field(model,fields)
        eigenvalues,eigenvectors = _checked_eigh(h,cfg.eigenvector_tolerance)
        occupations,mu = occupations_fixed_number(eigenvalues,electrons_per_supercell,
                                                  cfg.degeneracy_tolerance,cfg.temperature)
        physical = fields_from_eigensystem(model,eigenvectors,occupations)
        output = _project(physical,constraint)
        x,y = _pack(model,fields),_pack(model,output)
        residual_vector = y-x
        residual = float(np.max(np.abs(residual_vector),initial=0.))
        eu,ev = _interaction_energy(model,physical)
        band_energy = float(np.sum(eigenvalues*occupations)/model.nk)
        energy = band_energy-_sigma_expectation(model,fields,physical)+eu+ev
        entropy = _entropy(occupations)/model.nk
        free_energy = energy-cfg.temperature*entropy
        change = np.inf if previous_energy is None else abs(free_energy-previous_energy)
        energy_ok = cfg.energy_tolerance is None or change <= cfg.energy_tolerance
        history.append(dict(iteration=iteration,residual=residual,energy=energy,
                            free_energy=free_energy,energy_change=None if previous_energy is None else float(change)))
        if residual <= cfg.target_residual and energy_ok:
            break
        if iteration == cfg.max_iterations:
            break
        old_x.append(x.copy())
        old_r.append(residual_vector.copy())
        old_x,old_r = old_x[-cfg.history-1:],old_r[-cfg.history-1:]
        proposal = x+cfg.beta*residual_vector
        if cfg.mixing == "anderson" and iteration >= cfg.anderson_start and len(old_x) > 1 and x.size:
            dx = np.diff(np.asarray(old_x),axis=0).T
            dr = np.diff(np.asarray(old_r),axis=0).T
            try:
                gamma = np.linalg.lstsq(dr,residual_vector,rcond=1e-10)[0]
                candidate = proposal-(dx+cfg.beta*dr)@gamma
                if np.all(np.isfinite(candidate)) and np.max(np.abs(candidate-x)) <= cfg.anderson_max_step:
                    proposal = candidate
                else:
                    old_x,old_r = [],[]
            except np.linalg.LinAlgError:
                old_x,old_r = [],[]
        fields = _project(_unpack(model,proposal,output),constraint)
        previous_energy = free_energy
    rho = (eigenvectors*occupations[:,None,:])@eigenvectors.conj().swapaxes(-1,-2)
    final_fields = fields_from_density(model,rho)
    rebuilt = mean_field(model,_project(final_fields,constraint))
    check_values,check_vectors = _checked_eigh(rebuilt,cfg.eigenvector_tolerance)
    check_f,_ = occupations_fixed_number(check_values,electrons_per_supercell,cfg.degeneracy_tolerance,cfg.temperature)
    check_fields = _project(fields_from_eigensystem(model,check_vectors,check_f),constraint)
    final_residual = float(np.max(np.abs(_pack(model,check_fields)-_pack(model,_project(final_fields,constraint))),initial=0.))
    energies = energy_components(model,rho)
    energies["entropy"] = _entropy(occupations)/model.nk
    energies["free_energy"] = energies["total"]-cfg.temperature*energies["entropy"]
    converged = final_residual <= cfg.target_residual and energy_ok
    result = SCFResult(converged,"converged" if converged else "unconverged",iteration,
                       final_residual,history,rho,final_fields,eigenvalues,eigenvectors,
                       occupations,mu,h,rebuilt,energies,float(electrons_per_supercell),cfg,constraint,
                       input_fields=fields.copy())
    result.diagnostics = validate_result(model,result)
    return result


def _entropy(occupations):
    f = np.asarray(occupations)
    mask = (f > 0)&(f < 1)
    return float(-np.sum(f[mask]*np.log(f[mask])+(1-f[mask])*np.log1p(-f[mask])))


@dataclass
class ValidationPolicy:
    """Explicit numerical acceptance contract; not a universal physics test.

    None uses the SCF tolerance chosen for this calculation. A caller may set
    a different scientifically justified tolerance and record its rationale.
    A finite, admissible state above tolerance is needs_review, not a coding
    failure and not silently accepted. This policy does not infer a minimum.
    """
    physical_tolerance: float = 1e-9
    scf_tolerance: float | None = None
    rationale: str = "Use the calculation's declared SCF tolerance."


def validate_result(model: HFModel, result: SCFResult,
                    policy: ValidationPolicy | None=None) -> dict:
    """Physical checks and policy-dependent SCF status are kept distinct.

    Passing these checks is necessary, not proof of global-minimum selection,
    k-mesh/supercell convergence, or reproduction of a published phase map.
    """
    policy = policy or ValidationPolicy()
    physical_tolerance = policy.physical_tolerance
    required = ("rho","eigenvalues","eigenvectors","occupations","mu","residual",
                "electrons_per_supercell","hamiltonian_used",
                "hamiltonian_rebuilt","fields","input_fields","energies","settings","history")
    missing = [name for name in required if getattr(result,name,None) is None]
    if missing:
        return dict(status="fail",physical_pass=False,scf_pass=False,accepted=False,
                    checks={"required_evidence":dict(status="fail",missing=missing)},
                    failed_checks=["required_evidence"])
    try:
        result.settings.validate()
    except ValueError as exc:
        return dict(status="fail",physical_pass=False,scf_pass=False,accepted=False,
                    checks={"numerical_policy":dict(status="fail",message=str(exc))},
                    failed_checks=["numerical_policy"])
    scf_tolerance = result.settings.target_residual if policy.scf_tolerance is None else policy.scf_tolerance
    if not np.isfinite(physical_tolerance) or not np.isfinite(scf_tolerance) or physical_tolerance <= 0 or scf_tolerance <= 0:
        raise ValueError("Validation tolerances must be finite and positive")
    expected_shapes = {"rho":model.h0.shape,"eigenvalues":model.h0.shape[:2],
                       "eigenvectors":model.h0.shape,"occupations":model.h0.shape[:2],
                       "hamiltonian_used":model.h0.shape,"hamiltonian_rebuilt":model.h0.shape}
    wrong = [name for name,shape in expected_shapes.items() if np.shape(getattr(result,name)) != shape]
    for name in ("fields","input_fields"):
        fields = getattr(result,name)
        for component,shape in (("local",(model.nsite,2,2)),("bonds",(len(model.bonds),2,2))):
            if np.shape(getattr(fields,component,None)) != shape:
                wrong.append(f"{name}.{component}")
    required_energies = ("kinetic","onsite","nonlocal_interaction","interaction","total",
                         "sigma_trace","half_sigma_identity_error","entropy","free_energy")
    missing_energies = [name for name in required_energies if name not in result.energies]
    if wrong or missing_energies or not result.history:
        return dict(status="fail",physical_pass=False,scf_pass=False,accepted=False,
                    checks={"required_evidence":dict(status="fail",wrong_shape=wrong,
                            missing_energies=missing_energies,history_present=bool(result.history))},
                    failed_checks=["required_evidence"])
    rho = result.rho
    all_arrays = (rho,result.eigenvalues,result.eigenvectors,result.occupations,
                  result.hamiltonian_used,result.hamiltonian_rebuilt,
                  result.fields.local,result.fields.bonds,result.input_fields.local,result.input_fields.bonds,
                  np.asarray(list(result.energies.values())),
                  np.asarray([result.residual,result.electrons_per_supercell,result.mu]),
                  model.h0,model.onsite_u,model.bond_phases)
    finite = all(bool(np.all(np.isfinite(a))) for a in all_arrays)
    if not finite:
        return dict(status="fail",physical_pass=False,scf_pass=False,accepted=False,
                    checks={"finite_values":dict(status="fail",value=False,expected=True)},
                    failed_checks=["finite_values"])
    eig_rho = np.linalg.eigvalsh(rho)
    local_eig = np.linalg.eigvalsh(result.fields.local)
    number_error = abs(float(np.trace(rho,axis1=1,axis2=2).real.mean())-result.electrons_per_supercell)
    hermiticity = max(float(np.max(np.abs(a-a.conj().swapaxes(-1,-2))))
                      for a in (rho,result.hamiltonian_used,result.hamiltonian_rebuilt,
                                model.h0,result.fields.local,result.input_fields.local))
    hermiticity_tolerance = min(physical_tolerance,1e-10)
    if hermiticity > hermiticity_tolerance:
        return dict(status="fail",physical_pass=False,scf_pass=False,accepted=False,
                    checks={"finite_values":dict(status="pass",value=True,expected=True),
                            "hermiticity":dict(status="fail",value=hermiticity,tolerance=hermiticity_tolerance)},
                    failed_checks=["hermiticity"],hermiticity_error=hermiticity,
                    explanation="Dependent physical checks withheld until Hermiticity is repaired.")
    try:
        _constraint_compatible(model,result.constraint)
    except ValueError as exc:
        return dict(status="fail",physical_pass=False,scf_pass=False,accepted=False,
                    checks={"symmetry_constraints":dict(status="fail",message=str(exc))},
                    failed_checks=["symmetry_constraints"])
    constraint_error = 0.
    if result.constraint is not None:
        for fields in (result.fields,result.input_fields):
            projected = _project(fields,result.constraint)
            constraint_error = max(constraint_error,
                float(np.max(np.abs(fields.local-projected.local))),
                float(np.max(np.abs(fields.bonds-projected.bonds),initial=0.)))
        blocks = rho.reshape(model.nk,model.nsite,2,model.nsite,2)
        constraint_error = max(constraint_error,
            float(np.max(np.abs(blocks[:,:,0,:,1]))),
            float(np.max(np.abs(blocks[:,:,1,:,0]))))
        if result.constraint == "nonmagnetic":
            constraint_error = max(constraint_error,
                float(np.max(np.abs(blocks[:,:,0,:,0]-blocks[:,:,1,:,1]))))
    occupations = result.occupations
    occupancy_error = max(0.,float(-eig_rho.min()),float(eig_rho.max()-1),
                          float(-occupations.min()),float(occupations.max()-1),
                          float(-local_eig.min()),float(local_eig.max()-1))
    # Admissible occupations need not be the specified equilibrium filling.
    # Local fields alone cannot distinguish bonding and antibonding states.
    expected_f,_ = occupations_fixed_number(result.eigenvalues,result.electrons_per_supercell,
                                            result.settings.degeneracy_tolerance,result.settings.temperature)
    filling_error = float(np.max(np.abs(occupations-expected_f)))
    if result.settings.temperature > 0:
        x = np.clip((result.eigenvalues-result.mu)/result.settings.temperature,-700,700)
        mu_error = float(np.max(np.abs(occupations-1/(1+np.exp(x)))))
        mu_tolerance = physical_tolerance
        mu_error_units = "occupation"
    else:
        # At zero temperature mu is not unique inside a gap. A partially filled
        # degenerate shell permits deviations up to the declared shell tolerance.
        mu_error = max(0.,
            float(np.max(result.eigenvalues[expected_f > 0]-result.mu,initial=0.)),
            float(np.max(result.mu-result.eigenvalues[expected_f < 1],initial=0.)))
        mu_tolerance = result.settings.degeneracy_tolerance + physical_tolerance*max(
            1.,float(np.max(np.abs(result.eigenvalues))))
        mu_error_units = "energy"
    direct = energy_components(model,rho)
    direct["entropy"] = _entropy(occupations)/model.nk
    direct["free_energy"] = direct["total"]-result.settings.temperature*direct["entropy"]
    actual_fields = fields_from_density(model,rho)
    actual_rebuilt = mean_field(model,_project(actual_fields,result.constraint))
    used_from_input = mean_field(model,result.input_fields)
    field_error = max(float(np.max(np.abs(actual_fields.local-result.fields.local))),
                      float(np.max(np.abs(actual_fields.bonds-result.fields.bonds),initial=0.)))
    h_record_error = max(float(np.max(np.abs(used_from_input-result.hamiltonian_used))),
                         float(np.max(np.abs(actual_rebuilt-result.hamiltonian_rebuilt))))
    sigma = actual_rebuilt-model.h0
    sigma_trace = float(np.einsum("kab,kba->",sigma,rho).real/model.nk)
    energy_identity_error = abs(direct["interaction"]-.5*sigma_trace)
    energy_record_error = max(abs(direct[name]-result.energies[name])
                              for name in required_energies if name != "entropy")
    entropy_record_error = abs(direct["entropy"]-result.energies["entropy"])
    reconstructed = (result.eigenvectors*occupations[:,None,:])@result.eigenvectors.conj().swapaxes(-1,-2)
    density_reconstruction = float(np.max(np.abs(rho-reconstructed)))
    eig_residual = float(np.max(np.abs(result.hamiltonian_used@result.eigenvectors
                                      -result.eigenvectors*result.eigenvalues[:,None,:])))
    orthogonality = float(np.max(np.abs(result.eigenvectors.conj().swapaxes(-1,-2)@result.eigenvectors
                                       -np.eye(2*model.nsite))))
    commutator = result.hamiltonian_rebuilt@rho-rho@result.hamiltonian_rebuilt
    commutator_norm = float(np.max(np.abs(commutator)))
    scale = max(1.,abs(direct["total"]),float(np.max(np.abs(result.hamiltonian_used))))
    # Recompute the unmixed SCF map from actual arrays, never trust a saved flag.
    map_e,map_u = _checked_eigh(actual_rebuilt,result.settings.eigenvector_tolerance)
    map_f,_ = occupations_fixed_number(map_e,result.electrons_per_supercell,
                                       result.settings.degeneracy_tolerance,result.settings.temperature)
    map_fields = _project(fields_from_eigensystem(model,map_u,map_f),result.constraint)
    observed_residual = float(np.max(np.abs(_pack(model,map_fields)-_pack(model,_project(actual_fields,result.constraint))),initial=0.))
    residual_record_error = abs(observed_residual-result.residual)
    values = dict(particle_number=(number_error,physical_tolerance),
                  hermiticity=(hermiticity,physical_tolerance),
                  occupations=(occupancy_error,physical_tolerance),
                  occupation_consistency=(filling_error,physical_tolerance),
                  chemical_potential_consistency=(mu_error,mu_tolerance),
                  symmetry_constraints=(constraint_error,physical_tolerance),
                  entropy_consistency=(entropy_record_error,physical_tolerance*max(1.,model.nsite)),
                  energy_consistency=(max(energy_identity_error,energy_record_error),physical_tolerance*scale),
                  density_reconstruction=(density_reconstruction,physical_tolerance),
                  eigenvectors=(max(eig_residual/scale,orthogonality),physical_tolerance),
                  field_consistency=(field_error,physical_tolerance),
                  hamiltonian_consistency=(h_record_error,physical_tolerance*scale),
                  residual_consistency=(residual_record_error,physical_tolerance))
    checks = {name:dict(status="pass" if value <= tolerance else "fail",value=value,tolerance=tolerance)
              for name,(value,tolerance) in values.items()}
    checks["chemical_potential_consistency"]["error_units"] = mu_error_units
    checks["finite_values"] = dict(status="pass",value=True,expected=True)
    failed = [name for name,item in checks.items() if item["status"] == "fail"]
    scf_pass = observed_residual <= scf_tolerance
    # An optional energy-change stopping condition remains part of acceptance.
    last_change = result.history[-1].get("energy_change")
    energy_stop_ok = (result.settings.energy_tolerance is None or
                      (last_change is not None and last_change <= result.settings.energy_tolerance))
    scf_pass = scf_pass and energy_stop_ok
    checks["scf_convergence"] = dict(status="pass" if scf_pass else "needs_review",
                                    value=observed_residual,tolerance=scf_tolerance,
                                    energy_stop_ok=energy_stop_ok,rationale=policy.rationale)
    return dict(status="fail" if failed else ("pass" if scf_pass else "needs_review"),
                physical_pass=not failed,scf_pass=scf_pass,
                accepted=not failed and scf_pass,checks=checks,failed_checks=failed,
                particle_number_error=number_error,hermiticity_error=hermiticity,
                occupancy_error=occupancy_error,energy_identity_error=energy_identity_error,
                occupation_consistency_error=filling_error,entropy_record_error=entropy_record_error,
                energy_record_error=energy_record_error,density_reconstruction_error=density_reconstruction,
                eigensystem_error=eig_residual,orthogonality_error=orthogonality,
                scf_residual=observed_residual,requested_scf_tolerance=result.settings.target_residual,
                commutator_norm=commutator_norm,
                idempotency_error=float(np.max(np.abs(rho@rho-rho))),
                fractional_occupations=bool(np.any((occupations>1e-12)&(occupations<1-1e-12))))
