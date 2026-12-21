"""Run/validate a user-specified U+V lattice model from a portable JSON file.

Usage: python scripts/run_model.py assets/extended_hubbard_dimer.json --output run
       python scripts/run_model.py assets/extended_hubbard_dimer.json --output run --validate-only
Exit codes: 0 passed run checks, 2 structural/input failure, 3 needs SCF review,
4 stale artifact. Passing one start is not a phase/ground-state certification.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import traceback
import warnings
import numpy as np
from realspace_hf import (HFModel, HFFields, InteractionBond, SCFSettings,
                         SCFResult, ValidationPolicy, embed_spin,
                         fields_from_charge_spin, solve, validate_result)

SKILL = Path(__file__).resolve().parents[1]
ROUTES = {
    "finite_values": "references/model_adapter.md#required-inputs",
    "hermiticity": "references/conventions.md#mean-field-derivative",
    "eigenvectors": "references/conventions.md#density-and-basis",
    "density_reconstruction": "references/conventions.md#density-and-basis",
    "particle_number": "references/scf_and_orders.md#occupation-and-final-density",
    "occupations": "references/scf_and_orders.md#occupation-and-final-density",
    "occupation_consistency": "references/scf_and_orders.md#occupation-and-final-density",
    "chemical_potential_consistency": "references/conventions.md#energy-consistency-and-physical-output",
    "symmetry_constraints": "references/scf_and_orders.md#occupation-and-final-density",
    "numerical_policy": "references/scf_and_orders.md#convergence-policy",
    "entropy_consistency": "references/conventions.md#energy-consistency-and-physical-output",
    "energy_consistency": "references/conventions.md#energy-consistency-and-physical-output",
    "scf_convergence": "references/scf_and_orders.md#convergence-policy",
    "required_evidence": "references/reporting.md",
    "field_consistency": "references/conventions.md#true-position-fourier-gauge",
    "hamiltonian_consistency": "references/conventions.md#mean-field-derivative",
    "residual_consistency": "references/scf_and_orders.md#convergence-policy",
    "model_input": "references/model_adapter.md#required-inputs",
    "artifact_freshness": "references/validation.md#acceptance",
}


class StaleArtifactError(ValueError):
    """The saved run no longer represents the declared inputs or artifacts."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(config_path):
    source = [Path(__file__).resolve(), *sorted((SKILL / "scripts/realspace_hf").glob("*.py"))]
    return {"config_sha256": digest(config_path),
            "source_sha256": {str(p.relative_to(SKILL)): digest(p) for p in source}}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def build_model(config):
    """Explicit positions/kpoints; hopping and V entries each count a pair once."""
    positions = np.asarray(config["positions"], float)
    kpoints = np.asarray(config["kpoints"], float)
    ns = len(positions)
    h = np.zeros((len(kpoints), ns, ns), complex)
    site_energy = np.broadcast_to(np.asarray(config.get("site_energies", 0.), float), (ns,))
    h[:, np.arange(ns), np.arange(ns)] = site_energy
    seen = set()
    for entry in config.get("hoppings", []):
        i, j = entry["i"], entry["j"]
        r = np.asarray(entry["R"], float)
        if not isinstance(i, int) or not isinstance(j, int) or not (0 <= i < ns and 0 <= j < ns):
            raise ValueError("Hopping indices must be valid integer site indices")
        if r.shape != positions.shape[1:] or not np.all(np.isfinite(r)):
            raise ValueError("Hopping R must be a finite Cartesian translation")
        if config.get("lattice_vectors") is not None:
            lattice = np.asarray(config["lattice_vectors"],float)
            coefficients = np.linalg.solve(lattice.T,r)
            if not np.allclose(coefficients,np.rint(coefficients),atol=1e-10,rtol=0):
                raise ValueError("Hopping R is not a supercell lattice translation")
        elif np.linalg.norm(r) > 1e-12:
            warnings.warn("lattice_vectors not supplied: hopping R vectors cannot be checked "
                          "to be integer supercell translations", UserWarning, stacklevel=2)
        if i == j and np.linalg.norm(r) < 1e-12:
            raise ValueError("Use site_energies for zero-displacement diagonal hopping")
        key = min((i,j,*np.round(r,12)), (j,i,*np.round(-r,12)))
        if key in seen:
            raise ValueError("Duplicate/reverse hopping pair")
        seen.add(key)
        value = entry["value"]
        amplitude = complex(*value) if isinstance(value, list) else complex(value)
        z = amplitude*np.exp(1j*(kpoints@(r+positions[j]-positions[i])))
        h[:,i,j] += z
        h[:,j,i] += z.conj()
    bonds = [InteractionBond(**b) for b in config.get("interactions", [])]
    return HFModel(embed_spin(h), kpoints, positions,
                   onsite_u=config.get("onsite_u",0.), bonds=bonds,
                   cells_per_supercell=config.get("cells_per_supercell",1),
                   lattice_vectors=config.get("lattice_vectors"))


def save_result(output, result, provenance, config):
    np.savez_compressed(output/"arrays.npz", rho=result.rho,
        eigenvalues=result.eigenvalues, eigenvectors=result.eigenvectors,
        occupations=result.occupations, hamiltonian_used=result.hamiltonian_used,
        hamiltonian_rebuilt=result.hamiltonian_rebuilt,
        local=result.fields.local, bonds=result.fields.bonds,
        input_local=result.input_fields.local, input_bonds=result.input_fields.bonds)
    # The first energy change has no predecessor; encode absence as JSON null.
    history = [{k: (None if isinstance(v,float) and not np.isfinite(v) else v)
                for k,v in row.items()} for row in result.history]
    data = dict(converged=result.converged, status=result.status,
                iterations=result.iterations, residual=result.residual,
                history=history, mu=result.mu, energies=result.energies,
                electrons_per_supercell=result.electrons_per_supercell,
                settings=asdict(result.settings), constraint=result.constraint,
                provenance=provenance, config=config,
                arrays_sha256=digest(output/"arrays.npz"))
    write_json(output/"run.json", data)


def load_result(output):
    data = json.loads((output/"run.json").read_text(encoding="utf-8"))
    if data["arrays_sha256"] != digest(output/"arrays.npz"):
        raise StaleArtifactError("Saved arrays have changed since this run was written")
    history = data["history"]
    with np.load(output/"arrays.npz", allow_pickle=False) as a:
        result = SCFResult(data["converged"], data["status"], data["iterations"],
            data["residual"], history, a["rho"], HFFields(a["local"],a["bonds"]),
            a["eigenvalues"],a["eigenvectors"],a["occupations"],data["mu"],
            a["hamiltonian_used"],a["hamiltonian_rebuilt"],data["energies"],
            data["electrons_per_supercell"],SCFSettings(**data["settings"]),
            data["constraint"],HFFields(a["input_local"],a["input_bonds"]))
    return result, data


def add_recovery_context(output, report):
    failed = [name for name,check in report.get("checks",{}).items()
              if check.get("status") != "pass"]
    report["recovery_sections"] = {name: ROUTES.get(name,"references/validation.md") for name in failed}
    lines = ["# Current HF validation", "", "Status: "+report["status"], ""]
    if report["status"] == "pass":
        lines += ["Run-level checks passed. This does not certify competing-start or cell/mesh coverage."]
    else:
        lines += ["Preserve this attempt. Diagnose before changing code or numerical settings.", ""]
        for name in failed:
            ref = report["recovery_sections"][name]
            lines += ["## "+name, "", json.dumps(report["checks"][name],allow_nan=False), "",
                      "Reload: "+str(SKILL/ref.split("#")[0])+" ("+ref+")", ""]
        lines += ["See references/validation.md for the required scientific checks.",
                  "Keep attempts in distinct output directories; stop at the declared repair budget."]
    (output/"recovery_context.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        config=json.loads(args.config.read_text(encoding="utf-8"))
        model=build_model(config)
        provenance=fingerprint(args.config)
        if args.validate_only:
            result,data=load_result(args.output)
            if data["provenance"] != provenance or data["config"] != config:
                raise StaleArtifactError("Code or input changed after the saved calculation. Rerun before acceptance.")
            expected_settings=asdict(SCFSettings(**config.get("solver",{})))
            if (data["settings"] != expected_settings or
                data["electrons_per_supercell"] != config["electrons_per_supercell"] or
                data["constraint"] != config.get("constraint")):
                raise StaleArtifactError("Saved solver policy, filling or constraint differs from the input contract.")
        else:
            if (args.output/"run.json").exists() or (args.output/"arrays.npz").exists():
                raise FileExistsError("Use a new output directory to preserve the previous attempt")
            initial=config.get("initial_fields")
            fields=None if initial is None else fields_from_charge_spin(
                model,np.asarray(initial["charge"]),np.asarray(initial["spin"]))
            result=solve(model,config["electrons_per_supercell"],initial_fields=fields,
                         settings=SCFSettings(**config.get("solver",{})),
                         constraint=config.get("constraint"))
            save_result(args.output,result,provenance,config)
        report=validate_result(model,result,ValidationPolicy(**config.get("validation",{})))
        report["scope"]="One HF start; no automatic claim about minimum, phase, mesh or cell convergence."
        report["provenance"]=provenance
        report["artifact_sha256"]={p.name:digest(p) for p in (args.output/"run.json",args.output/"arrays.npz")}
        add_recovery_context(args.output,report)
        write_json(args.output/"validation.json",report)
        print(json.dumps({"status":report["status"],"energy":result.energy,
                          "residual":result.residual,"output":str(args.output.resolve())}))
        return 0 if report["status"]=="pass" else (3 if report["status"]=="needs_review" else 2)
    except Exception as exc:
        stale=isinstance(exc,StaleArtifactError)
        name="artifact_freshness" if stale else ("required_evidence" if isinstance(exc,FileNotFoundError) else "model_input")
        report={"status":"stale" if stale else "fail","accepted":False,
                "error":str(exc),"traceback":traceback.format_exc(),
                "checks":{name:{"status":"fail","error":str(exc)}}}
        # Keep a prior completed validation intact if an accidental rerun was refused.
        refused=isinstance(exc,FileExistsError)
        path=args.output/("attempt_error.json" if refused else "validation.json")
        if not refused:
            add_recovery_context(args.output,report)
        write_json(path,report)
        print(json.dumps({"status":report["status"],"error":str(exc)})); return 4 if stale else 2


if __name__=="__main__":
    sys.exit(main())
