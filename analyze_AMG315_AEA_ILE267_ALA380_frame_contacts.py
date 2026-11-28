from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import mdtraj as md

ROOT = Path("results/AMG315_AEA_CB1_mechanistic_revision")
MANIFEST = Path(
    "results/manuscript2_dataset_freeze/"
    "trajectory_chain_audit_20261007.tsv"
)
VALIDATED = Path("results/AMG315_AEA_CB1_80ns_comparison/AMG315_AEA_80ns_contact_occupancy_complete.tsv")
OUT = ROOT / "additional_frame_contacts"

TARGETS = {
    267: "ILE",
    380: "ALA",
}

PROTEIN_NAMES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU",
    "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
    "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH",
}

REFERENCES = {
    "AEA": {
        "R1": "systems/AEA_CB1/equil/AEA_CB1_NPT_unrestrained_ext1500ps_final.pdb",
        "R2": "systems/AEA_CB1/replicas/R2/stabilization/AEA_R2_unrestrained_500ps_final.pdb",
        "R3": "systems/AEA_CB1/replicas/R3/stabilization/AEA_R3_unrestrained_500ps_final.pdb",
    },
    "AMG315": {
        "R1": "systems/AMG315_CB1/equil/AMG315_CB1_NPT_unrestrained_final.pdb",
        "R2": "systems/AMG315_CB1/replicas/R2/stabilization/AMG315_R2_unrestrained_500ps_final.pdb",
        "R3": "systems/AMG315_CB1/replicas/R3/stabilization/AMG315_R3_unrestrained_500ps_final.pdb",
    },
    "THC": {
        "R1": "systems/THC_CB1/equil/THC_CB1_NPT_unrestrained_final.pdb",
        "R2": "systems/THC_CB1/replicas/R2/stabilization/THC_R2_unrestrained_500ps_final.pdb",
        "R3": "systems/THC_CB1/replicas/R3/stabilization/THC_R3_unrestrained_500ps_final.pdb",
    },
    "CP55940": {
        "R1": "systems/CP55940_CB1/equil/CP55940_CB1_NPT_unrestrained_final.pdb",
        "R2": "systems/CP55940_CB1/replicas/R2/stabilization/CP_R2_unrestrained_500ps_final.pdb",
        "R3": "systems/CP55940_CB1/replicas/R3/stabilization/CP_R3_unrestrained_500ps_final.pdb",
    },
}

ORDER = {
    "0to5ns": 0, "0to10ns": 0, "5to10ns": 1,
    "10to20ns": 2, "20to30ns": 3, "30to40ns": 4,
    "40to50ns": 5, "50to60ns": 6, "60to70ns": 7,
    "70to80ns": 8,
}

parser = argparse.ArgumentParser()
parser.add_argument("--ligand", required=True, choices=("AMG315", "AEA"))
parser.add_argument("--replica", required=True, choices=("R1", "R2", "R3"))
args = parser.parse_args()

ligand, replica = args.ligand, args.replica
destination = OUT / f"{ligand}_{replica}_frame_contacts.tsv"
assert not destination.exists(), f"Refusing overwrite: {destination}"

manifest = pd.read_csv(MANIFEST, sep="\t")
part = manifest[
    (manifest.ligand == ligand) &
    (manifest.replica == replica)
].copy()

assert not part.empty
assert part.segment.isin(ORDER).all()
assert not part.segment.duplicated().any()

part["order"] = part.segment.map(ORDER)
part = part.sort_values("order")

reference_path = Path(REFERENCES[ligand][replica])
assert reference_path.is_file(), reference_path
ref = md.load(str(reference_path))
atoms = list(ref.topology.atoms)

protein_heavy = [
    a.index for a in atoms
    if a.residue.name in PROTEIN_NAMES
    and a.element is not None
    and a.element.symbol != "H"
]
ligand_heavy = [
    a.index for a in atoms
    if a.residue.name == "UNK"
    and a.element is not None
    and a.element.symbol != "H"
]

assert len(protein_heavy) == 2426
assert len(ligand_heavy) > 0

# The original THC/CP analysis validates ligand-heavy counts
# independently. The residue selections below are checked explicitly.
residue_atoms = {}
for number, name in TARGETS.items():
    indices = [
        a.index for a in atoms
        if a.residue.resSeq == number
        and a.residue.name == name
        and a.element is not None
        and a.element.symbol != "H"
        and a.index in protein_heavy
    ]
    assert indices, f"Missing {name}{number} in {ligand} {replica}"
    residue_atoms[number] = np.array(indices, dtype=int)

validated = pd.read_csv(VALIDATED, sep="\t")
expected = validated[
    (validated.ligand == ligand) &
    (validated.replica == replica)
].set_index("residue_number")

records = []
frame_number = 0

for segment in part.itertuples(index=False):
    path = Path(segment.path)
    assert path.is_file(), path
    print(f"{ligand} {replica}: {segment.segment}", flush=True)

    for chunk in md.iterload(
        str(path), top=str(reference_path), chunk=100
    ):
        assert chunk.n_atoms == ref.n_atoms
        assert chunk.unitcell_lengths is not None

        xyz = chunk.xyz
        box = chunk.unitcell_lengths

        assert np.isfinite(xyz).all()
        assert np.isfinite(box).all()
        assert (box > 0).all()

        # Minimum-image distances, matching original analysis.
        # Each residue is contacted if ANY heavy-atom pair is <=0.4 nm.
        contacts = {}
        for number, indices in residue_atoms.items():
            delta = (
                xyz[:, ligand_heavy, None, :] -
                xyz[:, None, indices, :]
            )
            delta -= box[:, None, None, :] * np.round(
                delta / box[:, None, None, :]
            )
            dist2 = np.sum(delta * delta, axis=-1)
            contacts[number] = np.any(
                dist2 <= 0.4**2, axis=(1, 2)
            ).astype(np.uint8)

        for i in range(chunk.n_frames):
            frame_number += 1
            row = {
                "ligand": ligand,
                "replica": replica,
                "frame": frame_number,
            }
            for number, name in TARGETS.items():
                row[f"{name}{number}_contact"] = int(
                    contacts[number][i]
                )
            records.append(row)

assert frame_number == 8000, (
    f"{ligand} {replica}: expected 8000 frames, got {frame_number}"
)

result = pd.DataFrame(records)
assert not result.duplicated(["ligand", "replica", "frame"]).any()

print("\n===== VALIDATED OCCUPANCY COMPARISON =====")
for number, name in TARGETS.items():
    column = f"{name}{number}_contact"
    observed = int(result[column].sum())
    old = int(expected.loc[number, "frames_contacted"])
    print(f"{name}{number}: reconstructed={observed}, frozen={old}")
    assert observed == old, (
        f"CONTACT QC FAILED: {ligand} {replica} {name}{number}"
    )

OUT.mkdir(parents=True, exist_ok=True)
result.to_csv(destination, sep="\t", index=False)
print("SAVED:", destination)
print("STATUS: PASS", flush=True)
