from pathlib import Path
from collections import defaultdict

import mdtraj as md
import numpy as np
import pandas as pd

BASE = Path("systems/AMG315_CB1")
QC = Path("results/AMG315_CB1_production_QC_20ns")
OUT = Path("results/AMG315_CB1_interactions_20ns")
OUT.mkdir(parents=True, exist_ok=False)

DISTANCE_CUTOFF_NM = 0.35
ANGLE_CUTOFF_DEG = 135.0
FRAME_INTERVAL_PS = 10.0

CONFIG = {
    "R1": {
        "reference":
            BASE / "equil/AMG315_CB1_NPT_unrestrained_final.pdb",
        "segments": [
            BASE / "replicas/R1/AMG315_CB1_prod_5ns_R1.dcd",
            BASE / "replicas/R1/AMG315_CB1_prod_5to10ns_R1.dcd",
            BASE / "replicas/R1/AMG315_CB1_prod_10to20ns_R1.dcd",
        ],
    },
    "R2": {
        "reference":
            BASE / "replicas/R2/stabilization/"
            "AMG315_R2_unrestrained_500ps_final.pdb",
        "segments": [
            BASE / "replicas/R2/AMG315_CB1_prod_5ns_R2.dcd",
            BASE / "replicas/R2/AMG315_CB1_prod_5to10ns_R2.dcd",
            BASE / "replicas/R2/AMG315_CB1_prod_10to20ns_R2.dcd",
        ],
    },
    "R3": {
        "reference":
            BASE / "replicas/R3/stabilization/"
            "AMG315_R3_unrestrained_500ps_final.pdb",
        "segments": [
            BASE / "replicas/R3/AMG315_CB1_prod_5ns_R3.dcd",
            BASE / "replicas/R3/AMG315_CB1_prod_5to10ns_R3.dcd",
            BASE / "replicas/R3/AMG315_CB1_prod_10to20ns_R3.dcd",
        ],
    },
}

protein_names = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU",
    "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
    "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

hydrophobic_residues = {
    "ALA", "VAL", "ILE", "LEU", "MET", "PRO",
}

aromatic_residues = {
    "PHE", "TYR", "TRP", "HIS",
}

polar_residues = {
    "SER", "THR", "ASN", "GLN", "CYS",
}

charged_residues = {
    "ASP", "GLU", "LYS", "ARG",
}


def residue_class(name):
    if name in aromatic_residues:
        return "aromatic"
    if name in charged_residues:
        return "charged"
    if name in polar_residues:
        return "polar"
    if name in hydrophobic_residues:
        return "hydrophobic"
    return "other"


def atom_label(atom):
    return (
        f"{atom.residue.name}{atom.residue.resSeq}:"
        f"{atom.name}"
    )


def minimum_image(vector, box):
    return vector - box * np.round(vector / box)


def calculate_geometry(traj, donor, hydrogen, acceptor):
    da = md.compute_distances(
        traj,
        np.array([[donor, acceptor]], dtype=int),
        periodic=True,
    )[:, 0]

    angle = (
        md.compute_angles(
            traj,
            np.array([[donor, hydrogen, acceptor]], dtype=int),
            periodic=True,
        )[:, 0]
        * 180.0 / np.pi
    )

    present = (
        (da <= DISTANCE_CUTOFF_NM) &
        (angle >= ANGLE_CUTOFF_DEG)
    )

    return da, angle, present


all_hbond_occupancy = []
all_hbond_blocks = []
all_replica_summary = []
contact_tables = {}

print("=" * 78)
print("AMG315-CB1 THREE-REPLICA 20-NS INTERACTION ANALYSIS")
print("=" * 78)
print(
    "Hydrogen-bond criterion:",
    f"D-A <= {DISTANCE_CUTOFF_NM * 10:.1f} A;",
    f"D-H-A >= {ANGLE_CUTOFF_DEG:.0f} degrees",
)

for replica, config in CONFIG.items():
    print()
    print("=" * 78)
    print(replica)
    print("=" * 78)

    reference = md.load(str(config["reference"]))

    segments = [
        md.load(
            str(path),
            top=str(config["reference"]),
        )
        for path in config["segments"]
    ]

    assert [segment.n_frames for segment in segments] == [
        500, 500, 1000
    ]

    trajectory = md.join(
        segments,
        check_topology=True,
    )

    assert trajectory.n_frames == 2000
    assert trajectory.n_atoms == reference.n_atoms == 42295
    assert trajectory.unitcell_lengths is not None

    topology = trajectory.topology
    atoms = list(topology.atoms)

    ligand_atoms = [
        atom for atom in atoms
        if atom.residue.name == "UNK"
    ]

    ligand_indices = {
        atom.index for atom in ligand_atoms
    }

    protein_indices = {
        atom.index for atom in atoms
        if atom.residue.name in protein_names
    }

    assert len(ligand_atoms) == 68

    element_counts = defaultdict(int)

    for atom in ligand_atoms:
        if atom.element is not None:
            element_counts[atom.element.symbol] += 1

    assert dict(element_counts) == {
        "N": 1,
        "C": 24,
        "O": 2,
        "H": 41,
    }

    ligand_bonds = [
        (atom1, atom2)
        for atom1, atom2 in topology.bonds
        if (
            atom1.index in ligand_indices and
            atom2.index in ligand_indices
        )
    ]

    assert len(ligand_bonds) == 67

    # Candidate discovery uses permissive geometry; final occupancy is
    # recalculated below using the declared 3.5-A/135-degree criterion.
    candidates = md.baker_hubbard(
        trajectory,
        freq=0.0,
        exclude_water=True,
        periodic=True,
        sidechain_only=False,
        distance_cutoff=0.35,
        angle_cutoff=120,
    )

    ligand_protein_candidates = []

    for donor, hydrogen, acceptor in candidates:
        donor_is_ligand = donor in ligand_indices
        acceptor_is_ligand = acceptor in ligand_indices
        donor_is_protein = donor in protein_indices
        acceptor_is_protein = acceptor in protein_indices

        if (
            donor_is_ligand and acceptor_is_protein
        ) or (
            donor_is_protein and acceptor_is_ligand
        ):
            ligand_protein_candidates.append(
                (int(donor), int(hydrogen), int(acceptor))
            )

    ligand_protein_candidates = sorted(
        set(ligand_protein_candidates)
    )

    print("Frames:", trajectory.n_frames)
    print("Atoms:", trajectory.n_atoms)
    print(
        "Candidate ligand-protein H bonds:",
        len(ligand_protein_candidates),
    )

    frame_any = np.zeros(
        trajectory.n_frames,
        dtype=bool,
    )

    replica_occupancy_rows = []

    for donor, hydrogen, acceptor in ligand_protein_candidates:
        donor_atom = atoms[donor]
        hydrogen_atom = atoms[hydrogen]
        acceptor_atom = atoms[acceptor]

        da, angle, present = calculate_geometry(
            trajectory,
            donor,
            hydrogen,
            acceptor,
        )

        frame_any |= present

        if donor in ligand_indices:
            direction = "AMG315_TO_CB1"
            receptor_atom = acceptor_atom
            ligand_atom = donor_atom
        else:
            direction = "CB1_TO_AMG315"
            receptor_atom = donor_atom
            ligand_atom = acceptor_atom

        interaction = (
            f"{atom_label(donor_atom)}-"
            f"{hydrogen_atom.name}..."
            f"{atom_label(acceptor_atom)}"
        )

        row = {
            "replica": replica,
            "interaction": interaction,
            "direction": direction,
            "receptor_residue_name":
                receptor_atom.residue.name,
            "receptor_residue_number":
                receptor_atom.residue.resSeq,
            "receptor_atom": receptor_atom.name,
            "ligand_atom": ligand_atom.name,
            "donor_atom": donor_atom.name,
            "hydrogen_atom": hydrogen_atom.name,
            "acceptor_atom": acceptor_atom.name,
            "frames_present": int(present.sum()),
            "occupancy_percent":
                100.0 * float(present.mean()),
            "first10ns_occupancy_percent":
                100.0 * float(present[:1000].mean()),
            "last10ns_occupancy_percent":
                100.0 * float(present[1000:].mean()),
            "mean_DA_distance_A":
                10.0 * float(da.mean()),
            "minimum_DA_distance_A":
                10.0 * float(da.min()),
            "mean_DHA_angle_degrees":
                float(angle.mean()),
        }

        replica_occupancy_rows.append(row)
        all_hbond_occupancy.append(row)

        for block in range(20):
            start = block * 100
            end = start + 100

            all_hbond_blocks.append({
                "replica": replica,
                "interaction": interaction,
                "direction": direction,
                "receptor_residue_name":
                    receptor_atom.residue.name,
                "receptor_residue_number":
                    receptor_atom.residue.resSeq,
                "block_start_ns": float(block),
                "block_end_ns": float(block + 1),
                "occupancy_percent":
                    100.0 * float(
                        present[start:end].mean()
                    ),
            })

    occupancy = pd.DataFrame(replica_occupancy_rows)

    if len(occupancy):
        occupancy = occupancy.sort_values(
            [
                "occupancy_percent",
                "receptor_residue_number",
                "interaction",
            ],
            ascending=[False, True, True],
        ).reset_index(drop=True)
    else:
        occupancy = pd.DataFrame(
            columns=[
                "replica",
                "interaction",
                "direction",
                "receptor_residue_name",
                "receptor_residue_number",
                "receptor_atom",
                "ligand_atom",
                "donor_atom",
                "hydrogen_atom",
                "acceptor_atom",
                "frames_present",
                "occupancy_percent",
                "first10ns_occupancy_percent",
                "last10ns_occupancy_percent",
                "mean_DA_distance_A",
                "minimum_DA_distance_A",
                "mean_DHA_angle_degrees",
            ]
        )

    occupancy_file = (
        OUT /
        f"AMG315_CB1_20ns_{replica}_hbond_occupancy.tsv"
    )

    occupancy.to_csv(
        occupancy_file,
        sep="\t",
        index=False,
    )

    contact_file = (
        QC /
        f"AMG315_CB1_20ns_{replica}_contact_occupancy.tsv"
    )

    contacts = pd.read_csv(contact_file, sep="\t")
    contacts["replica"] = replica
    contacts["residue_class"] = contacts[
        "residue_name"
    ].map(residue_class)

    contact_tables[replica] = contacts.copy()

    any_hbond_occupancy = (
        100.0 * float(frame_any.mean())
    )

    first10_any = (
        100.0 * float(frame_any[:1000].mean())
    )

    last10_any = (
        100.0 * float(frame_any[1000:].mean())
    )

    persistent_hbonds = int(
        (occupancy["occupancy_percent"] >= 10.0).sum()
    )

    strong_hbonds = int(
        (occupancy["occupancy_percent"] >= 25.0).sum()
    )

    all_replica_summary.append({
        "replica": replica,
        "candidate_hbonds":
            len(ligand_protein_candidates),
        "persistent_hbonds_ge10pct":
            persistent_hbonds,
        "strong_hbonds_ge25pct":
            strong_hbonds,
        "frames_with_any_hbond_percent":
            any_hbond_occupancy,
        "first10ns_any_hbond_percent":
            first10_any,
        "last10ns_any_hbond_percent":
            last10_any,
        "contact_residues":
            len(contacts),
        "contact_residues_ge50pct":
            int(
                (
                    contacts["occupancy_percent"] >= 50.0
                ).sum()
            ),
        "contact_residues_ge75pct":
            int(
                (
                    contacts["occupancy_percent"] >= 75.0
                ).sum()
            ),
        "contact_residues_ge90pct":
            int(
                (
                    contacts["occupancy_percent"] >= 90.0
                ).sum()
            ),
    })

    print(
        "Frames with any AMG315-CB1 H bond:",
        f"{any_hbond_occupancy:.2f}%",
    )
    print(
        "First 10 ns / last 10 ns:",
        f"{first10_any:.2f}% / {last10_any:.2f}%",
    )
    print(
        "H bonds with occupancy >=10%:",
        persistent_hbonds,
    )
    print(
        "H bonds with occupancy >=25%:",
        strong_hbonds,
    )

    if len(occupancy):
        print()
        print("TOP HYDROGEN BONDS")

        for row in occupancy.head(10).itertuples():
            print(
                f"{row.interaction}: "
                f"{row.occupancy_percent:.2f}% "
                f"(first10={row.first10ns_occupancy_percent:.2f}%, "
                f"last10={row.last10ns_occupancy_percent:.2f}%)"
            )

hbond_occupancy = pd.DataFrame(all_hbond_occupancy)

if len(hbond_occupancy):
    hbond_occupancy = hbond_occupancy.sort_values(
        [
            "replica",
            "occupancy_percent",
            "receptor_residue_number",
        ],
        ascending=[True, False, True],
    )

hbond_occupancy.to_csv(
    OUT / "AMG315_CB1_20ns_all_hbond_occupancy.tsv",
    sep="\t",
    index=False,
)

pd.DataFrame(all_hbond_blocks).to_csv(
    OUT / "AMG315_CB1_20ns_hbond_1ns_blocks.tsv",
    sep="\t",
    index=False,
)

summary = pd.DataFrame(all_replica_summary)

summary.to_csv(
    OUT / "AMG315_CB1_20ns_interaction_summary.tsv",
    sep="\t",
    index=False,
)

# Construct the cross-replica contact consensus table.
all_keys = sorted(
    set().union(
        *[
            set(
                zip(
                    table["residue_name"],
                    table["residue_number"],
                )
            )
            for table in contact_tables.values()
        ]
    ),
    key=lambda key: (int(key[1]), str(key[0])),
)

consensus_rows = []

for residue_name, residue_number in all_keys:
    row = {
        "residue_name": residue_name,
        "residue_number": residue_number,
        "residue_class":
            residue_class(residue_name),
    }

    occupancies = []

    for replica in ("R1", "R2", "R3"):
        table = contact_tables[replica]

        match = table[
            (table["residue_name"] == residue_name) &
            (table["residue_number"] == residue_number)
        ]

        occupancy = (
            0.0
            if len(match) == 0
            else float(match.iloc[0]["occupancy_percent"])
        )

        row[f"{replica}_occupancy_percent"] = occupancy
        occupancies.append(occupancy)

    row["mean_occupancy_percent"] = float(
        np.mean(occupancies)
    )
    row["minimum_occupancy_percent"] = float(
        np.min(occupancies)
    )
    row["maximum_occupancy_percent"] = float(
        np.max(occupancies)
    )
    row["occupancy_range_percent"] = float(
        np.max(occupancies) - np.min(occupancies)
    )
    row["replicas_observed"] = int(
        sum(value > 0.0 for value in occupancies)
    )
    row["replicas_ge50pct"] = int(
        sum(value >= 50.0 for value in occupancies)
    )
    row["replicas_ge75pct"] = int(
        sum(value >= 75.0 for value in occupancies)
    )
    row["replicas_ge90pct"] = int(
        sum(value >= 90.0 for value in occupancies)
    )

    if row["replicas_ge75pct"] == 3:
        category = "CONSENSUS_HIGH"
    elif row["replicas_ge50pct"] == 3:
        category = "CONSENSUS_MODERATE"
    elif row["replicas_observed"] == 3:
        category = "CONSENSUS_CONTACT"
    elif row["replicas_observed"] == 1:
        category = "REPLICA_SPECIFIC"
    else:
        category = "PARTIAL_CONSENSUS"

    row["consensus_category"] = category
    consensus_rows.append(row)

consensus = pd.DataFrame(consensus_rows)

consensus = consensus.sort_values(
    [
        "replicas_ge75pct",
        "replicas_ge50pct",
        "mean_occupancy_percent",
        "residue_number",
    ],
    ascending=[False, False, False, True],
).reset_index(drop=True)

consensus.to_csv(
    OUT / "AMG315_CB1_20ns_contact_consensus.tsv",
    sep="\t",
    index=False,
)

print()
print("=" * 78)
print("THREE-REPLICA INTERACTION SUMMARY")
print("=" * 78)
print(summary.to_string(index=False))

print()
print("CONSENSUS CONTACT CATEGORIES")
print(
    consensus["consensus_category"]
    .value_counts()
    .to_string()
)

print()
print("TOP CROSS-REPLICA CONTACTS")

for row in consensus.head(20).itertuples():
    print(
        f"{row.residue_name} {row.residue_number}: "
        f"R1={row.R1_occupancy_percent:.1f}% "
        f"R2={row.R2_occupancy_percent:.1f}% "
        f"R3={row.R3_occupancy_percent:.1f}% "
        f"mean={row.mean_occupancy_percent:.1f}% "
        f"[{row.consensus_category}]"
    )

print()
print(
    "Saved:",
    OUT / "AMG315_CB1_20ns_interaction_summary.tsv",
)
print(
    "Saved:",
    OUT / "AMG315_CB1_20ns_contact_consensus.tsv",
)
print(
    "AMG315 THREE-REPLICA 20-NS INTERACTION ANALYSIS: COMPLETE"
)
