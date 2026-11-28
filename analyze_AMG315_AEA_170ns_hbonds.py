import ast
import sys
from pathlib import Path
from collections import defaultdict

import mdtraj as md
import numpy as np
import pandas as pd

ligand, replica = sys.argv[1:3]

assert ligand in ("AEA", "AMG315")
assert replica in ("R1", "R2", "R3")

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_hbonds"
)

OUT.mkdir(parents=True, exist_ok=True)

prefix = OUT / f"{ligand}_{replica}_170ns"

outputs = {
    name: Path(f"{prefix}_{name}.tsv")
    for name in (
        "hbond_events",
        "hbond_definitions",
        "hbond_frame_summary",
        "hbond_validation"
    )
}

for path in outputs.values():
    assert not path.exists(), path

# Recover the original reference configuration.
source = Path(
    f"scripts/analyze_{ligand}_CB1_80ns_three_replicas.py"
)

tree = ast.parse(source.read_text())
ns = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "md": md,
    "defaultdict": defaultdict
}

for node in tree.body:
    if isinstance(node, ast.For):
        break

    if isinstance(node, ast.Expr):
        continue

    if isinstance(node, ast.Assign):
        names = [
            t.id for t in node.targets
            if isinstance(t, ast.Name)
        ]

        if "OUT" in names:
            continue

    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]),
            str(source),
            "exec"
        ),
        ns
    )

    if "CONFIG" in ns:
        break

config = ns["CONFIG"][replica]
reference_path = config["reference"]

ref = md.load(str(reference_path))
top = ref.topology
atoms = list(top.atoms)

protein_names = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN",
    "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "PRO", "SER", "THR", "TRP",
    "TYR", "VAL"
}

protein = [
    a for a in atoms
    if a.residue.name in protein_names
]

ligand_atoms = [
    a for a in atoms
    if a.residue.name == "UNK"
]

def element(atom):
    return atom.element.symbol if atom.element else ""

assert sum(
    element(a) != "H" for a in ligand_atoms
) == (25 if ligand == "AEA" else 27)

assert ref.n_atoms == (
    42322 if ligand == "AEA" else 42295
)

neighbors = defaultdict(list)

for a, b in top.bonds:
    neighbors[a.index].append(b.index)
    neighbors[b.index].append(a.index)

def hydrogens(atom):
    return [
        i for i in neighbors[atom.index]
        if element(atoms[i]) == "H"
    ]

# Both ligands contain an amide NH, a carbonyl O
# and a hydroxyl OH.
ligand_N = [
    a for a in ligand_atoms
    if element(a) == "N"
]

ligand_O = [
    a for a in ligand_atoms
    if element(a) == "O"
]

assert len(ligand_N) == 1
assert len(ligand_O) == 2

NH = ligand_N[0]

OH = next(
    a for a in ligand_O if hydrogens(a)
)

CO = next(
    a for a in ligand_O if not hydrogens(a)
)

assert len(hydrogens(NH)) == 1
assert len(hydrogens(OH)) == 1

roles = {
    NH.index: "amide_N",
    OH.index: "hydroxyl_O",
    CO.index: "carbonyl_O"
}

print("LIGAND:", ligand)
print("REPLICA:", replica)
print("REFERENCE:", reference_path)
print("Amide nitrogen:", NH.name)
print("Hydroxyl oxygen:", OH.name)
print("Carbonyl oxygen:", CO.name)

ligand_donors = [NH, OH]
ligand_acceptors = [OH, CO]

# Conventional direct N-H and O-H hydrogen bonds.
# Sulfur-mediated and water-mediated interactions
# are outside this analysis.
protein_donors = [
    a for a in protein
    if element(a) in ("N", "O")
    and hydrogens(a)
]

def protein_acceptor(atom):

    e = element(atom)
    name = atom.name
    residue = atom.residue.name

    if e == "O":
        return True

    # Only unprotonated histidine ring nitrogen.
    if (
        e == "N"
        and residue == "HIS"
        and name in ("ND1", "NE2")
        and not hydrogens(atom)
    ):
        return True

    return False

protein_acceptors = [
    a for a in protein
    if protein_acceptor(a)
]

# Every eligible donor-acceptor pair.
pairs = []
definitions = []

def add_pair(donor, acceptor, direction):

    receptor = (
        acceptor if direction == "ligand_to_CB1"
        else donor
    )

    ligatom = (
        donor if direction == "ligand_to_CB1"
        else acceptor
    )

    pair_id = len(pairs)

    pairs.append((
        donor.index,
        acceptor.index,
        hydrogens(donor)
    ))

    definitions.append({
        "pair_id": pair_id,
        "direction": direction,
        "receptor_residue_name":
            receptor.residue.name,
        "receptor_residue_number":
            receptor.residue.resSeq,
        "receptor_atom": receptor.name,
        "ligand_atom": ligatom.name,
        "ligand_role": roles[ligatom.index],
        "donor_atom": donor.name,
        "acceptor_atom": acceptor.name,
        "donor_index": donor.index,
        "acceptor_index": acceptor.index,
        "hydrogen_atoms": ",".join(
            atoms[h].name
            for h in hydrogens(donor)
        )
    })

for donor in ligand_donors:
    for acceptor in protein_acceptors:
        add_pair(
            donor, acceptor, "ligand_to_CB1"
        )

for donor in protein_donors:
    for acceptor in ligand_acceptors:
        add_pair(
            donor, acceptor, "CB1_to_ligand"
        )

definitions = pd.DataFrame(definitions)

distance_pairs = np.asarray([
    (d, a) for d, a, hs in pairs
], dtype=int)

print("Eligible donor-acceptor pairs:", len(pairs))

# Original AMG315 hydrogen-specific counts for
# independent validation of the geometry.
validation_targets = {}
validation_counts = defaultdict(int)

if ligand == "AMG315":

    original = pd.read_csv(
        "results/AMG315_CB1_interactions_20ns/"
        "AMG315_CB1_20ns_all_hbond_occupancy.tsv",
        sep="\t"
    )

    original = original[
        original.replica == replica
    ]

    for row in original.itertuples():

        direction = (
            "ligand_to_CB1"
            if row.direction == "AMG315_TO_CB1"
            else "CB1_to_ligand"
        )

        match = definitions[
            (definitions.direction == direction) &
            (definitions.receptor_residue_number ==
             row.receptor_residue_number) &
            (definitions.receptor_atom ==
             row.receptor_atom) &
            (definitions.ligand_atom ==
             row.ligand_atom)
        ]

        # Chemically invalid original candidates
        # are intentionally excluded.
        if len(match) == 0:
            continue

        assert len(match) == 1

        pid = int(match.iloc[0].pair_id)

        h = next(
            h for h in pairs[pid][2]
            if atoms[h].name == row.hydrogen_atom
        )

        validation_targets[(pid, h)] = (
            row.interaction,
            int(row.frames_present)
        )

# Reconstruct the complete production trajectory.
folder = Path(
    f"systems/{ligand}_CB1/replicas/{replica}"
)

def segment(stage):
    return folder / (
        f"{ligand}_CB1_prod_{stage}_{replica}.dcd"
    )

if ligand == "AMG315":
    stages = [
        ("5ns", 500),
        ("5to10ns", 500)
    ]
else:
    stages = [("10ns", 1000)]

stages += [
    (f"{start}to{start+10}ns", 1000)
    for start in range(10, 90, 10)
]

stages += [
    ("90to110ns", 2000),
    ("110to140ns", 3000),
    ("140to170ns", 3000)
]

assert sum(n for _, n in stages) == 17000

events = []
frame_summary = []

# Store pair occupancy for AEA signature validation.
pair_counts_80ns = np.zeros(
    len(pairs), dtype=np.int64
)

offset = 0

for stage, expected in stages:

    path = segment(stage)
    assert path.exists(), path

    count = 0

    for chunk in md.iterload(
        str(path),
        top=str(reference_path),
        chunk=100
    ):

        assert chunk.n_atoms == ref.n_atoms
        assert chunk.unitcell_lengths is not None
        assert np.isfinite(chunk.xyz).all()
        assert np.all(chunk.unitcell_lengths > 0)
        assert np.allclose(
            chunk.unitcell_angles, 90, atol=0.01
        )

        n = chunk.n_frames

        # Exact donor-acceptor distances for all
        # chemically eligible pairs.
        distances = md.compute_distances(
            chunk,
            distance_pairs,
            periodic=True
        )

        close = distances <= 0.35

        # Only calculate angles for pairs that
        # satisfy the distance criterion in at
        # least one frame of this chunk.
        active = np.flatnonzero(
            close.any(axis=0)
        )

        present = np.zeros(
            (n, len(active)), dtype=bool
        )

        global_frames = (
            offset + count + np.arange(1, n+1)
        )

        for j, pid in enumerate(active):

            donor, acceptor, hs = pairs[pid]

            triples = np.asarray([
                (donor, h, acceptor)
                for h in hs
            ], dtype=int)

            angles = np.degrees(
                md.compute_angles(
                    chunk,
                    triples,
                    periodic=True
                )
            )

            hydrogen_present = (
                close[:, pid, None] &
                (angles >= 135.0)
            )

            # Union of equivalent donor hydrogens.
            present[:, j] = (
                hydrogen_present.any(axis=1)
            )

            if ligand == "AEA":
                pair_counts_80ns[pid] += int(
                    present[
                        global_frames <= 8000, j
                    ].sum()
                )

            if ligand == "AMG315":
                for k, h in enumerate(hs):

                    key = (int(pid), h)

                    if key in validation_targets:
                        validation_counts[key] += int(
                            hydrogen_present[
                                global_frames <= 2000,
                                k
                            ].sum()
                        )

            for i in np.flatnonzero(present[:, j]):

                best_angle = float(
                    angles[i].max()
                )

                events.append({
                    "frame": int(global_frames[i]),
                    "pair_id": int(pid),
                    "DA_distance_A":
                        float(distances[i, pid]*10),
                    "best_DHA_angle_deg": best_angle
                })

        active_residues = definitions.iloc[
            active
        ].receptor_residue_number.to_numpy()

        for i in range(n):

            bonded_residues = set(
                active_residues[present[i]]
            )

            frame_summary.append({
                "frame": int(global_frames[i]),
                "time_ps":
                    float(global_frames[i]*10),
                "n_hbonds":
                    int(present[i].sum()),
                "n_bonded_residues":
                    len(bonded_residues),
                "HIS178": int(
                    178 in bonded_residues
                ),
                "LYS376": int(
                    376 in bonded_residues
                ),
                "SER383": int(
                    383 in bonded_residues
                )
            })

        count += n

    assert count == expected, (
        stage, count, expected
    )

    offset += count

    print(
        stage, count, "frames PASS",
        flush=True
    )

assert offset == 17000

# Validate original AEA signature interactions.
validation = []

if ligand == "AEA":

    original = pd.read_csv(
        "results/AEA_CB1_80ns_QC/"
        "AEA_80ns_signature_hbond_replica_summary.tsv",
        sep="\t"
    )

    original = original[
        original.replica == replica
    ]

    signatures = [
        ("AEA_NH_to_HIS178_NE2",
         "ligand_to_CB1", 178, "NE2", "amide_N"),

        ("AEA_OH_to_HIS178_NE2",
         "ligand_to_CB1", 178, "NE2", "hydroxyl_O"),

        ("HIS178_ND1H_to_AEA_O1",
         "CB1_to_ligand", 178, "ND1", "carbonyl_O"),

        ("HIS178_ND1H_to_AEA_O2",
         "CB1_to_ligand", 178, "ND1", "hydroxyl_O"),

        ("LYS376_NZH_to_AEA_O1",
         "CB1_to_ligand", 376, "NZ", "carbonyl_O"),

        ("LYS376_NZH_to_AEA_O2",
         "CB1_to_ligand", 376, "NZ", "hydroxyl_O")
    ]

    for name, direction, res, atom, role in signatures:

        match = definitions[
            (definitions.direction == direction) &
            (definitions.receptor_residue_number == res) &
            (definitions.receptor_atom == atom) &
            (definitions.ligand_role == role)
        ]

        assert len(match) == 1

        pid = int(match.iloc[0].pair_id)

        old = original[
            original.interaction == name
        ]

        assert len(old) == 1

        expected = round(
            float(old.iloc[0].occupancy_percent)
            * 8000 / 100
        )

        observed = int(pair_counts_80ns[pid])

        validation.append({
            "interaction": name,
            "original_frames": expected,
            "recalculated_frames": observed,
            "difference_frames": observed-expected
        })

else:

    for key, (name, expected) in (
        validation_targets.items()
    ):

        observed = validation_counts[key]

        validation.append({
            "interaction": name,
            "original_frames": expected,
            "recalculated_frames": observed,
            "difference_frames": observed-expected
        })

validation = pd.DataFrame(validation)

assert len(validation) > 0

frames = pd.DataFrame(frame_summary)

assert len(frames) == 17000
assert np.array_equal(
    frames.frame, np.arange(1, 17001)
)

event_table = pd.DataFrame(
    events,
    columns=[
        "frame",
        "pair_id",
        "DA_distance_A",
        "best_DHA_angle_deg"
    ]
)

assert not event_table.duplicated(
    ["frame", "pair_id"]
).any()

assert len(event_table) == frames.n_hbonds.sum()

tables = {
    "hbond_events": event_table,
    "hbond_definitions": definitions,
    "hbond_frame_summary": frames,
    "hbond_validation": validation
}

for name, table in tables.items():

    table.insert(0, "replica", replica)
    table.insert(0, "ligand", ligand)

    table.to_csv(
        outputs[name],
        sep="\t",
        index=False
    )

    print("SAVED:", outputs[name], len(table))

print("\n===== ORIGINAL RESULT VALIDATION =====")

print(validation.to_string(index=False))

print(
    "Maximum absolute count difference:",
    validation.difference_frames.abs().max()
)

print("\n===== FULL 170 NS SUMMARY =====")

print(
    "Any direct hydrogen bond (%):",
    100*(frames.n_hbonds > 0).mean()
)

print(
    "Mean hydrogen bonds per frame:",
    frames.n_hbonds.mean()
)

for residue in ("HIS178", "LYS376", "SER383"):
    print(
        residue,
        "occupancy (%):",
        100*frames[residue].mean()
    )

print("STATUS: HBOND EXTRACTION COMPLETE")
