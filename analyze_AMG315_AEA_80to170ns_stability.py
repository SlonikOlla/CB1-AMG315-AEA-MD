import ast
import sys
from pathlib import Path
from collections import defaultdict

import mdtraj as md
import numpy as np
import pandas as pd

ligand = sys.argv[1]
replica = sys.argv[2]

assert ligand in ("AEA", "AMG315")
assert replica in ("R1", "R2", "R3")

SOURCE = Path(
    f"scripts/analyze_{ligand}_CB1_80ns_three_replicas.py"
)

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_stability"
)

OUT.mkdir(parents=True, exist_ok=True)

output = OUT / f"{ligand}_{replica}_80to170ns_stability.tsv"
contact_output = OUT / f"{ligand}_{replica}_80to170ns_all_contacts.tsv"

assert not output.exists(), output
assert not contact_output.exists(), contact_output

# Recover original mathematical implementation directly.
tree = ast.parse(SOURCE.read_text())

namespace = {
    "md": md,
    "np": np,
    "pd": pd,
    "Path": Path,
    "defaultdict": defaultdict
}

def execute(nodes):
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(SOURCE), "exec"), namespace)

def assignment_name(node):
    if isinstance(node, ast.Assign):
        if len(node.targets) == 1:
            if isinstance(node.targets[0], ast.Name):
                return node.targets[0].id
    return None

# Original configuration, functions and TM-core selection.
for node in tree.body:
    if isinstance(node, ast.For):
        break

    if assignment_name(node) == "OUT":
        continue

    if isinstance(node, ast.Expr):
        continue

    execute([node])

config = namespace["CONFIG"][replica]
reference_path = config["reference"]
reference = md.load(str(reference_path))

namespace.update({
    "replica": replica,
    "config": config,
    "reference": reference
})

# Locate the original per-replica calculation.
replica_loop = next(
    node for node in tree.body
    if isinstance(node, ast.For)
)

body = replica_loop.body

setup_start = next(
    i for i, node in enumerate(body)
    if assignment_name(node) == "top"
)

frame_loop_index = next(
    i for i, node in enumerate(body)
    if isinstance(node, ast.For)
    and isinstance(node.target, ast.Name)
    and node.target.id == "frame"
)

# Reuse original atom selections, reference coordinates,
# pocket definition and record initialization.
execute(body[setup_start:frame_loop_index])

frame_loop = body[frame_loop_index]

protein_ca = namespace["protein_ca"]
stable_core_ca = namespace["stable_core_ca"]
fixed_tm_core = namespace["fixed_tm_core"]
protein_heavy = namespace["protein_heavy"]
ligand_heavy = namespace["ligand_heavy"]

assert len(protein_ca) == 304
assert len(stable_core_ca) == 265
assert len(fixed_tm_core) == 147
assert len(protein_heavy) == 2426
assert len(ligand_heavy) == (25 if ligand == "AEA" else 27)
assert reference.n_atoms == (42322 if ligand == "AEA" else 42295)

# Verify matching TM-core residue definitions.
amg_tree = ast.parse(
    Path(
        "scripts/analyze_AMG315_CB1_80ns_three_replicas.py"
    ).read_text()
)

expected_tm = next(
    ast.literal_eval(node.value)
    for node in amg_tree.body
    if assignment_name(node) == "FIXED_TM_CORE_RESSEQ"
)

actual_tm = {
    reference.topology.atom(int(i)).residue.resSeq
    for i in fixed_tm_core
}

assert actual_tm == expected_tm

# Verify receptor atom ordering relative to R1.
r1_top = namespace["r1_top"]

def atom_identity(top, index):
    atom = top.atom(int(index))
    return (
        atom.name,
        atom.residue.name,
        atom.residue.resSeq
    )

for index in protein_heavy:
    assert atom_identity(reference.topology, index) == \
           atom_identity(r1_top, index)

# Identify consecutive receptor CA pairs for integrity checks.
ca_resseq = np.array([
    reference.topology.atom(int(i)).residue.resSeq
    for i in protein_ca
])

adjacent = np.diff(ca_resseq) == 1

left = protein_ca[:-1][adjacent]
right = protein_ca[1:][adjacent]

def check_chunk(chunk):
    assert chunk.n_atoms == reference.n_atoms
    assert chunk.unitcell_lengths is not None
    assert chunk.unitcell_angles is not None
    assert np.isfinite(chunk.xyz).all()
    assert np.isfinite(chunk.unitcell_lengths).all()
    assert np.all(chunk.unitcell_lengths > 0)
    assert np.allclose(chunk.unitcell_angles, 90, atol=0.01)

    # Detect receptor backbone splitting across periodic images.
    ca_distances = np.linalg.norm(
        chunk.xyz[:, left, :] - chunk.xyz[:, right, :],
        axis=-1
    )

    maximum = float(ca_distances.max())

    assert maximum < 0.6, (
        "Possible receptor discontinuity:", maximum
    )

    return maximum

rename = {
    f"{ligand}_pose_RMSD_A": "ligand_pose_RMSD_A",
    f"{ligand}_centroid_displacement_A":
        "ligand_centroid_displacement_A",
    f"{ligand}_internal_RMSD_A": "ligand_internal_RMSD_A",
    f"minimum_{ligand}_CB1_contact_A":
        "minimum_ligand_CB1_contact_A"
}

print("LIGAND:", ligand)
print("REPLICA:", replica)
print("REFERENCE:", reference_path)
print("REFERENCE POCKET ATOMS:", len(namespace["pocket_heavy"]))

# Numerical calibration using the first 100 original frames.
if ligand == "AEA":
    calibration_path = config["dcd"]
else:
    calibration_path = config["dcd_segments"][0]

chunk = next(md.iterload(
    str(calibration_path),
    top=str(reference_path),
    chunk=100
))

check_chunk(chunk)

namespace["trajectory"] = chunk
execute([frame_loop])

calibration = pd.DataFrame(
    namespace["records"]
).rename(columns=rename)

old = pd.read_csv(
    "results/AMG315_AEA_CB1_80ns_comparison/"
    "AMG315_AEA_80ns_harmonized_frame_metrics.tsv",
    sep="\t"
)

old = old[
    (old.ligand == ligand) &
    (old.replica == replica) &
    (old.frame <= 100)
].sort_values("frame")

assert len(calibration) == len(old) == 100
assert np.array_equal(calibration.frame, old.frame)

metrics = [
    c for c in calibration.columns
    if c not in ("replica", "frame", "time_ps")
]

print("\n===== ORIGINAL PIPELINE CALIBRATION =====")

for metric in metrics:
    difference = np.max(np.abs(
        calibration[metric].to_numpy(float) -
        old[metric].to_numpy(float)
    ))

    print(metric, f"{difference:.8f}")
    assert difference <= 0.001, metric

print("CALIBRATION PASS")

# Clear calibration data before production analysis.
namespace["records"] = []
namespace["contact_counts"] = defaultdict(int)

STAGES = [
    ("80to90ns", 1000),
    ("90to110ns", 2000),
    ("110to140ns", 3000),
    ("140to170ns", 3000)
]

offset = 8000
maximum_ca_distance = 0.0

for stage, expected in STAGES:

    path = (
        Path(f"systems/{ligand}_CB1/replicas/{replica}") /
        f"{ligand}_CB1_prod_{stage}_{replica}.dcd"
    )

    assert path.exists(), path
    count = 0

    for chunk in md.iterload(
        str(path),
        top=str(reference_path),
        chunk=100
    ):

        maximum_ca_distance = max(
            maximum_ca_distance,
            check_chunk(chunk)
        )

        namespace["trajectory"] = chunk

        previous = len(namespace["records"])

        # Execute the unchanged original frame calculation.
        execute([frame_loop])

        new_records = namespace["records"][previous:]

        assert len(new_records) == chunk.n_frames

        # Restore absolute simulation frame and time.
        for record in new_records:
            record["frame"] += offset + count
            record["time_ps"] = record["frame"] * 10.0

        count += chunk.n_frames

    assert count == expected, (stage, count, expected)

    offset += count

    print(stage, count, "frames PASS", flush=True)

assert offset == 17000

result = pd.DataFrame(
    namespace["records"]
).rename(columns=rename)

result.insert(0, "ligand", ligand)

assert len(result) == 9000
assert np.array_equal(
    result.frame.to_numpy(),
    np.arange(8001, 17001)
)

assert np.isfinite(result[metrics]).all().all()

result.to_csv(output, sep="\t", index=False)

contacts = pd.DataFrame([
    {
        "ligand": ligand,
        "replica": replica,
        "residue_name": name,
        "residue_number": number,
        "frames_contacted": count,
        "occupancy_percent": 100.0 * count / len(result)
    }
    for (name, number), count
    in namespace["contact_counts"].items()
])

contacts = contacts.sort_values(
    ["occupancy_percent", "residue_number"],
    ascending=[False, True]
)

contacts.to_csv(contact_output, sep="\t", index=False)

print("\n===== EXTENDED STABILITY SUMMARY =====")
print(result[metrics].mean().to_string())

print(
    "Maximum consecutive CA distance (A):",
    maximum_ca_distance * 10
)

print(
    "Receptor contact retention <=4 A (%):",
    100 * (result.minimum_ligand_CB1_contact_A <= 4).mean()
)

print(
    "Frames with minimum contact >5 A:",
    (result.minimum_ligand_CB1_contact_A > 5).sum()
)

print("SAVED:", output)
print("SAVED:", contact_output)
print("STATUS: EXTENDED STABILITY ANALYSIS COMPLETE")
