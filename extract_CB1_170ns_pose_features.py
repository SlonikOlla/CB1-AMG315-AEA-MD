from pathlib import Path
import sys
import numpy as np
import pandas as pd
import mdtraj as md

ligand = sys.argv[1]
replica = sys.argv[2]

assert ligand in ("AEA", "AMG315")
assert replica in ("R1", "R2", "R3")

source = Path(
    f"scripts/analyze_{ligand}_CB1_80ns_expanded_pose_states.py"
)

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_pose_features"
)

OUT.mkdir(parents=True, exist_ok=True)

prefix = OUT / f"{ligand}_{replica}_170ns"

outputs = [
    Path(f"{prefix}_features.npz"),
    Path(f"{prefix}_descriptive.tsv"),
    Path(f"{prefix}_validation.tsv")
]

assert not any(p.exists() for p in outputs)

text = source.read_text()

# Reuse original topology, reference and feature definitions.
setup = text.split(
    "for replica, config in CONFIG.items():"
)[0]

setup = setup.replace(
    "OUT.mkdir(parents=True, exist_ok=False)",
    "pass"
)

ns = {"__name__": "__main__"}
exec(compile(setup, str(source), "exec"), ns)

config = ns["CONFIG"][replica]

segments = list(config["segments"])

for stage in (
    "80to90ns",
    "90to110ns",
    "110to140ns",
    "140to170ns"
):
    segments.append(
        Path(f"systems/{ligand}_CB1/replicas/{replica}/"
             f"{ligand}_CB1_prod_{stage}_{replica}.dcd")
    )

expected = (
    [1000] * 8 if ligand == "AEA"
    else [500, 500] + [1000] * 7
)

expected += [1000, 2000, 3000, 3000]

assert len(segments) == len(expected)
assert sum(expected) == 17000

# Reuse original per-frame feature calculations.
start = text.index(
    "    for frame in range(trajectory.n_frames):"
)

end = text.index(
    "    print(f'{replica} feature extraction: PASS')",
    start
)

import textwrap

frame_code = textwrap.dedent(text[start:end])

# Preserve cumulative frame numbering across chunks.
frame_code = frame_code.replace(
    "frame + 1",
    "frame + frame_offset + 1"
)

# Save internally aligned ligand coordinates separately.
frame_code = frame_code.replace(
    "feature_rows.append(features)",
    """feature_rows.append(features)
    internal_rotation, internal_mobile, internal_target = kabsch(
        aligned_ligand, reference_ligand_coordinates
    )
    internal_coordinates = (
        (aligned_ligand - internal_mobile)
        @ internal_rotation + internal_target
    )
    internal_rows.append(internal_coordinates.copy())"""
)

compiled = compile(frame_code, str(source), "exec")

ns["replica"] = replica
ns["internal_rows"] = []

reference = md.load(str(config["reference"]))

def identities(topology):
    return [
        (a.residue.name, a.residue.resSeq, a.name)
        for a in topology.atoms
    ]

assert identities(reference.topology) == identities(
    ns["r1_topology"]
)

frame_offset = 0

for segment, expected_frames in zip(segments, expected):

    segment_frames = 0

    print("READING:", segment, flush=True)

    for trajectory in md.iterload(
        str(segment),
        top=str(config["reference"]),
        chunk=100
    ):

        assert trajectory.n_atoms == (
            42322 if ligand == "AEA" else 42295
        )

        assert np.allclose(
            trajectory.unitcell_angles,
            90.0,
            atol=0.001
        )

        ns["trajectory"] = trajectory
        ns["frame_offset"] = frame_offset

        exec(compiled, ns)

        frame_offset += trajectory.n_frames
        segment_frames += trajectory.n_frames

    assert segment_frames == expected_frames

    print(
        "PASS:", segment_frames,
        "Cumulative:", frame_offset,
        flush=True
    )

features = np.asarray(ns["feature_rows"])
internal = np.asarray(ns["internal_rows"])
descriptive = pd.DataFrame(ns["descriptive_rows"])

n_heavy = 25 if ligand == "AEA" else 27
n_features = 126 if ligand == "AEA" else 132

assert features.shape == (17000, n_features)
assert internal.shape == (17000, n_heavy, 3)
assert len(descriptive) == 17000

assert np.isfinite(features).all()
assert np.isfinite(internal).all()

assert np.array_equal(
    descriptive.replica_frame,
    np.arange(1, 17001)
)

assert np.array_equal(
    descriptive.time_ps,
    np.arange(1, 17001) * 10
)

# Validate original 80-ns descriptive measurements.
old = pd.read_csv(
    f"results/{ligand}_CB1_pose_states_80ns_expanded/"
    f"{ligand}_CB1_80ns_expanded_pose_state_frames.tsv",
    sep="\t"
)

old = old[old.replica == replica].sort_values(
    "replica_frame"
)

assert len(old) == 8000

assert np.array_equal(
    old.replica_frame.to_numpy(),
    descriptive.replica_frame.iloc[:8000].to_numpy()
)

validation = []

for col in (
    "HIS178_contact_A",
    "THR197_contact_A",
    "TRP279_contact_A",
    "MET363_contact_A",
    "SER383_contact_A",
    "PHE200_chi1_deg",
    "TRP356_chi2_deg"
):

    delta = (
        descriptive[col].iloc[:8000].to_numpy()
        - old[col].to_numpy()
    )

    if col.endswith("_deg"):
        delta = (delta + 180) % 360 - 180
        tolerance = 0.01
    else:
        tolerance = 0.001

    maximum = np.max(np.abs(delta))

    validation.append({
        "ligand": ligand,
        "replica": replica,
        "metric": col,
        "frames": 8000,
        "maximum_absolute_difference": maximum,
        "tolerance": tolerance,
        "passed": maximum <= tolerance
    })

    print("VALIDATION:", col, maximum)

validation = pd.DataFrame(validation)

assert validation.passed.all()

np.savez_compressed(
    outputs[0],
    features=features,
    internal_coordinates=internal,
    feature_names=np.asarray(ns["feature_names"]),
    ligand_atom_names=np.asarray([
        ns["r1_atoms"][i].name
        for i in ns["ligand_heavy"]
    ]),
    frame=np.arange(1, 17001),
    time_ps=np.arange(1, 17001) * 10
)

descriptive.insert(0, "ligand", ligand)

descriptive.to_csv(
    outputs[1], sep="\t", index=False
)

validation.to_csv(
    outputs[2], sep="\t", index=False
)

print("FEATURE MATRIX:", features.shape)
print("INTERNAL COORDINATES:", internal.shape)

print("STATUS: 170NS POSE FEATURE EXTRACTION PASS")
