from pathlib import Path
import sys
import ast

import numpy as np
import pandas as pd
import mdtraj as md

ligand, replica = sys.argv[1:3]

assert ligand in ("AEA", "AMG315")
assert replica in ("R1", "R2", "R3")

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_aromatic_packing"
OUT.mkdir(parents=True, exist_ok=True)

output = OUT / f"{ligand}_{replica}_170ns_aromatic.tsv"

assert not output.exists()

# Recover trajectory and topology paths from
# the original validated 80-ns analysis.

source = Path(
    f"scripts/analyze_{ligand}_CB1_80ns_expanded_pose_states.py"
).read_text()

tree = ast.parse(source)

namespace = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "md": md
}

# Execute original setup, but not trajectory analysis.
marker = "for replica, config in CONFIG.items():"

assert marker in source

setup = source.split(marker)[0]

# Prevent modification of original output directories.
setup_tree = ast.parse(setup)

class RemoveMkdir(ast.NodeTransformer):

    def visit_Expr(self, node):

        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "mkdir"
        ):
            return ast.Pass()

        return node

setup_tree = RemoveMkdir().visit(setup_tree)

ast.fix_missing_locations(setup_tree)

exec(
    compile(setup_tree, "<original_setup>", "exec"),
    namespace
)

config = namespace["CONFIG"][replica]

# Discover paths from the original configuration.

def collect_paths(obj):

    paths = []

    if isinstance(obj, (str, Path)):
        paths.append(Path(obj))

    elif isinstance(obj, dict):
        for value in obj.values():
            paths.extend(collect_paths(value))

    elif isinstance(obj, (list, tuple)):
        for value in obj:
            paths.extend(collect_paths(value))

    return paths

paths = collect_paths(config)

pdbs = [
    p for p in paths
    if p.suffix.lower() == ".pdb" and p.is_file()
]

dcds = [
    p for p in paths
    if p.suffix.lower() == ".dcd" and p.is_file()
]

assert pdbs, config
assert dcds, config

top_path = pdbs[0]

assert len(set(dcds)) == len(dcds)

# Find the four validated continuation segments
# within this ligand/replica production directory.

replica_root = (
    Path("systems") /
    f"{ligand}_CB1" /
    "replicas" /
    replica
)

search_root = replica_root

if not search_root.exists():
    search_root = Path("systems") / f"{ligand}_CB1"

all_dcds = list(search_root.rglob("*.dcd"))

for start, end in (
    (80, 90),
    (90, 110),
    (110, 140),
    (140, 170)
):

    candidates = [
        p for p in all_dcds
        if (
            f"{start}to{end}" in str(p)
            or f"{start}_to_{end}" in str(p)
        )
        and (
            replica in str(p)
        )
    ]

    assert len(candidates) == 1, (
        ligand, replica, start, end, candidates
    )

    dcds.append(candidates[0])

print("TOPOLOGY:", top_path)

for p in dcds:
    print("TRAJECTORY:", p)

top = md.load(str(top_path)).topology

expected_atoms = (
    42322 if ligand == "AEA" else 42295
)

assert top.n_atoms == expected_atoms

def atom_indices(resname, resseq, names):

    residues = [
        r for r in top.residues
        if r.name == resname
        and r.resSeq == resseq
    ]

    assert len(residues) == 1

    lookup = {
        a.name: a.index
        for a in residues[0].atoms
    }

    assert all(n in lookup for n in names)

    return np.array(
        [lookup[n] for n in names],
        dtype=int
    )

phe = atom_indices(
    "PHE", 200,
    ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"]
)

trp = atom_indices(
    "TRP", 356,
    ["CG", "CD1", "CD2", "NE1", "CE2",
     "CE3", "CZ2", "CZ3", "CH2"]
)

trp5 = atom_indices(
    "TRP", 356,
    ["CG", "CD1", "NE1", "CE2", "CD2"]
)

trp6 = atom_indices(
    "TRP", 356,
    ["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"]
)

phe_chi1 = atom_indices(
    "PHE", 200,
    ["N", "CA", "CB", "CG"]
)

trp_chi2 = atom_indices(
    "TRP", 356,
    ["CA", "CB", "CG", "CD1"]
)

def mic(delta, box):

    return delta - box*np.round(delta/box)

def unwrap_ring(x, box):

    anchor = x[:, :1, :]

    return anchor + mic(
        x-anchor,
        box[:, None, :]
    )

def geometry(x, y, box):

    x = unwrap_ring(x, box)
    y = unwrap_ring(y, box)

    cx = x.mean(axis=1)
    cy = y.mean(axis=1)

    delta = mic(cy-cx, box)

    centroid = np.linalg.norm(
        delta, axis=1
    )

    # Put both rings in the same periodic image.
    y = y + (
        cx + delta - cy
    )[:, None, :]

    pair_vectors = mic(
        x[:, :, None, :] -
        y[:, None, :, :],
        box[:, None, None, :]
    )

    minimum = np.linalg.norm(
        pair_vectors, axis=-1
    ).min(axis=(1, 2))

    # Least-squares ring planes.
    _, _, vx = np.linalg.svd(
        x-x.mean(axis=1, keepdims=True),
        full_matrices=False
    )

    _, _, vy = np.linalg.svd(
        y-y.mean(axis=1, keepdims=True),
        full_matrices=False
    )

    nx = vx[:, -1, :]
    ny = vy[:, -1, :]

    cosine = np.abs(
        np.sum(nx*ny, axis=1)
    )

    angle = np.degrees(
        np.arccos(
            np.clip(cosine, 0, 1)
        )
    )

    return centroid*10, minimum*10, angle

rows = []
offset = 0

for path in dcds:

    segment_frames = 0

    for t in md.iterload(
        str(path),
        top=str(top_path),
        chunk=100
    ):

        assert t.n_atoms == expected_atoms

        assert np.isfinite(t.xyz).all()

        box = t.unitcell_lengths

        assert box is not None
        assert np.isfinite(box).all()
        assert (box > 0).all()

        assert np.allclose(
            t.unitcell_angles, 90,
            atol=0.001
        )

        c, m, a = geometry(
            t.xyz[:, phe, :],
            t.xyz[:, trp, :],
            box
        )

        c5, m5, a5 = geometry(
            t.xyz[:, phe, :],
            t.xyz[:, trp5, :],
            box
        )

        c6, m6, a6 = geometry(
            t.xyz[:, phe, :],
            t.xyz[:, trp6, :],
            box
        )

        # Independent minimum-distance validation.
        pairs = np.array([
            [i, j] for i in phe for j in trp
        ])

        check = md.compute_distances(
            t, pairs, periodic=True
        ).min(axis=1)*10

        assert np.allclose(
            m, check, atol=0.001
        )

        angles = np.degrees(
            md.compute_dihedrals(
                t,
                np.vstack([phe_chi1, trp_chi2]),
                periodic=True
            )
        )

        n = t.n_frames

        frame = np.arange(
            offset+1, offset+n+1
        )

        rows.append(pd.DataFrame({
            "ligand": ligand,
            "replica": replica,
            "frame": frame,
            "time_ps": frame*10,
            "centroid_A": c,
            "minimum_distance_A": m,
            "plane_angle_deg": a,
            "contact_le_4A": (m <= 4).astype(int),
            "trp5_centroid_A": c5,
            "trp5_minimum_A": m5,
            "trp5_plane_angle_deg": a5,
            "trp6_centroid_A": c6,
            "trp6_minimum_A": m6,
            "trp6_plane_angle_deg": a6,
            "PHE200_chi1_deg": angles[:, 0],
            "TRP356_chi2_deg": angles[:, 1]
        }))

        offset += n
        segment_frames += n

    print(
        "SEGMENT PASS:",
        path,
        "frames:", segment_frames,
        "cumulative:", offset,
        flush=True
    )

df = pd.concat(rows, ignore_index=True)

assert len(df) == 17000

assert np.array_equal(
    df.frame, np.arange(1, 17001)
)

assert np.isfinite(
    df.select_dtypes(include="number")
).all().all()

assert df.plane_angle_deg.between(0, 90).all()

assert np.allclose(
    df.minimum_distance_A,
    np.minimum(
        df.trp5_minimum_A,
        df.trp6_minimum_A
    ),
    atol=0.001
)

# Validate TRP356 torsion against the completed
# independent microswitch analysis.

ref = pd.read_csv(
    ROOT / "extended_170ns_microswitches" /
    "AMG315_AEA_170ns_microswitch_frame_metrics.tsv",
    sep="\t"
)

ref = ref[
    (ref.ligand == ligand) &
    (ref.replica == replica)
].sort_values("frame")

assert len(ref) == 17000

assert np.array_equal(
    ref.frame, df.frame
)

difference = np.abs(
    (
        df.TRP356_chi2_deg.to_numpy() -
        ref.TRP356_chi2_deg.to_numpy() +
        180
    ) % 360 - 180
)

print(
    "TRP356 VALIDATION MAX ERROR DEG:",
    difference.max()
)

assert difference.max() <= 0.01

df.to_csv(output, sep="\t", index=False)

for start, end in (
    (0, 80),
    (80, 140),
    (140, 170),
    (0, 170)
):

    g = df[
        (df.time_ps > start*1000) &
        (df.time_ps <= end*1000)
    ]

    print(
        f"PERIOD {start}-{end} ns",
        "frames:", len(g),
        "centroid A:", g.centroid_A.mean(),
        "minimum A:", g.minimum_distance_A.mean(),
        "contact %:", 100*g.contact_le_4A.mean(),
        "plane angle:", g.plane_angle_deg.mean()
    )

print("STATUS: AROMATIC PACKING PASS")
