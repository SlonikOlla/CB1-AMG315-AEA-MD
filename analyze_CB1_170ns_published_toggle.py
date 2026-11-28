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

OUT = ROOT / "extended_170ns_experimental_comparison"
OUT.mkdir(parents=True, exist_ok=True)

output = OUT / f"{ligand}_{replica}_170ns_published_toggle.tsv"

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


# Published definition:
# Krishna Kumar et al., Nature Communications (2023)
# DOI: 10.1038/s41467-023-37864-4

w = atom_indices("TRP", 356, ["CB"])
c = atom_indices("CYS", 386, ["CA"])

indices = np.array([w[0], c[0]], dtype=int)

assert indices[0] != indices[1]

indices = np.sort(indices)

distances = []

for path in dcds:

    for chunk in md.iterload(
        str(path),
        top=str(top_path),
        chunk=100,
        atom_indices=indices
    ):

        assert chunk.n_atoms == 2

        assert chunk.unitcell_vectors is not None

        d = md.compute_distances(
            chunk,
            np.array([[0, 1]]),
            periodic=True
        )[:, 0] * 10

        assert np.isfinite(d).all()

        distances.extend(d)

distances = np.asarray(distances)

assert len(distances) == 17000

result = pd.DataFrame({
    "ligand": ligand,
    "replica": replica,
    "frame": np.arange(1, 17001),
    "time_ps": np.arange(1, 17001)*10,
    "W356_CB_C386_CA_distance_A": distances,
    "published_active_like": (
        distances > 6.7
    ).astype(int)
})

result.to_csv(output, sep=chr(9), index=False)

for start, end in [
    (0, 80),
    (80, 140),
    (140, 170),
    (0, 170)
]:

    x = result[
        (result.time_ps > start*1000) &
        (result.time_ps <= end*1000)
    ]

    print(
        ligand, replica,
        f"{start}-{end} ns",
        "Mean distance:",
        round(
            x.W356_CB_C386_CA_distance_A.mean(), 4
        ),
        "Active-like occupancy (%):",
        round(
            100*x.published_active_like.mean(), 4
        )
    )

print("STATUS: PUBLISHED TOGGLE METRIC PASS")
