from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment

ligand = sys.argv[1]
mode = sys.argv[2]

assert ligand in ("AEA", "AMG315")
assert mode in ("pose", "internal")

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

SRC = ROOT / "extended_170ns_pose_features"

OUT = ROOT / "extended_170ns_ligand_only_clustering"
OUT.mkdir(parents=True, exist_ok=True)

prefix = OUT / f"{ligand}_170ns_{mode}"

suffixes = [
    "state_frames.tsv",
    "cluster_diagnostics.tsv",
    "representatives.tsv",
    "historical_comparison.tsv",
    "model.npz"
]

assert not any(
    Path(f"{prefix}_{s}").exists()
    for s in suffixes
)

n_atoms = 25 if ligand == "AEA" else 27

matrices = []
metadata = []
atom_names = None

for replica in ("R1", "R2", "R3"):

    with np.load(
        SRC / f"{ligand}_{replica}_170ns_features.npz"
    ) as z:

        assert np.array_equal(
            z["frame"], np.arange(1, 17001)
        )

        assert np.array_equal(
            z["time_ps"], z["frame"]*10
        )

        names = z["ligand_atom_names"]

        if atom_names is None:
            atom_names = names
        else:
            assert np.array_equal(atom_names, names)

        if mode == "pose":

            x = z["features"][:, :3*n_atoms]

        else:

            x = z["internal_coordinates"].reshape(
                17000, 3*n_atoms
            )

    assert x.shape == (17000, 3*n_atoms)
    assert np.isfinite(x).all()

    # Euclidean distance becomes per-atom RMS
    # coordinate distance, expressed in Angstrom.
    x = x * 10 / np.sqrt(n_atoms)

    matrices.append(x)

    metadata.append(pd.DataFrame({
        "ligand": ligand,
        "replica": replica,
        "frame": np.arange(1, 17001),
        "time_ps": np.arange(1, 17001)*10
    }))

X = np.concatenate(matrices)

frames = pd.concat(
    metadata, ignore_index=True
)

assert len(X) == 51000

early = frames.frame.to_numpy() <= 8000

def fit(x, meta, period):

    print(
        "STARTING WARD:",
        ligand, mode, period, x.shape,
        flush=True
    )

    tree = linkage(
        x,
        method="ward",
        metric="euclidean",
        optimal_ordering=False
    )

    print("WARD COMPLETE", flush=True)

    overall = x.mean(axis=0)

    diagnostics = []
    partitions = {}

    for k in range(2, 9):

        raw = fcluster(
            tree, t=k, criterion="maxclust"
        )

        order = (
            pd.Series(raw).value_counts()
            .sort_values(ascending=False)
            .index.tolist()
        )

        mapping = {
            old: new
            for new, old in enumerate(order, 1)
        }

        labels = np.array([
            mapping[v] for v in raw
        ])

        assert len(np.unique(labels)) == k

        counts = np.bincount(labels)[1:]

        between = 0.0
        within = 0.0
        coverage = []

        for state in range(1, k+1):

            mask = labels == state
            group = x[mask]
            center = group.mean(axis=0)

            between += len(group)*np.sum(
                (center-overall)**2
            )

            within += np.sum(
                (group-center)**2
            )

            coverage.append(
                meta.loc[mask, "replica"].nunique()
            )

        ch = (
            between/(k-1) /
            (within/(len(x)-k))
        )

        diagnostics.append({
            "period": period,
            "states": k,
            "calinski_harabasz": ch,
            "minimum_state_percent":
                100*counts.min()/len(labels),
            "states_present_in_all_3_replicas":
                sum(v == 3 for v in coverage),
            "minimum_replica_coverage":
                min(coverage),
            "within_state_dispersion_A":
                np.sqrt(within/len(x)),
            "variance_explained_pct":
                100*between/(within+between)
        })

        partitions[k] = labels

    diagnostics = pd.DataFrame(diagnostics)

    eligible = diagnostics[
        diagnostics.minimum_state_percent >= 1
    ]

    if eligible.empty:
        eligible = diagnostics

    selected = int(
        eligible.sort_values(
            ["calinski_harabasz", "states"],
            ascending=[False, True]
        ).iloc[0].states
    )

    diagnostics["selected"] = (
        diagnostics.states == selected
    )

    print(
        diagnostics.to_string(index=False),
        flush=True
    )

    return tree, partitions, diagnostics, selected

early_meta = frames.loc[early].reset_index(drop=True)

old_tree, old_parts, old_diag, old_k = fit(
    X[early], early_meta, "0-80"
)

tree, parts, diag, selected = fit(
    X, frames, "0-170"
)

frames["state"] = parts[selected]

for k in range(2, 9):
    frames[f"state_k{k}"] = parts[k]

comparisons = []

for k in range(2, 9):

    a = old_parts[k]
    b = parts[k][early]

    table = pd.crosstab(a, b).to_numpy()

    i, j = linear_sum_assignment(-table)

    agreement = table[i, j].sum()/len(a)

    comparisons.append({
        "ligand": ligand,
        "mode": mode,
        "states": k,
        "historical_partition_agreement":
            agreement
    })

comparisons = pd.DataFrame(comparisons)

representatives = []
centers = []

for state in range(1, selected+1):

    indices = np.flatnonzero(
        frames.state.to_numpy() == state
    )

    center = X[indices].mean(axis=0)
    centers.append(center)

    distances = np.linalg.norm(
        X[indices]-center,
        axis=1
    )

    i = indices[np.argmin(distances)]

    representatives.append({
        "ligand": ligand,
        "mode": mode,
        "state": state,
        "replica": frames.iloc[i].replica,
        "frame": frames.iloc[i].frame,
        "time_ps": frames.iloc[i].time_ps,
        "distance_to_centroid_A":
            distances.min()
    })

frames.to_csv(
    f"{prefix}_state_frames.tsv",
    sep="\t", index=False
)

pd.concat(
    [old_diag, diag], ignore_index=True
).to_csv(
    f"{prefix}_cluster_diagnostics.tsv",
    sep="\t", index=False
)

pd.DataFrame(representatives).to_csv(
    f"{prefix}_representatives.tsv",
    sep="\t", index=False
)

comparisons.to_csv(
    f"{prefix}_historical_comparison.tsv",
    sep="\t", index=False
)

np.savez_compressed(
    f"{prefix}_model.npz",
    linkage=tree,
    historical_linkage=old_tree,
    centers=np.asarray(centers),
    atom_names=atom_names,
    selected_k=selected,
    historical_selected_k=old_k,
    historical_partitions=np.stack([
        old_parts[k] for k in range(2, 9)
    ]),
    candidate_k=np.arange(2, 9),
    coordinate_scale=10/np.sqrt(n_atoms)
)

print("\n===== HISTORICAL AGREEMENT =====")

print(comparisons.to_string(index=False))

print("\n===== SELECTED STATES =====")

print("Original:", old_k)
print("Extended:", selected)

print("\n===== FULL STATE OCCUPANCY =====")

print(
    pd.crosstab(
        frames.replica,
        frames.state,
        normalize="index"
    ).mul(100).to_string()
)

print("\n===== FINAL 30 NS STATE OCCUPANCY =====")

late = frames[frames.frame > 14000]

print(
    pd.crosstab(
        late.replica,
        late.state,
        normalize="index"
    ).mul(100).to_string()
)

print("\nSTATUS: LIGAND-ONLY CLUSTERING PASS")
