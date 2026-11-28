from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment

ligand = sys.argv[1]

assert ligand in ("AEA", "AMG315")

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

SRC = ROOT / "extended_170ns_pose_features"

OUT = ROOT / "extended_170ns_expanded_clustering"
OUT.mkdir(parents=True, exist_ok=True)

prefix = OUT / f"{ligand}_CB1_170ns"

matrices = []
frame_tables = []
feature_names = None

for replica in ("R1", "R2", "R3"):

    path = SRC / f"{ligand}_{replica}_170ns_features.npz"

    with np.load(path) as z:

        x = z["features"]
        names = z["feature_names"]

        assert np.array_equal(
            z["frame"], np.arange(1, 17001)
        )

        if feature_names is None:
            feature_names = names
        else:
            assert np.array_equal(
                feature_names, names
            )

    assert x.shape == (
        17000,
        126 if ligand == "AEA" else 132
    )

    matrices.append(x)

    frame_tables.append(pd.DataFrame({
        "ligand": ligand,
        "replica": replica,
        "frame": np.arange(1, 17001),
        "time_ps": np.arange(1, 17001)*10
    }))

X = np.concatenate(matrices)
frames = pd.concat(
    frame_tables, ignore_index=True
)

assert len(X) == 51000
assert np.isfinite(X).all()

early = frames.frame.to_numpy() <= 8000

def ch_score(x, labels):

    overall = x.mean(axis=0)
    between = 0.0
    within = 0.0

    unique = np.unique(labels)

    for state in unique:

        group = x[labels == state]
        center = group.mean(axis=0)

        between += len(group)*np.sum(
            (center-overall)**2
        )

        within += np.sum(
            (group-center)**2
        )

    return (
        between/(len(unique)-1) /
        (within/(len(x)-len(unique)))
    )

def fit_model(x, metadata, name):

    print(
        "\nFITTING:", name,
        "frames:", len(x),
        flush=True
    )

    mean = x.mean(axis=0)
    sd = x.std(axis=0)

    variable = sd > 1e-12

    standardized = (
        x[:, variable]-mean[variable]
    )/sd[variable]

    u, s, vt = np.linalg.svd(
        standardized,
        full_matrices=False
    )

    variance = s**2
    fraction = variance/variance.sum()

    n_components = int(
        np.searchsorted(
            np.cumsum(fraction), 0.9
        )+1
    )

    scores = (
        u[:, :n_components] *
        s[:n_components]
    )

    print(
        "PCA components:", n_components,
        "retained variance:",
        np.cumsum(fraction)[n_components-1],
        flush=True
    )

    print("STARTING WARD", flush=True)

    tree = linkage(
        scores,
        method="ward",
        metric="euclidean",
        optimal_ordering=False
    )

    print("WARD COMPLETE", flush=True)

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

        counts = np.bincount(labels)[1:]

        coverage = [
            metadata.loc[
                labels == state, "replica"
            ].nunique()
            for state in np.unique(labels)
        ]

        partitions[k] = labels

        diagnostics.append({
            "states": k,
            "calinski_harabasz":
                ch_score(scores, labels),
            "minimum_state_frames":
                counts.min(),
            "minimum_state_percent":
                100*counts.min()/len(labels),
            "states_present_in_all_3_replicas":
                sum(v == 3 for v in coverage),
            "minimum_replica_coverage":
                min(coverage)
        })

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

    model = {
        "mean": mean,
        "sd": sd,
        "variable": variable,
        "components": vt[:n_components],
        "scores": scores,
        "variance_fraction": fraction,
        "tree": tree,
        "selected_k": selected,
        "partitions": partitions,
        "diagnostics": diagnostics
    }

    print(
        diagnostics.to_string(index=False),
        flush=True
    )

    return model

# Reconstruct original 80-ns model.
early_frames = frames.loc[early].reset_index(
    drop=True
)

old_model = fit_model(
    X[early], early_frames, "0-80 ns"
)

old = pd.read_csv(
    f"results/{ligand}_CB1_pose_states_80ns_expanded/"
    f"{ligand}_CB1_80ns_expanded_pose_state_frames.tsv",
    sep="\t"
).rename(columns={"replica_frame": "frame"})

old = early_frames.merge(
    old[["replica", "frame", "state"]],
    on=["replica", "frame"],
    validate="one_to_one"
)

assert len(old) == 24000

old_k = old.state.nunique()

assert old_k == old_model["selected_k"]

reconstructed = old_model[
    "partitions"
][old_k]

def partition_agreement(a, b):

    table = pd.crosstab(a, b)

    i, j = linear_sum_assignment(
        -table.to_numpy()
    )

    matched = table.to_numpy()[i, j].sum()

    return matched/len(a)

agreement = partition_agreement(
    old.state.to_numpy(),
    reconstructed
)

print(
    "ORIGINAL PARTITION AGREEMENT:",
    agreement,
    flush=True
)

# Validate every original candidate partition.
candidates = pd.read_csv(
    f"results/{ligand}_CB1_pose_states_80ns_expanded/"
    f"{ligand}_CB1_80ns_expanded_candidate_partitions.tsv",
    sep="\t"
).rename(columns={"replica_frame": "frame"})

validation = []

for k in range(2, 9):

    original = early_frames.merge(
        candidates.loc[
            candidates.states_in_model == k,
            ["replica", "frame", "candidate_state"]
        ],
        on=["replica", "frame"],
        validate="one_to_one"
    )

    assert len(original) == 24000

    score = partition_agreement(
        original.candidate_state.to_numpy(),
        old_model["partitions"][k]
    )

    validation.append({
        "ligand": ligand,
        "states": k,
        "matched_fraction": score
    })

validation = pd.DataFrame(validation)

validation.to_csv(
    f"{prefix}_80ns_reconstruction_validation.tsv",
    sep="\t", index=False
)

print(validation.to_string(index=False))

assert agreement >= 0.99
assert validation.matched_fraction.min() >= 0.99

# Extend original clustering methodology to 170 ns.
full_model = fit_model(
    X, frames, "0-170 ns"
)

selected = full_model["selected_k"]

frames["state"] = full_model[
    "partitions"
][selected]

scores = full_model["scores"]

for i in range(min(5, scores.shape[1])):
    frames[f"PC{i+1}"] = scores[:, i]

for k in range(2, 9):
    frames[f"state_k{k}"] = (
        full_model["partitions"][k]
    )

# Compare extended partitions with reconstructed
# 80-ns partitions using identical historical frames.
comparison = []

for k in range(2, 9):

    score = partition_agreement(
        old_model["partitions"][k],
        full_model["partitions"][k][early]
    )

    comparison.append({
        "ligand": ligand,
        "states": k,
        "historical_partition_agreement": score
    })

comparison = pd.DataFrame(comparison)

representatives = []

for state in range(1, selected+1):

    indices = np.flatnonzero(
        frames.state.to_numpy() == state
    )

    center = scores[indices].mean(axis=0)

    distance = np.linalg.norm(
        scores[indices]-center, axis=1
    )

    i = indices[np.argmin(distance)]

    representatives.append({
        "state": state,
        "replica": frames.iloc[i].replica,
        "frame": frames.iloc[i].frame,
        "time_ps": frames.iloc[i].time_ps,
        "distance_to_centroid": distance.min()
    })

frames.to_csv(
    f"{prefix}_expanded_state_frames.tsv",
    sep="\t", index=False
)

full_model["diagnostics"].to_csv(
    f"{prefix}_expanded_cluster_diagnostics.tsv",
    sep="\t", index=False
)

comparison.to_csv(
    f"{prefix}_historical_partition_comparison.tsv",
    sep="\t", index=False
)

pd.DataFrame(representatives).to_csv(
    f"{prefix}_expanded_representatives.tsv",
    sep="\t", index=False
)

for label, model in (
    ("80ns", old_model),
    ("170ns", full_model)
):

    np.savez_compressed(
        f"{prefix}_{label}_expanded_model.npz",
        feature_names=feature_names,
        mean=model["mean"],
        sd=model["sd"],
        variable=model["variable"],
        components=model["components"],
        scores=model["scores"],
        variance_fraction=model["variance_fraction"],
        linkage=model["tree"],
        selected_k=model["selected_k"]
    )

print("\n===== HISTORICAL PARTITION COMPARISON =====")

print(comparison.to_string(index=False))

print("ORIGINAL SELECTED STATES:", old_k)
print("EXTENDED SELECTED STATES:", selected)

print("\n===== FULL STATE OCCUPANCY =====")

print(
    pd.crosstab(
        frames.replica,
        frames.state,
        normalize="index"
    ).mul(100).to_string()
)

print("\nSTATUS: EXPANDED CLUSTERING PASS")
