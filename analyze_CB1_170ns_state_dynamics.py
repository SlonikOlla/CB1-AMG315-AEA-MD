from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_state_dynamics"
OUT.mkdir(parents=True, exist_ok=True)

periods = {
    "0-80": (0, 8000),
    "80-140": (8000, 14000),
    "140-170": (14000, 17000),
    "80-170": (8000, 17000),
    "0-170": (0, 17000),
    "160-170": (16000, 17000)
}

occupancy = []
transitions = []
persistence = []
blocks = []
diversity = []
runs = []
similarity = []

for ligand in ("AEA", "AMG315"):

    models = {
        "expanded":
            ROOT / "extended_170ns_expanded_clustering" /
            f"{ligand}_CB1_170ns_expanded_state_frames.tsv",

        "pose":
            ROOT / "extended_170ns_ligand_only_clustering" /
            f"{ligand}_170ns_pose_state_frames.tsv",

        "internal":
            ROOT / "extended_170ns_ligand_only_clustering" /
            f"{ligand}_170ns_internal_state_frames.tsv"
    }

    for model, path in models.items():

        df = pd.read_csv(path, sep="\t")

        assert len(df) == 51000

        assert set(df.ligand) == {ligand}

        assert not df.duplicated(
            ["replica", "frame"]
        ).any()

        assert set(df.replica) == {
            "R1", "R2", "R3"
        }

        for resolution, column in (
            ("selected", "state"),
            ("k2", "state_k2"),
            ("k3", "state_k3"),
            ("k4", "state_k4")
        ):

            states = sorted(
                df[column].unique()
            )

            k = len(states)

            assert states == list(
                range(1, k+1)
            )

            if resolution != "selected":
                assert k == int(resolution[1:])

            common = {
                "ligand": ligand,
                "model": model,
                "resolution": resolution,
                "k": k
            }

            replica_arrays = {}

            for replica in ("R1", "R2", "R3"):

                g = df[
                    df.replica == replica
                ].sort_values("frame")

                assert np.array_equal(
                    g.frame.to_numpy(),
                    np.arange(1, 17001)
                )

                assert np.array_equal(
                    g.time_ps.to_numpy(),
                    g.frame.to_numpy()*10
                )

                labels = g[column].to_numpy(
                    dtype=int
                )

                replica_arrays[replica] = labels

                base = {
                    **common,
                    "replica": replica
                }

                # Full-trajectory contiguous runs.
                boundaries = np.r_[
                    0,
                    np.flatnonzero(
                        labels[1:] != labels[:-1]
                    )+1,
                    len(labels)
                ]

                for a, b in zip(
                    boundaries[:-1],
                    boundaries[1:]
                ):

                    runs.append({
                        **base,
                        "state": labels[a],
                        "first_frame": a+1,
                        "last_frame": b,
                        "first_time_ns": (a+1)/100,
                        "last_time_ns": b/100,
                        "sampled_duration_ns": (b-a)/100,
                        "boundary_censored": int(
                            a == 0 or b == len(labels)
                        )
                    })

                for period, (start, end) in periods.items():

                    x = labels[start:end]
                    n = len(x)

                    info = {
                        **base,
                        "period": period,
                        "frames": n
                    }

                    counts = np.bincount(
                        x, minlength=k+1
                    )[1:]

                    assert counts.sum() == n

                    p = counts/n

                    positive = p[p > 0]

                    entropy = -np.sum(
                        positive*np.log(positive)
                    )

                    changes = np.count_nonzero(
                        x[1:] != x[:-1]
                    )

                    diversity.append({
                        **info,
                        "occupied_states":
                            np.count_nonzero(counts),
                        "dominant_state":
                            int(np.argmax(counts)+1),
                        "dominant_state_pct":
                            100*p.max(),
                        "shannon_entropy": entropy,
                        "normalized_entropy":
                            entropy/np.log(k),
                        "effective_states":
                            np.exp(entropy),
                        "state_changes": changes,
                        "changes_per_ns":
                            changes/((n-1)/100)
                    })

                    matrix = np.zeros(
                        (k, k), dtype=int
                    )

                    np.add.at(
                        matrix,
                        (x[:-1]-1, x[1:]-1),
                        1
                    )

                    assert matrix.sum() == n-1

                    assert (
                        matrix.sum()-np.trace(matrix)
                        == changes
                    )

                    for state in states:

                        occupancy.append({
                            **info,
                            "state": state,
                            "occupied_frames":
                                counts[state-1],
                            "occupancy_pct":
                                100*p[state-1]
                        })

                        mask = x == state

                        padded = np.r_[
                            False, mask, False
                        ].astype(int)

                        diff = np.diff(padded)

                        starts = np.flatnonzero(
                            diff == 1
                        )

                        ends = np.flatnonzero(
                            diff == -1
                        )

                        lengths = ends-starts

                        complete = lengths[
                            (starts > 0) &
                            (ends < n)
                        ]

                        assert lengths.sum() == counts[state-1]

                        persistence.append({
                            **info,
                            "state": state,
                            "observed_runs": len(lengths),
                            "complete_runs": len(complete),
                            "mean_complete_run_ps":
                                complete.mean()*10
                                if len(complete) else np.nan,
                            "median_complete_run_ps":
                                np.median(complete)*10
                                if len(complete) else np.nan,
                            "longest_observed_run_ns":
                                lengths.max()/100
                                if len(lengths) else 0,
                            "occupied_frames_in_runs_ge_1ns_pct":
                                100*lengths[lengths >= 100].sum()
                                /counts[state-1]
                                if counts[state-1] else np.nan
                        })

                        total = matrix[state-1].sum()

                        for target in states:

                            count = matrix[
                                state-1, target-1
                            ]

                            transitions.append({
                                **info,
                                "from_state": state,
                                "to_state": target,
                                "count": count,
                                "probability":
                                    count/total
                                    if total else np.nan
                            })

                # Non-overlapping 10-ns windows.
                for start in range(0, 17000, 1000):

                    x = labels[start:start+1000]

                    counts = np.bincount(
                        x, minlength=k+1
                    )[1:]

                    for state in states:

                        blocks.append({
                            **base,
                            "start_ns": start/100,
                            "end_ns": (start+1000)/100,
                            "state": state,
                            "occupancy_pct":
                                counts[state-1]/10
                        })

            # Compare state distributions across replicas.
            for period, (start, end) in periods.items():

                distributions = {}

                for replica, labels in replica_arrays.items():

                    counts = np.bincount(
                        labels[start:end],
                        minlength=k+1
                    )[1:]

                    distributions[replica] = (
                        counts/counts.sum()
                    )

                for r1, r2 in (
                    ("R1", "R2"),
                    ("R1", "R3"),
                    ("R2", "R3")
                ):

                    p = distributions[r1]
                    q = distributions[r2]

                    overlap = np.minimum(p, q).sum()

                    similarity.append({
                        **common,
                        "period": period,
                        "replica_1": r1,
                        "replica_2": r2,
                        "occupancy_overlap_pct":
                            100*overlap,
                        "total_variation_distance":
                            0.5*np.abs(p-q).sum()
                    })

        print(ligand, model, "PASS")

tables = {
    "state_occupancy": pd.DataFrame(occupancy),
    "state_transitions": pd.DataFrame(transitions),
    "state_persistence": pd.DataFrame(persistence),
    "state_10ns_occupancy": pd.DataFrame(blocks),
    "state_diversity": pd.DataFrame(diversity),
    "state_contiguous_runs": pd.DataFrame(runs),
    "state_replica_similarity": pd.DataFrame(similarity)
}

assert len(tables["state_diversity"]) == 432
assert len(tables["state_replica_similarity"]) == 432

for name in tables:

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    assert not path.exists(), path

for name, table in tables.items():

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    table.to_csv(
        path, sep="\t", index=False
    )

    print("SAVED:", path, "ROWS:", len(table))

def show(table):

    print(
        table.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

d = tables["state_diversity"]

columns = [
    "ligand", "model", "replica",
    "dominant_state", "dominant_state_pct",
    "effective_states", "state_changes",
    "changes_per_ns"
]

for period in ("0-170", "140-170"):

    print("\n===== STATE DYNAMICS", period, "=====")

    show(d[
        (d.resolution == "selected") &
        (d.period == period)
    ][columns])

s = tables["state_replica_similarity"]

print("\n===== SELECTED MODEL REPLICA OVERLAP =====")

show(s[
    (s.resolution == "selected") &
    (s.period.isin(["0-170", "140-170"]))
][[
    "ligand", "model", "period",
    "replica_1", "replica_2",
    "occupancy_overlap_pct"
]])

print("\n===== FIXED-K SENSITIVITY: MEAN REPLICA OVERLAP =====")

show(
    s[
        (s.resolution != "selected") &
        (s.period.isin(["0-170", "140-170"]))
    ].groupby([
        "ligand", "model", "period", "resolution"
    ], as_index=False).occupancy_overlap_pct.mean()
)

p = tables["state_persistence"]

print("\n===== LONGEST OBSERVED STATE RUNS =====")

show(
    p[
        (p.resolution == "selected") &
        (p.period == "0-170")
    ].sort_values(
        "longest_observed_run_ns",
        ascending=False
    ).head(24)[[
        "ligand", "model", "replica", "state",
        "observed_runs",
        "longest_observed_run_ns",
        "occupied_frames_in_runs_ge_1ns_pct"
    ]]
)

print("\nSTATUS: STATE DYNAMICS ANALYSIS PASS")
