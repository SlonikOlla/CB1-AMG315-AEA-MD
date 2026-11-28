from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_hbonds"
)

periods = {
    "0-80": (0, 8000),
    "80-140": (8000, 14000),
    "140-170": (14000, 17000),
    "80-170": (8000, 17000),
    "0-140": (0, 14000),
    "0-170": (0, 17000),
    "160-170": (16000, 17000)
}

keys = [
    "direction",
    "receptor_residue_name",
    "receptor_residue_number",
    "receptor_atom",
    "ligand_role"
]

datasets = {}
all_events = []
all_frames = []
all_validation = []
observed_pairs = set()
observed_residues = set()
eligible_sets = []

for ligand in ("AEA", "AMG315"):
    for replica in ("R1", "R2", "R3"):

        prefix = OUT / f"{ligand}_{replica}_170ns"

        def read(name):
            table = pd.read_csv(
                f"{prefix}_{name}.tsv",
                sep="\t"
            )
            assert table.ligand.eq(ligand).all()
            assert table.replica.eq(replica).all()
            return table

        events = read("hbond_events")
        definitions = read("hbond_definitions")
        frames = read("hbond_frame_summary")
        validation = read("hbond_validation")

        assert len(frames) == 17000
        assert np.array_equal(
            frames.frame, np.arange(1, 17001)
        )
        assert np.array_equal(
            frames.time_ps, frames.frame*10
        )

        assert validation.difference_frames.eq(0).all()
        assert not definitions.pair_id.duplicated().any()
        assert not definitions.duplicated(keys).any()
        assert not events.duplicated(
            ["frame", "pair_id"]
        ).any()

        assert events.frame.between(1, 17000).all()
        assert events.pair_id.isin(
            definitions.pair_id
        ).all()

        assert np.isfinite(
            events[
                ["DA_distance_A", "best_DHA_angle_deg"]
            ].to_numpy()
        ).all()

        assert events.DA_distance_A.le(3.50001).all()
        assert events.best_DHA_angle_deg.ge(134.999).all()

        counts = (
            events.groupby("frame").size()
            .reindex(frames.frame, fill_value=0)
            .to_numpy()
        )

        assert np.array_equal(counts, frames.n_hbonds)

        events = events.merge(
            definitions[["pair_id"] + keys],
            on="pair_id",
            how="left",
            validate="many_to_one"
        )

        events["residue"] = (
            events.receptor_residue_name +
            events.receptor_residue_number.astype(str)
        )

        events["interaction"] = (
            events[keys].astype(str)
            .agg("|".join, axis=1)
        )

        eligible = set(
            definitions[keys].astype(str)
            .agg("|".join, axis=1)
        )

        eligible_sets.append(eligible)

        observed_pairs.update(events.interaction)
        observed_residues.update(events.residue)

        for residue in ("HIS178", "LYS376", "SER383"):
            reconstructed = frames.frame.isin(
                events.loc[
                    events.residue == residue, "frame"
                ]
            ).astype(int)

            assert np.array_equal(
                reconstructed, frames[residue]
            )

        datasets[(ligand, replica)] = (
            frames, events, eligible
        )

        all_events.append(events)
        all_frames.append(frames)
        all_validation.append(validation)

        print(
            ligand, replica,
            "PASS",
            "frames:", len(frames),
            "events:", len(events),
            "validation:", len(validation)
        )

# Both ligands should have equivalent eligible
# interactions after mapping their chemical roles.
assert all(
    x == eligible_sets[0]
    for x in eligible_sets
), "Eligible interaction definitions differ"

observed_residues.update(
    ["HIS178", "LYS376", "SER383"]
)

rows = []
pair_rows = []
block_rows = []

for (ligand, replica), (
    frames, events, eligible
) in datasets.items():

    for period, (start, end) in periods.items():

        f = frames[
            (frames.frame > start) &
            (frames.frame <= end)
        ]

        e = events[
            (events.frame > start) &
            (events.frame <= end)
        ]

        n = end-start
        assert len(f) == n

        base = {
            "ligand": ligand,
            "replica": replica,
            "period": period,
            "frames": n
        }

        metrics = {
            "any_hbond_pct":
                100*(f.n_hbonds > 0).mean(),

            "multiple_hbonds_pct":
                100*(f.n_hbonds >= 2).mean(),

            "mean_hbonds_per_frame":
                f.n_hbonds.mean(),

            "mean_bonded_residues":
                f.n_bonded_residues.mean()
        }

        residue_counts = (
            e.groupby("residue").frame.nunique()
        )

        for residue in sorted(observed_residues):

            count = int(
                residue_counts.get(residue, 0)
            )

            metrics[f"{residue}_pct"] = (
                100*count/n
            )

        for metric, value in metrics.items():

            rows.append({
                **base,
                "metric": metric,
                "value": value
            })

        pair_counts = (
            e.groupby("interaction").frame.nunique()
        )

        for interaction in sorted(observed_pairs):

            assert interaction in eligible

            count = int(
                pair_counts.get(interaction, 0)
            )

            pair_rows.append({
                **base,
                "interaction": interaction,
                "bonded_frames": count,
                "occupancy_pct": 100*count/n
            })

    # Nonoverlapping 10-ns blocks.
    for start in range(0, 17000, 1000):

        f = frames[
            (frames.frame > start) &
            (frames.frame <= start+1000)
        ]

        e = events[
            (events.frame > start) &
            (events.frame <= start+1000)
        ]

        assert len(f) == 1000

        row = {
            "ligand": ligand,
            "replica": replica,
            "start_ns": start/100,
            "end_ns": (start+1000)/100,
            "any_hbond_pct":
                100*(f.n_hbonds > 0).mean(),
            "mean_hbonds_per_frame":
                f.n_hbonds.mean()
        }

        counts = (
            e.groupby("residue").frame.nunique()
        )

        for residue in sorted(observed_residues):
            row[f"{residue}_pct"] = (
                100*counts.get(residue, 0)/1000
            )

        block_rows.append(row)

summary = pd.DataFrame(rows)
pairs = pd.DataFrame(pair_rows)
blocks = pd.DataFrame(block_rows)

# Exact two-sided permutation test using
# independent replica means, not frames.
def exact_test(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    assert len(a) == len(b) == 3

    x = np.concatenate([a, b])
    observed = abs(a.mean()-b.mean())

    null = []

    for idx in combinations(range(6), 3):

        mask = np.zeros(6, dtype=bool)
        mask[list(idx)] = True

        null.append(
            abs(x[mask].mean()-x[~mask].mean())
        )

    return np.mean(
        np.asarray(null) >= observed-1e-10
    )

def bh(p):

    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order]

    adjusted = ranked*len(p)/np.arange(
        1, len(p)+1
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)

    return result

def compare(table, feature, value):

    result = []

    for (period, metric), group in table.groupby(
        ["period", feature]
    ):

        a = group.loc[
            group.ligand == "AMG315", value
        ].to_numpy()

        b = group.loc[
            group.ligand == "AEA", value
        ].to_numpy()

        assert len(a) == len(b) == 3

        result.append({
            "period": period,
            feature: metric,
            "AMG315_mean": a.mean(),
            "AEA_mean": b.mean(),
            "difference": a.mean()-b.mean(),
            "AMG315_SD": a.std(ddof=1),
            "AEA_SD": b.std(ddof=1),
            "exact_p": exact_test(a, b),
            "complete_separation": int(
                a.min() > b.max() or
                b.min() > a.max()
            )
        })

    result = pd.DataFrame(result)

    result["BH_FDR"] = (
        result.groupby("period").exact_p
        .transform(bh)
    )

    return result

comparisons = compare(
    summary, "metric", "value"
)

pair_comparisons = compare(
    pairs, "interaction", "occupancy_pct"
)

temporal = comparisons.pivot(
    index="metric",
    columns="period",
    values="difference"
).reset_index()

tables = {
    "hbond_combined_events":
        pd.concat(all_events, ignore_index=True),

    "hbond_combined_frame_summary":
        pd.concat(all_frames, ignore_index=True),

    "hbond_combined_validation":
        pd.concat(all_validation, ignore_index=True),

    "hbond_replica_summary": summary,

    "hbond_pair_occupancy": pairs,

    "hbond_10ns_intervals": blocks,

    "hbond_comparisons": comparisons,

    "hbond_pair_comparisons": pair_comparisons,

    "hbond_temporal_contrasts": temporal
}

assert len(
    tables["hbond_combined_frame_summary"]
) == 102000

assert len(blocks) == 102

for name in tables:

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"
    assert not path.exists(), path

for name, table in tables.items():

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    table.to_csv(path, sep="\t", index=False)

    print("SAVED:", path, "ROWS:", len(table))

print("\n===== VALIDATION =====")

print(
    "Original interactions reproduced:",
    len(tables["hbond_combined_validation"])
)

print(
    "Eligible interaction definitions:",
    len(eligible_sets[0])
)

print(
    "Observed interactions:",
    len(observed_pairs)
)

print(
    "Observed receptor residues:",
    len(observed_residues)
)

print(
    "Total hydrogen-bond events:",
    len(tables["hbond_combined_events"])
)

print("\n===== FULL 170 NS COMPARISONS =====")

full = comparisons[
    comparisons.period == "0-170"
].copy()

full["abs_difference"] = full.difference.abs()

print(
    full.sort_values(
        "abs_difference", ascending=False
    ).drop(
        columns="abs_difference"
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n===== KEY TEMPORAL CONTRASTS =====")

focus = [
    "any_hbond_pct",
    "multiple_hbonds_pct",
    "mean_hbonds_per_frame",
    "HIS178_pct",
    "LYS376_pct",
    "SER383_pct"
]

print(
    temporal[
        temporal.metric.isin(focus)
    ][
        ["metric"] + list(periods)
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n===== TOP 20 ATOM-LEVEL CONTRASTS =====")

p = pair_comparisons[
    pair_comparisons.period == "0-170"
].copy()

p["abs_difference"] = p.difference.abs()

print(
    p.sort_values(
        "abs_difference", ascending=False
    ).head(20).drop(
        columns="abs_difference"
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSTATUS: CUMULATIVE HBOND ANALYSIS COMPLETE")
