from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

root = Path("results")
base = root / "AMG315_AEA_CB1_mechanistic_revision"
out = base / "extended_170ns_stability"

old = pd.read_csv(
    root / "AMG315_AEA_CB1_80ns_comparison" /
    "AMG315_AEA_80ns_harmonized_frame_metrics.tsv",
    sep="\t"
)

keys = ["ligand", "replica", "frame", "time_ps"]

metrics = [
    "stable_core_CA_RMSD_A",
    "TM_core_CA_RMSD_A",
    "all_protein_CA_RMSD_A",
    "protein_heavy_RMSD_A",
    "ligand_pose_RMSD_A",
    "ligand_centroid_displacement_A",
    "ligand_internal_RMSD_A",
    "minimum_ligand_CB1_contact_A",
    "box_volume_nm3"
]

columns = keys + metrics

assert len(old) == 48000
assert set(old.columns) == set(columns)

tables = []

for ligand in ("AMG315", "AEA"):
    for replica in ("R1", "R2", "R3"):

        a = old[
            (old.ligand == ligand) &
            (old.replica == replica)
        ].sort_values("frame")

        b = pd.read_csv(
            out / f"{ligand}_{replica}_80to170ns_stability.tsv",
            sep="\t"
        ).sort_values("frame")

        assert set(b.columns) == set(columns)
        assert len(a) == 8000
        assert len(b) == 9000

        assert (b.ligand == ligand).all()
        assert (b.replica == replica).all()

        d = pd.concat(
            [a[columns], b[columns]],
            ignore_index=True
        )

        assert np.array_equal(
            d.frame, np.arange(1, 17001)
        )

        assert np.array_equal(
            d.time_ps, d.frame * 10.0
        )

        assert np.isfinite(d[metrics]).all().all()
        assert (d[metrics] >= 0).all().all()
        assert (d.box_volume_nm3 > 0).all()

        tables.append(d)

full = pd.concat(tables, ignore_index=True)

assert len(full) == 102000
assert not full.duplicated(keys[:3]).any()

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "80-170": (80, 170),
    "0-140": (0, 140),
    "0-170": (0, 170),
    "160-170": (160, 170)
}

rows = []
blocks = []

for (ligand, replica), d in full.groupby(
    ["ligand", "replica"]
):

    for period, (start, end) in periods.items():

        x = d[
            (d.time_ps > start * 1000) &
            (d.time_ps <= end * 1000)
        ]

        assert len(x) == (end-start)*100

        row = {
            "ligand": ligand,
            "replica": replica,
            "period": period,
            "frames": len(x)
        }

        for metric in metrics:
            row[f"mean_{metric}"] = x[metric].mean()
            row[f"SD_{metric}"] = x[metric].std()
            row[f"median_{metric}"] = x[metric].median()
            row[f"max_{metric}"] = x[metric].max()

        row["contact_retention_pct"] = (
            100 * (x.minimum_ligand_CB1_contact_A <= 4).mean()
        )

        row["frames_contact_gt5A"] = int(
            (x.minimum_ligand_CB1_contact_A > 5).sum()
        )

        rows.append(row)

    for start in range(0, 170, 10):

        end = start + 10

        x = d[
            (d.time_ps > start * 1000) &
            (d.time_ps <= end * 1000)
        ]

        assert len(x) == 1000

        row = {
            "ligand": ligand,
            "replica": replica,
            "start_ns": start,
            "end_ns": end,
            "frames": len(x)
        }

        row.update(x[metrics].mean().to_dict())
        blocks.append(row)

summary = pd.DataFrame(rows)
intervals = pd.DataFrame(blocks)

assert len(summary) == 42
assert len(intervals) == 102

# Exact two-sided permutation test using replica means.
def exact_test(a, b):

    pooled = np.concatenate([a, b])
    observed = abs(a.mean() - b.mean())

    null = []

    for group in combinations(range(6), 3):

        mask = np.zeros(6, dtype=bool)
        mask[list(group)] = True

        null.append(abs(
            pooled[mask].mean() -
            pooled[~mask].mean()
        ))

    return np.mean(
        np.asarray(null) >= observed - 1e-12
    )

def bh(p):

    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p)+1)

    ranked = np.minimum.accumulate(ranked[::-1])[::-1]

    result = np.empty_like(p)
    result[order] = np.minimum(ranked, 1.0)

    return result

comparisons = []

# Box volume is retained as QC, not a biological endpoint.
biological_metrics = metrics[:-1]

for period in periods:

    x = summary[summary.period == period]

    for metric in biological_metrics:

        col = f"mean_{metric}"

        a = x[x.ligand == "AMG315"][col].to_numpy()
        b = x[x.ligand == "AEA"][col].to_numpy()

        assert len(a) == len(b) == 3

        difference = a.mean() - b.mean()

        comparisons.append({
            "period": period,
            "metric": metric,
            "AMG315_mean": a.mean(),
            "AEA_mean": b.mean(),
            "difference": difference,
            "AMG315_reduction_pct":
                100 * (1-a.mean()/b.mean()),
            "AMG315_replica_SD": a.std(ddof=1),
            "AEA_replica_SD": b.std(ddof=1),
            "exact_p": exact_test(a, b),
            "complete_replica_separation": int(
                a.max() < b.min() or
                b.max() < a.min()
            )
        })

comparison = pd.DataFrame(comparisons)

comparison["BH_FDR_within_period"] = (
    comparison.groupby("period")["exact_p"]
    .transform(bh)
)

temporal = comparison.pivot(
    index="metric",
    columns="period",
    values="difference"
).reset_index()

temporal = temporal[
    ["metric"] + list(periods)
]

outputs = {
    "AMG315_AEA_170ns_stability_frame_metrics.tsv": full,
    "AMG315_AEA_170ns_stability_replica_summary.tsv": summary,
    "AMG315_AEA_170ns_stability_10ns_intervals.tsv": intervals,
    "AMG315_AEA_170ns_stability_comparisons.tsv": comparison,
    "AMG315_AEA_170ns_stability_temporal_contrasts.tsv": temporal
}

for filename in outputs:
    assert not (out / filename).exists(), filename

for filename, table in outputs.items():

    path = out / filename
    table.to_csv(path, sep="\t", index=False)

    print("SAVED:", path, "ROWS:", len(table))

print("\n===== FULL 170 NS REPLICA MEANS =====")

selected = [
    "ligand", "replica",
    "mean_stable_core_CA_RMSD_A",
    "mean_TM_core_CA_RMSD_A",
    "mean_ligand_pose_RMSD_A",
    "mean_ligand_centroid_displacement_A",
    "mean_ligand_internal_RMSD_A",
    "contact_retention_pct",
    "frames_contact_gt5A"
]

print(
    summary[summary.period == "0-170"][selected]
    .round(4).to_string(index=False)
)

print("\n===== FINAL 30 NS REPLICA MEANS =====")

print(
    summary[summary.period == "140-170"][selected]
    .round(4).to_string(index=False)
)

print("\n===== TEMPORAL CONTRASTS AMG315 MINUS AEA =====")

print(temporal.round(4).to_string(index=False))

print("\n===== FULL 170 NS STATISTICAL COMPARISONS =====")

print(
    comparison[comparison.period == "0-170"]
    .round(4).to_string(index=False)
)

print("\n===== VALIDATION =====")
print("Total frames:", len(full))
print("Total measurements:", len(full)*len(metrics))
print("Replica-period summaries:", len(summary))
print("Ten-ns intervals:", len(intervals))
print("Statistical comparisons:", len(comparison))

print("STATUS: CUMULATIVE 170 NS STABILITY ANALYSIS COMPLETE")
