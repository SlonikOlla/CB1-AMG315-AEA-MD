from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_final_synthesis"
P = "AMG315_AEA_170ns_"

df = pd.read_csv(
    OUT / (P+"all_statistical_comparisons.tsv"),
    sep="\t"
)

assert len(df) == 617

# Harmonize statistical column names without
# changing the original source tables.

aliases = {
    "AMG315_mean": ["AMG315_mean_pct"],
    "AEA_mean": ["AEA_mean_pct"],
    "difference": ["difference_pp"],
    "AMG315_SD": ["AMG315_replica_SD"],
    "AEA_SD": ["AEA_replica_SD"],
    "complete_separation": [
        "complete_replica_separation"
    ],
    "BH_FDR": ["BH_FDR_within_period"]
}

for target, alternatives in aliases.items():

    if target not in df.columns:
        df[target] = np.nan

    for source in alternatives:

        if source not in df.columns:
            continue

        overlap = (
            df[target].notna() &
            df[source].notna()
        )

        assert np.allclose(
            df.loc[overlap, target],
            df.loc[overlap, source]
        )

        df[target] = df[target].combine_first(
            df[source]
        )

assert df[
    [
        "AMG315_mean", "AEA_mean",
        "difference", "AMG315_SD",
        "AEA_SD", "exact_p", "BH_FDR"
    ]
].notna().all().all()

assert np.allclose(
    df.AMG315_mean-df.AEA_mean,
    df.difference,
    atol=1e-8
)

df["statistical_family"] = df.domain

mask = df.domain == "Aromatic packing"

df.loc[mask, "statistical_family"] = (
    "Aromatic packing: " +
    df.loc[mask, "family"].astype(str)
)

# Complete separation for microswitches:
# exact p=0.1 alone is not used to infer
# separation for circular measurements.
# Missing values remain explicitly missing.

print("HARMONIZED SOURCE COMPARISONS:", len(df))

# Add inclusive simultaneous H-bond occupancy.

network = pd.read_csv(
    ROOT /
    "extended_170ns_pose_hbond_integration" /
    (P+"hbond_network_replica_summary.tsv"),
    sep="\t"
)

def exact_p(a, b):

    values = np.r_[a, b]
    observed = a.mean()-b.mean()

    null = []

    for selection in combinations(range(6), 3):

        mask = np.zeros(6, dtype=bool)
        mask[list(selection)] = True

        null.append(
            values[mask].mean() -
            values[~mask].mean()
        )

    return np.mean(
        np.abs(null) >= abs(observed)-1e-12
    )

pair_metrics = [
    "HIS178_and_SER383_pct",
    "ILE267_and_LYS376_pct"
]

pair_rows = []

for period, g in network.groupby("period"):

    assert len(g) == 6

    assert not g.duplicated(
        ["ligand", "replica"]
    ).any()

    for metric in pair_metrics:

        a = g.loc[
            g.ligand == "AMG315", metric
        ].to_numpy()

        b = g.loc[
            g.ligand == "AEA", metric
        ].to_numpy()

        assert len(a) == len(b) == 3

        pair_rows.append({
            "domain": "H-bond co-occurrence",
            "source_table":
                "hbond_network_replica_summary",
            "statistical_family":
                "Exploratory two-pair co-occurrence",
            "period": period,
            "metric": metric,
            "AMG315_mean": a.mean(),
            "AEA_mean": b.mean(),
            "difference": a.mean()-b.mean(),
            "AMG315_SD": a.std(ddof=1),
            "AEA_SD": b.std(ddof=1),
            "exact_p": exact_p(a, b),
            "complete_separation": int(
                a.min() > b.max() or
                b.min() > a.max()
            )
        })

pairs = pd.DataFrame(pair_rows)

# BH adjustment within the two-pair
# exploratory family for each period.

def bh(p):

    p = np.asarray(p, dtype=float)

    order = np.argsort(p)

    q = (
        p[order]*len(p) /
        np.arange(1, len(p)+1)
    )

    q = np.minimum.accumulate(q[::-1])[::-1]

    result = np.empty(len(p))
    result[order] = np.minimum(q, 1)

    return result

pairs["BH_FDR"] = pairs.groupby(
    "period"
).exact_p.transform(bh)

assert len(pairs) == 12

df = pd.concat(
    [df, pairs],
    ignore_index=True,
    sort=False
)

assert not df.duplicated(
    ["domain", "period", "metric"]
).any()

columns = [
    "domain",
    "statistical_family",
    "source_table",
    "period",
    "metric",
    "AMG315_mean",
    "AEA_mean",
    "difference",
    "AMG315_SD",
    "AEA_SD",
    "exact_p",
    "BH_FDR",
    "complete_separation"
]

harmonized = df[columns].copy()

full = harmonized[
    harmonized.period == "0-170"
].copy()

assert len(full) == 131

# Resolve all temporal evidence labels.

temporal = pd.read_csv(
    ROOT /
    "extended_170ns_temporal_robustness" /
    (P+"temporal_robustness_summary.tsv"),
    sep="\t"
)

mapping = {
    "HIS178": "HIS178_pct",
    "ILE267": "ILE267_pct",
    "LYS376": "LYS376_pct",
    "SER383": "SER383_pct",
    "any_direct_hbond": "any_hbond_pct",
    "HIS178_SER383": "HIS178_and_SER383_pct",
    "ILE267_LYS376": "ILE267_and_LYS376_pct",
    "contact_le_4A": "contact_4A_pct"
}

temporal["original_metric"] = temporal.metric

temporal["metric"] = temporal.metric.replace(
    mapping
)

def domain_for(metric):

    if metric.startswith("ligand_"):
        return "Stability"

    if metric in (
        "centroid_A",
        "minimum_distance_A",
        "plane_angle_deg",
        "contact_4A_pct"
    ):
        return "Aromatic packing"

    if metric.startswith(
        ("ARG214_", "ASN393_")
    ):
        return "Microswitches"

    if metric in pair_metrics:
        return "H-bond co-occurrence"

    return "Hydrogen bonding"

temporal["domain"] = temporal.metric.map(
    domain_for
)

evidence = temporal.merge(
    full,
    on=["domain", "metric"],
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(evidence) == 17

assert (evidence["_merge"] == "both").all()

error = np.abs(
    evidence.difference -
    evidence.difference_170ns
)

assert (error <= 1e-8).all()

# Validate final 30-ns effects as well.

late = harmonized[
    harmonized.period == "140-170"
][
    ["domain", "metric", "difference"]
].rename(
    columns={
        "difference": "source_final30_difference"
    }
)

evidence = evidence.merge(
    late,
    on=["domain", "metric"],
    how="left",
    validate="one_to_one"
)

assert evidence.source_final30_difference.notna().all()

late_error = np.abs(
    evidence.source_final30_difference -
    evidence.difference_final30ns
)

assert (late_error <= 1e-8).all()

# Use independently validated temporal
# separation values for the principal metrics.

evidence["complete_separation"] = (
    evidence.complete_separation.combine_first(
        evidence.separation_170ns
    )
)

assert np.array_equal(
    evidence.complete_separation,
    evidence.separation_170ns
)

evidence = evidence.drop(columns="_merge")

# Transfer verified separation information
# to the full inventory where applicable.

for _, row in evidence.iterrows():

    mask = (
        (full.domain == row.domain) &
        (full.metric == row.metric)
    )

    assert mask.sum() == 1

    full.loc[
        mask, "complete_separation"
    ] = row.complete_separation

print("\n===== FINAL VALIDATION =====")
print("Full-period matches:", len(error))
print("Maximum full-period error:", error.max())
print("Final30 matches:", len(late_error))
print("Maximum final30 error:", late_error.max())

print("\n===== FINAL PRINCIPAL EVIDENCE =====")

print(evidence[[
    "domain",
    "original_metric",
    "AMG315_mean",
    "AEA_mean",
    "difference",
    "exact_p",
    "BH_FDR",
    "separation_170ns",
    "separation_final30ns"
]].to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\n===== STATISTICAL INVENTORY =====")

inventory = []

for domain, g in full.groupby("domain"):

    inventory.append({
        "domain": domain,
        "metrics": len(g),
        "minimum_exact_p": g.exact_p.min(),
        "minimum_FDR": g.BH_FDR.min(),
        "p_le_005":
            int((g.exact_p <= 0.05).sum()),
        "FDR_le_005":
            int((g.BH_FDR <= 0.05).sum()),
        "complete_separation":
            int((g.complete_separation == 1).sum()),
        "separation_not_available":
            int(g.complete_separation.isna().sum())
    })

inventory = pd.DataFrame(inventory)

print(inventory.to_string(index=False))

outputs = {
    "harmonized_statistical_comparisons":
        harmonized,
    "harmonized_full_170ns_inventory":
        full,
    "final_principal_evidence":
        evidence,
    "final_statistical_domain_summary":
        inventory,
    "cooccurrence_statistical_comparisons":
        pairs
}

for name in outputs:

    assert not (
        OUT / (P+name+".tsv")
    ).exists()

for name, table in outputs.items():

    table.to_csv(
        OUT / (P+name+".tsv"),
        sep="\t",
        index=False
    )

    print("SAVED:", name, "ROWS:", len(table))

print("\nSTATUS: FINAL STATISTICAL SYNTHESIS PASS")
