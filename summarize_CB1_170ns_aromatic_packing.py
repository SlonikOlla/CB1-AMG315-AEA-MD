from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_aromatic_packing"
prefix = "AMG315_AEA_170ns_"

frames = []

for ligand in ("AEA", "AMG315"):

    for replica in ("R1", "R2", "R3"):

        path = OUT / (
            f"{ligand}_{replica}_170ns_aromatic.tsv"
        )

        df = pd.read_csv(path, sep="\t")

        assert len(df) == 17000
        assert set(df.ligand) == {ligand}
        assert set(df.replica) == {replica}

        assert np.array_equal(
            df.frame, np.arange(1, 17001)
        )

        assert np.array_equal(
            df.time_ps, df.frame*10
        )

        assert np.isfinite(
            df.select_dtypes(include="number")
        ).all().all()

        assert np.array_equal(
            df.contact_le_4A,
            (df.minimum_distance_A <= 4).astype(int)
        )

        assert np.allclose(
            df.minimum_distance_A,
            np.minimum(
                df.trp5_minimum_A,
                df.trp6_minimum_A
            ),
            atol=0.001
        )

        frames.append(df)

        print(ligand, replica, "VALIDATION PASS")

data = pd.concat(frames, ignore_index=True)

assert len(data) == 102000

assert not data.duplicated(
    ["ligand", "replica", "frame"]
).any()

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "80-170": (80, 170),
    "0-140": (0, 140),
    "0-170": (0, 170),
    "160-170": (160, 170)
}

primary = [
    "centroid_A",
    "minimum_distance_A",
    "contact_4A_pct",
    "plane_angle_deg"
]

secondary = [
    "trp5_centroid_A",
    "trp5_minimum_A",
    "trp5_plane_angle_deg",
    "trp6_centroid_A",
    "trp6_minimum_A",
    "trp6_plane_angle_deg",
    "contact_3.5A_pct",
    "contact_4.5A_pct",
    "contact_5A_pct",
    "trp5_contact_4A_pct",
    "trp6_contact_4A_pct"
]

metrics = primary + secondary

def circular_summary(x):

    rad = np.radians(x)

    z = np.exp(1j*rad).mean()

    concentration = abs(z)

    mean = np.degrees(np.angle(z))

    sd = np.degrees(
        np.sqrt(
            -2*np.log(
                np.clip(concentration, 1e-15, 1)
            )
        )
    )

    return mean, sd, concentration

def summarize(g):

    result = {
        c: g[c].mean()
        for c in [
            "centroid_A",
            "minimum_distance_A",
            "plane_angle_deg",
            "trp5_centroid_A",
            "trp5_minimum_A",
            "trp5_plane_angle_deg",
            "trp6_centroid_A",
            "trp6_minimum_A",
            "trp6_plane_angle_deg"
        ]
    }

    for cutoff in (3.5, 4, 4.5, 5):

        result[f"contact_{cutoff}A_pct"] = (
            100*(g.minimum_distance_A <= cutoff).mean()
        )

    for ring in ("trp5", "trp6"):

        result[f"{ring}_contact_4A_pct"] = (
            100*(g[f"{ring}_minimum_A"] <= 4).mean()
        )

    for torsion in (
        "PHE200_chi1_deg",
        "TRP356_chi2_deg"
    ):

        mean, sd, concentration = circular_summary(
            g[torsion].to_numpy()
        )

        result[torsion+"_circmean"] = mean
        result[torsion+"_circsd"] = sd
        result[torsion+"_concentration"] = concentration

    return result

rows = []
blocks = []

for (ligand, replica), g in data.groupby(
    ["ligand", "replica"]
):

    for period, (start, end) in periods.items():

        x = g[
            (g.time_ps > start*1000) &
            (g.time_ps <= end*1000)
        ]

        assert len(x) == (end-start)*100

        rows.append({
            "ligand": ligand,
            "replica": replica,
            "period": period,
            "frames": len(x),
            **summarize(x)
        })

    for start in range(0, 170, 10):

        x = g[
            (g.time_ps > start*1000) &
            (g.time_ps <= (start+10)*1000)
        ]

        assert len(x) == 1000

        blocks.append({
            "ligand": ligand,
            "replica": replica,
            "start_ns": start,
            "end_ns": start+10,
            **summarize(x)
        })

replicas = pd.DataFrame(rows)
blocks = pd.DataFrame(blocks)

assert len(replicas) == 42
assert len(blocks) == 102

def exact_test(a, b):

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

def bh(p):

    p = np.asarray(p)

    order = np.argsort(p)

    q = p[order]*len(p)/np.arange(1, len(p)+1)

    q = np.minimum.accumulate(q[::-1])[::-1]

    result = np.empty(len(p))

    result[order] = np.minimum(q, 1)

    return result

comparisons = []

for period in periods:

    g = replicas[replicas.period == period]

    for metric in metrics:

        a = g.loc[
            g.ligand == "AMG315", metric
        ].to_numpy()

        b = g.loc[
            g.ligand == "AEA", metric
        ].to_numpy()

        assert len(a) == len(b) == 3

        comparisons.append({
            "period": period,
            "metric": metric,
            "family":
                "primary" if metric in primary
                else "sensitivity",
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

comparisons = pd.DataFrame(comparisons)

comparisons["BH_FDR"] = comparisons.groupby(
    ["period", "family"]
).exact_p.transform(bh)

temporal = comparisons.pivot(
    index="metric",
    columns="period",
    values="difference"
).reset_index()

temporal["direction_preserved"] = (
    temporal["0-80"] *
    temporal["80-170"] > 0
).astype(int)

# Assess whether the group contrast depends
# on a single replica.
loo = []

for period in periods:

    g = replicas[replicas.period == period]

    for metric in primary:

        a = g[g.ligand == "AMG315"]
        b = g[g.ligand == "AEA"]

        differences = []

        for ra in ("R1", "R2", "R3"):

            for rb in ("R1", "R2", "R3"):

                difference = (
                    a.loc[a.replica != ra, metric].mean() -
                    b.loc[b.replica != rb, metric].mean()
                )

                differences.append(difference)

        loo.append({
            "period": period,
            "metric": metric,
            "minimum_difference": min(differences),
            "maximum_difference": max(differences),
            "positive_contrasts":
                sum(x > 0 for x in differences),
            "negative_contrasts":
                sum(x < 0 for x in differences),
            "total_contrasts": len(differences)
        })

loo = pd.DataFrame(loo)

tables = {
    "aromatic_frame_metrics": data,
    "aromatic_replica_summary": replicas,
    "aromatic_10ns_blocks": blocks,
    "aromatic_comparisons": comparisons,
    "aromatic_temporal_contrasts": temporal,
    "aromatic_leave_one_out": loo
}

for name in tables:

    assert not (
        OUT / f"{prefix}{name}.tsv"
    ).exists()

for name, table in tables.items():

    path = OUT / f"{prefix}{name}.tsv"

    table.to_csv(path, sep="\t", index=False)

    print("SAVED:", path, "ROWS:", len(table))

def show(x):

    print(x.to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}"
    ))

print("\n===== PRIMARY AROMATIC PACKING COMPARISONS =====")

show(comparisons[
    (comparisons.family == "primary") &
    (comparisons.period.isin([
        "0-80", "80-140", "140-170",
        "0-170", "160-170"
    ]))
])

print("\n===== FULL 170 NS SENSITIVITY ANALYSIS =====")

show(comparisons[
    (comparisons.family == "sensitivity") &
    (comparisons.period == "0-170")
])

print("\n===== FINAL 30 NS SENSITIVITY ANALYSIS =====")

show(comparisons[
    (comparisons.family == "sensitivity") &
    (comparisons.period == "140-170")
])

print("\n===== TEMPORAL CONTRASTS: AMG315 MINUS AEA =====")

show(temporal)

print("\n===== LEAVE-ONE-REPLICA-OUT SENSITIVITY =====")

show(loo[
    loo.period.isin([
        "0-170", "140-170", "160-170"
    ])
])

print("\n===== AEA R3 TEMPORAL AROMATIC GEOMETRY =====")

show(blocks[
    (blocks.ligand == "AEA") &
    (blocks.replica == "R3")
][[
    "start_ns",
    "end_ns",
    "centroid_A",
    "minimum_distance_A",
    "contact_4A_pct",
    "plane_angle_deg",
    "PHE200_chi1_deg_circmean",
    "TRP356_chi2_deg_circmean",
    "TRP356_chi2_deg_concentration"
]])

print("\nSTATUS: AROMATIC PACKING SUMMARY PASS")
