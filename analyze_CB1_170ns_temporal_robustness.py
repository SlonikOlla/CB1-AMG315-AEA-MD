from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_temporal_robustness"
OUT.mkdir(parents=True, exist_ok=True)

PREFIX = "AMG315_AEA_170ns_"

data = pd.read_csv(
    ROOT / "extended_170ns_aromatic_packing" /
    (PREFIX+"rotamer_integrated_frames.tsv"),
    sep="\t"
)

assert len(data) == 102000

keys = ["ligand", "replica", "frame"]

assert not data.duplicated(keys).any()

assert np.array_equal(
    data.time_ps, data.frame*10
)

# Principal measurements from Steps 15-20.

linear = [
    "ligand_pose_RMSD_A",
    "ligand_centroid_displacement_A",
    "ligand_internal_RMSD_A",
    "centroid_A",
    "minimum_distance_A",
    "plane_angle_deg",
    "ARG214_ASP338_ionic_lock_min_A",
    "ARG214_CA_ALA342_CA_distance_A",
    "ASN393_CG_TYR397_OH_distance_A"
]

binary = [
    "contact_le_4A",
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383",
    "any_direct_hbond"
]

data["HIS178_SER383"] = (
    (data.HIS178 == 1) &
    (data.SER383 == 1)
).astype(int)

data["ILE267_LYS376"] = (
    (data.ILE267 == 1) &
    (data.LYS376 == 1)
).astype(int)

binary += [
    "HIS178_SER383",
    "ILE267_LYS376"
]

metrics = linear + binary

assert np.isfinite(
    data[metrics].to_numpy()
).all()

for metric in binary:

    assert set(data[metric].unique()) <= {0, 1}

# Cumulative and moving windows.

windows = []

for end in (
    20, 40, 60, 80, 90,
    110, 140, 150, 160, 170
):

    windows.append(
        ("cumulative", 0, end)
    )

for start in range(0, 141, 10):

    windows.append(
        ("moving30", start, start+30)
    )

rows = []

for (ligand, replica), g in data.groupby(
    ["ligand", "replica"]
):

    g = g.sort_values("frame")

    assert len(g) == 17000

    assert np.array_equal(
        g.frame, np.arange(1, 17001)
    )

    for kind, start, end in windows:

        x = g[
            (g.time_ps > start*1000) &
            (g.time_ps <= end*1000)
        ]

        assert len(x) == (end-start)*100

        for metric in metrics:

            scale = 100 if metric in binary else 1

            rows.append({
                "ligand": ligand,
                "replica": replica,
                "window_type": kind,
                "start_ns": start,
                "end_ns": end,
                "metric": metric,
                "frames": len(x),
                "value": scale*x[metric].mean()
            })

    print(ligand, replica, "TEMPORAL PASS")

replicas = pd.DataFrame(rows)

assert len(replicas) == (
    6*len(windows)*len(metrics)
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

comparisons = []

group_keys = [
    "window_type",
    "start_ns",
    "end_ns",
    "metric"
]

for key, g in replicas.groupby(group_keys):

    a = g.loc[
        g.ligand == "AMG315", "value"
    ].to_numpy()

    b = g.loc[
        g.ligand == "AEA", "value"
    ].to_numpy()

    assert len(a) == len(b) == 3

    delta = a.mean()-b.mean()

    comparisons.append({
        **dict(zip(group_keys, key)),
        "AMG315_mean": a.mean(),
        "AEA_mean": b.mean(),
        "AMG315_SD": a.std(ddof=1),
        "AEA_SD": b.std(ddof=1),
        "difference": delta,
        "exact_p": exact_p(a, b),
        "complete_separation": int(
            a.min() > b.max() or
            b.min() > a.max()
        )
    })

comparisons = pd.DataFrame(comparisons)

summary = []

for metric, g in comparisons.groupby("metric"):

    cumulative = g[
        g.window_type == "cumulative"
    ].set_index("end_ns")

    moving = g[
        g.window_type == "moving30"
    ].sort_values("end_ns")

    final = cumulative.loc[170, "difference"]

    late = moving[moving.start_ns >= 80]

    direction = np.sign(final)

    summary.append({
        "metric": metric,
        "difference_80ns":
            cumulative.loc[80, "difference"],
        "difference_110ns":
            cumulative.loc[110, "difference"],
        "difference_140ns":
            cumulative.loc[140, "difference"],
        "difference_170ns": final,
        "difference_final30ns":
            moving.iloc[-1].difference,
        "change_140to170":
            final-cumulative.loc[140, "difference"],
        "cumulative_windows_same_direction":
            int(
                (
                    np.sign(cumulative.difference)
                    == direction
                ).sum()
            ),
        "cumulative_windows_total":
            len(cumulative),
        "moving_windows_same_direction":
            int(
                (
                    np.sign(moving.difference)
                    == direction
                ).sum()
            ),
        "moving_windows_total":
            len(moving),
        "late_windows_same_direction":
            int(
                (
                    np.sign(late.difference)
                    == direction
                ).sum()
            ),
        "late_windows_total": len(late),
        "late_min_difference":
            late.difference.min(),
        "late_max_difference":
            late.difference.max(),
        "separation_170ns":
            cumulative.loc[
                170, "complete_separation"
            ],
        "separation_final30ns":
            moving.iloc[-1].complete_separation
    })

summary = pd.DataFrame(summary)

# Independent validation against completed
# aromatic packing and stability summaries.

checks = []

sources = [
    (
        "extended_170ns_aromatic_packing",
        "aromatic_comparisons",
        {
            "centroid_A": "centroid_A",
            "minimum_distance_A": "minimum_distance_A",
            "plane_angle_deg": "plane_angle_deg",
            "contact_le_4A": "contact_4A_pct"
        }
    ),
    (
        "extended_170ns_stability",
        "stability_comparisons",
        {
            "ligand_pose_RMSD_A":
                "ligand_pose_RMSD_A",
            "ligand_centroid_displacement_A":
                "ligand_centroid_displacement_A",
            "ligand_internal_RMSD_A":
                "ligand_internal_RMSD_A"
        }
    )
]

for folder, filename, mapping in sources:

    old = pd.read_csv(
        ROOT / folder /
        (PREFIX+filename+".tsv"),
        sep="\t"
    )

    # Validate the shared comparison schema.

    required = {
        "period", "metric", "difference"
    }

    if not required <= set(old.columns):

        print(
            "VALIDATION SCHEMA DIFFERENT:",
            filename, list(old.columns)
        )

        continue

    for new_metric, old_metric in mapping.items():

        for period, kind, start, end in [
            ("0-80", "cumulative", 0, 80),
            ("0-140", "cumulative", 0, 140),
            ("0-170", "cumulative", 0, 170),
            ("140-170", "moving30", 140, 170)
        ]:

            a = comparisons[
                (comparisons.metric == new_metric) &
                (comparisons.window_type == kind) &
                (comparisons.start_ns == start) &
                (comparisons.end_ns == end)
            ]

            b = old[
                (old.metric == old_metric) &
                (old.period == period)
            ]

            if len(b) != 1:

                print(
                    "VALIDATION LABEL NOT FOUND:",
                    filename, old_metric, period
                )

                continue

            assert len(a) == 1

            new = a.difference.iloc[0]
            previous = b.difference.iloc[0]

            error = abs(new-previous)

            assert error <= 1e-5, (
                new_metric, period,
                new, previous, error
            )

            checks.append({
                "metric": new_metric,
                "period": period,
                "new_difference": new,
                "previous_difference": previous,
                "absolute_error": error
            })

checks = pd.DataFrame(checks)

tables = {
    "temporal_replica_windows": replicas,
    "temporal_window_comparisons": comparisons,
    "temporal_robustness_summary": summary,
    "temporal_validation": checks
}

for name in tables:

    assert not (
        OUT / f"{PREFIX}{name}.tsv"
    ).exists()

for name, table in tables.items():

    table.to_csv(
        OUT / f"{PREFIX}{name}.tsv",
        sep="\t",
        index=False
    )

    print("SAVED:", name, "ROWS:", len(table))

def show(x):

    print(x.to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}"
    ))

print("\n===== TEMPORAL CONTRAST SUMMARY =====")

show(summary[[
    "metric",
    "difference_80ns",
    "difference_110ns",
    "difference_140ns",
    "difference_170ns",
    "difference_final30ns",
    "change_140to170"
]])

print("\n===== DIRECTIONAL ROBUSTNESS =====")

show(summary[[
    "metric",
    "cumulative_windows_same_direction",
    "cumulative_windows_total",
    "moving_windows_same_direction",
    "moving_windows_total",
    "late_windows_same_direction",
    "late_windows_total",
    "separation_170ns",
    "separation_final30ns"
]])

print("\n===== LATE WINDOW CONTRASTS =====")

show(summary[[
    "metric",
    "late_min_difference",
    "late_max_difference"
]])

print("\n===== VALIDATION =====")

print("Completed comparisons:", len(checks))

if len(checks):

    print(
        "Maximum absolute error:",
        checks.absolute_error.max()
    )

print("\nSTATUS: TEMPORAL ROBUSTNESS PASS")
