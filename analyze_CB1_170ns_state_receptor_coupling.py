from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_conformational_coupling"
PREFIX = "AMG315_AEA_170ns_"

keys = ["ligand", "replica", "frame"]

data = pd.read_csv(
    ROOT / "extended_170ns_aromatic_packing" /
    (PREFIX+"rotamer_integrated_frames.tsv"),
    sep="\t"
)

states = pd.read_csv(
    ROOT / "extended_170ns_pose_hbond_integration" /
    (PREFIX+"pose_hbond_frames.tsv"),
    sep="\t"
)

assert len(data) == 102000
assert len(states) == 204000
assert not data.duplicated(keys).any()

assert set(states.model) == {"pose", "internal"}

# Use ligand-only states to avoid circularity
# from receptor features included in expanded states.

for torsion in (
    "PHE200_chi1_deg",
    "TRP356_chi2_deg",
    "TYR397_chi1_deg"
):

    angle = np.radians(data[torsion])

    data[torsion+"_sin"] = np.sin(angle)
    data[torsion+"_cos"] = np.cos(angle)

metrics = [
    "centroid_A",
    "minimum_distance_A",
    "plane_angle_deg",
    "contact_le_4A",
    "ARG214_ASP338_ionic_lock_min_A",
    "ARG214_CA_ALA342_CA_distance_A",
    "ASN393_CG_TYR397_OH_distance_A",
    "PHE200_chi1_deg_sin",
    "PHE200_chi1_deg_cos",
    "TRP356_chi2_deg_sin",
    "TRP356_chi2_deg_cos",
    "TYR397_chi1_deg_sin",
    "TYR397_chi1_deg_cos"
]

assert np.isfinite(
    data[metrics].to_numpy()
).all()

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "0-170": (0, 170),
    "160-170": (160, 170)
}

resolutions = [
    "state", "state_k2",
    "state_k3", "state_k4"
]

occupancy = []
contrasts = []

for model in ("pose", "internal"):

    s = states[
        states.model == model
    ].copy()

    assert len(s) == 102000
    assert not s.duplicated(keys).any()

    merged = data[
        keys+["time_ps"]+metrics
    ].merge(
        s[keys+["time_ps"]+resolutions],
        on=keys,
        validate="one_to_one",
        suffixes=("", "_check")
    )

    assert len(merged) == 102000

    assert np.array_equal(
        merged.time_ps,
        merged.time_ps_check
    )

    assert merged[resolutions].notna().all().all()

    for (ligand, replica), g in merged.groupby(
        ["ligand", "replica"]
    ):

        g = g.sort_values("frame").copy()

        assert len(g) == 17000

        g["block"] = (g.frame-1)//1000

        for period, (start, end) in periods.items():

            x = g[
                (g.time_ps > start*1000) &
                (g.time_ps <= end*1000)
            ].copy()

            assert len(x) == (end-start)*100

            for resolution in resolutions:

                for state in sorted(
                    x[resolution].unique()
                ):

                    inside = x[resolution] == state

                    n_in = int(inside.sum())
                    n_out = int((~inside).sum())

                    occupancy.append({
                        "ligand": ligand,
                        "replica": replica,
                        "model": model,
                        "resolution": resolution,
                        "period": period,
                        "state": state,
                        "state_frames": n_in,
                        "other_frames": n_out,
                        "occupancy_pct":
                            100*n_in/len(x)
                    })

                    # Require at least 100 sampled
                    # frames in each comparison group.

                    if min(n_in, n_out) < 100:
                        continue

                    # Within-block comparisons:
                    # require >=20 frames in both
                    # groups within the same block.

                    blocks = []

                    for block, b in x.groupby("block"):

                        mask = b[resolution] == state

                        na = int(mask.sum())
                        nb = int((~mask).sum())

                        if min(na, nb) < 20:
                            continue

                        delta = (
                            b.loc[mask, metrics].mean() -
                            b.loc[~mask, metrics].mean()
                        )

                        blocks.append(delta)

                    for metric in metrics:

                        scale = (
                            100 if metric == "contact_le_4A"
                            else 1
                        )

                        a = x.loc[inside, metric].mean()
                        b = x.loc[~inside, metric].mean()

                        adjusted = [
                            z[metric]*scale
                            for z in blocks
                        ]

                        contrasts.append({
                            "ligand": ligand,
                            "replica": replica,
                            "model": model,
                            "resolution": resolution,
                            "period": period,
                            "state": state,
                            "metric": metric,
                            "state_frames": n_in,
                            "other_frames": n_out,
                            "state_mean": a*scale,
                            "other_mean": b*scale,
                            "raw_difference": (a-b)*scale,
                            "informative_blocks": len(blocks),
                            "within_block_difference":
                                np.mean(adjusted)
                                if adjusted else np.nan,
                            "positive_blocks":
                                sum(v > 0 for v in adjusted),
                            "negative_blocks":
                                sum(v < 0 for v in adjusted)
                        })

        print(
            ligand, replica, model,
            "STATE COUPLING PASS"
        )

occupancy = pd.DataFrame(occupancy)
contrasts = pd.DataFrame(contrasts)

consensus = []

group_keys = [
    "ligand",
    "model",
    "resolution",
    "period",
    "state",
    "metric"
]

for key, g in contrasts.groupby(group_keys):

    for method in (
        "raw_difference",
        "within_block_difference"
    ):

        z = g.copy()

        # Require at least two informative
        # blocks for adjusted replica estimates.

        if method == "within_block_difference":

            z = z[z.informative_blocks >= 2]

        values = z[method].dropna().to_numpy()

        n = len(values)

        consensus.append({
            **dict(zip(group_keys, key)),
            "method": method,
            "informative_replicas": n,
            "mean_difference":
                values.mean() if n else np.nan,
            "minimum_difference":
                values.min() if n else np.nan,
            "maximum_difference":
                values.max() if n else np.nan,
            "positive_replicas":
                int((values > 0).sum()),
            "negative_replicas":
                int((values < 0).sum()),
            "consistent_direction": int(
                n >= 2 and (
                    (values > 0).all() or
                    (values < 0).all()
                )
            )
        })

consensus = pd.DataFrame(consensus)

tables = {
    "state_receptor_occupancy": occupancy,
    "state_receptor_replica_contrasts": contrasts,
    "state_receptor_consensus": consensus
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

focus = [
    "centroid_A",
    "minimum_distance_A",
    "plane_angle_deg",
    "contact_le_4A",
    "ARG214_ASP338_ionic_lock_min_A",
    "ARG214_CA_ALA342_CA_distance_A",
    "ASN393_CG_TYR397_OH_distance_A"
]

for ligand in ("AEA", "AMG315"):

    for model in ("pose", "internal"):

        print(
            "\n===== SELECTED STATES:",
            ligand, model, "====="
        )

        x = consensus[
            (consensus.ligand == ligand) &
            (consensus.model == model) &
            (consensus.resolution == "state") &
            (consensus.period == "0-170") &
            (consensus.metric.isin(focus)) &
            (consensus.consistent_direction == 1)
        ]

        show(x[[
            "state",
            "metric",
            "method",
            "informative_replicas",
            "mean_difference",
            "minimum_difference",
            "maximum_difference"
        ]])

print("\n===== SENSITIVITY SUMMARY =====")

x = consensus[
    (consensus.period == "0-170") &
    (consensus.consistent_direction == 1)
]

show(
    x.groupby([
        "ligand",
        "model",
        "resolution",
        "method",
        "informative_replicas"
    ]).size().reset_index(
        name="consistent_associations"
    )
)

print("\n===== THREE-REPLICA ADJUSTED ASSOCIATIONS =====")

show(consensus[
    (consensus.period == "0-170") &
    (consensus.resolution == "state") &
    (consensus.method == "within_block_difference") &
    (consensus.informative_replicas == 3) &
    (consensus.consistent_direction == 1)
])

print("\nSTATUS: STATE RECEPTOR COUPLING PASS")
