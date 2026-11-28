from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_conformational_coupling"
OUT.mkdir(parents=True, exist_ok=True)

PREFIX = "AMG315_AEA_170ns_"

data = pd.read_csv(
    ROOT / "extended_170ns_aromatic_packing" /
    (PREFIX+"rotamer_integrated_frames.tsv"),
    sep="\t"
)

assert len(data) == 102000

assert not data.duplicated(
    ["ligand", "replica", "frame"]
).any()

assert np.array_equal(
    data.time_ps, data.frame*10
)

# Represent torsions using sine and cosine
# rather than treating angles as linear values.

for torsion in (
    "PHE200_chi1_deg",
    "TRP356_chi2_deg",
    "TYR397_chi1_deg"
):

    angle = np.radians(data[torsion])

    data[torsion+"_sin"] = np.sin(angle)
    data[torsion+"_cos"] = np.cos(angle)

ligand_metrics = [
    "ligand_pose_RMSD_A",
    "ligand_centroid_displacement_A",
    "ligand_internal_RMSD_A",
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383",
    "any_direct_hbond"
]

receptor_metrics = [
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

columns = ligand_metrics + receptor_metrics

assert data[columns].notna().all().all()

assert np.isfinite(
    data[columns].to_numpy()
).all()

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "80-170": (80, 170),
    "0-170": (0, 170),
    "160-170": (160, 170)
}

rows = []
block_rows = []

def correlation(x, y):

    if np.std(x) < 1e-12:
        return np.nan

    if np.std(y) < 1e-12:
        return np.nan

    return np.corrcoef(x, y)[0, 1]

for (ligand, replica), g in data.groupby(
    ["ligand", "replica"]
):

    g = g.sort_values("frame").copy()

    assert len(g) == 17000

    assert np.array_equal(
        g.frame, np.arange(1, 17001)
    )

    g["block"] = (g.frame-1)//1000

    for period, (start, end) in periods.items():

        x = g[
            (g.time_ps > start*1000) &
            (g.time_ps <= end*1000)
        ].copy()

        assert len(x) == (end-start)*100

        ranks = x[columns].rank()

        # Remove block-level means from ranks.
        residual = ranks - ranks.groupby(
            x.block
        ).transform("mean")

        for lm in ligand_metrics:

            for rm in receptor_metrics:

                raw = correlation(
                    ranks[lm], ranks[rm]
                )

                adjusted = correlation(
                    residual[lm], residual[rm]
                )

                rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "period": period,
                    "ligand_metric": lm,
                    "receptor_metric": rm,
                    "frames": len(x),
                    "spearman_rho": raw,
                    "block_adjusted_rank_r": adjusted
                })

    for block, x in g.groupby("block"):

        assert len(x) == 1000

        ranks = x[columns].rank()

        for lm in ligand_metrics:

            for rm in receptor_metrics:

                block_rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "start_ns": block*10,
                    "end_ns": (block+1)*10,
                    "ligand_metric": lm,
                    "receptor_metric": rm,
                    "spearman_rho": correlation(
                        ranks[lm], ranks[rm]
                    )
                })

    print(ligand, replica, "COUPLING PASS")

replicas = pd.DataFrame(rows)
blocks = pd.DataFrame(block_rows)

assert len(replicas) == 3744
assert len(blocks) == 10608

consensus = []

group_columns = [
    "ligand",
    "period",
    "ligand_metric",
    "receptor_metric"
]

for key, g in replicas.groupby(group_columns):

    for method in (
        "spearman_rho",
        "block_adjusted_rank_r"
    ):

        for subset in ("all", "exclude_R3"):

            x = g.copy()

            if subset == "exclude_R3":
                x = x[x.replica != "R3"]

            values = x[method].dropna().to_numpy()

            n = len(values)

            consensus.append({
                **dict(zip(group_columns, key)),
                "method": method,
                "replica_subset": subset,
                "informative_replicas": n,
                "mean_r": (
                    values.mean() if n else np.nan
                ),
                "minimum_r": (
                    values.min() if n else np.nan
                ),
                "maximum_r": (
                    values.max() if n else np.nan
                ),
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
    "coupling_replica_correlations": replicas,
    "coupling_10ns_correlations": blocks,
    "coupling_replica_consensus": consensus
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

def strongest(ligand, period, method, subset):

    x = consensus[
        (consensus.ligand == ligand) &
        (consensus.period == period) &
        (consensus.method == method) &
        (consensus.replica_subset == subset) &
        (consensus.consistent_direction == 1) &
        (
            consensus.informative_replicas ==
            (3 if subset == "all" else 2)
        )
    ].copy()

    x["absolute_r"] = x.mean_r.abs()

    x = x.sort_values(
        "absolute_r", ascending=False
    ).head(15)

    print(x[[
        "ligand_metric",
        "receptor_metric",
        "informative_replicas",
        "mean_r",
        "minimum_r",
        "maximum_r"
    ]].to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}"
    ))

for ligand in ("AEA", "AMG315"):

    for method in (
        "spearman_rho",
        "block_adjusted_rank_r"
    ):

        print(
            "\n===== FULL 170 NS:",
            ligand, method, "====="
        )

        strongest(
            ligand, "0-170", method, "all"
        )

    print(
        "\n===== FINAL 30 NS:",
        ligand, "BLOCK ADJUSTED ====="
    )

    strongest(
        ligand, "140-170",
        "block_adjusted_rank_r", "all"
    )

print("\n===== AEA WITHOUT R3 =====")

strongest(
    "AEA", "0-170",
    "block_adjusted_rank_r", "exclude_R3"
)

print("\nSTATUS: CONFORMATIONAL COUPLING PASS")
