from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_conformational_coupling"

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

assert np.isfinite(
    data[columns].to_numpy()
).all()

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "0-170": (0, 170)
}

def normalize(x):

    x = np.asarray(x, dtype=float)

    x = x-x.mean(axis=0)

    norm = np.sqrt(
        np.sum(x*x, axis=0)
    )

    valid = norm > 1e-12

    result = np.zeros_like(x)

    result[:, valid] = (
        x[:, valid]/norm[valid]
    )

    return result, valid

def corr_matrix(x):

    a, va = normalize(x[ligand_metrics])
    b, vb = normalize(x[receptor_metrics])

    r = a.T @ b

    r[~va, :] = np.nan
    r[:, ~vb] = np.nan

    return r

def bh(p):

    p = np.asarray(p, dtype=float)

    result = np.full(len(p), np.nan)

    valid = np.isfinite(p)

    values = p[valid]

    if not len(values):
        return result

    order = np.argsort(values)

    q = (
        values[order]*len(values) /
        np.arange(1, len(values)+1)
    )

    q = np.minimum.accumulate(q[::-1])[::-1]

    adjusted = np.empty(len(values))

    adjusted[order] = np.minimum(q, 1)

    result[valid] = adjusted

    return result

sensitivity = []
permutations = []

for (ligand, replica), g in data.groupby(
    ["ligand", "replica"]
):

    g = g.sort_values("frame")

    assert len(g) == 17000

    assert np.array_equal(
        g.frame, np.arange(1, 17001)
    )

    assert np.array_equal(
        g.time_ps, g.frame*10
    )

    for period, (start, end) in periods.items():

        x = g[
            (g.time_ps > start*1000) &
            (g.time_ps <= end*1000)
        ].copy()

        ranks = x[columns].rank()

        for width in (1, 5, 10, 20):

            block = (
                (x.frame-1)//(width*100)
            )

            residual = ranks-ranks.groupby(
                block
            ).transform("mean")

            r = corr_matrix(residual)

            for i, lm in enumerate(ligand_metrics):

                for j, rm in enumerate(receptor_metrics):

                    sensitivity.append({
                        "ligand": ligand,
                        "replica": replica,
                        "period": period,
                        "block_ns": width,
                        "ligand_metric": lm,
                        "receptor_metric": rm,
                        "adjusted_r": r[i, j]
                    })

        if period not in ("0-170", "140-170"):
            continue

        # Circular shifts of rank series.
        # Test both unadjusted and block-adjusted
        # associations.

        for method in ("raw", "adjusted_10ns"):

            if method == "raw":

                values = ranks

            else:

                block = (x.frame-1)//1000

                values = ranks-ranks.groupby(
                    block
                ).transform("mean")

            a, va = normalize(
                values[ligand_metrics]
            )

            b, vb = normalize(
                values[receptor_metrics]
            )

            observed = a.T @ b

            n = len(values)

            # FFT calculates correlations for
            # all circular time shifts efficiently.

            fa = np.fft.rfft(a, axis=0)
            fb = np.fft.rfft(b, axis=0)

            # Exclude shifts less than 1 ns
            # from either end of the series.

            allowed = np.arange(100, n-99)

            for i, lm in enumerate(ligand_metrics):

                for j, rm in enumerate(receptor_metrics):

                    if not (va[i] and vb[j]):

                        obs = np.nan
                        p = np.nan
                        q95 = np.nan

                    else:

                        null = np.fft.irfft(
                            np.conj(fa[:, i]) *
                            fb[:, j],
                            n=n
                        )

                        obs = observed[i, j]

                        assert abs(
                            null[0]-obs
                        ) < 1e-10

                        absolute_null = np.abs(
                            null[allowed]
                        )

                        p = (
                            1+np.sum(
                                absolute_null >=
                                abs(obs)-1e-12
                            )
                        )/(1+len(allowed))

                        q95 = np.quantile(
                            absolute_null, 0.95
                        )

                    permutations.append({
                        "ligand": ligand,
                        "replica": replica,
                        "period": period,
                        "method": method,
                        "ligand_metric": lm,
                        "receptor_metric": rm,
                        "observed_r": obs,
                        "shift_null_p": p,
                        "null_abs_r_95pct": q95,
                        "eligible_shifts": len(allowed)
                    })

    print(
        ligand, replica,
        "SENSITIVITY PASS",
        flush=True
    )

sensitivity = pd.DataFrame(sensitivity)
permutations = pd.DataFrame(permutations)

assert len(sensitivity) == 9984
assert len(permutations) == 2496

permutations["BH_FDR"] = permutations.groupby(
    ["ligand", "replica", "period", "method"]
).shift_null_p.transform(bh)

# Validate 10-ns adjusted correlations against
# the completed Step 20A analysis.

previous = pd.read_csv(
    OUT / (
        PREFIX+"coupling_replica_correlations.tsv"
    ),
    sep="\t"
)

keys = [
    "ligand", "replica", "period",
    "ligand_metric", "receptor_metric"
]

check = sensitivity[
    sensitivity.block_ns == 10
].merge(
    previous[
        keys+["block_adjusted_rank_r"]
    ],
    on=keys,
    validate="one_to_one"
)

assert len(check) == 2496

assert np.allclose(
    check.adjusted_r,
    check.block_adjusted_rank_r,
    atol=1e-10,
    equal_nan=True
)

print("STEP 20A RECONSTRUCTION PASS")

group_keys = [
    "ligand",
    "period",
    "ligand_metric",
    "receptor_metric"
]

consensus = []

for key, g in sensitivity.groupby(group_keys):

    pivot = g.pivot(
        index="replica",
        columns="block_ns",
        values="adjusted_r"
    )

    assert pivot.shape == (3, 4)

    values = pivot.to_numpy()

    complete = np.isfinite(values).all()

    positive = complete and (values > 0).all()
    negative = complete and (values < 0).all()

    row = {
        **dict(zip(group_keys, key)),
        "all_12_informative": int(complete),
        "consistent_all_replicas_and_widths":
            int(positive or negative),
        "minimum_r":
            np.nanmin(values)
            if np.isfinite(values).any()
            else np.nan,
        "maximum_r":
            np.nanmax(values)
            if np.isfinite(values).any()
            else np.nan
    }

    for width in (1, 5, 10, 20):

        row[f"mean_r_{width}ns"] = (
            pivot[width].mean()
        )

    consensus.append(row)

consensus = pd.DataFrame(consensus)

null_consensus = []

for key, g in permutations.groupby(
    group_keys+["method"]
):

    valid = g.dropna(subset=["observed_r"])

    n = len(valid)

    values = valid.observed_r.to_numpy()

    consistent = n == 3 and (
        (values > 0).all() or
        (values < 0).all()
    )

    null_consensus.append({
        **dict(zip(group_keys+["method"], key)),
        "informative_replicas": n,
        "mean_r":
            values.mean() if n else np.nan,
        "consistent_direction": int(consistent),
        "replicas_shift_p_le_005":
            int((valid.shift_null_p <= 0.05).sum()),
        "replicas_FDR_le_005":
            int((valid.BH_FDR <= 0.05).sum())
    })

null_consensus = pd.DataFrame(null_consensus)

tables = {
    "coupling_block_sensitivity": sensitivity,
    "coupling_shift_null": permutations,
    "coupling_block_consensus": consensus,
    "coupling_shift_consensus": null_consensus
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

for ligand in ("AEA", "AMG315"):

    for period in ("0-170", "140-170"):

        print(
            "\n===== ROBUST BLOCK ASSOCIATIONS:",
            ligand, period, "====="
        )

        x = consensus[
            (consensus.ligand == ligand) &
            (consensus.period == period) &
            (
                consensus.
                consistent_all_replicas_and_widths == 1
            )
        ].copy()

        x["absolute_r"] = (
            x.mean_r_10ns.abs()
        )

        show(
            x.sort_values(
                "absolute_r",
                ascending=False
            ).head(15)
        )

        print(
            "\n===== SHIFT NULL CONSENSUS:",
            ligand, period, "====="
        )

        x = null_consensus[
            (null_consensus.ligand == ligand) &
            (null_consensus.period == period) &
            (
                null_consensus.
                consistent_direction == 1
            ) &
            (
                null_consensus.
                replicas_shift_p_le_005 >= 2
            )
        ].copy()

        show(
            x.sort_values(
                [
                    "replicas_FDR_le_005",
                    "replicas_shift_p_le_005"
                ],
                ascending=False
            )
        )

print("\nSTATUS: COUPLING SENSITIVITY PASS")
