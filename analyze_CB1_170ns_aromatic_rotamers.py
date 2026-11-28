from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_aromatic_packing"
PREFIX = "AMG315_AEA_170ns_"

def read(folder, filename):

    return pd.read_csv(
        ROOT / folder / filename,
        sep="\t"
    )

keys = ["ligand", "replica", "frame"]

data = read(
    "extended_170ns_aromatic_packing",
    PREFIX+"aromatic_frame_metrics.tsv"
)

stability = read(
    "extended_170ns_stability",
    PREFIX+"stability_frame_metrics.tsv"
)

switches = read(
    "extended_170ns_microswitches",
    PREFIX+"microswitch_frame_metrics.tsv"
)

network = read(
    "extended_170ns_hbonds",
    PREFIX+"network_frames.tsv"
)

pose = read(
    "extended_170ns_pose_hbond_integration",
    PREFIX+"pose_hbond_frames.tsv"
)

print("POSE MODELS:", pose.model.unique())

assert len(data) == 102000

def join(base, other, columns):

    assert len(other) == 102000

    assert not other.duplicated(keys).any()

    merged = base.merge(
        other[keys+["time_ps"]+columns],
        on=keys,
        how="left",
        validate="one_to_one",
        suffixes=("", "_check")
    )

    assert len(merged) == len(base)

    assert np.array_equal(
        merged.time_ps,
        merged.time_ps_check
    )

    assert merged[columns].notna().all().all()

    return merged.drop(columns="time_ps_check")

data = join(data, stability, [
    "ligand_pose_RMSD_A",
    "ligand_centroid_displacement_A",
    "ligand_internal_RMSD_A"
])

data = join(data, switches, [
    "ARG214_ASP338_ionic_lock_min_A",
    "ARG214_CA_ALA342_CA_distance_A",
    "ASN393_CG_TYR397_OH_distance_A",
    "TYR397_chi1_deg"
])

data = join(data, network, [
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383",
    "any_direct_hbond",
    "network_state"
])

for model in pose.model.unique():

    p = pose[pose.model == model].copy()

    name = str(model)+"_state"

    p = p.rename(columns={"state": name})

    data = join(data, p, [name])

print("ALL FRAME JOINS PASS")

def angular_distance(x, center):

    return np.abs(
        (x-center+180) % 360-180
    )

def classify(x, width):

    normal = angular_distance(x, 100) <= width

    alternate = angular_distance(x, -15) <= width

    assert not (normal & alternate).any()

    return np.select(
        [normal, alternate],
        ["canonical_region", "alternative_region"],
        default="intermediate"
    )

for width in (30, 45, 50):

    data[f"rotamer_{width}"] = classify(
        data.TRP356_chi2_deg.to_numpy(),
        width
    )

data = data.sort_values(keys).reset_index(drop=True)

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "0-170": (0, 170),
    "160-170": (160, 170)
}

metrics = [
    "centroid_A",
    "minimum_distance_A",
    "plane_angle_deg",
    "contact_le_4A",
    "ligand_pose_RMSD_A",
    "ligand_centroid_displacement_A",
    "ligand_internal_RMSD_A",
    "ARG214_ASP338_ionic_lock_min_A",
    "ARG214_CA_ALA342_CA_distance_A",
    "ASN393_CG_TYR397_OH_distance_A",
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383",
    "any_direct_hbond"
]

binary = {
    "contact_le_4A",
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383",
    "any_direct_hbond"
}

occupancy = []
runs = []
conditioned = []
contrasts = []
state_rows = []
windows = []

for (ligand, replica), g in data.groupby(
    ["ligand", "replica"]
):

    g = g.sort_values("frame").reset_index(drop=True)

    assert len(g) == 17000

    assert np.array_equal(
        g.frame, np.arange(1, 17001)
    )

    for width in (30, 45, 50):

        col = f"rotamer_{width}"

        for period, (start, end) in periods.items():

            x = g[
                (g.time_ps > start*1000) &
                (g.time_ps <= end*1000)
            ]

            for state in (
                "canonical_region",
                "alternative_region",
                "intermediate"
            ):

                n = (x[col] == state).sum()

                occupancy.append({
                    "ligand": ligand,
                    "replica": replica,
                    "period": period,
                    "width_deg": width,
                    "rotamer": state,
                    "frames": n,
                    "occupancy_pct": 100*n/len(x)
                })

    labels = g.rotamer_45.to_numpy()

    edges = np.r_[
        0,
        np.flatnonzero(
            labels[1:] != labels[:-1]
        )+1,
        len(g)
    ]

    for i, j in zip(edges[:-1], edges[1:]):

        runs.append({
            "ligand": ligand,
            "replica": replica,
            "rotamer": labels[i],
            "first_frame": g.frame.iloc[i],
            "last_frame": g.frame.iloc[j-1],
            "first_sample_ns": g.time_ps.iloc[i]/1000,
            "last_sample_ns": g.time_ps.iloc[j-1]/1000,
            "sampled_frames": j-i,
            "sampled_duration_ns": (j-i)*0.01,
            "boundary_run": int(i == 0 or j == len(g))
        })

    for period, (start, end) in periods.items():

        x = g[
            (g.time_ps > start*1000) &
            (g.time_ps <= end*1000)
        ]

        for state, y in x.groupby("rotamer_45"):

            row = {
                "ligand": ligand,
                "replica": replica,
                "period": period,
                "rotamer": state,
                "frames": len(y)
            }

            for metric in metrics:

                scale = 100 if metric in binary else 1

                row[metric] = scale*y[metric].mean()

            conditioned.append(row)

            state_columns = [
                c for c in y.columns
                if c.endswith("_state")
            ]

            for column in state_columns:

                for label, n in y[column].value_counts().items():

                    state_rows.append({
                        "ligand": ligand,
                        "replica": replica,
                        "period": period,
                        "rotamer": state,
                        "state_model": column,
                        "state": label,
                        "frames": n,
                        "conditional_pct": 100*n/len(y)
                    })

        a = x[x.rotamer_45 == "alternative_region"]
        b = x[x.rotamer_45 == "canonical_region"]

        if len(a) >= 100 and len(b) >= 100:

            for metric in metrics:

                scale = 100 if metric in binary else 1

                contrasts.append({
                    "ligand": ligand,
                    "replica": replica,
                    "period": period,
                    "metric": metric,
                    "alternative_frames": len(a),
                    "canonical_frames": len(b),
                    "alternative_mean": scale*a[metric].mean(),
                    "canonical_mean": scale*b[metric].mean(),
                    "difference": scale*(
                        a[metric].mean()-b[metric].mean()
                    )
                })

    # One-nanosecond windows for the transition region.
    if ligand == "AEA" and replica == "R3":

        for start in range(100, 170):

            x = g[
                (g.time_ps > start*1000) &
                (g.time_ps <= (start+1)*1000)
            ]

            assert len(x) == 100

            row = {
                "start_ns": start,
                "end_ns": start+1,
                "alternative_pct": 100*(
                    x.rotamer_45 == "alternative_region"
                ).mean(),
                "canonical_pct": 100*(
                    x.rotamer_45 == "canonical_region"
                ).mean()
            }

            for metric in metrics:

                scale = 100 if metric in binary else 1

                row[metric] = scale*x[metric].mean()

            for torsion in (
                "PHE200_chi1_deg",
                "TRP356_chi2_deg"
            ):

                z = np.exp(
                    1j*np.radians(x[torsion])
                ).mean()

                row[torsion+"_circmean"] = (
                    np.degrees(np.angle(z))
                )

                row[torsion+"_concentration"] = abs(z)

            windows.append(row)

occupancy = pd.DataFrame(occupancy)
runs = pd.DataFrame(runs)
conditioned = pd.DataFrame(conditioned)
contrasts = pd.DataFrame(contrasts)
state_rows = pd.DataFrame(state_rows)
windows = pd.DataFrame(windows)

tables = {
    "rotamer_integrated_frames": data,
    "rotamer_occupancy": occupancy,
    "rotamer_sampled_runs": runs,
    "rotamer_conditioned_metrics": conditioned,
    "rotamer_within_replica_contrasts": contrasts,
    "rotamer_conditioned_states": state_rows,
    "AEA_R3_transition_1ns": windows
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

print("\n===== ALTERNATIVE ROTAMER OCCUPANCY =====")

show(occupancy[
    (occupancy.rotamer == "alternative_region") &
    (occupancy.period.isin(["0-170", "140-170"]))
])

print("\n===== LONGEST ALTERNATIVE ROTAMER RUNS =====")

show(
    runs[
        runs.rotamer == "alternative_region"
    ].sort_values(
        "sampled_frames",
        ascending=False
    ).head(20)
)

print("\n===== AEA R3 ROTAMER CONTRASTS =====")

if not contrasts.empty:

    show(contrasts[
        (contrasts.ligand == "AEA") &
        (contrasts.replica == "R3") &
        (contrasts.period == "0-170")
    ])

print("\n===== AEA R3 TRANSITION WINDOWS =====")

show(windows[
    windows.start_ns.between(125, 145)
][[
    "start_ns",
    "end_ns",
    "alternative_pct",
    "canonical_pct",
    "centroid_A",
    "minimum_distance_A",
    "plane_angle_deg",
    "ligand_pose_RMSD_A",
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383",
    "TRP356_chi2_deg_circmean"
]])

print("\n===== AEA R3 ROTAMER-STATE ASSOCIATIONS =====")

show(state_rows[
    (state_rows.ligand == "AEA") &
    (state_rows.replica == "R3") &
    (state_rows.period == "0-170")
])

print("\nSTATUS: ROTAMER INTEGRATION PASS")
