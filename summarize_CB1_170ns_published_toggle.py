from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_experimental_comparison"
)

P = "AMG315_AEA_170ns_"

metric = "W356_CB_C386_CA_distance_A"

periods = {
    "0-80": (0, 80),
    "80-140": (80, 140),
    "140-170": (140, 170),
    "80-170": (80, 170),
    "0-170": (0, 170),
    "160-170": (160, 170)
}

rows = []
frames = []

for ligand in ("AEA", "AMG315"):

    for replica in ("R1", "R2", "R3"):

        path = OUT / (
            f"{ligand}_{replica}_170ns_published_toggle.tsv"
        )

        assert path.is_file(), path

        g = pd.read_csv(path, sep="\t")

        assert len(g) == 17000
        assert (g.ligand == ligand).all()
        assert (g.replica == replica).all()

        assert np.array_equal(
            g.frame, np.arange(1, 17001)
        )

        assert np.array_equal(
            g.time_ps, g.frame*10
        )

        assert np.isfinite(g[metric]).all()
        assert (g[metric] > 0).all()

        assert np.array_equal(
            g.published_active_like,
            (g[metric] > 6.7).astype(int)
        )

        frames.append(g)

        for period, (start, end) in periods.items():

            x = g[
                (g.time_ps > start*1000) &
                (g.time_ps <= end*1000)
            ]

            assert len(x) == (end-start)*100

            for interval in (10, 1000):

                z = x[x.time_ps % interval == 0]

                assert len(z) == (
                    (end-start)*1000//interval
                )

                rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "period": period,
                    "sampling_ps": interval,
                    "frames": len(z),
                    "mean_distance_A": z[metric].mean(),
                    "median_distance_A": z[metric].median(),
                    "active_like_pct":
                        100*z.published_active_like.mean()
                })

        print(ligand, replica, "VALIDATION PASS")

replicas = pd.DataFrame(rows)

assert len(replicas) == 72

combined = pd.concat(frames, ignore_index=True)

assert len(combined) == 102000

assert not combined.duplicated(
    ["ligand", "replica", "frame"]
).any()

comparisons = []

for (period, interval), g in replicas.groupby(
    ["period", "sampling_ps"]
):

    a = g[g.ligand == "AMG315"]
    b = g[g.ligand == "AEA"]

    assert len(a) == len(b) == 3

    for measurement in (
        "mean_distance_A",
        "active_like_pct"
    ):

        av = a[measurement].to_numpy()
        bv = b[measurement].to_numpy()

        comparisons.append({
            "period": period,
            "sampling_ps": interval,
            "metric": measurement,
            "AMG315_mean": av.mean(),
            "AEA_mean": bv.mean(),
            "difference": av.mean()-bv.mean(),
            "AMG315_SD": av.std(ddof=1),
            "AEA_SD": bv.std(ddof=1),
            "complete_separation": int(
                av.min() > bv.max() or
                bv.min() > av.max()
            )
        })

comparisons = pd.DataFrame(comparisons)

# Integrate the new measurement with the previously
# validated TRP356 rotamer analysis.

aromatic = pd.read_csv(
    OUT.parent / "extended_170ns_aromatic_packing" /
    (P+"rotamer_integrated_frames.tsv"),
    sep="\t"
)

keys = ["ligand", "replica", "frame"]

integrated = combined.merge(
    aromatic[
        keys+[
            "time_ps",
            "TRP356_chi2_deg",
            "rotamer_45",
            "centroid_A",
            "minimum_distance_A"
        ]
    ],
    on=keys,
    validate="one_to_one",
    suffixes=("", "_check")
)

assert len(integrated) == 102000

assert np.array_equal(
    integrated.time_ps,
    integrated.time_ps_check
)

rotamers = integrated.groupby(
    ["ligand", "replica", "rotamer_45"]
).agg(
    frames=(metric, "size"),
    mean_distance_A=(metric, "mean"),
    active_like_fraction=("published_active_like", "mean")
).reset_index()

rotamers["active_like_pct"] = (
    100*rotamers.pop("active_like_fraction")
)

tables = {
    "published_toggle_frames": combined,
    "published_toggle_replica_summary": replicas,
    "published_toggle_comparisons": comparisons,
    "published_toggle_rotamer_integration": rotamers
}

for name, table in tables.items():

    path = OUT / (P+name+".tsv")

    assert not path.exists(), path

    table.to_csv(path, sep=chr(9), index=False)

    print("SAVED:", name, "ROWS:", len(table))

def show(x):

    print(x.to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}"
    ))

print("\n===== FULL 170 NS: REPLICA VALUES =====")

show(replicas[replicas.period == "0-170"])

print("\n===== FINAL 30 NS: REPLICA VALUES =====")

show(replicas[replicas.period == "140-170"])

print("\n===== TEMPORAL COMPARISONS =====")

show(comparisons[
    comparisons.metric == "active_like_pct"
])

print("\n===== ROTAMER INTEGRATION =====")

show(rotamers)

print("\nSTATUS: PUBLISHED TOGGLE COMPARISON PASS")
