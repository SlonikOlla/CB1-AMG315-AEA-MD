from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

SRC = ROOT / "extended_170ns_pose_features"

OUT = ROOT / "extended_170ns_pose_dispersion"
OUT.mkdir(parents=True, exist_ok=True)

periods = {
    "0-80": (0, 8000),
    "80-140": (8000, 14000),
    "140-170": (14000, 17000),
    "80-170": (8000, 17000),
    "0-140": (0, 14000),
    "0-170": (0, 17000),
    "160-170": (16000, 17000)
}

rows = []
atom_rows = []
torsion_rows = []
block_rows = []
between_rows = []

def dispersion(x):
    centered = x - x.mean(axis=0)
    return np.sqrt(
        np.mean(np.sum(centered**2, axis=-1))
    )

def calculate(pose, internal, torsion, distances):

    centroid = pose.mean(axis=1)

    circular_r = np.linalg.norm(
        torsion.mean(axis=0),
        axis=1
    )

    circular_r = np.clip(circular_r, 0, 1)

    return {
        "pose_dispersion_A":
            10 * dispersion(pose),

        "internal_dispersion_A":
            10 * dispersion(internal),

        "centroid_dispersion_A":
            10 * dispersion(centroid),

        "intramolecular_distance_dispersion_A":
            10 * np.sqrt(
                np.mean(distances.var(axis=0))
            ),

        "mean_torsional_circular_variance":
            np.mean(1-circular_r)
    }

for ligand in ("AEA", "AMG315"):

    n_atoms = 25 if ligand == "AEA" else 27
    n_features = 126 if ligand == "AEA" else 132

    pair_i, pair_j = np.triu_indices(
        n_atoms, k=1
    )

    all_pose = {}
    all_internal = {}

    for replica in ("R1", "R2", "R3"):

        prefix = SRC / f"{ligand}_{replica}_170ns"

        with np.load(
            f"{prefix}_features.npz"
        ) as z:

            features = z["features"]
            internal = z["internal_coordinates"]
            names = z["feature_names"]
            atoms = z["ligand_atom_names"]
            frame = z["frame"]
            time = z["time_ps"]

        assert features.shape == (
            17000, n_features
        )

        assert internal.shape == (
            17000, n_atoms, 3
        )

        assert np.isfinite(features).all()
        assert np.isfinite(internal).all()

        assert np.array_equal(
            frame, np.arange(1, 17001)
        )

        assert np.array_equal(
            time, frame*10
        )

        n_cart = 3*n_atoms

        pose = features[:, :n_cart].reshape(
            -1, n_atoms, 3
        )

        torsion = features[
            :, n_cart:n_cart+42
        ].reshape(-1, 21, 2)

        assert np.allclose(
            np.linalg.norm(torsion, axis=2),
            1,
            atol=1e-6
        )

        assert all(
            str(x).startswith("ligand_")
            for x in names[:n_cart]
        )

        assert all(
            str(x).startswith("torsion_")
            for x in names[n_cart:n_cart+42]
        )

        distances = np.linalg.norm(
            pose[:, pair_i] - pose[:, pair_j],
            axis=2
        )

        internal_distances = np.linalg.norm(
            internal[:, pair_i] -
            internal[:, pair_j],
            axis=2
        )

        # Rigid alignment must preserve all
        # intramolecular distances.
        max_difference = np.max(
            np.abs(distances-internal_distances)
        )

        assert max_difference < 1e-5

        all_pose[replica] = pose
        all_internal[replica] = internal

        for period, (start, end) in periods.items():

            p = pose[start:end]
            q = internal[start:end]
            t = torsion[start:end]
            d = distances[start:end]

            metrics = calculate(p, q, t, d)

            rows.append({
                "ligand": ligand,
                "replica": replica,
                "period": period,
                "frames": end-start,
                **metrics
            })

            pose_atom_rmsf = 10*np.sqrt(
                np.mean(
                    np.sum(
                        (p-p.mean(axis=0))**2,
                        axis=2
                    ),
                    axis=0
                )
            )

            internal_atom_rmsf = 10*np.sqrt(
                np.mean(
                    np.sum(
                        (q-q.mean(axis=0))**2,
                        axis=2
                    ),
                    axis=0
                )
            )

            for i, atom in enumerate(atoms):

                atom_rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "period": period,
                    "atom": atom,
                    "pose_RMSF_A":
                        pose_atom_rmsf[i],
                    "internal_RMSF_A":
                        internal_atom_rmsf[i]
                })

            resultant = np.clip(
                np.linalg.norm(
                    t.mean(axis=0), axis=1
                ),
                0, 1
            )

            for i, r in enumerate(resultant):

                torsion_rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "period": period,
                    "torsion": i+1,
                    "resultant_length": r,
                    "circular_variance": 1-r
                })

        for start in range(0, 17000, 1000):

            end = start+1000

            block_rows.append({
                "ligand": ligand,
                "replica": replica,
                "start_ns": start/100,
                "end_ns": end/100,
                **calculate(
                    pose[start:end],
                    internal[start:end],
                    torsion[start:end],
                    distances[start:end]
                )
            })

        print(
            ligand, replica,
            "PASS",
            "maximum internal distance discrepancy:",
            max_difference
        )

    # Decompose pooled coordinate variance into
    # within-replica and between-replica components.
    for period, (start, end) in periods.items():

        for label, dataset in (
            ("pose", all_pose),
            ("internal", all_internal)
        ):

            arrays = [
                dataset[r][start:end]
                for r in ("R1", "R2", "R3")
            ]

            means = np.stack([
                x.mean(axis=0)
                for x in arrays
            ])

            within = np.mean([
                dispersion(x)**2
                for x in arrays
            ])

            between = dispersion(means)**2

            total = dispersion(
                np.concatenate(arrays, axis=0)
            )**2

            assert np.isclose(
                total, within+between,
                atol=1e-8,
                rtol=1e-5
            )

            between_rows.append({
                "ligand": ligand,
                "period": period,
                "coordinate_type": label,
                "within_replica_variance_A2":
                    100*within,
                "between_replica_variance_A2":
                    100*between,
                "total_variance_A2":
                    100*total,
                "between_replica_fraction_pct":
                    100*between/total
            })

summary = pd.DataFrame(rows)
atoms = pd.DataFrame(atom_rows)
torsions = pd.DataFrame(torsion_rows)
blocks = pd.DataFrame(block_rows)
between = pd.DataFrame(between_rows)

assert len(summary) == 42
assert len(atoms) == 1092
assert len(torsions) == 882
assert len(blocks) == 102
assert len(between) == 28

metrics = [
    "pose_dispersion_A",
    "internal_dispersion_A",
    "centroid_dispersion_A",
    "intramolecular_distance_dispersion_A",
    "mean_torsional_circular_variance"
]

def exact_test(a, b):

    x = np.r_[a, b]

    observed = abs(a.mean()-b.mean())

    null = []

    for idx in combinations(range(6), 3):

        mask = np.zeros(6, dtype=bool)
        mask[list(idx)] = True

        null.append(
            abs(
                x[mask].mean() -
                x[~mask].mean()
            )
        )

    return np.mean(
        np.asarray(null) >= observed-1e-12
    )

comparison_rows = []

for period in periods:

    g = summary[summary.period == period]

    for metric in metrics:

        a = g.loc[
            g.ligand == "AMG315", metric
        ].to_numpy()

        b = g.loc[
            g.ligand == "AEA", metric
        ].to_numpy()

        assert len(a) == len(b) == 3

        comparison_rows.append({
            "period": period,
            "metric": metric,
            "AMG315_mean": a.mean(),
            "AEA_mean": b.mean(),
            "difference": a.mean()-b.mean(),
            "AMG315_reduction_pct":
                100*(b.mean()-a.mean())/b.mean(),
            "AMG315_SD": a.std(ddof=1),
            "AEA_SD": b.std(ddof=1),
            "exact_p": exact_test(a, b),
            "complete_separation": int(
                a.max() < b.min() or
                b.max() < a.min()
            )
        })

comparisons = pd.DataFrame(comparison_rows)

def bh(p):

    p = np.asarray(p)
    order = np.argsort(p)

    q = p[order]*len(p)/np.arange(
        1, len(p)+1
    )

    q = np.minimum.accumulate(q[::-1])[::-1]

    result = np.empty(len(p))
    result[order] = np.minimum(q, 1)

    return result

comparisons["BH_FDR"] = (
    comparisons.groupby("period")
    .exact_p.transform(bh)
)

temporal = comparisons.pivot(
    index="metric",
    columns="period",
    values="difference"
).reset_index()

tables = {
    "dispersion_replica_summary": summary,
    "dispersion_atom_RMSF": atoms,
    "dispersion_torsions": torsions,
    "dispersion_10ns_blocks": blocks,
    "dispersion_variance_decomposition": between,
    "dispersion_comparisons": comparisons,
    "dispersion_temporal_contrasts": temporal
}

for name in tables:

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    assert not path.exists(), path

for name, table in tables.items():

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    table.to_csv(path, sep="\t", index=False)

    print("SAVED:", path, "ROWS:", len(table))

def show(table):
    print(
        table.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )

print("\n===== FULL 170 NS REPLICA DISPERSION =====")

show(summary[summary.period == "0-170"])

print("\n===== FINAL 30 NS REPLICA DISPERSION =====")

show(summary[summary.period == "140-170"])

print("\n===== FULL 170 NS COMPARISONS =====")

show(comparisons[comparisons.period == "0-170"])

print("\n===== FINAL 30 NS COMPARISONS =====")

show(comparisons[comparisons.period == "140-170"])

print("\n===== TEMPORAL CONTRASTS =====")

show(temporal)

print("\n===== WITHIN/BETWEEN REPLICA VARIANCE =====")

show(between[between.period == "0-170"])

print("\nSTATUS: CONFORMATIONAL DISPERSION ANALYSIS PASS")
