from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_all_contacts"
OUT.mkdir(parents=True, exist_ok=True)

STABILITY = ROOT / "extended_170ns_stability"

HBONDS = ROOT / "extended_170ns_hbonds"

datasets = {}
all_residues = set()

for ligand in ("AEA", "AMG315"):

    original_dir = Path(
        "results/AEA_CB1_80ns_QC"
        if ligand == "AEA"
        else "results/AMG315_CB1_production_QC_80ns"
    )

    for replica in ("R1", "R2", "R3"):

        files = {
            "0-80": (
                original_dir /
                f"{ligand}_CB1_80ns_{replica}_contact_occupancy.tsv"
            ),
            "80-170": (
                STABILITY /
                f"{ligand}_{replica}_80to170ns_all_contacts.tsv"
            )
        }

        for period, path in files.items():

            table = pd.read_csv(path, sep="\t")

            n = 8000 if period == "0-80" else 9000

            assert table.replica.eq(replica).all()

            if "ligand" in table.columns:
                assert table.ligand.eq(ligand).all()

            assert table.frames_contacted.between(
                0, n
            ).all()

            assert np.allclose(
                table.frames_contacted,
                np.round(table.frames_contacted)
            )

            assert np.allclose(
                table.occupancy_percent,
                100*table.frames_contacted/n,
                atol=1e-6,
                rtol=0
            )

            table["residue"] = (
                table.residue_name +
                table.residue_number.astype(str)
            )

            assert not table.residue.duplicated().any()

            counts = (
                table.set_index("residue")
                .frames_contacted.astype(int)
            )

            datasets[
                (ligand, replica, period)
            ] = counts

            all_residues.update(counts.index)

            print(
                ligand, replica, period,
                "PASS",
                "residues:", len(counts)
            )

residues = sorted(
    all_residues,
    key=lambda x: int(x[3:])
)

rows = []

for ligand in ("AEA", "AMG315"):

    for replica in ("R1", "R2", "R3"):

        early = datasets[
            (ligand, replica, "0-80")
        ]

        late = datasets[
            (ligand, replica, "80-170")
        ]

        for residue in residues:

            a = int(early.get(residue, 0))
            b = int(late.get(residue, 0))

            for period, n, count in (
                ("0-80", 8000, a),
                ("80-170", 9000, b),
                ("0-170", 17000, a+b)
            ):

                rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "residue": residue,
                    "period": period,
                    "frames": n,
                    "contacted": count,
                    "occupancy_pct": 100*count/n
                })

summary = pd.DataFrame(rows)

assert len(summary) == 18*len(residues)

# Validate against the independently completed
# eight-residue contact analysis.
old = pd.read_csv(
    ROOT /
    "extended_170ns_eight_residue_contacts" /
    "AMG315_AEA_170ns_replica_contact_occupancy.tsv",
    sep="\t"
)

old_keys = [
    "ligand", "replica", "residue"
]

early = old[old.period == "0-80"].copy()

full = old[old.period == "0-170"].copy()

late = old[
    old.period.isin(["80-140", "140-170"])
].groupby(
    old_keys, as_index=False
)[["frames", "contacted"]].sum()

late["period"] = "80-170"

validation_reference = pd.concat(
    [early, late, full],
    ignore_index=True
)

validation = validation_reference.merge(
    summary,
    on=old_keys + ["period"],
    suffixes=("_original", "_new"),
    validate="one_to_one"
)

assert len(validation) == 144

assert np.array_equal(
    validation.frames_original,
    validation.frames_new
)

validation["difference_frames"] = (
    validation.contacted_new -
    validation.contacted_original
)

assert validation.difference_frames.eq(0).all()

print(
    "\nEight-residue validation:",
    len(validation),
    "comparisons; exact agreement"
)

# Replica-level exact permutation test.
def exact_test(a, b):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    assert len(a) == len(b) == 3

    x = np.r_[a, b]

    observed = abs(a.mean()-b.mean())

    null = []

    for idx in combinations(range(6), 3):

        mask = np.zeros(6, dtype=bool)
        mask[list(idx)] = True

        null.append(
            abs(x[mask].mean()-x[~mask].mean())
        )

    return np.mean(
        np.asarray(null) >= observed-1e-10
    )

def bh(p):

    p = np.asarray(p, dtype=float)

    order = np.argsort(p)

    adjusted = (
        p[order]*len(p) /
        np.arange(1, len(p)+1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1)

    return result

comparison_rows = []

for (period, residue), g in summary.groupby(
    ["period", "residue"]
):

    a = g.loc[
        g.ligand == "AMG315",
        "occupancy_pct"
    ].to_numpy()

    b = g.loc[
        g.ligand == "AEA",
        "occupancy_pct"
    ].to_numpy()

    assert len(a) == len(b) == 3

    comparison_rows.append({
        "period": period,
        "residue": residue,
        "AMG315_mean_pct": a.mean(),
        "AEA_mean_pct": b.mean(),
        "difference_pp": a.mean()-b.mean(),
        "AMG315_SD": a.std(ddof=1),
        "AEA_SD": b.std(ddof=1),
        "AMG315_replicas_ge50pct":
            int((a >= 50).sum()),
        "AEA_replicas_ge50pct":
            int((b >= 50).sum()),
        "exact_p": exact_test(a, b),
        "complete_separation": int(
            a.min() > b.max() or
            b.min() > a.max()
        )
    })

comparisons = pd.DataFrame(comparison_rows)

comparisons["BH_FDR"] = (
    comparisons.groupby("period")
    .exact_p.transform(bh)
)

temporal = comparisons.pivot(
    index="residue",
    columns="period",
    values="difference_pp"
).reset_index()

temporal["direction_preserved"] = (
    temporal["0-80"] *
    temporal["80-170"] > 0
).astype(int)

# Integrate contact and hydrogen-bond counts.
events = pd.read_csv(
    HBONDS /
    "AMG315_AEA_170ns_hbond_combined_events.tsv",
    sep="\t"
)

assert len(events) == 107191

assert set(events.residue).issubset(
    all_residues
)

integrated_rows = []

windows = {
    "0-80": (0, 8000),
    "80-170": (8000, 17000),
    "0-170": (0, 17000)
}

for row in summary.itertuples():

    start, end = windows[row.period]

    e = events[
        (events.ligand == row.ligand) &
        (events.replica == row.replica) &
        (events.residue == row.residue) &
        (events.frame > start) &
        (events.frame <= end)
    ]

    hb_count = e.frame.nunique()

    # Necessary consistency condition:
    # a direct hydrogen bond must involve a
    # heavy-atom contact within 4 angstroms.
    assert hb_count <= row.contacted, (
        row.ligand,
        row.replica,
        row.residue,
        row.period,
        hb_count,
        row.contacted
    )

    integrated_rows.append({
        "ligand": row.ligand,
        "replica": row.replica,
        "residue": row.residue,
        "period": row.period,
        "frames": row.frames,
        "contacted_frames": row.contacted,
        "hbond_frames": hb_count,
        "contact_pct": row.occupancy_pct,
        "hbond_pct":
            100*hb_count/row.frames,
        "contact_without_direct_hbond_pct":
            100*(row.contacted-hb_count)/row.frames,
        "hbond_fraction_of_contact_pct":
            100*hb_count/row.contacted
            if row.contacted else np.nan
    })

integrated = pd.DataFrame(integrated_rows)

consensus = integrated.groupby(
    ["ligand", "period", "residue"],
    as_index=False
).agg(
    mean_contact_pct=("contact_pct", "mean"),
    mean_hbond_pct=("hbond_pct", "mean"),
    mean_contact_without_hbond_pct=(
        "contact_without_direct_hbond_pct", "mean"
    )
)

tables = {
    "replica_contact_occupancy": summary,
    "contact_comparisons": comparisons,
    "contact_temporal_contrasts": temporal,
    "eight_residue_validation": validation,
    "integrated_contact_hbond_replicas": integrated,
    "integrated_contact_hbond_consensus": consensus
}

for name in tables:

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    assert not path.exists(), path

for name, table in tables.items():

    path = OUT / f"AMG315_AEA_170ns_{name}.tsv"

    table.to_csv(path, sep="\t", index=False)

    print("SAVED:", path, "ROWS:", len(table))

print("\n===== COMPLETE CONTACT NETWORK =====")

print("Unique contacted residues:", len(residues))

full = comparisons[
    comparisons.period == "0-170"
].copy()

full["abs_difference"] = (
    full.difference_pp.abs()
)

print("\n===== TOP 25 CONTACT DIFFERENCES =====")

print(
    full.sort_values(
        "abs_difference", ascending=False
    ).head(25).drop(
        columns="abs_difference"
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\n===== SHARED HIGH-OCCUPANCY CONTACTS =====")

shared = full[
    (full.AMG315_replicas_ge50pct == 3) &
    (full.AEA_replicas_ge50pct == 3)
]

print(
    shared.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\n===== TOP TEMPORAL CONTACT CONTRASTS =====")

top_residues = full.sort_values(
    "abs_difference", ascending=False
).head(20).residue

print(
    temporal[
        temporal.residue.isin(top_residues)
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\n===== INTEGRATED POLAR ANCHORING =====")

focus = [
    "HIS178", "ILE267", "LYS376", "SER383",
    "ALA380", "PHE200", "PHE268", "PHE379",
    "ASP266", "PHE177"
]

print(
    consensus[
        (consensus.period == "0-170") &
        (consensus.residue.isin(focus))
    ].sort_values(
        ["residue", "ligand"]
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nSTATUS: COMPLETE CONTACT NETWORK ANALYSIS PASS")
