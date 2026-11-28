from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

OUT = ROOT / "extended_170ns_final_synthesis"
OUT.mkdir(parents=True, exist_ok=True)

P = "AMG315_AEA_170ns_"

sources = [
    (
        "Stability",
        "extended_170ns_stability",
        "stability_comparisons"
    ),
    (
        "Conformational dispersion",
        "extended_170ns_pose_dispersion",
        "dispersion_comparisons"
    ),
    (
        "Hydrogen bonding",
        "extended_170ns_hbonds",
        "hbond_comparisons"
    ),
    (
        "Residue contacts",
        "extended_170ns_all_contacts",
        "contact_comparisons"
    ),
    (
        "Aromatic packing",
        "extended_170ns_aromatic_packing",
        "aromatic_comparisons"
    ),
    (
        "Microswitches",
        "extended_170ns_microswitches",
        "microswitch_comparisons"
    )
]

tables = []

for domain, folder, filename in sources:

    path = ROOT / folder / (P+filename+".tsv")

    assert path.is_file(), path

    df = pd.read_csv(path, sep="\t")

    print("\nSOURCE:", domain)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    if "metric" not in df.columns:

        if "residue" in df.columns:

            df = df.rename(
                columns={"residue": "metric"}
            )

        else:

            raise ValueError(
                f"Unknown metric schema: {path}"
            )

    assert "period" in df.columns

    df.insert(0, "domain", domain)
    df.insert(1, "source_table", filename)

    tables.append(df)

combined = pd.concat(
    tables,
    ignore_index=True,
    sort=False
)

assert not combined.duplicated(
    ["domain", "period", "metric"]
).any()

full = combined[
    combined.period == "0-170"
].copy()

assert full.domain.nunique() == 6

temporal = pd.read_csv(
    ROOT / "extended_170ns_temporal_robustness" /
    (P+"temporal_robustness_summary.tsv"),
    sep="\t"
)

assert len(temporal) == 17

mapping = {
    "contact_le_4A": "contact_4A_pct"
}

temporal["original_metric"] = temporal.metric

temporal["metric"] = temporal.metric.replace(
    mapping
)

# Restrict matching to the appropriate
# analytical domain.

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

print("\n===== TEMPORAL EVIDENCE MATCHING =====")

print(evidence[[
    "domain",
    "original_metric",
    "metric",
    "_merge"
]].to_string(index=False))

# Verify matched effect estimates where the
# original table contains a difference column.

if "difference" in evidence.columns:

    valid = (
        (evidence["_merge"] == "both") &
        evidence.difference.notna()
    )

    errors = np.abs(
        evidence.loc[valid, "difference"] -
        evidence.loc[valid, "difference_170ns"]
    )

    assert (errors <= 1e-5).all()

    print(
        "\nValidated matched differences:",
        len(errors)
    )

    if len(errors):

        print(
            "Maximum absolute error:",
            errors.max()
        )

print("\n===== FULL 170 NS STATISTICAL INVENTORY =====")

for domain, g in full.groupby("domain"):

    print("\nDOMAIN:", domain)
    print("Metrics:", len(g))

    for column in (
        "exact_p",
        "BH_FDR",
        "complete_separation"
    ):

        if column not in g.columns:
            continue

        v = pd.to_numeric(
            g[column], errors="coerce"
        ).dropna()

        if not len(v):
            continue

        if column == "complete_separation":

            print(
                "Complete separation:",
                int((v == 1).sum()),
                "/", len(v)
            )

        else:

            print(
                column,
                "minimum:", v.min(),
                "at or below 0.05:",
                int((v <= 0.05).sum())
            )

outputs = {
    "all_statistical_comparisons": combined,
    "full_170ns_statistical_inventory": full,
    "temporal_evidence_crosswalk": evidence
}

for name in outputs:

    assert not (
        OUT / (P+name+".tsv")
    ).exists()

for name, table in outputs.items():

    path = OUT / (P+name+".tsv")

    table.to_csv(
        path,
        sep="\t",
        index=False
    )

    print("SAVED:", path, "ROWS:", len(table))

print("\nSTATUS: FINAL EVIDENCE INVENTORY PASS")
