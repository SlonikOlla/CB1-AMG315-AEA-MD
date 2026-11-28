#!/usr/bin/env python3
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("results")
POSE = ROOT / "AMG315_AEA_CB1_80ns_comparison/AMG315_AEA_80ns_harmonized_frame_metrics.tsv"
MICRO = ROOT / "AMG315_AEA_CB1_80ns_microswitch_comparison/AMG315_AEA_80ns_microswitch_frame_metrics.tsv"
OUT = ROOT / "AMG315_AEA_CB1_mechanistic_revision"
OUT.mkdir(parents=True, exist_ok=True)

PREDICTORS = [
    "ligand_pose_RMSD_A",
    "ligand_centroid_displacement_A",
    "ligand_internal_RMSD_A",
    "TM_core_CA_RMSD_A",
]
TARGETS = [
    "ARG214_ASP338_ionic_lock_min_A",
    "ARG214_CA_ALA342_CA_distance_A",
    "ASN393_CG_TYR397_OH_distance_A",
]

def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return {
        (r["ligand"], r["replica"], int(r["frame"]), float(r["time_ps"])): r
        for r in rows
    }

pose = load(POSE)
micro = load(MICRO)
assert len(pose) == len(micro) == 48000
assert pose.keys() == micro.keys()

groups = defaultdict(list)
for key in sorted(pose):
    groups[key[:2]].append(key)

def detrend_windows(values, times):
    values = np.asarray(values, dtype=float)
    times = np.asarray(times, dtype=float)
    windows = np.minimum(((times - 1e-8) // 10000).astype(int), 7)
    residuals = values.copy()
    for w in np.unique(windows):
        mask = windows == w
        residuals[mask] -= values[mask].mean()
    return residuals

records = []

for (ligand, replica), keys in sorted(groups.items()):
    times = np.array([k[3] for k in keys])

    for predictor in PREDICTORS:
        x = np.array([float(pose[k][predictor]) for k in keys])
        xr = detrend_windows(x, times)

        for target in TARGETS:
            y = np.array([float(micro[k][target]) for k in keys])
            yr = detrend_windows(y, times)

            raw_rho = float(spearmanr(x, y).statistic)
            residual_rho = float(spearmanr(xr, yr).statistic)

            records.append({
                "ligand": ligand,
                "replica": replica,
                "predictor": predictor,
                "microswitch": target,
                "frames": len(keys),
                "raw_spearman_rho": raw_rho,
                "within_10ns_window_spearman_rho": residual_rho,
            })

path = OUT / "CB1_ligand_microswitch_replica_correlations.tsv"
with open(path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0], delimiter="\t")
    writer.writeheader()
    writer.writerows(records)

print("Written:", path)
print("Replica-level comparisons:", len(records))

print("\nArg214-Asp338 correlations:")
for r in records:
    if r["microswitch"] == "ARG214_ASP338_ionic_lock_min_A":
        print(
            r["ligand"], r["replica"],
            r["predictor"],
            "raw =", round(r["raw_spearman_rho"], 3),
            "within-window =", round(
                r["within_10ns_window_spearman_rho"], 3
            )
        )
