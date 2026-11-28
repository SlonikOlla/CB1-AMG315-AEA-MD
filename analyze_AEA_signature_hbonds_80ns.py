import mdtraj as md
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path("systems/AEA_CB1")
OUT = Path("results/AEA_CB1_80ns_QC")
OUT.mkdir(parents=True, exist_ok=True)

CONFIG = {
    "R1": {
        "top": BASE / "equil/AEA_CB1_NPT_unrestrained_ext1500ps_final.pdb",
        "dcd": BASE / "replicas/R1/AEA_CB1_prod_10ns_R1.dcd",
        "dcd2": BASE / "replicas/R1/AEA_CB1_prod_10to20ns_R1.dcd",
        "dcd3": BASE / "replicas/R1/AEA_CB1_prod_20to30ns_R1.dcd",
        "dcd4": BASE / "replicas/R1/AEA_CB1_prod_30to40ns_R1.dcd",
        "dcd5": BASE / "replicas/R1/AEA_CB1_prod_40to50ns_R1.dcd",
        "dcd6": BASE / "replicas/R1/AEA_CB1_prod_50to60ns_R1.dcd",
        "dcd7": BASE / "replicas/R1/AEA_CB1_prod_60to70ns_R1.dcd",
        "dcd8": BASE / "replicas/R1/AEA_CB1_prod_70to80ns_R1.dcd",
    },
    "R2": {
        "top": BASE / "replicas/R2/stabilization/AEA_R2_unrestrained_500ps_final.pdb",
        "dcd": BASE / "replicas/R2/AEA_CB1_prod_10ns_R2.dcd",
        "dcd2": BASE / "replicas/R2/AEA_CB1_prod_10to20ns_R2.dcd",
        "dcd3": BASE / "replicas/R2/AEA_CB1_prod_20to30ns_R2.dcd",
        "dcd4": BASE / "replicas/R2/AEA_CB1_prod_30to40ns_R2.dcd",
        "dcd5": BASE / "replicas/R2/AEA_CB1_prod_40to50ns_R2.dcd",
        "dcd6": BASE / "replicas/R2/AEA_CB1_prod_50to60ns_R2.dcd",
        "dcd7": BASE / "replicas/R2/AEA_CB1_prod_60to70ns_R2.dcd",
        "dcd8": BASE / "replicas/R2/AEA_CB1_prod_70to80ns_R2.dcd",
    },
    "R3": {
        "top": BASE / "replicas/R3/stabilization/AEA_R3_unrestrained_500ps_final.pdb",
        "dcd": BASE / "replicas/R3/AEA_CB1_prod_10ns_R3.dcd",
        "dcd2": BASE / "replicas/R3/AEA_CB1_prod_10to20ns_R3.dcd",
        "dcd3": BASE / "replicas/R3/AEA_CB1_prod_20to30ns_R3.dcd",
        "dcd4": BASE / "replicas/R3/AEA_CB1_prod_30to40ns_R3.dcd",
        "dcd5": BASE / "replicas/R3/AEA_CB1_prod_40to50ns_R3.dcd",
        "dcd6": BASE / "replicas/R3/AEA_CB1_prod_50to60ns_R3.dcd",
        "dcd7": BASE / "replicas/R3/AEA_CB1_prod_60to70ns_R3.dcd",
        "dcd8": BASE / "replicas/R3/AEA_CB1_prod_70to80ns_R3.dcd",
    },
}

DISTANCE_CUTOFF_NM = 0.35
ANGLE_CUTOFF_DEG = 135.0

def atom_index(top, residue_name, residue_number, atom_name):
    matches = [
        atom.index for atom in top.atoms
        if atom.residue.name == residue_name
        and atom.residue.resSeq == residue_number
        and atom.name == atom_name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {residue_name} {residue_number} "
            f"{atom_name}; found {len(matches)}"
        )
    return matches[0]

def ligand_atom(top, atom_name):
    matches = [
        atom.index for atom in top.atoms
        if atom.residue.name == "UNK"
        and atom.name == atom_name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one UNK {atom_name}; found {len(matches)}"
        )
    return matches[0]

def minimum_image(vector, box):
    return vector - box * np.round(vector / box)

def geometry(xyz, box, donor, hydrogen, acceptor):
    donor_acceptor = minimum_image(
        xyz[acceptor] - xyz[donor], box
    )
    hydrogen_donor = minimum_image(
        xyz[donor] - xyz[hydrogen], box
    )
    hydrogen_acceptor = minimum_image(
        xyz[acceptor] - xyz[hydrogen], box
    )

    distance = np.linalg.norm(donor_acceptor)

    cosine = np.dot(hydrogen_donor, hydrogen_acceptor)
    cosine /= (
        np.linalg.norm(hydrogen_donor) *
        np.linalg.norm(hydrogen_acceptor)
    )
    angle = np.degrees(
        np.arccos(np.clip(cosine, -1.0, 1.0))
    )

    return distance, angle

records = []

for replica, config in CONFIG.items():
    first_segment = md.load(
        str(config["dcd"]),
        top=str(config["top"])
    )
    second_segment = md.load(
        str(config["dcd2"]),
        top=str(config["top"])
    )
    third_segment = md.load(
        str(config["dcd3"]),
        top=str(config["top"])
    )
    fourth_segment = md.load(
        str(config["dcd4"]),
        top=str(config["top"])
    )
    fifth_segment = md.load(
        str(config["dcd5"]),
        top=str(config["top"])
    )
    sixth_segment = md.load(
        str(config["dcd6"]),
        top=str(config["top"])
    )
    seventh_segment = md.load(
        str(config["dcd7"]),
        top=str(config["top"])
    )
    eighth_segment = md.load(
        str(config["dcd8"]),
        top=str(config["top"])
    )

    assert first_segment.n_frames == 1000
    assert second_segment.n_frames == 1000
    assert third_segment.n_frames == 1000
    assert fourth_segment.n_frames == 1000
    assert fifth_segment.n_frames == 1000
    assert sixth_segment.n_frames == 1000
    assert seventh_segment.n_frames == 1000
    assert eighth_segment.n_frames == 1000
    assert first_segment.n_atoms == second_segment.n_atoms
    assert first_segment.n_atoms == third_segment.n_atoms
    assert first_segment.n_atoms == fourth_segment.n_atoms
    assert first_segment.n_atoms == fifth_segment.n_atoms
    assert first_segment.n_atoms == sixth_segment.n_atoms
    assert first_segment.n_atoms == seventh_segment.n_atoms
    assert first_segment.n_atoms == eighth_segment.n_atoms

    traj = first_segment.join(second_segment)
    traj = traj.join(third_segment)
    traj = traj.join(fourth_segment)
    traj = traj.join(fifth_segment)
    traj = traj.join(sixth_segment)
    traj = traj.join(seventh_segment)
    traj = traj.join(eighth_segment)

    del first_segment
    del second_segment
    del third_segment
    del fourth_segment
    del fifth_segment
    del sixth_segment
    del seventh_segment
    del eighth_segment

    top = traj.topology

    assert traj.n_frames == 8000
    assert traj.unitcell_lengths is not None

    n1 = ligand_atom(top, "N1x")
    hn = ligand_atom(top, "H32x")
    o1 = ligand_atom(top, "O1x")
    o2 = ligand_atom(top, "O2x")
    ho = ligand_atom(top, "H37x")

    his_nd1 = atom_index(top, "HIS", 178, "ND1")
    his_hd1 = atom_index(top, "HIS", 178, "HD1")
    his_ne2 = atom_index(top, "HIS", 178, "NE2")

    lys_nz = atom_index(top, "LYS", 376, "NZ")
    lys_hydrogens = [
        atom_index(top, "LYS", 376, name)
        for name in ("HZ1", "HZ2", "HZ3")
    ]

    candidates = [
        (
            "AEA_NH_to_HIS178_NE2",
            n1, [hn], his_ne2
        ),
        (
            "AEA_OH_to_HIS178_NE2",
            o2, [ho], his_ne2
        ),
        (
            "HIS178_ND1H_to_AEA_O1",
            his_nd1, [his_hd1], o1
        ),
        (
            "HIS178_ND1H_to_AEA_O2",
            his_nd1, [his_hd1], o2
        ),
        (
            "LYS376_NZH_to_AEA_O1",
            lys_nz, lys_hydrogens, o1
        ),
        (
            "LYS376_NZH_to_AEA_O2",
            lys_nz, lys_hydrogens, o2
        ),
    ]

    for frame in range(traj.n_frames):
        xyz = traj.xyz[frame]
        box = traj.unitcell_lengths[frame]

        for label, donor, hydrogens, acceptor in candidates:
            alternatives = [
                geometry(xyz, box, donor, h, acceptor)
                for h in hydrogens
            ]

            # Choose the hydrogen giving the most linear D-H-A angle.
            distance = alternatives[0][0]
            angle = max(value[1] for value in alternatives)

            present = (
                distance <= DISTANCE_CUTOFF_NM and
                angle >= ANGLE_CUTOFF_DEG
            )

            records.append({
                "replica": replica,
                "frame": frame + 1,
                "time_ps": (frame + 1) * 10.0,
                "interaction": label,
                "donor_acceptor_distance_A": distance * 10.0,
                "DHA_angle_degrees": angle,
                "hydrogen_bond_present": int(present),
            })

table = pd.DataFrame(records)

summary = (
    table.groupby(["replica", "interaction"], as_index=False)
    .agg(
        occupancy_percent=(
            "hydrogen_bond_present",
            lambda x: 100.0 * x.mean()
        ),
        mean_DA_distance_A=(
            "donor_acceptor_distance_A",
            "mean"
        ),
        minimum_DA_distance_A=(
            "donor_acceptor_distance_A",
            "min"
        ),
        mean_DHA_angle_degrees=(
            "DHA_angle_degrees",
            "mean"
        ),
        maximum_DHA_angle_degrees=(
            "DHA_angle_degrees",
            "max"
        ),
    )
)

period_table = table.copy()
period_table["period"] = np.select(
    [
        period_table.time_ps <= 10000.0,
        period_table.time_ps <= 20000.0,
        period_table.time_ps <= 30000.0,
        period_table.time_ps <= 40000.0,
        period_table.time_ps <= 50000.0,
        period_table.time_ps <= 60000.0,
        period_table.time_ps <= 70000.0,
    ],
    [
        "0-10 ns",
        "10-20 ns",
        "20-30 ns",
        "30-40 ns",
        "40-50 ns",
        "50-60 ns",
        "60-70 ns",
    ],
    default="70-80 ns"
)

period_summary = (
    period_table.groupby(
        ["replica", "period", "interaction"],
        as_index=False
    )
    .agg(
        occupancy_percent=(
            "hydrogen_bond_present",
            lambda x: 100.0 * x.mean()
        ),
        mean_DA_distance_A=(
            "donor_acceptor_distance_A",
            "mean"
        ),
        minimum_DA_distance_A=(
            "donor_acceptor_distance_A",
            "min"
        ),
        mean_DHA_angle_degrees=(
            "DHA_angle_degrees",
            "mean"
        ),
        maximum_DHA_angle_degrees=(
            "DHA_angle_degrees",
            "max"
        ),
    )
)

consensus = (
    summary.groupby("interaction", as_index=False)
    .agg(
        mean_occupancy_percent=("occupancy_percent", "mean"),
        SD_occupancy_percent=("occupancy_percent", "std"),
        replicas_with_occupancy_ge10_percent=(
            "occupancy_percent",
            lambda x: int((x >= 10.0).sum())
        ),
        mean_DA_distance_A=("mean_DA_distance_A", "mean"),
    )
    .sort_values("mean_occupancy_percent", ascending=False)
)

frame_file = OUT / "AEA_80ns_signature_hbond_frame_metrics.tsv"
replica_file = OUT / "AEA_80ns_signature_hbond_replica_summary.tsv"
period_file = OUT / "AEA_80ns_signature_hbond_period_summary.tsv"
consensus_file = OUT / "AEA_80ns_signature_hbond_consensus.tsv"

table.to_csv(frame_file, sep="\t", index=False)
summary.to_csv(replica_file, sep="\t", index=False)
period_summary.to_csv(period_file, sep="\t", index=False)
consensus.to_csv(consensus_file, sep="\t", index=False)

print("=" * 78)
print("PHASE 6 — STEP 10A.16")
print("AEA COMBINED 0-40 NS SIGNATURE HYDROGEN-BOND GEOMETRY")
print("=" * 78)
print(
    f"Criterion: donor-acceptor <= "
    f"{DISTANCE_CUTOFF_NM * 10:.1f} A and "
    f"D-H-A angle >= {ANGLE_CUTOFF_DEG:.0f} degrees"
)

print("\nREPLICA RESULTS")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\n0-10 VS 10-20 VS 20-30 VS 30-40 VS 40-50 NS RESULTS")
print(
    period_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nTHREE-REPLICA 0-40 NS CONSENSUS")
print(consensus.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nSaved:", frame_file)
print("Saved:", replica_file)
print("Saved:", period_file)
print("Saved:", consensus_file)
print("PHASE 5 — STEP 9I.5 H-BOND ANALYSIS: COMPLETE")
