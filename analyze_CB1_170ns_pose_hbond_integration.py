from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision"
)

HB = ROOT / "extended_170ns_hbonds"
CL = ROOT / "extended_170ns_ligand_only_clustering"

OUT = ROOT / "extended_170ns_pose_hbond_integration"
OUT.mkdir(parents=True, exist_ok=True)

prefix = "AMG315_AEA_170ns_"

keys = ["ligand", "replica", "frame"]

focus = [
    "HIS178", "ILE267", "LYS376", "SER383"
]

network = pd.read_csv(
    HB / f"{prefix}network_frames.tsv",
    sep="\t"
)

events = pd.read_csv(
    HB / f"{prefix}hbond_combined_events.tsv",
    sep="\t"
)

assert len(network) == 102000
assert not network.duplicated(keys).any()

assert set(network.ligand) == {
    "AEA", "AMG315"
}

# Independently reconstruct residue-level flags.
for residue in focus:

    observed = events.loc[
        events.residue == residue, keys
    ].drop_duplicates()

    observed[residue+"_check"] = 1

    check = network[keys+[residue]].merge(
        observed,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    expected = check[
        residue+"_check"
    ].fillna(0).astype(int)

    assert np.array_equal(
        check[residue].astype(int),
        expected
    )

    print("NETWORK VALIDATION:", residue, "PASS")

# Complete the outstanding historical
# frame-level AEA hydrogen-bond validation.
mapping = {
    "AEA_NH_to_HIS178_NE2":
        "ligand_to_CB1|HIS|178|NE2|amide_N",

    "AEA_OH_to_HIS178_NE2":
        "ligand_to_CB1|HIS|178|NE2|hydroxyl_O",

    "HIS178_ND1H_to_AEA_O1":
        "CB1_to_ligand|HIS|178|ND1|carbonyl_O",

    "HIS178_ND1H_to_AEA_O2":
        "CB1_to_ligand|HIS|178|ND1|hydroxyl_O",

    "LYS376_NZH_to_AEA_O1":
        "CB1_to_ligand|LYS|376|NZ|carbonyl_O",

    "LYS376_NZH_to_AEA_O2":
        "CB1_to_ligand|LYS|376|NZ|hydroxyl_O"
}

original = pd.read_csv(
    "results/AEA_CB1_80ns_QC/"
    "AEA_80ns_signature_hbond_frame_metrics.tsv",
    sep="\t"
)

assert len(original) == 144000

validation = []

for old_name, new_name in mapping.items():

    a = original[
        original.interaction == old_name
    ].copy()

    assert len(a) == 24000

    b = events[
        (events.ligand == "AEA") &
        (events.frame <= 8000) &
        (events.interaction == new_name)
    ][["replica", "frame"]].drop_duplicates()

    b["reconstructed"] = 1

    a = a.merge(
        b,
        on=["replica", "frame"],
        how="left",
        validate="one_to_one"
    )

    reconstructed = a.reconstructed.fillna(
        0
    ).astype(int)

    old = a.hydrogen_bond_present

    if old.dtype == object:

        old = old.astype(str).str.lower().map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0
        })

    assert old.notna().all()

    mismatches = np.count_nonzero(
        old.astype(int).to_numpy() !=
        reconstructed.to_numpy()
    )

    validation.append({
        "interaction": old_name,
        "frames": len(a),
        "mismatches": mismatches
    })

    assert mismatches == 0

print("AEA HISTORICAL HB FLAGS: 144000 PASS")

periods = {
    "0-80": (0, 8000),
    "80-140": (8000, 14000),
    "140-170": (14000, 17000),
    "80-170": (8000, 17000),
    "0-170": (0, 17000),
    "160-170": (16000, 17000)
}

network["HIS178_and_SER383"] = (
    network.HIS178.astype(bool) &
    network.SER383.astype(bool)
).astype(int)

network["ILE267_and_LYS376"] = (
    network.ILE267.astype(bool) &
    network.LYS376.astype(bool)
).astype(int)

signals = focus + [
    "HIS178_and_SER383",
    "ILE267_and_LYS376",
    "any_direct_hbond"
]

for signal in signals:

    assert set(network[signal].unique()).issubset(
        {0, 1}
    )

network_states = sorted(
    network.network_state.unique()
)

state_rows = []
network_rows = []
association_rows = []
pair_rows = []
integrated = []

for ligand in ("AEA", "AMG315"):

    for model in ("pose", "internal"):

        df = pd.read_csv(
            CL / f"{ligand}_170ns_{model}_state_frames.tsv",
            sep="\t"
        )

        assert len(df) == 51000

        df = df.merge(
            network,
            on=keys,
            validate="one_to_one",
            suffixes=("", "_network")
        )

        assert len(df) == 51000

        if "time_ps_network" in df.columns:

            assert np.array_equal(
                df.time_ps,
                df.time_ps_network
            )

        df["model"] = model

        integrated.append(
            df[keys+[
                "model", "time_ps", "state",
                "state_k2", "state_k3", "state_k4",
                "network_state"
            ]+signals].copy()
        )

        for resolution, column in (
            ("selected", "state"),
            ("k2", "state_k2"),
            ("k3", "state_k3"),
            ("k4", "state_k4")
        ):

            states = sorted(df[column].unique())

            for replica in ("R1", "R2", "R3"):

                r = df[
                    df.replica == replica
                ].sort_values("frame")

                assert np.array_equal(
                    r.frame,
                    np.arange(1, 17001)
                )

                for period, (start, end) in periods.items():

                    g = r.iloc[start:end]

                    base = {
                        "ligand": ligand,
                        "model": model,
                        "resolution": resolution,
                        "replica": replica,
                        "period": period
                    }

                    n = len(g)

                    for signal in signals:

                        y = g[signal].to_numpy()

                        for state in states:

                            mask = (
                                g[column].to_numpy()
                                == state
                            )

                            n_state = mask.sum()
                            n_other = n-n_state

                            p_state = (
                                100*y[mask].mean()
                                if n_state else np.nan
                            )

                            p_other = (
                                100*y[~mask].mean()
                                if n_other else np.nan
                            )

                            association_rows.append({
                                **base,
                                "state": state,
                                "signal": signal,
                                "state_frames": n_state,
                                "other_frames": n_other,
                                "signal_in_state_pct":
                                    p_state,
                                "signal_outside_state_pct":
                                    p_other,
                                "difference_pp":
                                    p_state-p_other,
                                "adequate_sampled_occupancy":
                                    int(
                                        n_state >= 100 and
                                        n_other >= 100
                                    )
                            })

                    for state in states:

                        sub = g[g[column] == state]

                        n_state = len(sub)

                        state_rows.append({
                            **base,
                            "state": state,
                            "state_frames": n_state,
                            "state_occupancy_pct":
                                100*n_state/n,
                            **{
                                signal+"_pct":
                                    100*sub[signal].mean()
                                if n_state else np.nan
                                for signal in signals
                            }
                        })

                        counts = sub.network_state.value_counts()

                        for net in network_states:

                            count = counts.get(net, 0)

                            network_rows.append({
                                **base,
                                "state": state,
                                "network_state": net,
                                "state_frames": n_state,
                                "network_frames": count,
                                "conditional_occupancy_pct":
                                    100*count/n_state
                                    if n_state else np.nan
                            })

                    # Pair occupancy by replica, without
                    # conditioning on ligand state.
                    if resolution == "selected":

                        pair_rows.append({
                            **base,
                            "frames": n,
                            **{
                                signal+"_pct":
                                    100*g[signal].mean()
                                for signal in signals
                            }
                        })

states = pd.DataFrame(state_rows)
networks = pd.DataFrame(network_rows)
associations = pd.DataFrame(association_rows)
pairs = pd.DataFrame(pair_rows).drop(
    columns=["model", "resolution"]
).drop_duplicates()

assert len(pairs) == 36

# Summarize within-replica contrasts without
# pooling individual frames across replicas.
eligible = associations[
    associations.adequate_sampled_occupancy == 1
].copy()

group_keys = [
    "ligand", "model", "resolution",
    "period", "state", "signal"
]

consensus = eligible.groupby(
    group_keys, as_index=False
).agg(
    informative_replicas=("replica", "nunique"),
    mean_difference_pp=("difference_pp", "mean"),
    minimum_difference_pp=("difference_pp", "min"),
    maximum_difference_pp=("difference_pp", "max"),
    positive_replicas=(
        "difference_pp",
        lambda x: int((x > 0).sum())
    ),
    negative_replicas=(
        "difference_pp",
        lambda x: int((x < 0).sum())
    )
)

consensus["consistent_direction"] = (
    (
        consensus.positive_replicas ==
        consensus.informative_replicas
    ) |
    (
        consensus.negative_replicas ==
        consensus.informative_replicas
    )
).astype(int)

tables = {
    "pose_hbond_frames":
        pd.concat(integrated, ignore_index=True),

    "pose_hbond_state_summary":
        states,

    "pose_hbond_network_occupancy":
        networks,

    "pose_hbond_within_replica_associations":
        associations,

    "pose_hbond_association_consensus":
        consensus,

    "hbond_network_replica_summary":
        pairs,

    "AEA_historical_hbond_frame_validation":
        pd.DataFrame(validation)
}

assert len(tables["pose_hbond_frames"]) == 204000

for name in tables:

    path = OUT / f"{prefix}{name}.tsv"

    assert not path.exists(), path

for name, table in tables.items():

    path = OUT / f"{prefix}{name}.tsv"

    table.to_csv(path, sep="\t", index=False)

    print("SAVED:", path, "ROWS:", len(table))

def show(table):

    print(
        table.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

print("\n===== FINAL 30 NS POSE AND HB NETWORKS =====")

show(states[
    (states.model == "pose") &
    (states.resolution == "selected") &
    (states.period == "140-170") &
    (states.state_occupancy_pct >= 5)
][[
    "ligand", "replica", "state",
    "state_occupancy_pct",
    "HIS178_pct", "ILE267_pct",
    "LYS376_pct", "SER383_pct",
    "HIS178_and_SER383_pct",
    "ILE267_and_LYS376_pct",
    "any_direct_hbond_pct"
]])

print("\n===== FULL 170 NS NETWORK OCCUPANCY =====")

show(pairs[pairs.period == "0-170"])

print("\n===== REPRODUCIBLE WITHIN-REPLICA ASSOCIATIONS =====")

c = consensus[
    (consensus.resolution == "selected") &
    (consensus.period == "0-170") &
    (consensus.informative_replicas >= 2) &
    (consensus.consistent_direction == 1)
].copy()

c["absolute_difference"] = (
    c.mean_difference_pp.abs()
)

show(
    c.sort_values(
        "absolute_difference",
        ascending=False
    ).head(30).drop(
        columns="absolute_difference"
    )
)

print("\n===== AEA R2 STATE-SPECIFIC HB NETWORKS =====")

show(states[
    (states.ligand == "AEA") &
    (states.replica == "R2") &
    (states.model == "pose") &
    (states.resolution == "selected") &
    (states.period == "0-170")
])

print("\nSTATUS: POSE-HBOND INTEGRATION PASS")
