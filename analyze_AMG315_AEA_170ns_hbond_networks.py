from pathlib import Path
from itertools import combinations, product

import numpy as np
import pandas as pd

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_hbonds"
)

prefix = OUT / "AMG315_AEA_170ns"

frames = pd.read_csv(
    f"{prefix}_hbond_combined_frame_summary.tsv",
    sep="\t"
)

events = pd.read_csv(
    f"{prefix}_hbond_combined_events.tsv",
    sep="\t"
)

assert len(frames) == 102000
assert len(events) == 107191

focus = [
    "HIS178",
    "ILE267",
    "LYS376",
    "SER383"
]

periods = {
    "0-80": (0, 8000),
    "80-140": (8000, 14000),
    "140-170": (14000, 17000),
    "0-170": (0, 17000),
    "160-170": (16000, 17000)
}

state_rows = []
pair_rows = []
run_rows = []
frame_tables = []
block_rows = []

patterns = list(
    product([0, 1], repeat=len(focus))
)

def state_name(pattern):

    names = [
        residue
        for residue, present in zip(focus, pattern)
        if present
    ]

    return "+".join(names) if names else "none_of_four"

def runs_of_true(values):

    padded = np.r_[False, values, False].astype(int)

    changes = np.diff(padded)

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    assert len(starts) == len(ends)

    return starts, ends

for ligand in ("AEA", "AMG315"):

    for replica in ("R1", "R2", "R3"):

        f = frames[
            (frames.ligand == ligand) &
            (frames.replica == replica)
        ].copy().sort_values("frame")

        e = events[
            (events.ligand == ligand) &
            (events.replica == replica)
        ]

        assert len(f) == 17000

        assert np.array_equal(
            f.frame, np.arange(1, 17001)
        )

        for residue in focus:

            reconstructed = f.frame.isin(
                e.loc[
                    e.residue == residue, "frame"
                ]
            ).astype(int)

            if residue in f.columns:

                assert np.array_equal(
                    f[residue], reconstructed
                )

            f[residue] = reconstructed

        f["any_direct_hbond"] = (
            f.n_hbonds > 0
        ).astype(int)

        f["n_focus_residues"] = (
            f[focus].sum(axis=1)
        )

        f["any_focus_hbond"] = (
            f.n_focus_residues > 0
        ).astype(int)

        f["network_state"] = [
            state_name(row)
            for row in f[focus].to_numpy()
        ]

        frame_tables.append(f)

        for period, (start, end) in periods.items():

            s = f[
                (f.frame > start) &
                (f.frame <= end)
            ]

            n = len(s)

            assert n == end-start

            base = {
                "ligand": ligand,
                "replica": replica,
                "period": period,
                "frames": n
            }

            counts = s.network_state.value_counts()

            assert counts.sum() == n

            for pattern in patterns:

                state = state_name(pattern)

                count = int(counts.get(state, 0))

                state_rows.append({
                    **base,
                    "state": state,
                    "bonded_frames": count,
                    "occupancy_pct": 100*count/n
                })

            for a, b in combinations(focus, 2):

                x = s[a].to_numpy(dtype=bool)
                y = s[b].to_numpy(dtype=bool)

                both = int((x & y).sum())

                pa = x.mean()
                pb = y.mean()

                pair_rows.append({
                    **base,
                    "residue_A": a,
                    "residue_B": b,
                    "A_pct": 100*pa,
                    "B_pct": 100*pb,
                    "both_pct": 100*both/n,
                    "A_only_pct":
                        100*(x & ~y).mean(),
                    "B_only_pct":
                        100*(~x & y).mean(),
                    "neither_pct":
                        100*(~x & ~y).mean(),
                    "B_given_A_pct":
                        100*both/x.sum()
                        if x.any() else np.nan,
                    "A_given_B_pct":
                        100*both/y.sum()
                        if y.any() else np.nan,
                    "excess_cooccurrence_pp":
                        100*(both/n-pa*pb)
                })

            signals = focus + [
                "any_direct_hbond",
                "any_focus_hbond"
            ]

            for signal in signals:

                values = s[signal].to_numpy(
                    dtype=bool
                )

                starts, ends = runs_of_true(values)

                lengths = ends-starts

                complete = (
                    (starts > 0) &
                    (ends < n)
                )

                uncensored = lengths[complete]

                assert lengths.sum() == values.sum()

                run_rows.append({
                    **base,
                    "signal": signal,
                    "occupancy_pct":
                        100*values.mean(),
                    "sampled_runs": len(lengths),
                    "boundary_censored_runs":
                        int((~complete).sum()),
                    "complete_runs": len(uncensored),
                    "mean_complete_run_ps":
                        10*uncensored.mean()
                        if len(uncensored)
                        else np.nan,
                    "median_complete_run_ps":
                        10*np.median(uncensored)
                        if len(uncensored)
                        else np.nan,
                    "longest_observed_run_ps":
                        10*lengths.max()
                        if len(lengths) else 0,
                    "occupied_frames_in_runs_ge100ps_pct":
                        100*lengths[lengths >= 10].sum()
                        /values.sum()
                        if values.any() else np.nan,
                    "transitions":
                        int(np.count_nonzero(
                            values[1:] != values[:-1]
                        ))
                })

        for start in range(0, 17000, 1000):

            s = f[
                (f.frame > start) &
                (f.frame <= start+1000)
            ]

            assert len(s) == 1000

            counts = s.network_state.value_counts()

            for pattern in patterns:

                state = state_name(pattern)

                block_rows.append({
                    "ligand": ligand,
                    "replica": replica,
                    "start_ns": start/100,
                    "end_ns": (start+1000)/100,
                    "state": state,
                    "occupancy_pct":
                        100*counts.get(state, 0)/1000
                })

states = pd.DataFrame(state_rows)
pairs = pd.DataFrame(pair_rows)
runs = pd.DataFrame(run_rows)
blocks = pd.DataFrame(block_rows)

network_frames = pd.concat(
    frame_tables, ignore_index=True
)

assert len(network_frames) == 102000

assert len(states) == 480
assert len(pairs) == 180
assert len(runs) == 180
assert len(blocks) == 1632

assert np.allclose(
    states.groupby(
        ["ligand", "replica", "period"]
    ).occupancy_pct.sum(),
    100
)

consensus = states.groupby(
    ["ligand", "period", "state"],
    as_index=False
).agg(
    mean_occupancy_pct=("occupancy_pct", "mean"),
    SD_occupancy_pct=("occupancy_pct", "std")
)

contrasts = consensus.pivot(
    index=["period", "state"],
    columns="ligand",
    values="mean_occupancy_pct"
).reset_index()

contrasts["difference_pp"] = (
    contrasts.AMG315-contrasts.AEA
)

tables = {
    "network_frames": network_frames,
    "network_state_occupancy": states,
    "network_pair_cooccurrence": pairs,
    "network_sampled_persistence": runs,
    "network_10ns_state_occupancy": blocks,
    "network_state_consensus": consensus,
    "network_state_contrasts": contrasts
}

for name in tables:
    path = Path(f"{prefix}_{name}.tsv")
    assert not path.exists(), path

for name, table in tables.items():

    path = Path(f"{prefix}_{name}.tsv")

    table.to_csv(
        path, sep="\t", index=False
    )

    print("SAVED:", path, "ROWS:", len(table))

print("\n===== FULL 170 NS NETWORK STATES =====")

full = contrasts[
    contrasts.period == "0-170"
].copy()

full["abs_difference"] = (
    full.difference_pp.abs()
)

print(
    full.sort_values(
        "abs_difference", ascending=False
    ).drop(
        columns="abs_difference"
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\n===== FINAL 30 NS NETWORK STATES =====")

print(
    contrasts[
        contrasts.period == "140-170"
    ].sort_values(
        "difference_pp", ascending=False
    ).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\n===== FULL 170 NS CO-OCCURRENCE =====")

print(
    pairs[
        pairs.period == "0-170"
    ].groupby(
        ["ligand", "residue_A", "residue_B"]
    )[
        ["both_pct", "excess_cooccurrence_pp"]
    ].mean().reset_index().to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\n===== FULL 170 NS SAMPLED PERSISTENCE =====")

print(
    runs[
        runs.period == "0-170"
    ][[
        "ligand", "replica", "signal",
        "occupancy_pct",
        "mean_complete_run_ps",
        "longest_observed_run_ps",
        "occupied_frames_in_runs_ge100ps_pct"
    ]].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nSTATUS: HBOND NETWORK ANALYSIS COMPLETE")
