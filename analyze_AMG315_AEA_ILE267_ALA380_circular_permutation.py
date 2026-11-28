from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("results/AMG315_AEA_CB1_mechanistic_revision")
CONTACT_DIR = ROOT / "additional_frame_contacts"
MICRO_DIR = Path("results/AMG315_AEA_CB1_80ns_microswitch_comparison")
OUT = ROOT / "additional_contact_permutations"

METRIC = "ARG214_ASP338_ionic_lock_min_A"
N_PERM = 5000
MIN_STATE_FRAMES = 20
SEED = 20261008

TARGETS = [
    ("AEA", "ALA380"),
    ("AMG315", "ALA380"),
    ("AEA", "ILE267"),
    ("AMG315", "ILE267"),
]

rng = np.random.default_rng(SEED)

micro_files = []
for p in MICRO_DIR.glob("*frame_metrics.tsv"):
    header = pd.read_csv(p, sep="\t", nrows=0).columns
    if set(("ligand", "replica", "frame", METRIC)).issubset(header):
        micro_files.append(p)

if len(micro_files) != 1:
    raise RuntimeError(
        f"Expected one integrated microswitch table: {micro_files}"
    )

micro = pd.read_csv(
    micro_files[0],
    sep="\t",
    usecols=["ligand", "replica", "frame", METRIC]
)

assert len(micro) == 48000
assert not micro.duplicated(
    ["ligand", "replica", "frame"]
).any()

results = []
null_records = []

for ligand, residue in TARGETS:

    print(f"\n===== {ligand} – {residue} =====", flush=True)

    contact_tables = []
    for replica in ("R1", "R2", "R3"):
        p = CONTACT_DIR / f"{ligand}_{replica}_frame_contacts.tsv"
        contact_tables.append(pd.read_csv(p, sep="\t"))

    contacts = pd.concat(contact_tables, ignore_index=True)

    col = f"{residue}_contact"

    joined = contacts[
        ["ligand", "replica", "frame", col]
    ].merge(
        micro,
        on=["ligand", "replica", "frame"],
        validate="one_to_one"
    )

    assert len(joined) == 24000
    assert joined[METRIC].notna().all()

    joined["interval"] = (
        (joined.frame - 1) // 1000
    )

    blocks = {}
    observed_replica = {}

    for replica in ("R1", "R2", "R3"):

        rep = joined[joined.replica == replica]

        assert len(rep) == 8000
        assert np.array_equal(
            np.sort(rep.frame.to_numpy()),
            np.arange(1, 8001)
        )

        eligible_blocks = []
        observed_deltas = []

        for interval in range(8):

            sub = rep[
                rep.interval == interval
            ].sort_values("frame")

            assert len(sub) == 1000

            state = sub[col].to_numpy(dtype=np.int8)
            values = sub[METRIC].to_numpy(dtype=float)

            n_present = int(state.sum())
            n_absent = len(state) - n_present

            if (
                n_present < MIN_STATE_FRAMES
                or n_absent < MIN_STATE_FRAMES
            ):
                continue

            observed_delta = (
                values[state == 1].mean()
                - values[state == 0].mean()
            )

            eligible_blocks.append((state, values))
            observed_deltas.append(observed_delta)

        if not eligible_blocks:
            raise RuntimeError(
                f"No eligible intervals: {ligand} {replica}"
            )

        blocks[replica] = eligible_blocks
        observed_replica[replica] = float(
            np.mean(observed_deltas)
        )

    observed = float(
        np.mean(list(observed_replica.values()))
    )

    null = np.empty(N_PERM, dtype=float)

    for iteration in range(N_PERM):

        replica_deltas = []

        for replica in ("R1", "R2", "R3"):

            block_deltas = []

            for state, values in blocks[replica]:

                # Shift by at least one frame.
                shift = int(
                    rng.integers(1, len(state))
                )

                shifted = np.roll(state, shift)

                delta = (
                    values[shifted == 1].mean()
                    - values[shifted == 0].mean()
                )

                block_deltas.append(delta)

            replica_deltas.append(
                np.mean(block_deltas)
            )

        null[iteration] = np.mean(replica_deltas)

    # Two-sided test centered on the empirical null.
    null_center = float(np.mean(null))
    observed_deviation = abs(observed - null_center)
    null_deviations = abs(null - null_center)

    p_value = (
        1 + np.count_nonzero(
            null_deviations >= observed_deviation
        )
    ) / (N_PERM + 1)

    results.append({
        "ligand": ligand,
        "residue": residue,
        "metric": METRIC,
        "observed_mean_delta_A": observed,
        "R1_delta_A": observed_replica["R1"],
        "R2_delta_A": observed_replica["R2"],
        "R3_delta_A": observed_replica["R3"],
        "null_mean_A": null_center,
        "null_SD_A": float(np.std(null, ddof=1)),
        "null_2p5_A": float(np.quantile(null, 0.025)),
        "null_97p5_A": float(np.quantile(null, 0.975)),
        "permutation_p_two_sided": p_value,
        "n_permutations": N_PERM,
    })

    for value in null:
        null_records.append({
            "ligand": ligand,
            "residue": residue,
            "null_delta_A": float(value),
        })

    print(
        f"Observed: {observed:+.4f} Å | "
        f"Null: {null_center:+.4f} Å | "
        f"p={p_value:.5f}",
        flush=True
    )

summary = pd.DataFrame(results)

# Holm adjustment across the four selected comparisons.
p = summary.permutation_p_two_sided.to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))
running = 0.0

for rank, index in enumerate(order):
    candidate = min(
        1.0, (len(p) - rank) * p[index]
    )
    running = max(running, candidate)
    adjusted[index] = running

summary["holm_p_four_tests"] = adjusted

# Preserve previous results: refuse to overwrite this step's outputs.
OUT.mkdir(parents=True, exist_ok=True)
summary_path = OUT / "contact_circular_permutation_summary.tsv"
null_path = OUT / "contact_circular_permutation_null.tsv"

if summary_path.exists() or null_path.exists():
    raise RuntimeError(
        "Permutation output already exists; refusing overwrite."
    )

summary.to_csv(
    summary_path, sep="\t", index=False
)

pd.DataFrame(null_records).to_csv(
    null_path, sep="\t", index=False
)

print("\n===== FINAL PERMUTATION RESULTS =====")
print(summary.round(5).to_string(index=False))

print("\nSTATUS: PASS")
