from pathlib import Path
import ast
import numpy as np
import pandas as pd
import mdtraj as md

SOURCE = Path(
    "scripts/analyze_AMG315_AEA_ILE267_ALA380_frame_contacts.py"
)
OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_eight_residue_contacts"
)

tree = ast.parse(SOURCE.read_text())

def get_constant(name):
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name) and t.id == name
                for t in node.targets
            ):
                return ast.literal_eval(node.value)
    raise ValueError(f"Missing {name}")

REFERENCES = get_constant("REFERENCES")
PROTEIN_NAMES = get_constant("PROTEIN_NAMES")

TARGETS = {
    178: "HIS",
    200: "PHE",
    267: "ILE",
    268: "PHE",
    376: "LYS",
    379: "PHE",
    380: "ALA",
    383: "SER",
}

STAGES = {
    "140to170ns": (140, 170, 3000),
}

OUT.mkdir(parents=True, exist_ok=True)

for ligand in ("AMG315", "AEA"):
    for replica in ("R1", "R2", "R3"):
        reference = Path(REFERENCES[ligand][replica])
        ref = md.load(str(reference))
        atoms = list(ref.topology.atoms)

        ligand_heavy = np.array([
            a.index for a in atoms
            if a.residue.name == "UNK"
            and a.element is not None
            and a.element.symbol != "H"
        ], dtype=int)

        protein_heavy = {
            a.index for a in atoms
            if a.residue.name in PROTEIN_NAMES
            and a.element is not None
            and a.element.symbol != "H"
        }

        assert len(protein_heavy) == 2426
        assert len(ligand_heavy) == (27 if ligand == "AMG315" else 25)

        residue_atoms = {}

        for number, name in TARGETS.items():
            indices = [
                a.index for a in atoms
                if a.residue.resSeq == number
                and a.residue.name == name
                and a.index in protein_heavy
            ]
            assert indices, f"Missing {name}{number}"
            residue_atoms[number] = np.array(indices, dtype=int)

        destination = OUT / f"{ligand}_{replica}_140to170ns_contacts.tsv"
        assert not destination.exists(), f"Refusing overwrite: {destination}"

        records = []
        global_frame = 14000

        for stage, (start_ns, end_ns, expected) in STAGES.items():
            path = Path(
                f"systems/{ligand}_CB1/replicas/{replica}/"
                f"{ligand}_CB1_prod_{stage}_{replica}.dcd"
            )
            assert path.is_file(), path

            count = 0

            for chunk in md.iterload(
                str(path), top=str(reference), chunk=100
            ):
                assert chunk.n_atoms == ref.n_atoms
                assert chunk.unitcell_lengths is not None

                xyz = chunk.xyz
                box = chunk.unitcell_lengths

                assert np.isfinite(xyz).all()
                assert np.isfinite(box).all()
                assert (box > 0).all()
                assert np.allclose(chunk.unitcell_angles, 90, atol=0.01)

                contacts = {}

                for number, indices in residue_atoms.items():
                    delta = (
                        xyz[:, ligand_heavy, None, :] -
                        xyz[:, None, indices, :]
                    )

                    delta -= box[:, None, None, :] * np.round(
                        delta / box[:, None, None, :]
                    )

                    dist2 = np.sum(delta * delta, axis=-1)

                    contacts[number] = np.any(
                        dist2 <= 0.4**2, axis=(1, 2)
                    ).astype(np.uint8)

                for i in range(chunk.n_frames):
                    count += 1
                    global_frame += 1

                    row = {
                        "ligand": ligand,
                        "replica": replica,
                        "stage": stage,
                        "frame": global_frame,
                        "time_ns": global_frame / 100,
                    }

                    for number, name in TARGETS.items():
                        row[f"{name}{number}_contact"] = int(
                            contacts[number][i]
                        )

                    records.append(row)

            assert count == expected, (
                f"{ligand} {replica} {stage}: "
                f"{count} frames instead of {expected}"
            )

            print(
                f"{ligand} {replica} {stage}: "
                f"{count} frames PASS",
                flush=True,
            )

        assert global_frame == 17000
        result = pd.DataFrame(records)
        assert len(result) == 3000
        assert not result.duplicated(["ligand", "replica", "frame"]).any()

        result.to_csv(destination, sep="\t", index=False)
        print("SAVED:", destination, flush=True)

print("\nSTATUS: ALL SIX REPLICAS COMPLETE", flush=True)
