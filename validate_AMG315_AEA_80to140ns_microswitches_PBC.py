from pathlib import Path
import ast
import numpy as np
import pandas as pd
import mdtraj as md

SOURCE = Path("scripts/analyze_AMG315_AEA_CB1_80ns_microswitches.py")
OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_140ns_microswitches_PBC_validation"
)

def source_object(name):
    tree = ast.parse(SOURCE.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                if name == "SYSTEMS":
                    return eval(
                        compile(
                            ast.Expression(node.value),
                            str(SOURCE),
                            "eval",
                        ),
                        {"Path": Path},
                        {},
                    )
                return ast.literal_eval(node.value)
    raise ValueError(f"Missing source definition: {name}")

SYSTEMS = source_object("SYSTEMS")
LINEAR = source_object("LINEAR")
CIRCULAR = source_object("CIRCULAR")

# Execute only the original function definitions, not its analysis.
tree = ast.parse(SOURCE.read_text())
functions = ast.Module(
    body=[n for n in tree.body if isinstance(n, ast.FunctionDef)],
    type_ignores=[]
)
namespace = {"np": np, "md": md}
exec(compile(functions, str(SOURCE), "exec"), namespace)
selections = namespace["selections"]

STAGES = [
    ("80to90ns", 1000),
    ("90to110ns", 2000),
    ("110to140ns", 3000),
]

OUT.mkdir(parents=True, exist_ok=True)

for ligand in ("AMG315", "AEA"):
    system = SYSTEMS[ligand]

    for replica in ("R1", "R2", "R3"):
        reference_path = (
            system["base"] / system["references"][replica]
        )
        reference = md.load(str(reference_path))
        assert reference.n_atoms == system["atoms"]

        selected = selections(reference.topology)

        output = OUT / f"{ligand}_{replica}_80to140ns_microswitches.tsv"
        assert not output.exists(), f"Refusing overwrite: {output}"

        records = []
        frame_offset = 8000

        for stage, expected_frames in STAGES:
            trajectory_path = (
                system["base"] / "replicas" / replica /
                f"{ligand}_CB1_prod_{stage}_{replica}.dcd"
            )
            assert trajectory_path.is_file(), trajectory_path

            count = 0

            for chunk in md.iterload(
                str(trajectory_path),
                top=str(reference_path),
                chunk=100,
            ):
                assert chunk.n_atoms == system["atoms"]

                ionic = md.compute_distances(
                    chunk, selected["ionic_pairs"], periodic=True
                ).min(axis=1)

                tm_distance = md.compute_distances(
                    chunk, selected["tm3_tm6"], periodic=True
                )[:, 0]

                npy_distance = md.compute_distances(
                    chunk, selected["npy"], periodic=True
                )[:, 0]

                trp = md.compute_dihedrals(
                    chunk, selected["trp_chi2"], periodic=True
                )[:, 0]

                tyr = md.compute_dihedrals(
                    chunk, selected["tyr_chi1"], periodic=True
                )[:, 0]

                frames = np.arange(
                    frame_offset + count + 1,
                    frame_offset + count + chunk.n_frames + 1,
                )

                records.append(pd.DataFrame({
                    "ligand": ligand,
                    "replica": replica,
                    "frame": frames,
                    "time_ps": frames * 10.0,
                    LINEAR[0]: ionic * 10.0,
                    LINEAR[1]: tm_distance * 10.0,
                    LINEAR[2]: npy_distance * 10.0,
                    CIRCULAR[0]: np.rad2deg(trp),
                    CIRCULAR[1]: np.rad2deg(tyr),
                }))

                count += chunk.n_frames

            assert count == expected_frames, (
                ligand, replica, stage, count, expected_frames
            )

            frame_offset += count
            print(
                f"{ligand} {replica} {stage}: "
                f"{count} frames PASS",
                flush=True,
            )

        result = pd.concat(records, ignore_index=True)

        assert len(result) == 6000
        assert result.frame.iloc[0] == 8001
        assert result.frame.iloc[-1] == 14000
        assert result.frame.is_unique
        assert np.isfinite(
            result[LINEAR + CIRCULAR].to_numpy(float)
        ).all()

        result.to_csv(output, sep="\t", index=False)

        print("SAVED:", output, flush=True)

print("\nSTATUS: ALL SIX MICROSWITCH EXTENSIONS COMPLETE")
