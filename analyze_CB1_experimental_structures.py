from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

OUT = Path(
    "results/AMG315_AEA_CB1_mechanistic_revision/"
    "extended_170ns_experimental_comparison"
)

structures = {
    "5U09": "inactive",
    "5TGZ": "inactive",
    "8GHV": "active_Gi",
    "6N4B": "active_Gi",
    "6KPG": "active_Gi"
}

residues = {
    178: "HIS",
    200: "PHE",
    214: "ARG",
    267: "ILE",
    338: "ASP",
    342: "ALA",
    356: "TRP",
    376: "LYS",
    383: "SER",
    386: "CYS",
    393: "ASN",
    397: "TYR"
}

phe_ring = [
    "CG", "CD1", "CD2",
    "CE1", "CE2", "CZ"
]

trp_ring = [
    "CG", "CD1", "CD2",
    "NE1", "CE2", "CE3",
    "CZ2", "CZ3", "CH2"
]

def distance(a, b):

    return float(np.linalg.norm(a-b))

def minimum_distance(a, b):

    return float(
        np.linalg.norm(
            a[:, None, :]-b[None, :, :],
            axis=2
        ).min()
    )

def normal(a):

    centered = a-a.mean(axis=0)

    return np.linalg.svd(
        centered,
        full_matrices=False
    )[2][-1]

def plane_angle(a, b):

    dot = abs(
        np.dot(normal(a), normal(b))
    )

    return float(
        np.degrees(
            np.arccos(np.clip(dot, 0, 1))
        )
    )

def dihedral(p):

    p = np.asarray(p)

    b0 = p[0]-p[1]
    b1 = p[2]-p[1]
    b2 = p[3]-p[2]

    b1 = b1/np.linalg.norm(b1)

    v = b0-np.dot(b0, b1)*b1
    w = b2-np.dot(b2, b1)*b1

    return float(np.degrees(
        np.arctan2(
            np.dot(np.cross(b1, v), w),
            np.dot(v, w)
        )
    ))

rows = []

for pdb, category in structures.items():

    path = (
        OUT / "experimental_structures" /
        f"{pdb}.pdb"
    )

    raw = path.read_bytes()

    chains = {}

    for line in raw.decode().splitlines():

        if line.startswith("ENDMDL"):
            break

        if not line.startswith("ATOM  "):
            continue

        chain = line[21]
        resname = line[17:20].strip()
        resnum = int(line[22:26])
        insertion = line[26].strip()

        if insertion:
            continue

        if residues.get(resnum) != resname:
            continue

        atom = line[12:16].strip()
        alt = line[16].strip()

        occupancy = float(line[54:60])

        xyz = np.array([
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54])
        ])

        assert np.isfinite(xyz).all()

        atoms = chains.setdefault(chain, {})

        key = (resnum, atom)

        priority = (
            occupancy,
            int(alt in ("", "A"))
        )

        if (
            key not in atoms or
            priority > atoms[key][0]
        ):

            atoms[key] = (priority, xyz)

    scores = {
        c: len({key[0] for key in atoms})
        for c, atoms in chains.items()
    }

    print("\nSTRUCTURE:", pdb)
    print("Chain residue matches:", scores)

    assert scores, (
        pdb, "No matching CB1 chains"
    )

    candidates = [
        c for c, n in scores.items()
        if n == max(scores.values())
    ]

    assert len(candidates) == 1, (
        pdb, candidates
    )

    chain = candidates[0]

    assert scores[chain] >= 8

    atoms = chains[chain]

    print("Selected receptor chain:", chain)

    def get(resnum, atom):

        return atoms[(resnum, atom)][1]

    def group(resnum, names):

        return np.array([
            get(resnum, name)
            for name in names
        ])

    def aromatic_centroid():

        return distance(
            group(200, phe_ring).mean(axis=0),
            group(356, trp_ring).mean(axis=0)
        )

    def aromatic_minimum():

        return minimum_distance(
            group(200, phe_ring),
            group(356, trp_ring)
        )

    measurements = {
        "W356_CB_C386_CA_distance_A":
            lambda: distance(
                get(356, "CB"),
                get(386, "CA")
            ),

        "centroid_A":
            aromatic_centroid,

        "minimum_distance_A":
            aromatic_minimum,

        "plane_angle_deg":
            lambda: plane_angle(
                group(200, phe_ring),
                group(356, trp_ring)
            ),

        "ARG214_ASP338_ionic_lock_min_A":
            lambda: minimum_distance(
                group(214, ["NH1", "NH2"]),
                group(338, ["OD1", "OD2"])
            ),

        "ARG214_CA_ALA342_CA_distance_A":
            lambda: distance(
                get(214, "CA"),
                get(342, "CA")
            ),

        "ASN393_CG_TYR397_OH_distance_A":
            lambda: distance(
                get(393, "CG"),
                get(397, "OH")
            ),

        "TRP356_chi2_deg":
            lambda: dihedral(
                group(356, [
                    "CA", "CB", "CG", "CD1"
                ])
            ),

        "TYR397_chi1_deg":
            lambda: dihedral(
                group(397, [
                    "N", "CA", "CB", "CG"
                ])
            )
    }

    row = {
        "PDB": pdb,
        "category": category,
        "chain": chain,
        "matched_residues": scores[chain],
        "SHA256": hashlib.sha256(raw).hexdigest()
    }

    for metric, calculate in measurements.items():

        try:

            value = calculate()

            assert np.isfinite(value)

            row[metric] = value

        except KeyError as e:

            print("MISSING ATOM:", metric, e)

            row[metric] = np.nan

    rows.append(row)

df = pd.DataFrame(rows)

assert len(df) == 5

d = df.W356_CB_C386_CA_distance_A

df["published_active_like"] = np.where(
    d.notna(),
    (d > 6.7).astype(float),
    np.nan
)

path = OUT / "CB1_experimental_structure_metrics.tsv"

df.to_csv(path, sep=chr(9), index=False)

print("\n===== EXPERIMENTAL STRUCTURAL METRICS =====")

print(
    df.drop(columns="SHA256").to_string(
        index=False,
        float_format=lambda v: f"{v:.4f}"
    )
)

print("\nSAVED:", path)

print("\nSTATUS: EXPERIMENTAL STRUCTURE COMPARISON PASS")
