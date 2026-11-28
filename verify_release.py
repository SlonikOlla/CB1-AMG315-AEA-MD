from pathlib import Path
import csv, hashlib, ast
root=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
with (root/'publication/supplementary_tables/TABLE_INDEX.tsv').open() as f:
    rows=list(csv.DictReader(f,delimiter=chr(9)))
for row in rows:
    p=root/'publication/supplementary_tables'/row['file']
    assert sha(p)==row['sha256'],p
with (root/'publication/source_data/experimental_structure_metrics.tsv').open() as f:
    structures=list(csv.DictReader(f,delimiter=chr(9)))
for row in structures:
    p=root/'reference_structures'/(row['PDB']+'.pdb')
    assert sha(p)==row['SHA256'],p
with (root/'docs/extended_script_sources.tsv').open() as f:
    for row in csv.DictReader(f,delimiter=chr(9)):
        p=root/row['release_path']; assert sha(p)==row['sha256'],p
for p in root.rglob('*.py'):
    ast.parse(p.read_text(),filename=str(p))
print(f'PASS: {len(rows)} supplementary tables; {len(structures)} PDB files; extended script checksums; Python syntax')
