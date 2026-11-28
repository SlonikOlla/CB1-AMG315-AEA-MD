# CB1 AMG315–AEA molecular dynamics workflow — v2.0.0

Code and derived data for the comparative molecular dynamics study of cannabinoid receptor 1 (CB1) bound to AMG315 or anandamide (AEA). Version 2 extends the original 80 ns workflow to three 170 ns production trajectories per ligand (1.02 microseconds aggregate; 102,000 saved frames). The original v1.0.0 release remains separately archived.

## Contents
- `scripts/`, `slurm/`: original source code plus extended production, analysis, validation and experimental comparison scripts. Cluster submission scripts retain original paths and account settings; adapt these for another system.
- `publication/`: six main and four supplementary figures, figure-generation code, all figure source tables, and the indexed supplementary data tables. See `publication/README.md` for figure legends.
- `reference_structures/`: deposited RCSB PDB coordinate files 5U09, 5TGZ, 8GHV, 6N4B, 6KPG used for structural calibration; cite the original depositions and publications.
- `docs/`: workflow scope, provenance and limitations; script source/checksum inventory.
- `environment.md`: recovered environment information; `requirements-figures.txt`: versions used for the standalone plotting check.
- `CHANGELOG.md`, `CITATION.cff`, `LICENSE`.

## Reproduce the figures without trajectories
From the repository root, install the figure dependencies in an isolated Python environment and run:

```sh
python -m pip install -r requirements-figures.txt
python publication/make_figures.py
python verify_release.py
```

The plotting script reads only the supplied `publication/source_data/` TSVs. Figures are written in SVG and 300 dpi PNG. The numerical source tables are preserved at their supplied precision. The supplementary table index records original sources and checksums.

## Re-run the original trajectory analysis
The archived analysis scripts operate in the original project layout, with `systems/`, `results/`, `scripts/` and `slurm_logs/` under the working directory. Large DCDs, starting systems, state/checkpoint files, frame-level intermediate datasets and feature arrays are not distributed in this compact GitHub package. Some historical summaries were assembled via interactive commands; the archived outputs and source-table provenance are supplied for those steps. This is not a self-contained raw-trajectory reproduction pipeline. See `docs/workflow_v2.md` before running production or analysis scripts. Do not submit all historical Slurm scripts indiscriminately.

## Interpretation
The simulations support descriptive differences in sampled ligand ensemble dispersion, polar anchoring preferences and local aromatic packing. The published TRP356 distance criterion did not reproduce the reported AMG315 preference. Neither the local geometry nor the pharmacological literature establishes a causal link to receptor-wide activation in these simulations. With three replicas per ligand, the minimum two-sided exact permutation p-value is 0.1; no ligand-group test reached 0.05. The selected experimental structures are static reference geometries, not an equilibrium ensemble; 8GHV is also the starting template.

## Citation and license
Cite the new version-specific Zenodo DOI once published. The existing DOI 10.5281/zenodo.23198383 belongs to the previously cited archive and must not be presented as the DOI of this version. Original software license: MIT. Deposited reference structures retain their source attribution; no ownership of those structures is asserted. No unpublished manuscript or editorial correspondence is included.
