# Extended workflow and provenance

Original project root: `~/cannabinoid_receptor_modeling`. This release candidate was built from the original v1.0.0 GitHub ZIP and the final 170 ns Nibi archive and subsequent experimental comparison archive. `extended_script_sources.tsv` records the copied scripts. Original v1 source files are retained; any replaced copies are preserved in `historical_v1/`.

## Production
Three replicas per ligand, 0–80, 80–90, 90–110, 110–140, 140–170 ns; 10 ps saved-coordinate cadence. See original and extended Slurm scripts. AEA final 140–170 ns was run on Rorqual from the 140 ns serialized state (not the unsuccessful binary-checkpoint validation). XML restart preserves positions, velocities, box, time and parameters but not stochastic RNG state. The exact Rorqual array submission wrapper was not found in the supplied archives. `run_CB1_state_continuation.py` is the recovered continuation implementation. Historical Nibi AEA 140–170 ns checkpoint wrappers are retained for provenance only, not the final AEA production route. AMG315 recovery wrappers are historical recovery jobs, not additional independent replicas. Do not count validation or recovery segments twice.

## Analysis order (original paths and archived intermediate inputs required)
1. Historical 80 ns analysis; extend contacts and microswitches with the 80–140 and 140–170 scripts and PBC validation. The exact interactive consolidation commands for some contact/microswitch summaries are not separately archived in the supplied script directory.
2. `analyze_AMG315_AEA_80to170ns_stability.py`, then `summarize_AMG315_AEA_170ns_stability.py`.
3. `analyze_AMG315_AEA_170ns_hbonds.py`, then `summarize_AMG315_AEA_170ns_hbonds.py`, `analyze_AMG315_AEA_170ns_hbond_networks.py`, `summarize_AMG315_AEA_170ns_all_contacts.py`.
4. `extract_CB1_170ns_pose_features.py`, `analyze_CB1_170ns_conformational_dispersion.py`, `analyze_CB1_170ns_expanded_clustering.py`, `analyze_CB1_170ns_ligand_only_clustering.py`, `analyze_CB1_170ns_state_dynamics.py`, `analyze_CB1_170ns_pose_hbond_integration.py`.
5. `analyze_CB1_170ns_aromatic_packing.py`, `summarize_CB1_170ns_aromatic_packing.py`, `analyze_CB1_170ns_aromatic_rotamers.py`.
6. `analyze_CB1_170ns_conformational_coupling.py`, `analyze_CB1_170ns_coupling_sensitivity.py`, `analyze_CB1_170ns_state_receptor_coupling.py`, `analyze_CB1_170ns_temporal_robustness.py`, `summarize_CB1_170ns_final_evidence.py`, `finalize_CB1_170ns_evidence.py`.
7. `analyze_CB1_170ns_published_toggle.py`, `summarize_CB1_170ns_published_toggle.py`, `analyze_CB1_experimental_structures.py`. Copy the five supplied PDBs into the original `results/AMG315_AEA_CB1_mechanistic_revision/extended_170ns_experimental_comparison/experimental_structures/` directory for the original structural script. `publication/compare_8GHV_polar_contacts.py` and `extract_structural_figure_data.py` retain their original archive-based interfaces; extracted source tables are already provided.

Original workflow scripts may refuse to overwrite existing outputs; run in a separate working directory. No raw trajectories are shipped here. The figure-source data preparation is partly represented by the supplied extracted data, not a fully automated raw-to-figure build. The standalone plot generation is the tested reproducibility target of this release candidate. Source code syntax and supplied table/checksum validation do not constitute an independent re-run of the full HPC calculations.

## Data lineage
Main Nibi archive SHA256: `13d708850d90b503f3f55a1ce47183ce270365ba5ec64a94d523f55ca02a9705`.
Supplemental experimental archive SHA256: `67268f4b72acae8cbe2056936407b4dd359752219040146c9bb4c61f5dabfb7e`.
See `publication/supplementary_tables/TABLE_INDEX.tsv` for the per-table source and checksum. Experimental structure files are independently checksummed against `publication/source_data/experimental_structure_metrics.tsv`.
