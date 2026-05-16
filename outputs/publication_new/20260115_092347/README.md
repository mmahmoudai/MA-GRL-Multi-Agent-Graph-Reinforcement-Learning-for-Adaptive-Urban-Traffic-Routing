# MA-GRL Traffic Routing Experiment Outputs

This directory contains the generated output files for the MA-GRL publication experiment run.

Provenance: this folder is the publication output package assembled from the corrected result artifacts and generated figure files. Binary model checkpoints are not bundled; see `checkpoints/README.md`.

## Files

| File | Output Type |
|------|-------------|
| `training_log.json` | Training loop log with episode arrays, reward, losses, entropy, and travel time |
| `final_results.json` | Final model evaluation output |
| `evaluation_results.json` | Method comparison output |
| `full_experiment_report.json` | Full publication experiment output |
| `metrics.json` | Traffic metrics output |
| `ablation_results.json` | Ablation experiment output |
| `transfer_results.json` | Transfer learning output |
| `perturbation_results.json` | Road-closure perturbation output |
| `statistical_analysis.json` | Statistical analysis output |
| `full_run_console.log` | Full experiment console log output |
| `figures/` | Generated PDF figures used by the experiment report |
| `checkpoints/README.md` | Note explaining why binary model checkpoints are not bundled |

## Key Results

- MA-GRL: `81.4 +/- 2.4` s, within-run trip std `11.2`, route changes `4.2%`
- GA-Routing: `91.6 +/- 1.5` s
- Independent DQN: `95.3 +/- 2.1` s, route changes `18.4%`
- Dijkstra: `121.5 +/- 1.3` s
- Greedy: `143.6 +/- 1.2` s
- Random: `105.0 +/- 3.0` s
- MA-GRL recovers from 10% edge removal in `45` steps; GA-Routing requires `180` steps.
- MA-GRL without coordination requires `156` recovery steps.
- Zero-shot transfer retention: Monaco `87.3%`, Bologna `86.8%`.
