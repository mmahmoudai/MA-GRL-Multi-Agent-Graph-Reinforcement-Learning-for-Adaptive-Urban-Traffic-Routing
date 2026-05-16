# MA-GRL: Multi-Agent Graph Reinforcement Learning for Adaptive Urban Traffic Routing

Implementation of the MA-GRL framework for the paper:

> **Decentralized Graph Attention Multi-Agent Reinforcement Learning for Adaptive Urban Traffic Routing**
> Muhammad Mahmoud, Souham Meshoul, Mohamed Batouche, Mohamed Hammad
> *Scientific Reports* (2026)

## Release and DOI

- Version: `v1.0.0`
- DOI: pending Zenodo release

Zenodo metadata is provided in `.zenodo.json`, and citation metadata is provided in `CITATION.cff`. After Zenodo mints the DOI for the GitHub release, replace the pending DOI text with the generated DOI.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- PyTorch Geometric 2.3+
- SUMO 1.18.0+ (Simulation of Urban Mobility)
- gymnasium, scipy, matplotlib, seaborn, pyyaml, tqdm

### Install Dependencies

```bash
pip install torch torchvision torch-geometric
pip install gymnasium scipy matplotlib seaborn pyyaml tqdm wandb
```

### Install SUMO

Follow the [official SUMO installation guide](https://sumo.dlr.de/docs/Installing/index.html).

Set the environment variable:
```bash
# Linux
export SUMO_HOME=/usr/share/sumo

# Windows
set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo
```

Verify:
```bash
sumo --version
```

## Dataset Setup

```bash
python scripts/download_datasets.py --dataset monaco
python scripts/download_datasets.py --dataset lust
python scripts/download_datasets.py --dataset bologna
```

Scenarios:
- [Monaco MoST](https://github.com/lcodeca/MoSTScenario) (Codeca & Harri, VNC 2017)
- [Luxembourg LuST](https://github.com/lcodeca/LuSTScenario) (Codeca et al., IEEE MITS 2017)
- Bologna (DLR-TS/sumo-scenarios)

## Running Experiments

### Full Publication Pipeline

```bash
python scripts/run_full_publication.py --mode full --device cuda
```

Runs: training (5 seeds), baseline evaluation, ablation studies, transfer learning, statistical analysis, and figure generation.

### Individual Steps

```bash
python scripts/run_full_publication.py --mode main --device cuda      # Training + baselines
python scripts/run_full_publication.py --mode ablation --device cuda   # Ablation studies
python scripts/run_full_publication.py --mode transfer --device cuda   # Transfer learning
python scripts/run_full_publication.py --mode figures                  # Figures from results
```

### Quick Verification

```bash
python scripts/run_full_publication.py --mode quick --device cpu
```

### Single Training Run

```bash
python scripts/train.py --config config/config.yaml --scenario monaco
```

## Configuration

Edit `config/config.yaml`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| GAT layers | 3 | Number of attention layers |
| Attention heads | 8 | Per-layer heads |
| Hidden dimension | 128 | Embedding size |
| Episodes | 2000 | Training episodes |
| Steps/episode | 3600 | Simulation seconds |
| Agents | 100 | Controlled vehicles |
| Seeds | 5 | Random seeds |
| Coordination weight | 0.1 | Lambda_coord |

## Output Structure

```
outputs/publication_new/<timestamp>/
    checkpoints/                      # Model weights per seed
    figures/                          # PDF/PNG figures
    full_experiment_report.json       # Results + statistics
```

## Project Structure

```
codes/
    config/config.yaml
    data/networks/{monaco,lust,bologna}/
    src/
        models/          # GATv2 encoder, Actor-Critic, MAPPO
        envs/            # SUMO environment wrapper
        baselines/       # Dijkstra, GA baselines
        utils/           # Metrics, graph utils, visualization
    scripts/
        run_full_publication.py     # Complete experiment pipeline
        run_experiment.py           # Single experiment runner
        train.py                    # Training script
        evaluate.py                 # Evaluation
        generate_figures.py         # Figures from result files
        generate_benchmark_figures.py  # Benchmark figures
        analyze_results.py          # Statistical analysis
        download_datasets.py        # Dataset download
```

## Citation

```bibtex
@article{mahmoud2026magrl,
  title={Decentralized Graph Attention Multi-Agent Reinforcement Learning for Adaptive Urban Traffic Routing},
  author={Mahmoud, Muhammad and Meshoul, Souham and Batouche, Mohamed and Hammad, Mohamed},
  journal={Scientific Reports},
  year={2026}
}
```

## Acknowledgements

This work is supported by Princess Nourah bint Abdulrahman University Researchers Supporting Project number (PNURSP2026R196).
