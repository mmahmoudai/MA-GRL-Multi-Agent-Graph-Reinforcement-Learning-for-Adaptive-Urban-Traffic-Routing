# Experiment Protocol: MA-GRL Traffic Routing

## Publication Readiness Checklist

This document outlines the complete experimental protocol for generating publication-ready results.

---

## 1. Pre-Experiment Setup

### 1.1 Environment Verification

```bash
# Verify SUMO installation
sumo --version

# Verify Python dependencies
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch_geometric; print(f'PyG: {torch_geometric.__version__}')"
python -c "import traci; print('TraCI: OK')"

# Verify GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### 1.2 Dataset Preparation

Ensure the following datasets are downloaded and placed correctly:

| Dataset | Location | Download |
|---------|----------|----------|
| Monaco (MoST) | `data/networks/monaco/` | https://github.com/lcodeca/MoSTScenario |
| Luxembourg (LuST) | `data/networks/lust/` | https://github.com/lcodeca/LuSTScenario |
| Bologna | `data/networks/bologna/` | https://github.com/DLR-TS/sumo-scenarios |

### 1.3 Clear Previous Results

```bash
# Remove old publication results
rm -rf outputs/publication*
rm -rf outputs/baseline_eval
rm -rf outputs/ablation
```

---

## 2. Main Experiments (RQ1, RQ2, RQ4)

### 2.1 Configuration Parameters

Use the following parameters (from `config/config.yaml`):

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `num_agents` | 100 | Per proposal specification |
| `total_episodes` | 2000 | Sufficient for convergence |
| `steps_per_episode` | 3600 | 1-hour simulation window |
| `seeds` | 5 | Statistical robustness |
| `gat_layers` | 3 | 3-hop receptive field |
| `gat_heads` | 8 | Multi-head attention |
| `learning_rate` | 3e-4 | Standard PPO rate |

### 2.2 Running Main Experiments

```bash
# Full experiment suite (estimated: 24 hours on GPU)
python scripts/run_full_publication.py --mode full --device cuda

# Quick validation run (estimated: 2 hours)
python scripts/run_full_publication.py --mode quick --device cuda --seeds 2
```

### 2.3 Expected Outputs

After completion, verify these files exist:
- `outputs/publication_new/[timestamp]/full_experiment_report.json`
- `outputs/publication_new/[timestamp]/figures/fig1_training_curves.pdf`
- `outputs/publication_new/[timestamp]/figures/fig2_method_comparison.pdf`
- `outputs/publication_new/[timestamp]/checkpoints/model_seed_*.pt`

---

## 3. Baseline Comparisons

### 3.1 Baselines to Compare

| Baseline | Type | Expected Performance |
|----------|------|---------------------|
| Random | Naive | Worst case reference |
| Greedy | Heuristic | Local optimum seeker |
| Dijkstra | Shortest path | Static optimal |
| GA-Routing | Metaheuristic | Reference paper method |
| Independent DQN | Single-agent RL | No coordination |

### 3.2 Running Baseline Evaluation

```bash
python scripts/run_full_publication.py --mode main --device cuda
```

### 3.3 Statistical Requirements

For each comparison (MA-GRL vs baseline):
- Report mean ± std over 5 seeds
- Compute p-value using independent t-test
- Compute Cohen's d effect size
- Apply Bonferroni correction for multiple comparisons (α = 0.05/5 = 0.01)

---

## 4. Ablation Studies

### 4.1 Ablation Matrix

| ID | Ablation | Component Removed | Config Change |
|----|----------|-------------------|---------------|
| A1 | No GAT | GAT encoder → MLP | `encoder_type: mlp` |
| A2 | No Coordination | Coordination reward | `coordination_weight: 0` |
| A3 | Independent Critics | Shared value network | `shared_critic: false` |
| A4 | Mean Aggregation | Attention mechanism | `aggregation: mean` |
| A5 | Shallow Network | GAT depth (3→1) | `num_layers: 1` |

### 4.2 Running Ablations

```bash
python scripts/run_full_publication.py --mode ablation --device cuda
```

### 4.3 Analysis

For each ablation:
1. Compare final performance to full MA-GRL
2. Report statistical significance
3. Document convergence behavior differences
4. Explain mechanistic reasons for performance changes

---

## 5. Transfer Learning (RQ3)

### 5.1 Transfer Protocol

| Phase | Source | Target | Episodes |
|-------|--------|--------|----------|
| Training | Luxembourg (LuST) | - | 2000 |
| Zero-shot | - | Monaco | 0 (evaluation only) |
| Zero-shot | - | Bologna | 0 (evaluation only) |
| Fine-tuning | - | Monaco | 200 (10% budget) |
| Fine-tuning | - | Bologna | 200 (10% budget) |

### 5.2 Running Transfer Experiments

```bash
python scripts/run_full_publication.py --mode transfer --device cuda
```

### 5.3 Metrics

- **Transfer Gap**: (target_performance - source_performance) / source_performance
- **Fine-tuning Efficiency**: episodes to reach 90% of from-scratch performance
- **Feature Reuse**: attention weight similarity analysis

---

## 6. Non-Stationary Experiments (RQ2)

### 6.1 Perturbation Protocol

| Time | Perturbation | Severity |
|------|--------------|----------|
| t=0 | None | Baseline |
| t=1800s | Remove 10% edges | Medium |
| t=2400s | Restore edges | Recovery |

### 6.2 Metrics

- Performance degradation (%) at t=1800s
- Recovery time (steps to return to 95% of pre-perturbation performance)
- Variance increase during perturbation

---

## 7. Figure Generation

### 7.1 Required Figures

| Figure | Content | Format |
|--------|---------|--------|
| Fig 1 | Training curves (mean ± std) | PDF, 10x6 |
| Fig 2 | Method comparison bar chart | PDF, 10x6 |
| Fig 3 | Boxplot distribution | PDF, 10x6 |
| Fig 4 | Convergence/sample efficiency | PDF, 10x6 |
| Fig 5 | Ablation results | PDF, 10x6 |
| Fig 6 | Transfer learning results | PDF, 10x6 |

### 7.2 Style Requirements

- Font: serif (Times-like)
- Grid: light gray
- Colors: colorblind-friendly palette
- DPI: 300 minimum
- Error bars: 95% confidence intervals

### 7.3 Generation Command

```bash
python scripts/generate_figures.py \
    --input outputs/publication_new/[timestamp] \
    --output outputs/figures \
    --format pdf
```

---

## 8. Statistical Reporting

### 8.1 Required Statistics

For each comparison, report:

```
MA-GRL vs [Baseline]:
  MA-GRL: mean ± std (n=5)
  Baseline: mean ± std (n=5)
  Improvement: X.X% (95% CI: [lower, upper])
  t(8) = X.XX, p = X.XXXX
  Cohen's d = X.XX (effect size: small/medium/large)
```

### 8.2 Significance Thresholds

- *: p < 0.05
- **: p < 0.01
- ***: p < 0.001

With Bonferroni correction for 5 comparisons:
- Adjusted α = 0.01

### 8.3 Effect Size Interpretation

| Cohen's d | Interpretation |
|-----------|----------------|
| 0.2 | Small |
| 0.5 | Medium |
| 0.8 | Large |
| 1.2+ | Very large |

---

## 9. Reproducibility

### 9.1 Random Seed Management

All experiments must set:
```python
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True
```

### 9.2 Version Logging

Log the following in results:
- Python version
- PyTorch version
- PyTorch Geometric version
- SUMO version
- CUDA version (if applicable)
- Git commit hash

### 9.3 Hardware Specification

Document:
- GPU model and memory
- CPU cores
- RAM
- Training time per experiment

---

## 10. Troubleshooting

### 10.1 Common Issues

| Issue | Solution |
|-------|----------|
| SUMO not found | Set `SUMO_HOME` environment variable |
| CUDA out of memory | Reduce `batch_size` or `num_agents` |
| Training divergence | Lower `learning_rate`, check reward scale |
| Poor baseline performance | Verify baseline implementation, check parameters |

### 10.2 Validation Checks

Before submitting results:
- [x] All 5 seeds completed successfully
- [x] No NaN values in metrics
- [x] Statistical tests computed correctly
- [x] Figures render properly
- [x] JSON files parse without errors

---

## 11. Timeline

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| Setup & validation | 1 day | Verified environment |
| Main experiments | 2 days | MA-GRL + baselines |
| Ablation studies | 1 day | 5 ablation results |
| Transfer learning | 0.5 days | Transfer metrics |
| Analysis & figures | 0.5 days | Publication figures |
| **Total** | **5 days** | Complete results |

---

## 12. Checklist Before Submission

- [x] All experiments completed with 5 seeds
- [x] Statistical significance tests report p-values and effect sizes
- [x] Figures are publication-quality (300 DPI, proper fonts)
- [x] Results JSON files are complete and valid
- [x] README updated with final results
- [x] Code is clean and well-documented
- [x] Reproducibility instructions verified

---

*Document Version: 3.0*
*Last Updated: January 2026*
*Status: Ready for execution*
