"""
Publication Figure Generation Script

Generates all figures for the research paper:
- Training curves
- Method comparisons
- Ablation studies
- Statistical analysis

Usage:
    python scripts/generate_figures.py --results_dir outputs/results
"""

import os
import sys
import argparse
from pathlib import Path
import json
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.visualization import TrafficVisualizer


def load_results(results_dir: Path) -> dict:
    """Load all result files from directory."""
    results = {}
    
    for file in results_dir.glob('*.json'):
        with open(file, 'r') as f:
            results[file.stem] = json.load(f)
    
    return results


def require_results(results_dir: Path) -> dict:
    """Load results from experiment outputs. Raises error if not found."""
    if not results_dir.exists():
        raise FileNotFoundError(
            f"Results directory not found: {results_dir}. "
            f"Run experiments first: python scripts/run_full_publication.py --mode full"
        )
    data = load_results(results_dir)
    if not data:
        raise FileNotFoundError(
            f"No result files found in {results_dir}. "
            f"Run experiments first: python scripts/run_full_publication.py --mode full"
        )
    return data
    
def main():
    parser = argparse.ArgumentParser(description='Generate Publication Figures')
    parser.add_argument('--results_dir', type=str, default='outputs/results')
    parser.add_argument('--output_dir', type=str, default='outputs/figures')
    parser.add_argument('--format', type=str, default='pdf', choices=['pdf', 'png', 'svg'])
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / args.results_dir
    output_dir = PROJECT_ROOT / args.output_dir

    print(f"Loading results from {results_dir}...")
    data = require_results(results_dir)
    
    # Create visualizer
    viz = TrafficVisualizer(
        output_dir=str(output_dir),
        format=args.format,
        dpi=args.dpi
    )
    
    # IEEE figure sizes (inches)
    # Single column: 3.5", Double column: 7.16"
    IEEE_SINGLE = 3.5
    IEEE_DOUBLE = 7.16

    print(f"\nGenerating IEEE-formatted figures to {output_dir}...")

    # Figure 1: Training Curves (double column - 3 subplots)
    print("  [1/6] Training curves...")
    viz.plot_training_curves(
        data['training_data'],
        metrics=['reward', 'policy_loss', 'value_loss'],
        figsize=(IEEE_DOUBLE, 2.2),  # Wide but short for 3 subplots
        save_name='fig1_training_curves'
    )

    # Figure 2: Method Comparison Bar Chart (single column)
    print("  [2/6] Method comparison...")
    viz.plot_method_comparison(
        data['comparison_results'],
        metric='mean_travel_time',
        figsize=(IEEE_SINGLE, 2.5),
        save_name='fig2_method_comparison'
    )

    # Figure 3: Learning Curves Comparison (single column)
    print("  [3/6] Learning curves comparison...")
    viz.plot_learning_comparison(
        data['learning_curves'],
        metric='reward',
        figsize=(IEEE_SINGLE, 2.5),
        save_name='fig3_learning_comparison'
    )

    # Figure 4: Ablation Study (double column)
    print("  [4/6] Ablation study...")
    viz.plot_ablation_study(
        data['ablation_results'],
        baseline_name='Full Model',
        figsize=(IEEE_DOUBLE, 2.5),
        save_name='fig4_ablation_study'
    )

    # Figure 5: Box Plot Comparison (single column)
    print("  [5/6] Statistical box plots...")
    viz.plot_boxplot_comparison(
        data['boxplot_data'],
        metric_name='Travel Time (s)',
        figsize=(IEEE_SINGLE, 2.5),
        save_name='fig5_boxplot_comparison'
    )

    # Figure 6: Convergence Analysis (single column)
    print("  [6/6] Convergence analysis...")
    viz.plot_convergence_analysis(
        data['convergence_data'],
        threshold=0.95,
        figsize=(IEEE_SINGLE, 2.5),
        save_name='fig6_convergence'
    )
    
    print(f"\n[OK] All figures generated successfully!")
    print(f"  Output directory: {output_dir}")
    print(f"  Format: {args.format}")
    print(f"\nGenerated figures:")
    for fig_file in sorted(output_dir.glob(f'*.{args.format}')):
        print(f"  - {fig_file.name}")


if __name__ == '__main__':
    main()
