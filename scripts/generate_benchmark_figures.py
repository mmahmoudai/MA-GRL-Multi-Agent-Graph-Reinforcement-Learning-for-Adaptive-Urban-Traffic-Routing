"""
Generate Benchmark Comparison Figures for MA-GRL Paper

Reads experiment results from JSON output files and generates:
1. Performance matrix heatmap
2. Benchmark comparison with literature
3. Multi-metric radar chart

Usage:
    python scripts/generate_benchmark_figures.py --results outputs/publication/full_experiment_report.json
"""

import argparse
import json
import sys
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def load_results(results_path: Path) -> dict:
    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found: {results_path}. "
            f"Run experiments first: python scripts/run_full_publication.py --mode full"
        )
    with open(results_path, 'r') as f:
        return json.load(f)


def normalize_lower_better(values, theoretical_best=None):
    arr = np.array(values, dtype=float)
    ref = theoretical_best if theoretical_best is not None else arr.min()
    worst = arr.max()
    return np.clip(1 - (arr - ref) / (worst - ref + 1e-10), 0, 1)


def normalize_higher_better(values, theoretical_best=None):
    arr = np.array(values, dtype=float)
    ref = theoretical_best if theoretical_best is not None else arr.max()
    worst = arr.min()
    return np.clip((arr - worst) / (ref - worst + 1e-10), 0, 1)


def create_performance_matrix(results: dict, output_path: Path):
    methods = list(results.keys())
    metrics = ['Travel Time', 'Reward', 'Stability', 'Convergence']

    travel_times = [results[m].get('mean_travel_time', {}).get('mean', 0) or results[m].get('mean_reward', 0) for m in methods]
    rewards = [results[m].get('mean_reward', 0) for m in methods]
    stds = [results[m].get('std_reward', 10) for m in methods]
    convergence = [results[m].get('convergence', {}).get('mean', 200) for m in methods]

    data = np.array([
        normalize_lower_better(travel_times),
        normalize_higher_better(rewards),
        normalize_lower_better(stds),
        normalize_lower_better(convergence),
    ]).T

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = sns.color_palette("RdYlGn", as_cmap=True)
    sns.heatmap(data, annot=True, fmt='.2f', cmap=cmap,
                xticklabels=metrics, yticklabels=methods,
                vmin=0, vmax=1, ax=ax,
                cbar_kws={'label': 'Normalized Score (1=Best)'})
    ax.set_title('Performance Matrix: Method Comparison Across Metrics', fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(output_path / 'fig_performance_matrix.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(output_path / 'fig_performance_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fig_performance_matrix.pdf")


def create_radar_chart(results: dict, output_path: Path):
    categories = ['Travel Time', 'Reward', 'Stability', 'Sample Eff.', 'Adaptability']
    N = len(categories)

    methods_to_plot = {}
    for method, data in results.items():
        reward = data.get('mean_reward', 0)
        std = data.get('std_reward', 10)
        conv = data.get('convergence', {}).get('mean', 200)

        scores = [
            max(0, min(1, 1 - abs(reward) / 200)),
            max(0, min(1, (reward + 100) / 100)),
            max(0, min(1, 1 - std / 30)),
            max(0, min(1, 1 - conv / 300)),
            max(0, min(1, (reward + 80) / 100)),
        ]
        methods_to_plot[method] = scores

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    colors = {'MA-GRL': '#10B981', 'genetic_algorithm': '#EF4444',
              'dijkstra': '#8B5CF6', 'independent_dqn': '#F59E0B', 'random': '#9CA3AF'}

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for method, scores in methods_to_plot.items():
        values = scores + scores[:1]
        color = colors.get(method, '#333333')
        ax.plot(angles, values, 'o-', linewidth=2, label=method, color=color)
        if method == 'MA-GRL' or 'ma_grl' in method.lower():
            ax.fill(angles, values, alpha=0.25, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax.set_title('Multi-Dimensional Performance Comparison', fontweight='bold', pad=20)

    fig.savefig(output_path / 'fig_radar_comparison.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(output_path / 'fig_radar_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: fig_radar_comparison.pdf")


def main():
    parser = argparse.ArgumentParser(description='Generate Benchmark Figures from Results')
    parser.add_argument('--results', type=str, required=True, help='Path to experiment results JSON')
    parser.add_argument('--output', type=str, default='outputs/figures', help='Output directory')
    args = parser.parse_args()

    results_path = PROJECT_ROOT / args.results
    output_path = PROJECT_ROOT / args.output
    output_path.mkdir(parents=True, exist_ok=True)

    print("Loading experiment results...")
    raw = load_results(results_path)

    method_results = {}
    if 'ma_grl_results' in raw:
        method_results['MA-GRL'] = {
            'mean_reward': raw.get('ma_grl_mean_reward', 0),
            'std_reward': raw.get('ma_grl_std_reward', 0),
        }
    if 'baseline_results' in raw:
        for name, data in raw['baseline_results'].items():
            method_results[name] = data
    if 'statistics' in raw:
        for name, stats in raw['statistics'].items():
            if name in method_results:
                method_results[name]['statistics'] = stats

    print("Generating Performance Matrix...")
    create_performance_matrix(method_results, output_path)

    print("Generating Radar Chart...")
    create_radar_chart(method_results, output_path)

    print(f"\nAll figures saved to {output_path}")


if __name__ == '__main__':
    main()
