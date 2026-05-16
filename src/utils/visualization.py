"""
Visualization Utilities for Traffic Routing Results

Generates publication-quality figures:
- Training curves
- Method comparisons
- Traffic heatmaps
- Statistical analysis plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import pandas as pd
from pathlib import Path


# IEEE T-ITS Publication style settings
# Column width: 3.5" (single), 7.16" (double)
IEEE_COLUMN_WIDTH = 3.5  # inches
IEEE_DOUBLE_COLUMN_WIDTH = 7.16  # inches

STYLE_CONFIG = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 9,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'legend.fontsize': 7,
    'figure.titlesize': 10,
    'axes.linewidth': 0.5,
    'grid.linewidth': 0.3,
    'lines.linewidth': 1.0,
    'lines.markersize': 4,
    'text.usetex': False,  # Set True if LaTeX available
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.format': 'pdf',
    'pdf.fonttype': 42,  # TrueType fonts in PDF
    'ps.fonttype': 42,
}

# Color palette for methods
METHOD_COLORS = {
    'ma_grl': '#2ecc71',      # Green
    'MA-GRL': '#2ecc71',
    'genetic_algorithm': '#e74c3c',  # Red
    'GA': '#e74c3c',
    'dijkstra': '#3498db',    # Blue
    'Dijkstra': '#3498db',
    'independent_dqn': '#9b59b6',  # Purple
    'DQN': '#9b59b6',
    'random': '#95a5a6',      # Gray
    'Random': '#95a5a6',
    'sumo_dua': '#f39c12',    # Orange
    'DUA': '#f39c12',
}


class TrafficVisualizer:
    """
    Visualization class for traffic routing experiments.
    
    Args:
        output_dir: Directory to save figures
        format: Figure format (pdf, png, svg)
        dpi: Resolution for raster formats
    """
    
    def __init__(
        self,
        output_dir: str = 'outputs/figures',
        format: str = 'pdf',
        dpi: int = 300
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.format = format
        self.dpi = dpi
        
        # Apply style
        plt.rcParams.update(STYLE_CONFIG)
        sns.set_palette("colorblind")
    
    def plot_training_curves(
        self,
        training_data: Dict[str, Dict],
        metrics: List[str] = ['reward', 'travel_time', 'loss'],
        figsize: Tuple[int, int] = (12, 4),
        save_name: str = 'training_curves'
    ) -> plt.Figure:
        """
        Plot training curves for multiple metrics.
        
        Args:
            training_data: Dict with 'episodes', 'reward', 'travel_time', etc.
            metrics: List of metrics to plot
            figsize: Figure size
            save_name: Filename for saved figure
            
        Returns:
            Matplotlib figure
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
        
        if n_metrics == 1:
            axes = [axes]
        
        episodes = training_data.get('episodes', range(len(training_data.get(metrics[0], []))))
        
        for ax, metric in zip(axes, metrics):
            if metric in training_data:
                values = training_data[metric]
                
                # Plot with confidence interval if available
                if f'{metric}_std' in training_data:
                    mean = np.array(values)
                    std = np.array(training_data[f'{metric}_std'])
                    ax.fill_between(episodes, mean - std, mean + std, alpha=0.3)
                
                ax.plot(episodes, values, linewidth=1.5)
                
                # Smoothed curve
                if len(values) > 10:
                    window = min(50, len(values) // 5)
                    smoothed = pd.Series(values).rolling(window=window, min_periods=1).mean()
                    ax.plot(episodes, smoothed, linewidth=2, linestyle='--', alpha=0.8)
                
                ax.set_xlabel('Episode')
                ax.set_ylabel(self._format_metric_name(metric))
                ax.grid(True, alpha=0.3)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / f'{save_name}.{self.format}'
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_method_comparison(
        self,
        results: Dict[str, Dict],
        metric: str = 'mean_travel_time',
        figsize: Tuple[int, int] = (8, 6),
        save_name: str = 'method_comparison'
    ) -> plt.Figure:
        """
        Bar plot comparing methods on a metric.
        
        Args:
            results: Dict mapping method -> metrics dict
            metric: Metric to compare
            figsize: Figure size
            save_name: Filename
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        methods = list(results.keys())
        means = []
        stds = []
        colors = []
        
        for method in methods:
            data = results[method]
            if isinstance(data.get(metric), dict):
                means.append(data[metric].get('mean', 0))
                stds.append(data[metric].get('std', 0))
            else:
                means.append(data.get(metric, 0))
                stds.append(0)
            colors.append(METHOD_COLORS.get(method, '#333333'))
        
        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=0.5)
        
        ax.set_xticks(x)
        ax.set_xticklabels([self._format_method_name(m) for m in methods], rotation=45, ha='right')
        ax.set_ylabel(self._format_metric_name(metric))
        ax.grid(True, axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels on bars
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax.annotate(f'{mean:.1f}±{std:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        save_path = self.output_dir / f'{save_name}.{self.format}'
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_boxplot_comparison(
        self,
        results: Dict[str, List[float]],
        metric_name: str = 'Travel Time (s)',
        figsize: Tuple[int, int] = (8, 6),
        save_name: str = 'boxplot_comparison'
    ) -> plt.Figure:
        """
        Box plot for statistical comparison of methods.
        
        Args:
            results: Dict mapping method -> list of values
            metric_name: Y-axis label
            figsize: Figure size
            save_name: Filename
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        methods = list(results.keys())
        data = [results[m] for m in methods]
        colors = [METHOD_COLORS.get(m, '#333333') for m in methods]
        
        bp = ax.boxplot(data, patch_artist=True, labels=[self._format_method_name(m) for m in methods])
        
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel(metric_name)
        ax.grid(True, axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        save_path = self.output_dir / f'{save_name}.{self.format}'
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_learning_comparison(
        self,
        learning_curves: Dict[str, Dict],
        metric: str = 'reward',
        figsize: Tuple[int, int] = (8, 6),
        save_name: str = 'learning_comparison'
    ) -> plt.Figure:
        """
        Compare learning curves of multiple methods.
        
        Args:
            learning_curves: Dict mapping method -> training data
            metric: Metric to plot
            figsize: Figure size
            save_name: Filename
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        for method, data in learning_curves.items():
            if metric in data:
                episodes = data.get('episodes', range(len(data[metric])))
                values = data[metric]
                color = METHOD_COLORS.get(method, '#333333')
                
                # Smooth curve
                if len(values) > 10:
                    window = min(50, len(values) // 5)
                    smoothed = pd.Series(values).rolling(window=window, min_periods=1).mean()
                    ax.plot(episodes, smoothed, label=self._format_method_name(method),
                           color=color, linewidth=2)
                    ax.fill_between(episodes, 
                                   pd.Series(values).rolling(window=window).quantile(0.25),
                                   pd.Series(values).rolling(window=window).quantile(0.75),
                                   color=color, alpha=0.2)
                else:
                    ax.plot(episodes, values, label=self._format_method_name(method),
                           color=color, linewidth=2)
        
        ax.set_xlabel('Episode')
        ax.set_ylabel(self._format_metric_name(metric))
        ax.legend(frameon=False)
        ax.grid(True, alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        save_path = self.output_dir / f'{save_name}.{self.format}'
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_ablation_study(
        self,
        ablation_results: Dict[str, Dict],
        baseline_name: str = 'Full Model',
        figsize: Tuple[int, int] = (10, 6),
        save_name: str = 'ablation_study'
    ) -> plt.Figure:
        """
        Plot ablation study results.
        
        Args:
            ablation_results: Dict mapping ablation -> metrics
            baseline_name: Name of full model
            figsize: Figure size
            save_name: Filename
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ablations = list(ablation_results.keys())
        metrics = ['mean_travel_time', 'throughput', 'route_entropy']
        
        x = np.arange(len(ablations))
        width = 0.25
        
        for i, metric in enumerate(metrics):
            values = [ablation_results[a].get(metric, {}).get('mean', 0) for a in ablations]
            ax.bar(x + i * width, values, width, label=self._format_metric_name(metric))
        
        ax.set_xticks(x + width)
        ax.set_xticklabels(ablations, rotation=45, ha='right')
        ax.legend(frameon=False)
        ax.grid(True, axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        save_path = self.output_dir / f'{save_name}.{self.format}'
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_convergence_analysis(
        self,
        convergence_data: Dict[str, np.ndarray],
        threshold: float = 0.95,
        figsize: Tuple[int, int] = (8, 6),
        save_name: str = 'convergence'
    ) -> plt.Figure:
        """
        Plot convergence analysis showing episodes to convergence.
        
        Args:
            convergence_data: Dict mapping method -> reward array
            threshold: Fraction of final performance for convergence
            figsize: Figure size
            save_name: Filename
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        convergence_episodes = {}
        
        for method, rewards in convergence_data.items():
            final_perf = np.mean(rewards[-10:])
            target = threshold * final_perf
            
            # Find first episode exceeding threshold
            converged = np.where(rewards >= target)[0]
            conv_ep = converged[0] if len(converged) > 0 else len(rewards)
            convergence_episodes[method] = conv_ep
        
        methods = list(convergence_episodes.keys())
        episodes = list(convergence_episodes.values())
        colors = [METHOD_COLORS.get(m, '#333333') for m in methods]
        
        bars = ax.barh(methods, episodes, color=colors, edgecolor='black', linewidth=0.5)
        
        ax.set_xlabel(f'Episodes to {int(threshold*100)}% Performance')
        ax.grid(True, axis='x', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels
        for bar, ep in zip(bars, episodes):
            ax.annotate(f'{ep}',
                       xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                       xytext=(3, 0),
                       textcoords="offset points",
                       ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        
        save_path = self.output_dir / f'{save_name}.{self.format}'
        fig.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def _format_metric_name(self, metric: str) -> str:
        """Format metric name for display."""
        replacements = {
            'mean_travel_time': 'Mean Travel Time (s)',
            'travel_time': 'Travel Time (s)',
            'reward': 'Episode Reward',
            'loss': 'Loss',
            'throughput': 'Throughput (veh/h)',
            'route_entropy': 'Route Entropy (bits)',
            'travel_time_index': 'Travel Time Index',
            'total_co2': 'CO₂ Emissions (g)',
            'mean_speed': 'Mean Speed (m/s)',
            'policy_loss': 'Policy Loss',
            'value_loss': 'Value Loss',
            'entropy': 'Policy Entropy',
        }
        return replacements.get(metric, metric.replace('_', ' ').title())
    
    def _format_method_name(self, method: str) -> str:
        """Format method name for display."""
        replacements = {
            'ma_grl': 'MA-GRL (Ours)',
            'genetic_algorithm': 'Genetic Algorithm',
            'dijkstra': 'Dijkstra',
            'independent_dqn': 'Independent DQN',
            'random': 'Random',
            'sumo_dua': 'SUMO DUA',
        }
        return replacements.get(method, method)


def plot_training_curves(training_log: Dict, output_path: str):
    """Convenience function for plotting training curves."""
    viz = TrafficVisualizer(output_dir=str(Path(output_path).parent))
    viz.plot_training_curves(training_log, save_name=Path(output_path).stem)


def plot_comparison(results: Dict, output_path: str, metric: str = 'mean_travel_time'):
    """Convenience function for plotting method comparison."""
    viz = TrafficVisualizer(output_dir=str(Path(output_path).parent))
    viz.plot_method_comparison(results, metric=metric, save_name=Path(output_path).stem)
