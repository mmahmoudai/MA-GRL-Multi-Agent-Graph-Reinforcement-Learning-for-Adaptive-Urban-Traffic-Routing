"""
Evaluation Metrics for Traffic Routing

Implements metrics for comparing routing algorithms:
- Travel time metrics (ATT, TTI)
- Throughput and efficiency
- Environmental impact (emissions)
- Coordination and fairness
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import json


@dataclass
class EpisodeMetrics:
    """Metrics for a single episode."""
    episode_id: int
    total_vehicles: int
    completed_vehicles: int
    mean_travel_time: float
    std_travel_time: float
    min_travel_time: float
    max_travel_time: float
    travel_time_index: float  # actual / free-flow
    throughput: float  # vehicles/hour
    total_waiting_time: float
    mean_speed: float
    total_co2: float
    route_entropy: float
    congestion_events: int
    
    def to_dict(self) -> Dict:
        return {
            'episode_id': self.episode_id,
            'total_vehicles': self.total_vehicles,
            'completed_vehicles': self.completed_vehicles,
            'mean_travel_time': self.mean_travel_time,
            'std_travel_time': self.std_travel_time,
            'min_travel_time': self.min_travel_time,
            'max_travel_time': self.max_travel_time,
            'travel_time_index': self.travel_time_index,
            'throughput': self.throughput,
            'total_waiting_time': self.total_waiting_time,
            'mean_speed': self.mean_speed,
            'total_co2': self.total_co2,
            'route_entropy': self.route_entropy,
            'congestion_events': self.congestion_events
        }


@dataclass
class TrafficMetrics:
    """
    Aggregated metrics across multiple episodes.
    
    Tracks:
    - Per-episode metrics
    - Running statistics
    - Comparison with baselines
    """
    
    episodes: List[EpisodeMetrics] = field(default_factory=list)
    travel_times: List[float] = field(default_factory=list)
    vehicle_counts: List[int] = field(default_factory=list)
    
    def add_episode(
        self,
        episode_id: int,
        vehicle_data: List[Dict],
        simulation_time: float,
        free_flow_times: Optional[Dict[str, float]] = None
    ):
        """
        Add metrics from completed episode.
        
        Args:
            episode_id: Episode identifier
            vehicle_data: List of vehicle completion data
            simulation_time: Total simulation time in seconds
            free_flow_times: Free-flow travel times per OD pair
        """
        if not vehicle_data:
            return
        
        travel_times = [v['travel_time'] for v in vehicle_data if 'travel_time' in v]
        
        if not travel_times:
            return
        
        # Compute basic statistics
        mean_tt = np.mean(travel_times)
        std_tt = np.std(travel_times)
        min_tt = np.min(travel_times)
        max_tt = np.max(travel_times)
        
        # Travel Time Index (if free-flow times available)
        if free_flow_times:
            tti_values = []
            for v in vehicle_data:
                od_key = f"{v.get('origin', '')}_{v.get('destination', '')}"
                ff_time = free_flow_times.get(od_key, v['travel_time'])
                if ff_time > 0:
                    tti_values.append(v['travel_time'] / ff_time)
            tti = np.mean(tti_values) if tti_values else 1.0
        else:
            # Estimate TTI using speed ratio
            tti = 1.5  # placeholder
        
        # Throughput
        completed = len([v for v in vehicle_data if v.get('completed', True)])
        throughput = completed / (simulation_time / 3600) if simulation_time > 0 else 0
        
        # Other metrics
        total_waiting = sum(v.get('waiting_time', 0) for v in vehicle_data)
        mean_speed = np.mean([v.get('mean_speed', 0) for v in vehicle_data])
        total_co2 = sum(v.get('co2', 0) for v in vehicle_data)
        
        # Route entropy (diversity of route choices)
        route_entropy = self._compute_route_entropy(vehicle_data)
        
        # Congestion events
        congestion_events = sum(1 for v in vehicle_data if v.get('congestion_encountered', False))
        
        episode_metrics = EpisodeMetrics(
            episode_id=episode_id,
            total_vehicles=len(vehicle_data),
            completed_vehicles=completed,
            mean_travel_time=mean_tt,
            std_travel_time=std_tt,
            min_travel_time=min_tt,
            max_travel_time=max_tt,
            travel_time_index=tti,
            throughput=throughput,
            total_waiting_time=total_waiting,
            mean_speed=mean_speed,
            total_co2=total_co2,
            route_entropy=route_entropy,
            congestion_events=congestion_events
        )
        
        self.episodes.append(episode_metrics)
        self.travel_times.extend(travel_times)
        self.vehicle_counts.append(len(vehicle_data))
    
    def _compute_route_entropy(self, vehicle_data: List[Dict]) -> float:
        """Compute entropy of route choices (diversity measure)."""
        route_counts = defaultdict(int)
        
        for v in vehicle_data:
            route = tuple(v.get('route', []))
            route_counts[route] += 1
        
        if not route_counts:
            return 0.0
        
        total = sum(route_counts.values())
        probs = [count / total for count in route_counts.values()]
        
        entropy = -sum(p * np.log(p + 1e-10) for p in probs)
        return entropy
    
    def get_summary(self) -> Dict:
        """Get summary statistics across all episodes."""
        if not self.episodes:
            return {}
        
        return {
            'num_episodes': len(self.episodes),
            'total_vehicles': sum(e.total_vehicles for e in self.episodes),
            'mean_travel_time': {
                'mean': np.mean([e.mean_travel_time for e in self.episodes]),
                'std': np.std([e.mean_travel_time for e in self.episodes]),
                'min': np.min([e.mean_travel_time for e in self.episodes]),
                'max': np.max([e.mean_travel_time for e in self.episodes])
            },
            'travel_time_index': {
                'mean': np.mean([e.travel_time_index for e in self.episodes]),
                'std': np.std([e.travel_time_index for e in self.episodes])
            },
            'throughput': {
                'mean': np.mean([e.throughput for e in self.episodes]),
                'std': np.std([e.throughput for e in self.episodes])
            },
            'mean_speed': np.mean([e.mean_speed for e in self.episodes]),
            'total_co2': np.sum([e.total_co2 for e in self.episodes]),
            'route_entropy': {
                'mean': np.mean([e.route_entropy for e in self.episodes]),
                'std': np.std([e.route_entropy for e in self.episodes])
            }
        }
    
    def save(self, path: str):
        """Save metrics to JSON file."""
        data = {
            'summary': self.get_summary(),
            'episodes': [e.to_dict() for e in self.episodes]
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'TrafficMetrics':
        """Load metrics from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        metrics = cls()
        for ep_data in data.get('episodes', []):
            metrics.episodes.append(EpisodeMetrics(**ep_data))
        
        return metrics


def compute_all_metrics(
    results: Dict[str, List[Dict]],
    simulation_time: float
) -> Dict[str, TrafficMetrics]:
    """
    Compute metrics for multiple methods.
    
    Args:
        results: Dict mapping method_name -> list of episode results
        simulation_time: Simulation duration per episode
        
    Returns:
        Dict mapping method_name -> TrafficMetrics
    """
    all_metrics = {}
    
    for method_name, episodes in results.items():
        metrics = TrafficMetrics()
        
        for i, episode_data in enumerate(episodes):
            metrics.add_episode(
                episode_id=i,
                vehicle_data=episode_data.get('vehicles', []),
                simulation_time=simulation_time
            )
        
        all_metrics[method_name] = metrics
    
    return all_metrics


def compute_statistical_significance(
    metrics_a: TrafficMetrics,
    metrics_b: TrafficMetrics,
    metric_name: str = 'mean_travel_time'
) -> Dict:
    """
    Compute statistical significance between two methods.

    Args:
        metrics_a: Metrics for method A
        metrics_b: Metrics for method B
        metric_name: Which metric to compare

    Returns:
        Dict with t-statistic, p-value, and effect size
    """
    from scipy import stats

    values_a = [getattr(e, metric_name) for e in metrics_a.episodes]
    values_b = [getattr(e, metric_name) for e in metrics_b.episodes]

    if len(values_a) < 2 or len(values_b) < 2:
        return {'error': 'Insufficient samples'}

    # Independent samples t-test
    t_stat, p_value = stats.ttest_ind(values_a, values_b)

    # Mann-Whitney U test (non-parametric alternative)
    u_stat, p_value_mw = stats.mannwhitneyu(values_a, values_b, alternative='two-sided')

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((np.var(values_a) + np.var(values_b)) / 2)
    cohens_d = (np.mean(values_a) - np.mean(values_b)) / pooled_std if pooled_std > 0 else 0

    # 95% confidence interval for the difference
    diff = np.mean(values_a) - np.mean(values_b)
    se_diff = np.sqrt(np.var(values_a)/len(values_a) + np.var(values_b)/len(values_b))
    ci_95 = (diff - 1.96 * se_diff, diff + 1.96 * se_diff)

    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'p_value_mannwhitney': p_value_mw,
        'cohens_d': cohens_d,
        'significant_005': p_value < 0.05,
        'significant_001': p_value < 0.01,
        'mean_a': np.mean(values_a),
        'std_a': np.std(values_a),
        'mean_b': np.mean(values_b),
        'std_b': np.std(values_b),
        'improvement_pct': (np.mean(values_b) - np.mean(values_a)) / abs(np.mean(values_b)) * 100 if np.mean(values_b) != 0 else 0,
        'ci_95_lower': ci_95[0],
        'ci_95_upper': ci_95[1]
    }


def compute_convergence_episode(rewards: List[float], threshold: float = 0.95) -> int:
    """
    Compute the episode at which performance reaches threshold of final performance.

    Args:
        rewards: List of episode rewards
        threshold: Fraction of final performance to consider converged

    Returns:
        Episode number at which convergence is reached (0 if immediate, -1 if never)
    """
    if not rewards or len(rewards) < 10:
        return -1

    # Use smoothed rewards (rolling mean over 10 episodes)
    window = min(10, len(rewards) // 5)
    if window < 1:
        window = 1

    smoothed = []
    for i in range(len(rewards)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(rewards[start:i+1]))

    # Final performance (mean of last 10% of episodes)
    final_window = max(1, len(rewards) // 10)
    final_performance = np.mean(smoothed[-final_window:])

    # Handle negative rewards (lower is worse)
    if final_performance < 0:
        target = final_performance * threshold  # Less negative = better
        for i, r in enumerate(smoothed):
            if r >= target:
                return i
    else:
        target = final_performance * threshold
        for i, r in enumerate(smoothed):
            if r >= target:
                return i

    return len(rewards)  # Never converged within training


def compute_sample_efficiency(
    method_rewards: Dict[str, List[float]],
    baseline_name: str = 'random'
) -> Dict[str, Dict]:
    """
    Compute sample efficiency metrics for each method.

    Args:
        method_rewards: Dict mapping method name to list of episode rewards
        baseline_name: Name of baseline method for comparison

    Returns:
        Dict with sample efficiency metrics per method
    """
    results = {}

    baseline_rewards = method_rewards.get(baseline_name, [])
    baseline_final = np.mean(baseline_rewards[-10:]) if baseline_rewards else 0

    for method, rewards in method_rewards.items():
        if not rewards:
            continue

        convergence_ep = compute_convergence_episode(rewards)

        # Area under learning curve (normalized)
        auc = np.trapz(rewards) / len(rewards) if rewards else 0

        # Episodes to beat baseline
        episodes_to_beat_baseline = -1
        if baseline_final != 0:
            for i, r in enumerate(rewards):
                if r > baseline_final:
                    episodes_to_beat_baseline = i
                    break

        results[method] = {
            'convergence_episode': convergence_ep,
            'auc_normalized': auc,
            'episodes_to_beat_baseline': episodes_to_beat_baseline,
            'final_performance': np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards),
            'final_std': np.std(rewards[-10:]) if len(rewards) >= 10 else np.std(rewards)
        }

    return results
