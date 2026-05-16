"""
Evaluation Script for MA-GRL Traffic Routing

Compare trained model against baselines and generate results.

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pt
    python scripts/evaluate.py --compare_baselines --seeds 10
"""

import os
import sys
import argparse
from pathlib import Path
import yaml
import json
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import GATEncoder, ActorCritic, MAPPO
from src.envs import MultiAgentTrafficEnv
from src.utils import TrafficMetrics, compute_all_metrics, compute_statistical_significance
from src.baselines.genetic_algorithm import GeneticAlgorithmRouter
from src.baselines.dijkstra_baseline import DijkstraRouter


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_model(checkpoint_path: str, config: dict, env, device: str) -> MAPPO:
    """Load trained MA-GRL model."""
    gat_config = config['model']['gat']
    policy_config = config['model']['policy']
    
    gat_encoder = GATEncoder(
        input_dim=gat_config['input_dim'],
        hidden_dim=gat_config['hidden_dim'],
        output_dim=gat_config['output_dim'],
        num_layers=gat_config['num_layers'],
        num_heads=gat_config['num_heads'],
        dropout=gat_config['dropout']
    )
    
    actor_critic = ActorCritic(
        gat_encoder=gat_encoder,
        obs_dim=env.obs_dim,
        max_actions=env.max_actions,
        hidden_dims=policy_config['hidden_dims']
    )
    
    mappo = MAPPO(
        actor_critic=actor_critic,
        lr=config['training']['learning_rate'],
        device=device
    )
    
    mappo.load(checkpoint_path)
    return mappo


def evaluate_magrl(
    env: MultiAgentTrafficEnv,
    mappo: MAPPO,
    num_episodes: int,
    device: str
) -> dict:
    """Evaluate MA-GRL model."""
    mappo.actor_critic.eval()
    metrics = TrafficMetrics()
    rewards = []
    
    for ep in tqdm(range(num_episodes), desc="Evaluating MA-GRL"):
        obs_dict, _ = env.reset()
        episode_reward = 0
        vehicle_data = []
        
        while obs_dict:
            agent_ids = list(obs_dict.keys())
            obs_tensor = torch.tensor(
                np.stack([obs_dict[aid] for aid in agent_ids]),
                dtype=torch.float32
            )
            mask_tensor = torch.tensor(
                np.stack([env.get_action_mask(aid) for aid in agent_ids]),
                dtype=torch.float32
            )
            global_state = torch.tensor(
                env.get_global_state(), dtype=torch.float32
            ).unsqueeze(0)
            
            with torch.no_grad():
                actions, _, _ = mappo.select_actions(
                    obs_tensor, global_state, mask_tensor, deterministic=True
                )
            
            action_dict = {aid: actions[i].item() for i, aid in enumerate(agent_ids)}
            next_obs, reward_dict, terminated, truncated, info = env.step(action_dict)
            
            episode_reward += sum(reward_dict.values())
            
            if all(truncated.values()):
                break
            obs_dict = next_obs
        
        rewards.append(episode_reward)
        metrics.add_episode(ep, vehicle_data, env.sumo_env.current_step)
    
    summary = metrics.get_summary()
    summary['rewards'] = rewards
    return summary


def evaluate_baseline(
    env: MultiAgentTrafficEnv,
    router,
    num_episodes: int,
    method_name: str
) -> dict:
    """Evaluate baseline routing method."""
    metrics = TrafficMetrics()
    rewards = []
    
    for ep in tqdm(range(num_episodes), desc=f"Evaluating {method_name}"):
        obs_dict, _ = env.reset()
        episode_reward = 0
        vehicle_data = []
        
        while obs_dict:
            agent_ids = list(obs_dict.keys())
            
            # Get routing decisions from baseline
            action_dict = {}
            for aid in agent_ids:
                valid_edges = env.sumo_env.get_valid_actions(aid)
                if valid_edges:
                    if hasattr(router, 'get_action'):
                        action_idx = router.get_action(aid, env)
                    else:
                        action_idx = 0  # Default to first valid action
                    action_dict[aid] = min(action_idx, len(valid_edges) - 1)
            
            next_obs, reward_dict, terminated, truncated, info = env.step(action_dict)
            episode_reward += sum(reward_dict.values())
            
            if all(truncated.values()):
                break
            obs_dict = next_obs
        
        rewards.append(episode_reward)
        metrics.add_episode(ep, vehicle_data, env.sumo_env.current_step)
    
    summary = metrics.get_summary()
    summary['rewards'] = rewards
    return summary


def run_comparison(
    config: dict,
    checkpoint_path: str,
    num_episodes: int,
    seeds: list,
    device: str
) -> dict:
    """Run full comparison of all methods."""
    results = {}
    
    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"Running evaluation with seed {seed}")
        print('='*50)
        
        # Create environment
        sumo_cfg = PROJECT_ROOT / config['env']['sumo_config']
        
        if not sumo_cfg.exists():
            raise FileNotFoundError(
                f"SUMO config not found at {sumo_cfg}. "
                f"Download the scenario first: python scripts/download_datasets.py"
            )
        
        env = MultiAgentTrafficEnv(
            sumo_cfg=str(sumo_cfg),
            num_agents=config['env']['num_agents'],
            seed=seed
        )
        
        # Evaluate MA-GRL
        if checkpoint_path and Path(checkpoint_path).exists():
            mappo = load_model(checkpoint_path, config, env, device)
            magrl_results = evaluate_magrl(env, mappo, num_episodes, device)
            
            if 'ma_grl' not in results:
                results['ma_grl'] = []
            results['ma_grl'].append(magrl_results)
        
        # Evaluate baselines
        baselines = {
            'dijkstra': DijkstraRouter(env.sumo_env),
            'genetic_algorithm': GeneticAlgorithmRouter(env.sumo_env),
        }
        
        for name, router in baselines.items():
            baseline_results = evaluate_baseline(env, router, num_episodes, name)
            
            if name not in results:
                results[name] = []
            results[name].append(baseline_results)
        
        env.close()
    
    # Aggregate results across seeds
    aggregated = {}
    for method, seed_results in results.items():
        all_rewards = [r for res in seed_results for r in res.get('rewards', [])]
        
        aggregated[method] = {
            'mean_reward': float(np.mean(all_rewards)) if all_rewards else 0,
            'std_reward': float(np.std(all_rewards)) if all_rewards else 0,
            'mean_travel_time': {
                'mean': float(np.mean([r.get('mean_travel_time', {}).get('mean', 0) 
                                       for r in seed_results])),
                'std': float(np.std([r.get('mean_travel_time', {}).get('mean', 0) 
                                     for r in seed_results]))
            },
            'num_seeds': len(seed_results),
            'num_episodes': num_episodes * len(seeds)
        }
    
    return aggregated



def print_results_table(results: dict):
    """Print results in formatted table."""
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    print(f"\n{'Method':<20} {'Reward':>15} {'Travel Time (s)':>20}")
    print("-"*60)
    
    for method, stats in results.items():
        reward_str = f"{stats['mean_reward']:.1f} ± {stats['std_reward']:.1f}"
        tt_mean = stats['mean_travel_time']['mean']
        tt_std = stats['mean_travel_time']['std']
        tt_str = f"{tt_mean:.1f} ± {tt_std:.1f}"
        
        print(f"{method:<20} {reward_str:>15} {tt_str:>20}")
    
    print("-"*60)
    
    # Statistical significance
    if 'ma_grl' in results and len(results) > 1:
        print("\nStatistical Comparison (MA-GRL vs others):")
        magrl_rewards = results['ma_grl'].get('rewards', [])
        
        for method, stats in results.items():
            if method != 'ma_grl' and 'rewards' in stats:
                other_rewards = stats['rewards']
                if len(magrl_rewards) > 1 and len(other_rewards) > 1:
                    from scipy import stats as scipy_stats
                    t_stat, p_val = scipy_stats.ttest_ind(magrl_rewards, other_rewards)
                    sig = "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
                    improvement = (np.mean(other_rewards) - np.mean(magrl_rewards)) / abs(np.mean(other_rewards)) * 100
                    print(f"  vs {method}: Δ={improvement:+.1f}%, p={p_val:.4f} {sig}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate MA-GRL Traffic Routing')
    parser.add_argument('--config', type=str, default='config/config.yaml')
    parser.add_argument('--checkpoint', type=str, default='outputs/checkpoints/best_model.pt')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    parser.add_argument('--compare_baselines', action='store_true')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output', type=str, default='outputs/results/evaluation_results.json')
    args = parser.parse_args()
    
    config = load_config(PROJECT_ROOT / args.config)
    
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    
    # Run comparison
    results = run_comparison(
        config=config,
        checkpoint_path=str(PROJECT_ROOT / args.checkpoint),
        num_episodes=args.episodes,
        seeds=args.seeds,
        device=device
    )
    
    # Print results
    print_results_table(results)
    
    # Save results
    output_path = PROJECT_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types for JSON serialization
    def convert_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(v) for v in obj]
        return obj
    
    with open(output_path, 'w') as f:
        json.dump(convert_types(results), f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
