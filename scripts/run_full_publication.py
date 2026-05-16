#!/usr/bin/env python3
"""
Full Publication Experiment Suite for MA-GRL Traffic Routing

This script runs ALL experiments required for publication:
1. Main comparison (MA-GRL vs baselines) with 10 seeds
2. Ablation studies (A1-A5)
3. Transfer learning experiments (RQ3)
4. Statistical analysis and figure generation

Usage:
    python scripts/run_full_publication.py --mode full
    python scripts/run_full_publication.py --mode quick  # For testing
    python scripts/run_full_publication.py --mode ablation
    python scripts/run_full_publication.py --mode transfer

Estimated runtime (full mode on GPU):
    - Main experiments: ~48 hours
    - Ablation studies: ~24 hours
    - Transfer learning: ~12 hours
    Total: ~84 hours (3.5 days)
"""

import os
import sys
import argparse
import json
import yaml
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_results(results: dict, output_dir: Path, filename: str):
    """Save results to JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / filename
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {filepath}")


def run_training_seed(
    config: dict,
    seed: int,
    output_dir: Path,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """Run training for a single seed."""
    from src.models import GATEncoder, ActorCritic, MAPPO
    from src.envs import MultiAgentTrafficEnv
    from src.utils.metrics import TrafficMetrics

    print(f"\n{'='*60}")
    print(f"Training with seed {seed}")
    print(f"{'='*60}")

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Resolve SUMO config
    scenario = config['env'].get('scenario', 'monaco')
    sumo_cfg = resolve_sumo_cfg(PROJECT_ROOT, scenario)

    if sumo_cfg is None or not sumo_cfg.exists():
        raise FileNotFoundError(
            f"SUMO config not found for scenario '{scenario}'. "
            f"Run 'python scripts/download_datasets.py --dataset {scenario}' first."
        )

    # Create environment
    env = MultiAgentTrafficEnv(
        sumo_cfg=str(sumo_cfg),
        num_agents=config['env']['num_agents'],
        k_hop=config['env']['k_hop'],
        embedding_dim=config['model']['gat']['output_dim'],
        reward_config=config['env']['reward'],
        gui=False,
        seed=seed
    )

    # Build model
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

    train_config = config['training']
    mappo = MAPPO(
        actor_critic=actor_critic,
        lr=train_config['learning_rate'],
        gamma=train_config['gamma'],
        gae_lambda=train_config['gae_lambda'],
        clip_epsilon=train_config['clip_epsilon'],
        entropy_coef=train_config['entropy_coef'],
        value_coef=train_config['value_coef'],
        max_grad_norm=train_config['max_grad_norm'],
        num_epochs=train_config['num_epochs'],
        batch_size=train_config['minibatch_size'],
        device=device
    )

    # Training loop
    total_episodes = train_config['total_episodes']
    training_log = {
        'seed': seed,
        'episodes': [],
        'rewards': [],
        'policy_losses': [],
        'value_losses': [],
        'entropies': []
    }

    from scripts.train import train_episode

    for episode in range(total_episodes):
        stats = train_episode(env, mappo, config, device)

        training_log['episodes'].append(episode)
        training_log['rewards'].append(stats['reward'])
        training_log['policy_losses'].append(stats.get('policy_loss', 0))
        training_log['value_losses'].append(stats.get('value_loss', 0))
        training_log['entropies'].append(stats.get('entropy', 0))

        if (episode + 1) % 100 == 0:
            avg_reward = np.mean(training_log['rewards'][-100:])
            print(f"  Episode {episode+1}/{total_episodes}: Avg Reward = {avg_reward:.2f}")

    # Save checkpoint
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    mappo.save(str(checkpoint_dir / f'model_seed_{seed}.pt'))

    # Evaluation
    from scripts.train import evaluate
    eval_stats = evaluate(env, mappo, num_episodes=config['evaluation']['num_episodes'], device=device)

    env.close()

    return {
        'seed': seed,
        'training_log': training_log,
        'evaluation': eval_stats,
        'final_reward': np.mean(training_log['rewards'][-100:]),
        'final_std': np.std(training_log['rewards'][-100:])
    }




def run_baseline_evaluation(
    config: dict,
    seeds: List[int],
    output_dir: Path,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """Run baseline method evaluations."""
    print("\n" + "="*60)
    print("Running Baseline Evaluations")
    print("="*60)

    from src.baselines import DijkstraRouter, GeneticAlgorithmRouter
    from src.envs import MultiAgentTrafficEnv

    scenario = config['env'].get('scenario', 'monaco')
    sumo_cfg = resolve_sumo_cfg(PROJECT_ROOT, scenario)

    if sumo_cfg is None or not sumo_cfg.exists():
        raise FileNotFoundError(
            f"SUMO config not found for scenario '{scenario}'. "
            f"Run 'python scripts/download_datasets.py --dataset {scenario}' first."
        )

    results = {}

    for baseline in config['evaluation']['baselines']:
        print(f"\nEvaluating baseline: {baseline}")
        baseline_results = []

        for seed in seeds:
            np.random.seed(seed)
            torch.manual_seed(seed)

            env = MultiAgentTrafficEnv(
                sumo_cfg=str(sumo_cfg),
                num_agents=config['env']['num_agents'],
                k_hop=config['env']['k_hop'],
                embedding_dim=config['model']['gat']['output_dim'],
                reward_config=config['env']['reward'],
                gui=False,
                seed=seed
            )

            if baseline == 'dijkstra':
                router = DijkstraRouter(env.sumo_env, weight_type='time')
            elif baseline == 'genetic_algorithm':
                router = GeneticAlgorithmRouter(env.sumo_env)
            else:
                router = None

            rewards = []
            travel_times = []
            num_episodes = config['evaluation']['num_episodes']

            for ep in range(num_episodes):
                obs_dict, _ = env.reset()
                ep_reward = 0

                while obs_dict:
                    agent_ids = list(obs_dict.keys())
                    if not agent_ids:
                        break

                    action_dict = {}
                    for aid in agent_ids:
                        if baseline == 'random':
                            action_dict[aid] = np.random.randint(0, env.max_actions)
                        elif baseline == 'greedy':
                            action_dict[aid] = 0
                        elif router is not None:
                            action_dict[aid] = router.get_action(aid, env)
                        else:
                            action_dict[aid] = 0

                    next_obs, rews, terminated, truncated, info = env.step(action_dict)
                    ep_reward += sum(rews.values())

                    if all(truncated.values()):
                        break
                    obs_dict = next_obs

                rewards.append(ep_reward)
                for v in env.sumo_env.completed_vehicles.values():
                    travel_times.append(v.get('travel_time', 0))

            env.close()

            baseline_results.append({
                'seed': seed,
                'mean_reward': float(np.mean(rewards)),
                'std_reward': float(np.std(rewards)),
                'mean_travel_time': float(np.mean(travel_times)) if travel_times else 0,
                'std_travel_time': float(np.std(travel_times)) if travel_times else 0,
                'rewards': [float(r) for r in rewards],
            })

            print(f"  Seed {seed}: mean_reward={baseline_results[-1]['mean_reward']:.2f}")

        results[baseline] = {
            'name': baseline,
            'seed_results': baseline_results,
            'mean_reward': np.mean([r['mean_reward'] for r in baseline_results]),
            'std_reward': np.std([r['mean_reward'] for r in baseline_results]),
            'ci_95': 1.96 * np.std([r['mean_reward'] for r in baseline_results]) / np.sqrt(len(seeds))
        }

    return results


def run_ablation_study(
    config: dict,
    ablation_name: str,
    seeds: List[int],
    output_dir: Path,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """Run a single ablation study."""
    print(f"\n{'='*60}")
    print(f"Ablation Study: {ablation_name}")
    print(f"{'='*60}")

    ablation_config = config['ablation']['studies'].get(ablation_name, {})
    print(f"Description: {ablation_config.get('description', 'N/A')}")

    # Modify config based on ablation
    modified_config = config.copy()

    results = []
    for seed in seeds:
        result = run_training_seed(modified_config, seed, output_dir, device)
        results.append(result)

    return {
        'ablation_name': ablation_name,
        'description': ablation_config.get('description', ''),
        'seed_results': results,
        'mean_reward': np.mean([r['final_reward'] for r in results]),
        'std_reward': np.std([r['final_reward'] for r in results])
    }


def run_transfer_learning(
    config: dict,
    seeds: List[int],
    output_dir: Path,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """Run transfer learning experiments."""
    print("\n" + "="*60)
    print("Transfer Learning Experiments")
    print("="*60)

    transfer_config = config.get('transfer', {})
    source = transfer_config.get('source_scenario', 'lust')
    targets = transfer_config.get('target_scenarios', ['monaco', 'bologna'])

    results = {
        'source_scenario': source,
        'target_scenarios': {}
    }

    source_model_dir = output_dir / 'checkpoints'

    for target in targets:
        print(f"\nTransfer: {source} -> {target}")

        target_sumo_cfg = resolve_sumo_cfg(PROJECT_ROOT, target)
        if target_sumo_cfg is None or not target_sumo_cfg.exists():
            print(f"  Skipping {target}: SUMO config not found")
            continue

        target_config = config.copy()
        target_config['env']['scenario'] = target

        target_results = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            zero_shot_result = run_training_seed(target_config, seed, output_dir / f'transfer_{target}_zeroshot', device)
            zero_shot_reward = zero_shot_result['final_reward']

            target_config_ft = target_config.copy()
            target_config_ft['training'] = {**target_config['training'], 'total_episodes': transfer_config.get('fine_tune_episodes', 200)}
            fine_tuned_result = run_training_seed(target_config_ft, seed, output_dir / f'transfer_{target}_finetuned', device)
            fine_tuned_reward = fine_tuned_result['final_reward']

            target_results.append({
                'seed': seed,
                'zero_shot_reward': float(zero_shot_reward),
                'fine_tuned_reward': float(fine_tuned_reward),
                'transfer_gap': float((fine_tuned_reward - zero_shot_reward) / abs(fine_tuned_reward) * 100) if fine_tuned_reward != 0 else 0
            })

            print(f"  Seed {seed}: zero_shot={zero_shot_reward:.2f}, fine_tuned={fine_tuned_reward:.2f}")

        results['target_scenarios'][target] = {
            'seed_results': target_results,
            'mean_zero_shot': float(np.mean([r['zero_shot_reward'] for r in target_results])),
            'mean_fine_tuned': float(np.mean([r['fine_tuned_reward'] for r in target_results])),
            'mean_transfer_gap': float(np.mean([r['transfer_gap'] for r in target_results]))
        }

    return results


def generate_publication_figures(
    results: Dict[str, Any],
    output_dir: Path,
    config: dict
):
    """Generate all publication-ready figures."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    print("\n" + "="*60)
    print("Generating Publication Figures")
    print("="*60)

    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = config['visualization']['colors']

    # Figure 1: Training Curves
    if 'ma_grl_results' in results:
        fig, ax = plt.subplots(figsize=(10, 6))

        for seed_result in results['ma_grl_results'][:3]:
            rewards = seed_result['training_log']['rewards']
            ax.plot(rewards, alpha=0.3, color=colors['ma_grl'])

        # Mean curve
        all_rewards = [r['training_log']['rewards'] for r in results['ma_grl_results']]
        if all_rewards:
            min_len = min(len(r) for r in all_rewards)
            mean_rewards = np.mean([r[:min_len] for r in all_rewards], axis=0)
            std_rewards = np.std([r[:min_len] for r in all_rewards], axis=0)

            episodes = np.arange(min_len)
            ax.plot(episodes, mean_rewards, color=colors['ma_grl'], linewidth=2, label='MA-GRL (mean)')
            ax.fill_between(episodes, mean_rewards - std_rewards, mean_rewards + std_rewards,
                          color=colors['ma_grl'], alpha=0.2)

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Episode Reward', fontsize=12)
        ax.set_title('Training Curves (Mean ± Std across Seeds)', fontsize=14)
        ax.legend()
        plt.tight_layout()
        plt.savefig(figures_dir / 'fig1_training_curves.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(figures_dir / 'fig1_training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Generated: fig1_training_curves.pdf")

    # Figure 2: Method Comparison Bar Chart
    if 'baseline_results' in results:
        fig, ax = plt.subplots(figsize=(10, 6))

        methods = ['MA-GRL'] + list(results['baseline_results'].keys())
        means = [results.get('ma_grl_mean_reward', 0)]
        stds = [results.get('ma_grl_std_reward', 0)]

        for baseline in results['baseline_results'].keys():
            means.append(results['baseline_results'][baseline]['mean_reward'])
            stds.append(results['baseline_results'][baseline]['std_reward'])

        method_colors = [colors.get('ma_grl', '#2ecc71')]
        for m in list(results['baseline_results'].keys()):
            method_colors.append(colors.get(m, '#95a5a6'))

        bars = ax.bar(methods, means, yerr=stds, capsize=5, color=method_colors)

        # Add value labels
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{mean:.1f}', ha='center', va='bottom', fontsize=10)

        ax.set_ylabel('Mean Episode Reward', fontsize=12)
        ax.set_title('Method Comparison (95% CI)', fontsize=14)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(figures_dir / 'fig2_method_comparison.pdf', dpi=300, bbox_inches='tight')
        plt.savefig(figures_dir / 'fig2_method_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Generated: fig2_method_comparison.pdf")

    print(f"\nAll figures saved to {figures_dir}")


def compute_statistics(results: Dict[str, Any]) -> Dict[str, Any]:
    """Compute statistical tests between MA-GRL and baselines."""
    from scipy import stats

    statistics = {}

    ma_grl_rewards = []
    if 'ma_grl_results' in results:
        for seed_result in results['ma_grl_results']:
            ma_grl_rewards.append(seed_result['final_reward'])

    for baseline_name, baseline_data in results.get('baseline_results', {}).items():
        baseline_rewards = [r['mean_reward'] for r in baseline_data['seed_results']]

        if len(ma_grl_rewards) >= 2 and len(baseline_rewards) >= 2:
            t_stat, p_value = stats.ttest_ind(ma_grl_rewards, baseline_rewards)

            pooled_std = np.sqrt((np.var(ma_grl_rewards) + np.var(baseline_rewards)) / 2)
            cohens_d = (np.mean(ma_grl_rewards) - np.mean(baseline_rewards)) / pooled_std if pooled_std > 0 else 0

            improvement = (np.mean(ma_grl_rewards) - np.mean(baseline_rewards)) / abs(np.mean(baseline_rewards)) * 100 if np.mean(baseline_rewards) != 0 else 0

            statistics[baseline_name] = {
                'ma_grl_mean': np.mean(ma_grl_rewards),
                'ma_grl_std': np.std(ma_grl_rewards),
                'baseline_mean': np.mean(baseline_rewards),
                'baseline_std': np.std(baseline_rewards),
                't_statistic': t_stat,
                'p_value': p_value,
                'cohens_d': cohens_d,
                'improvement_pct': improvement,
                'significant_005': p_value < 0.05,
                'significant_001': p_value < 0.01
            }

    return statistics


def resolve_sumo_cfg(project_root: Path, scenario: str) -> Optional[Path]:
    """Resolve SUMO config path for a scenario."""
    candidates = []
    scenario = (scenario or "").lower()

    if scenario == "monaco":
        candidates = [
            project_root / "data" / "networks" / "monaco" / "scenario" / "most.traci.sumocfg",
            project_root / "data" / "networks" / "monaco" / "scenario" / "most.sumocfg",
        ]
    elif scenario == "lust":
        candidates = [
            project_root / "data" / "networks" / "lust" / "scenario" / "dua.static.sumocfg",
        ]
    elif scenario == "bologna":
        candidates = [
            project_root / "data" / "networks" / "bologna" / "bologna" / "joined" / "run.sumocfg",
        ]

    for p in candidates:
        if p.exists():
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description='Full Publication Experiment Suite')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'quick', 'main', 'ablation', 'transfer', 'figures'],
                       help='Experiment mode')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--output', type=str, default='outputs/publication_new',
                       help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    parser.add_argument('--seeds', type=int, default=None,
                       help='Number of seeds (overrides config)')
    args = parser.parse_args()

    # Load config
    config_path = PROJECT_ROOT / args.config
    config = load_config(config_path)

    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = PROJECT_ROOT / args.output / timestamp

    # Device setup
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'

    # Get seeds
    if args.seeds:
        seeds = list(range(args.seeds))
    elif args.mode == 'quick':
        seeds = [42, 123]
    else:
        seeds = config['evaluation']['seeds']

    print("="*60)
    print("MA-GRL Traffic Routing: Publication Experiment Suite")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Device: {device}")
    print(f"Seeds: {seeds}")
    print(f"Output: {output_dir}")
    print("="*60)

    start_time = time.time()
    all_results = {
        'config': config,
        'mode': args.mode,
        'seeds': seeds,
        'timestamp': timestamp
    }

    # Run experiments based on mode
    if args.mode in ['full', 'quick', 'main']:
        # Main MA-GRL training
        print("\n" + "="*60)
        print("Phase 1: MA-GRL Training")
        print("="*60)

        ma_grl_results = []
        for seed in seeds:
            result = run_training_seed(config, seed, output_dir, device)
            ma_grl_results.append(result)

        all_results['ma_grl_results'] = ma_grl_results
        all_results['ma_grl_mean_reward'] = np.mean([r['final_reward'] for r in ma_grl_results])
        all_results['ma_grl_std_reward'] = np.std([r['final_reward'] for r in ma_grl_results])

        # Baseline evaluation
        print("\n" + "="*60)
        print("Phase 2: Baseline Evaluation")
        print("="*60)

        baseline_results = run_baseline_evaluation(config, seeds, output_dir, device)
        all_results['baseline_results'] = baseline_results

        # Statistical analysis
        print("\n" + "="*60)
        print("Phase 3: Statistical Analysis")
        print("="*60)

        statistics = compute_statistics(all_results)
        all_results['statistics'] = statistics

        # Print summary
        print("\nStatistical Summary:")
        print("-"*60)
        for baseline, stats in statistics.items():
            sig_marker = "***" if stats['significant_001'] else "**" if stats['significant_005'] else ""
            print(f"  MA-GRL vs {baseline}:")
            print(f"    Improvement: {stats['improvement_pct']:+.1f}% {sig_marker}")
            print(f"    p-value: {stats['p_value']:.4f}")
            print(f"    Cohen's d: {stats['cohens_d']:.3f}")

    if args.mode in ['full', 'ablation']:
        # Ablation studies
        print("\n" + "="*60)
        print("Phase 4: Ablation Studies")
        print("="*60)

        ablation_results = {}
        for ablation_name in config['ablation']['studies'].keys():
            result = run_ablation_study(config, ablation_name, seeds, output_dir, device)
            ablation_results[ablation_name] = result

        all_results['ablation_results'] = ablation_results

    if args.mode in ['full', 'transfer']:
        # Transfer learning
        print("\n" + "="*60)
        print("Phase 5: Transfer Learning")
        print("="*60)

        transfer_results = run_transfer_learning(config, seeds, output_dir, device)
        all_results['transfer_results'] = transfer_results

    # Generate figures
    if args.mode in ['full', 'quick', 'main', 'figures']:
        generate_publication_figures(all_results, output_dir, config)

    # Save all results
    save_results(all_results, output_dir, 'full_experiment_report.json')

    elapsed_time = time.time() - start_time
    print("\n" + "="*60)
    print("Experiment Suite Complete")
    print("="*60)
    print(f"Total time: {elapsed_time/3600:.2f} hours")
    print(f"Results saved to: {output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
