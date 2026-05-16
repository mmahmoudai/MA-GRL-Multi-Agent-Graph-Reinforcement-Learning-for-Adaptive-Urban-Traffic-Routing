"""
Master Experiment Runner for MA-GRL Traffic Routing

Runs complete experiment pipeline:
1. Data preparation & validation
2. Training MA-GRL model
3. Evaluation against baselines
4. Statistical analysis
5. Figure generation

Usage:
    python scripts/run_experiment.py --mode full          # Full pipeline
    python scripts/run_experiment.py --mode train         # Training only
    python scripts/run_experiment.py --mode evaluate      # Evaluation only
    python scripts/run_experiment.py --mode figures       # Generate figures
    python scripts/run_experiment.py --mode quick         # Quick test (few episodes)
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import json
import yaml
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_dependencies():
    """Check all required dependencies are installed."""
    print("="*60)
    print("Checking dependencies...")
    print("="*60)
    
    missing = []
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print("  CUDA not available, using CPU")
    except ImportError:
        missing.append("torch")
    
    try:
        import torch_geometric
        print(f"✓ PyTorch Geometric {torch_geometric.__version__}")
    except ImportError:
        missing.append("torch-geometric")
    
    try:
        import gymnasium
        print(f"✓ Gymnasium {gymnasium.__version__}")
    except ImportError:
        missing.append("gymnasium")
    
    try:
        import traci
        print(f"✓ TraCI (SUMO Python API)")
    except ImportError:
        missing.append("traci")
    
    try:
        import sumolib
        print(f"✓ SUMOlib")
    except ImportError:
        missing.append("sumolib")
    
    # Check SUMO_HOME
    sumo_home = os.environ.get('SUMO_HOME')
    if sumo_home:
        print(f"✓ SUMO_HOME: {sumo_home}")
    else:
        print("⚠ SUMO_HOME not set")
        print("  Set it with: set SUMO_HOME=C:\\Program Files (x86)\\Eclipse\\Sumo")
    
    if missing:
        print(f"\n✗ Missing dependencies: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\nAll dependencies satisfied!\n")
    return True


def check_datasets():
    """Check available datasets."""
    print("="*60)
    print("Checking datasets...")
    print("="*60)
    
    datasets = {
        'monaco': PROJECT_ROOT / 'data' / 'networks' / 'monaco' / 'scenario' / 'most.traci.sumocfg',
        'lust': PROJECT_ROOT / 'data' / 'networks' / 'lust' / 'scenario' / 'dua.static.sumocfg',
        'bologna': PROJECT_ROOT / 'data' / 'networks' / 'bologna' / 'bologna' / 'joined' / 'run.sumocfg',
    }
    
    available = []
    
    for name, path in datasets.items():
        if path.exists():
            print(f"✓ {name}: {path}")
            available.append(name)
        else:
            print(f"✗ {name}: Not found at {path}")
    
    if not available:
        print("\n⚠ No datasets found!")
        print("Download with: python scripts/download_datasets.py --dataset monaco")
        return None
    
    print(f"\nAvailable datasets: {', '.join(available)}")
    return available[0]  # Return first available


def create_output_dirs():
    """Create output directories."""
    dirs = {
        'checkpoints': PROJECT_ROOT / 'outputs' / 'checkpoints',
        'logs': PROJECT_ROOT / 'outputs' / 'logs',
        'results': PROJECT_ROOT / 'outputs' / 'results',
        'figures': PROJECT_ROOT / 'outputs' / 'figures',
    }
    
    for name, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
    
    return dirs


def run_training(config: dict, quick_mode: bool = False):
    """Run training pipeline."""
    print("\n" + "="*60)
    print("TRAINING MA-GRL MODEL")
    print("="*60 + "\n")
    
    from src.models import GATEncoder, ActorCritic, MAPPO
    from src.envs import MultiAgentTrafficEnv
    from src.utils import TrafficMetrics
    from tqdm import tqdm
    
    device = config['experiment']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        print("CUDA not available, using CPU")
    
    # Adjust for quick mode
    if quick_mode:
        config['training']['total_episodes'] = 50
        config['training']['steps_per_episode'] = 500
        config['env']['num_agents'] = 20
        print("Quick mode: Reduced episodes=50, steps=500, agents=20")
    
    # Create environment
    sumo_cfg = PROJECT_ROOT / config['env']['sumo_config']
    
    if not sumo_cfg.exists():
        print(f"SUMO config not found: {sumo_cfg}")
        return None
    
    print(f"Creating environment: {config['env']['scenario']}")
    print(f"  Config: {sumo_cfg}")
    print(f"  Agents: {config['env']['num_agents']}")
    print(f"  Episodes: {config['training']['total_episodes']}")
    
    env = MultiAgentTrafficEnv(
        sumo_cfg=str(sumo_cfg),
        num_agents=config['env']['num_agents'],
        k_hop=config['env']['k_hop'],
        embedding_dim=config['model']['gat']['output_dim'],
        reward_config=config['env']['reward'],
        gui=config['env'].get('gui', False),
        seed=config['experiment']['seed']
    )
    
    # Build model
    print("\nBuilding MA-GRL model...")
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
    print(f"\nStarting training for {train_config['total_episodes']} episodes...")
    
    training_log = {
        'episodes': [],
        'reward': [],
        'policy_loss': [],
        'value_loss': [],
        'entropy': [],
        'mean_speed': [],
    }
    
    best_reward = float('-inf')
    dirs = create_output_dirs()
    
    for episode in tqdm(range(train_config['total_episodes']), desc="Training"):
        # Reset environment
        obs_dict, info = env.reset()
        episode_reward = 0
        episode_length = 0
        
        # Episode loop
        for step in range(train_config['steps_per_episode']):
            agent_ids = env.agent_ids
            if not agent_ids:
                break
            
            # Get graph embeddings
            edge_features, edge_index = env.get_graph_data()
            x = torch.tensor(edge_features, dtype=torch.float32, device=device)
            ei = torch.tensor(edge_index, dtype=torch.long, device=device)
            
            node_emb = mappo.actor_critic.get_graph_embeddings(x, ei)
            global_emb = node_emb.mean(dim=0, keepdim=True)
            
            # Build observations
            pos_idx, dest_idx, progress = env.get_agent_state_arrays(agent_ids)
            pos_idx_t = torch.tensor(pos_idx, dtype=torch.long, device=device)
            dest_idx_t = torch.tensor(dest_idx, dtype=torch.long, device=device)
            progress_t = torch.tensor(progress, dtype=torch.float32, device=device)
            obs_tensor = torch.cat([node_emb[pos_idx_t], node_emb[dest_idx_t], progress_t], dim=-1)
            
            # Action masks
            action_masks = env.get_all_action_masks()
            mask_list = [action_masks[aid] for aid in agent_ids]
            mask_tensor = torch.tensor(np.stack(mask_list), dtype=torch.float32, device=device)
            
            global_state = global_emb.expand(obs_tensor.shape[0], -1)
            
            # Select actions
            actions, log_probs, values = mappo.select_actions(
                obs_tensor, global_state, mask_tensor
            )
            
            action_dict = {aid: actions[i].item() for i, aid in enumerate(agent_ids)}
            
            # Step environment
            next_obs_dict, rewards, terminated, truncated, info = env.step(action_dict)
            
            # Store transition
            reward_tensor = torch.tensor([rewards.get(aid, 0) for aid in agent_ids], 
                                        dtype=torch.float32, device=device)
            done_tensor = torch.tensor(
                [terminated.get(aid, False) or truncated.get(aid, False) for aid in agent_ids],
                dtype=torch.float32, device=device
            )
            
            mappo.store_transition(
                obs_tensor, actions, reward_tensor, done_tensor,
                log_probs, values, mask_tensor, global_state
            )
            
            episode_reward += reward_tensor.mean().item()
            episode_length += 1
            
            if all(truncated.values()):
                break
            
            obs_dict = next_obs_dict
        
        # PPO update
        train_stats = mappo.update()
        
        # Log
        training_log['episodes'].append(episode)
        training_log['reward'].append(episode_reward)
        training_log['policy_loss'].append(train_stats.get('policy_loss', 0))
        training_log['value_loss'].append(train_stats.get('value_loss', 0))
        training_log['entropy'].append(train_stats.get('entropy', 0))
        training_log['mean_speed'].append(info.get('mean_speed', 0))
        
        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            mappo.save(str(dirs['checkpoints'] / 'best_model.pt'))
        
        # Periodic checkpoint
        if (episode + 1) % config['training']['save_freq'] == 0:
            mappo.save(str(dirs['checkpoints'] / f'checkpoint_{episode+1}.pt'))
            print(f"\n  Episode {episode+1}: Reward={episode_reward:.2f}, "
                  f"Loss={train_stats.get('policy_loss', 0):.4f}")
    
    # Final save
    mappo.save(str(dirs['checkpoints'] / 'final_model.pt'))
    
    with open(dirs['logs'] / 'training_log.json', 'w') as f:
        json.dump(training_log, f, indent=2)
    
    env.close()
    
    print(f"\nTraining complete! Best reward: {best_reward:.2f}")
    print(f"Model saved to: {dirs['checkpoints']}")
    
    return training_log


def run_evaluation(config: dict):
    """Run evaluation against baselines."""
    print("\n" + "="*60)
    print("EVALUATING METHODS")
    print("="*60 + "\n")
    
    from src.models import GATEncoder, ActorCritic, MAPPO
    from src.envs import MultiAgentTrafficEnv
    from src.baselines import DijkstraRouter, GeneticAlgorithmRouter
    from src.utils import TrafficMetrics, compute_statistical_significance
    from tqdm import tqdm
    
    device = config['experiment']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    
    dirs = create_output_dirs()
    
    # Check for trained model
    model_path = dirs['checkpoints'] / 'best_model.pt'
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {model_path}. "
            f"Run training first: python scripts/run_experiment.py --mode train"
        )
    
    # Create environment
    sumo_cfg = PROJECT_ROOT / config['env']['sumo_config']
    
    env = MultiAgentTrafficEnv(
        sumo_cfg=str(sumo_cfg),
        num_agents=config['env']['num_agents'],
        k_hop=config['env']['k_hop'],
        embedding_dim=config['model']['gat']['output_dim'],
        reward_config=config['env']['reward'],
        gui=False,
        seed=config['experiment']['seed']
    )
    
    # Load trained model
    print("Loading trained MA-GRL model...")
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
    mappo.load(str(model_path))
    mappo.actor_critic.eval()
    
    # Initialize baselines
    print("Initializing baselines...")
    baselines = {
        'dijkstra': DijkstraRouter(env.sumo_env, weight_type='time'),
        'dijkstra_dynamic': DijkstraRouter(env.sumo_env, weight_type='dynamic'),
        'genetic_algorithm': GeneticAlgorithmRouter(env.sumo_env),
    }
    
    # Evaluate methods
    num_episodes = config['evaluation']['num_episodes']
    results = {}
    
    # Evaluate MA-GRL
    print(f"\nEvaluating MA-GRL ({num_episodes} episodes)...")
    magrl_rewards = []
    magrl_travel_times = []
    
    for ep in tqdm(range(num_episodes), desc="MA-GRL"):
        obs_dict, _ = env.reset()
        episode_reward = 0
        
        while obs_dict:
            agent_ids = env.agent_ids
            if not agent_ids:
                break
            
            edge_features, edge_index = env.get_graph_data()
            x = torch.tensor(edge_features, dtype=torch.float32, device=device)
            ei = torch.tensor(edge_index, dtype=torch.long, device=device)
            
            node_emb = mappo.actor_critic.get_graph_embeddings(x, ei)
            global_emb = node_emb.mean(dim=0, keepdim=True)
            
            pos_idx, dest_idx, progress = env.get_agent_state_arrays(agent_ids)
            pos_idx_t = torch.tensor(pos_idx, dtype=torch.long, device=device)
            dest_idx_t = torch.tensor(dest_idx, dtype=torch.long, device=device)
            progress_t = torch.tensor(progress, dtype=torch.float32, device=device)
            obs_tensor = torch.cat([node_emb[pos_idx_t], node_emb[dest_idx_t], progress_t], dim=-1)
            
            action_masks = env.get_all_action_masks()
            mask_list = [action_masks[aid] for aid in agent_ids]
            mask_tensor = torch.tensor(np.stack(mask_list), dtype=torch.float32, device=device)
            global_state = global_emb.expand(obs_tensor.shape[0], -1)
            
            with torch.no_grad():
                actions, _, _ = mappo.select_actions(obs_tensor, global_state, mask_tensor, deterministic=True)
            
            action_dict = {aid: actions[i].item() for i, aid in enumerate(agent_ids)}
            next_obs_dict, rewards, terminated, truncated, info = env.step(action_dict)
            
            episode_reward += sum(rewards.values())
            
            if all(truncated.values()):
                break
            obs_dict = next_obs_dict
        
        magrl_rewards.append(episode_reward)
        
        # Collect travel times from completed vehicles
        for v in env.sumo_env.completed_vehicles.values():
            magrl_travel_times.append(v.get('travel_time', 0))
    
    results['ma_grl'] = {
        'mean_reward': float(np.mean(magrl_rewards)),
        'std_reward': float(np.std(magrl_rewards)),
        'mean_travel_time': {
            'mean': float(np.mean(magrl_travel_times)) if magrl_travel_times else 0,
            'std': float(np.std(magrl_travel_times)) if magrl_travel_times else 0,
        },
        'rewards': magrl_rewards,
        'travel_times': magrl_travel_times,
    }
    
    # Evaluate baselines
    for name, router in baselines.items():
        print(f"\nEvaluating {name} ({num_episodes} episodes)...")
        baseline_rewards = []
        baseline_travel_times = []
        
        for ep in tqdm(range(num_episodes), desc=name):
            obs_dict, _ = env.reset()
            episode_reward = 0
            
            while obs_dict:
                agent_ids = list(obs_dict.keys())
                if not agent_ids:
                    break
                
                action_dict = {}
                for aid in agent_ids:
                    action_idx = router.get_action(aid, env)
                    action_dict[aid] = action_idx
                
                next_obs_dict, rewards, terminated, truncated, info = env.step(action_dict)
                episode_reward += sum(rewards.values())
                
                if all(truncated.values()):
                    break
                obs_dict = next_obs_dict
            
            baseline_rewards.append(episode_reward)
            
            for v in env.sumo_env.completed_vehicles.values():
                baseline_travel_times.append(v.get('travel_time', 0))
        
        results[name] = {
            'mean_reward': float(np.mean(baseline_rewards)),
            'std_reward': float(np.std(baseline_rewards)),
            'mean_travel_time': {
                'mean': float(np.mean(baseline_travel_times)) if baseline_travel_times else 0,
                'std': float(np.std(baseline_travel_times)) if baseline_travel_times else 0,
            },
            'rewards': baseline_rewards,
            'travel_times': baseline_travel_times,
        }
    
    env.close()
    
    # Save results
    with open(dirs['results'] / 'evaluation_results.json', 'w') as f:
        # Convert lists for JSON
        save_results = {}
        for method, data in results.items():
            save_results[method] = {
                'mean_reward': data['mean_reward'],
                'std_reward': data['std_reward'],
                'mean_travel_time': data['mean_travel_time'],
            }
        json.dump(save_results, f, indent=2)
    
    # Print results table
    print_results_table(results)
    
    return results



def print_results_table(results: dict):
    """Print formatted results table."""
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"\n{'Method':<25} {'Reward':>15} {'Travel Time (s)':>20}")
    print("-"*65)
    
    for method, stats in results.items():
        reward_str = f"{stats['mean_reward']:.1f} ± {stats['std_reward']:.1f}"
        tt_mean = stats['mean_travel_time']['mean']
        tt_std = stats['mean_travel_time']['std']
        tt_str = f"{tt_mean:.1f} ± {tt_std:.1f}"
        
        print(f"{method:<25} {reward_str:>15} {tt_str:>20}")
    
    print("-"*65)
    
    # Improvement calculation
    if 'ma_grl' in results and 'genetic_algorithm' in results:
        magrl_tt = results['ma_grl']['mean_travel_time']['mean']
        ga_tt = results['genetic_algorithm']['mean_travel_time']['mean']
        improvement = (ga_tt - magrl_tt) / ga_tt * 100
        print(f"\nMA-GRL vs GA: {improvement:.1f}% travel time reduction")


def run_figure_generation(config: dict):
    """Generate publication figures."""
    print("\n" + "="*60)
    print("GENERATING FIGURES")
    print("="*60 + "\n")
    
    from src.utils.visualization import TrafficVisualizer
    
    dirs = create_output_dirs()
    viz = TrafficVisualizer(output_dir=str(dirs['figures']), format='png', dpi=300)
    
    # Load training log
    training_log_path = dirs['logs'] / 'training_log.json'
    if training_log_path.exists():
        with open(training_log_path, 'r') as f:
            training_log = json.load(f)
        
        print("Generating training curves...")
        viz.plot_training_curves(training_log, metrics=['reward', 'policy_loss', 'entropy'])
    else:
        print("No training log found. Run training first.")
    
    # Load evaluation results
    eval_results_path = dirs['results'] / 'evaluation_results.json'
    if eval_results_path.exists():
        with open(eval_results_path, 'r') as f:
            eval_results = json.load(f)
        
        print("Generating method comparison...")
        viz.plot_method_comparison(eval_results, metric='mean_travel_time')
    else:
        print("No evaluation results found. Run evaluation first.")
    
    print(f"\nFigures saved to: {dirs['figures']}")
    
    # List generated figures
    for fig in dirs['figures'].glob('*.png'):
        print(f"  - {fig.name}")


def main():
    parser = argparse.ArgumentParser(description='MA-GRL Traffic Routing Experiment Runner')
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'train', 'evaluate', 'figures', 'quick', 'check'],
                       help='Execution mode')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Configuration file')
    parser.add_argument('--scenario', type=str, default=None,
                       help='SUMO scenario (monaco, lust, bologna)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("MA-GRL TRAFFIC ROUTING EXPERIMENT")
    print(f"Mode: {args.mode}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Check dependencies
    if not check_dependencies():
        if args.mode != 'check':
            print("\nFix dependencies before running experiments.")
        return
    
    # Check datasets
    available_dataset = check_datasets()
    
    if args.mode == 'check':
        return
    
    # Load config
    config_path = PROJECT_ROOT / args.config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override with CLI args
    if args.scenario:
        config['env']['scenario'] = args.scenario
    if args.device:
        config['experiment']['device'] = args.device
    
    # Auto-select scenario if not specified
    if available_dataset and not args.scenario:
        config['env']['scenario'] = available_dataset
        
        # Update SUMO config path based on scenario
        scenario_paths = {
            'monaco': 'data/networks/monaco/scenario/most.traci.sumocfg',
            'lust': 'data/networks/lust/scenario/dua.static.sumocfg',
            'bologna': 'data/networks/bologna/bologna/joined/run.sumocfg',
        }
        if available_dataset in scenario_paths:
            config['env']['sumo_config'] = scenario_paths[available_dataset]
    
    print(f"\nUsing scenario: {config['env']['scenario']}")
    
    # Run based on mode
    if args.mode == 'full':
        run_training(config)
        run_evaluation(config)
        run_figure_generation(config)
        
    elif args.mode == 'train':
        run_training(config)
        
    elif args.mode == 'evaluate':
        run_evaluation(config)
        
    elif args.mode == 'figures':
        run_figure_generation(config)
        
    elif args.mode == 'quick':
        run_training(config, quick_mode=True)
        config['evaluation']['num_episodes'] = 3
        run_evaluation(config)
        run_figure_generation(config)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
