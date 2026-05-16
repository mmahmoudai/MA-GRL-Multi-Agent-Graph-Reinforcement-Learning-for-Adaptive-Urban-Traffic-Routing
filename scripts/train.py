"""
Training Script for MA-GRL Traffic Routing

Usage:
    python scripts/train.py --config config/config.yaml
    python scripts/train.py --scenario lust --num_agents 100 --episodes 1000
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import yaml
import json
import numpy as np
import torch
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import GATEncoder, ActorCritic, MAPPO
from src.envs import MultiAgentTrafficEnv
from src.utils import TrafficMetrics

# Optional: Weights & Biases logging
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_wandb(config: dict) -> bool:
    """Initialize Weights & Biases logging."""
    if not WANDB_AVAILABLE:
        print("W&B not available. Logging locally only.")
        return False
    
    try:
        wandb.init(
            project=config['experiment'].get('wandb_project', 'ma-grl-traffic'),
            entity=config['experiment'].get('wandb_entity'),
            name=f"{config['experiment']['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config=config
        )
        return True
    except Exception as e:
        print(f"W&B init failed: {e}. Logging locally only.")
        return False


def create_directories(base_dir: Path) -> dict:
    """Create output directories."""
    dirs = {
        'checkpoints': base_dir / 'outputs' / 'checkpoints',
        'logs': base_dir / 'outputs' / 'logs',
        'results': base_dir / 'outputs' / 'results',
        'figures': base_dir / 'outputs' / 'figures',
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def resolve_sumo_cfg(project_root: Path, scenario: str) -> Path | None:
    """Resolve a default .sumocfg for a known scenario (first existing candidate)."""
    candidates: list[Path] = []
    scenario = (scenario or "").lower()

    if scenario == "monaco":
        candidates = [
            project_root / "data" / "networks" / "monaco" / "scenario" / "most.traci.sumocfg",
            project_root / "data" / "networks" / "monaco" / "scenario" / "most.sumocfg",
        ]
    elif scenario == "lust":
        candidates = [
            project_root / "data" / "networks" / "lust" / "scenario" / "dua.static.sumocfg",
            project_root / "data" / "networks" / "lust" / "scenario" / "dua.actuated.sumocfg",
            project_root / "data" / "networks" / "lust" / "scenario" / "due.static.sumocfg",
            project_root / "data" / "networks" / "lust" / "scenario" / "due.actuated.sumocfg",
        ]
    elif scenario == "bologna":
        candidates = [
            project_root / "data" / "networks" / "bologna" / "bologna" / "joined" / "run.sumocfg",
            project_root / "data" / "networks" / "bologna" / "bologna" / "pasubio" / "run.sumocfg",
            project_root / "data" / "networks" / "bologna" / "bologna" / "acosta" / "run.sumocfg",
        ]

    for p in candidates:
        if p.exists():
            return p
    return None


def build_model(config: dict, env: MultiAgentTrafficEnv, device: str):
    """Build MA-GRL model from config."""
    gat_config = config['model']['gat']
    policy_config = config['model']['policy']
    
    # GAT Encoder
    gat_encoder = GATEncoder(
        input_dim=gat_config['input_dim'],
        hidden_dim=gat_config['hidden_dim'],
        output_dim=gat_config['output_dim'],
        num_layers=gat_config['num_layers'],
        num_heads=gat_config['num_heads'],
        dropout=gat_config['dropout']
    )
    
    # Actor-Critic
    actor_critic = ActorCritic(
        gat_encoder=gat_encoder,
        obs_dim=env.obs_dim,
        max_actions=env.max_actions,
        hidden_dims=policy_config['hidden_dims']
    )
    
    # MA-PPO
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
    
    return mappo


def train_episode(
    env: MultiAgentTrafficEnv,
    mappo: MAPPO,
    config: dict,
    device: str
) -> dict:
    """Run a single training episode."""
    obs_dict, info = env.reset()
    
    episode_reward = 0
    episode_length = 0
    travel_times = []
    
    max_steps = config['training']['steps_per_episode']

    for step in range(max_steps):
        # Fixed agent ordering for stable rollout tensors
        agent_ids = env.agent_ids

        # Graph encoding
        edge_features, edge_index = env.get_graph_data()
        x = torch.tensor(edge_features, dtype=torch.float32, device=device)
        ei = torch.tensor(edge_index, dtype=torch.long, device=device)
        node_emb = mappo.actor_critic.get_graph_embeddings(x, ei)  # (|E|, D)
        global_emb = node_emb.mean(dim=0, keepdim=True)  # (1, D)

        # Build per-agent observations: [pos_emb, dest_emb, progress]
        pos_idx, dest_idx, progress = env.get_agent_state_arrays(agent_ids)
        pos_idx_t = torch.tensor(pos_idx, dtype=torch.long, device=device)
        dest_idx_t = torch.tensor(dest_idx, dtype=torch.long, device=device)
        progress_t = torch.tensor(progress, dtype=torch.float32, device=device)
        obs_tensor = torch.cat([node_emb[pos_idx_t], node_emb[dest_idx_t], progress_t], dim=-1)

        # Action masks
        action_masks = env.get_all_action_masks()
        mask_list = [action_masks[aid] for aid in agent_ids]
        mask_tensor = torch.tensor(np.stack(mask_list), dtype=torch.float32, device=device)

        # Expand global embedding to per-agent for buffer shape consistency
        global_state = global_emb.expand(obs_tensor.shape[0], -1)
        
        # Select actions
        actions, log_probs, values = mappo.select_actions(
            obs_tensor, global_state, mask_tensor
        )
        
        # Convert to dict for environment
        action_dict = {aid: actions[i].item() for i, aid in enumerate(agent_ids)}
        
        # Step environment
        next_obs_dict, rewards, terminated, truncated, info = env.step(action_dict)
        
        # Store transition
        reward_tensor = torch.tensor([rewards.get(aid, 0) for aid in agent_ids], dtype=torch.float32, device=device)
        done_tensor = torch.tensor(
            [terminated.get(aid, False) or truncated.get(aid, False) for aid in agent_ids],
            dtype=torch.float32,
            device=device
        )
        
        mappo.store_transition(
            obs_tensor, actions, reward_tensor, done_tensor,
            log_probs, values, mask_tensor, global_state
        )
        
        episode_reward += reward_tensor.mean().item()
        episode_length += 1
        
        # Check if all agents done
        if all(truncated.values()):
            break
        
        obs_dict = next_obs_dict
    
    # PPO update
    train_stats = mappo.update()
    
    return {
        'reward': episode_reward,
        'length': episode_length,
        'num_agents': info.get('num_active_agents', 0),
        'mean_speed': info.get('mean_speed', 0),
        **train_stats
    }


def evaluate(
    env: MultiAgentTrafficEnv,
    mappo: MAPPO,
    num_episodes: int = 5,
    device: str = 'cuda'
) -> dict:
    """Evaluate trained model.

    Args:
        env: Multi-agent traffic environment
        mappo: Trained MA-PPO agent
        num_episodes: Number of evaluation episodes
        device: Compute device

    Returns:
        Dictionary with evaluation metrics including rewards and traffic metrics
    """
    mappo.actor_critic.eval()

    metrics = TrafficMetrics()
    total_rewards = []
    episode_lengths = []
    all_travel_times = []

    for ep in range(num_episodes):
        obs_dict, _ = env.reset()
        episode_reward = 0
        episode_steps = 0

        # Clear completed vehicles at episode start to avoid stale data
        env.sumo_env.completed_vehicles.clear()

        while obs_dict:
            agent_ids = env.agent_ids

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
                actions, _, _ = mappo.select_actions(
                    obs_tensor, global_state, mask_tensor, deterministic=True
                )

            action_dict = {aid: actions[i].item() for i, aid in enumerate(agent_ids)}
            next_obs_dict, rewards, terminated, truncated, info = env.step(action_dict)

            episode_reward += sum(rewards.values())
            episode_steps += 1

            if all(truncated.values()):
                break

            obs_dict = next_obs_dict

        # Collect all completed vehicles for this episode
        vehicle_data = list(env.sumo_env.completed_vehicles.values())

        # Extract travel times
        for v in vehicle_data:
            if 'travel_time' in v:
                all_travel_times.append(v['travel_time'])

        total_rewards.append(episode_reward)
        episode_lengths.append(episode_steps)
        metrics.add_episode(ep, vehicle_data, env.sumo_env.current_step)

    # Compile results
    result = {
        'mean_reward': float(np.mean(total_rewards)),
        'std_reward': float(np.std(total_rewards)),
        'min_reward': float(np.min(total_rewards)),
        'max_reward': float(np.max(total_rewards)),
        'mean_episode_length': float(np.mean(episode_lengths)),
        'num_episodes': num_episodes,
        'total_completed_vehicles': len(all_travel_times),
    }

    # Add travel time statistics if available
    if all_travel_times:
        result.update({
            'mean_travel_time': float(np.mean(all_travel_times)),
            'std_travel_time': float(np.std(all_travel_times)),
            'min_travel_time': float(np.min(all_travel_times)),
            'max_travel_time': float(np.max(all_travel_times)),
        })

    # Add metrics summary
    metrics_summary = metrics.get_summary()
    if metrics_summary:
        result['traffic_metrics'] = metrics_summary

    return result


def main():
    parser = argparse.ArgumentParser(description='Train MA-GRL for Traffic Routing')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--scenario', type=str, default=None,
                       help='SUMO scenario name (overrides config)')
    parser.add_argument('--num_agents', type=int, default=None,
                       help='Number of agents (overrides config)')
    parser.add_argument('--episodes', type=int, default=None,
                       help='Number of training episodes (overrides config)')
    parser.add_argument('--steps_per_episode', type=int, default=None,
                       help='Max environment steps per episode (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--no_wandb', action='store_true',
                       help='Disable W&B logging')
    args = parser.parse_args()
    
    # Load config
    config_path = PROJECT_ROOT / args.config
    config = load_config(config_path)
    
    # Override config with CLI args
    if args.scenario:
        config['env']['scenario'] = args.scenario
    if args.num_agents:
        config['env']['num_agents'] = args.num_agents
    if args.episodes:
        config['training']['total_episodes'] = args.episodes
    if args.steps_per_episode:
        config['training']['steps_per_episode'] = args.steps_per_episode
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.device:
        config['experiment']['device'] = args.device
    
    # Setup
    device = config['experiment']['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Create directories
    dirs = create_directories(PROJECT_ROOT)
    
    # Initialize W&B
    use_wandb = not args.no_wandb and setup_wandb(config)
    
    # Create environment
    resolved = resolve_sumo_cfg(PROJECT_ROOT, config['env'].get('scenario'))
    if resolved is not None:
        config['env']['sumo_config'] = str(resolved.relative_to(PROJECT_ROOT))

    sumo_cfg = PROJECT_ROOT / config['env']['sumo_config']
    
    print(f"Creating environment with scenario: {config['env']['scenario']}")
    print(f"SUMO config: {sumo_cfg}")
    
    # Check if SUMO config exists, if not use placeholder
    if not sumo_cfg.exists():
        raise FileNotFoundError(
            f"SUMO config not found at {sumo_cfg}. "
            f"Download the scenario first: python scripts/download_datasets.py --dataset {scenario}"
        )
    
    env = MultiAgentTrafficEnv(
        sumo_cfg=str(sumo_cfg),
        num_agents=config['env']['num_agents'],
        k_hop=config['env']['k_hop'],
        embedding_dim=config['model']['gat']['output_dim'],
        reward_config=config['env']['reward'],
        gui=config['env'].get('gui', False),
        seed=args.seed
    )
    
    # Build model
    print("Building MA-GRL model...")
    mappo = build_model(config, env, device)
    
    # Set learning rate scheduler
    total_steps = config['training']['total_episodes']
    mappo.set_lr_scheduler(total_steps, config['training'].get('lr_scheduler', 'linear'))
    
    # Training loop
    print(f"Starting training for {total_steps} episodes...")
    
    training_log = {
        'episodes': [],
        'reward': [],
        'policy_loss': [],
        'value_loss': [],
        'entropy': [],
        'travel_time': []
    }
    
    best_reward = float('-inf')
    
    for episode in tqdm(range(total_steps), desc="Training"):
        # Train episode
        stats = train_episode(env, mappo, config, device)
        
        # Log
        training_log['episodes'].append(episode)
        training_log['reward'].append(stats['reward'])
        training_log['policy_loss'].append(stats.get('policy_loss', 0))
        training_log['value_loss'].append(stats.get('value_loss', 0))
        training_log['entropy'].append(stats.get('entropy', 0))
        
        if use_wandb:
            wandb.log({
                'episode': episode,
                'reward': stats['reward'],
                'policy_loss': stats.get('policy_loss', 0),
                'value_loss': stats.get('value_loss', 0),
                'entropy': stats.get('entropy', 0),
                'episode_length': stats['length'],
                'learning_rate': stats.get('learning_rate', 0)
            })
        
        # Periodic evaluation
        if (episode + 1) % config['training']['eval_freq'] == 0:
            eval_stats = evaluate(env, mappo, num_episodes=3, device=device)
            print(f"\nEpisode {episode + 1}: Reward={stats['reward']:.2f}, "
                  f"Eval Reward={eval_stats['mean_reward']:.2f}")
            
            if eval_stats['mean_reward'] > best_reward:
                best_reward = eval_stats['mean_reward']
                mappo.save(str(dirs['checkpoints'] / 'best_model.pt'))
        
        # Periodic checkpoint
        if (episode + 1) % config['training']['save_freq'] == 0:
            mappo.save(str(dirs['checkpoints'] / f'checkpoint_{episode+1}.pt'))
    
    # Final save
    mappo.save(str(dirs['checkpoints'] / 'final_model.pt'))
    
    # Save training log
    with open(dirs['logs'] / 'training_log.json', 'w') as f:
        json.dump(training_log, f, indent=2)
    
    # Final evaluation
    print("\nRunning final evaluation...")
    final_stats = evaluate(env, mappo, num_episodes=10, device=device)
    print(f"Final Results: Mean Reward = {final_stats['mean_reward']:.2f} ± {final_stats['std_reward']:.2f}")
    
    with open(dirs['results'] / 'final_results.json', 'w') as f:
        json.dump(final_stats, f, indent=2)
    
    env.close()
    
    if use_wandb:
        wandb.finish()
    
    print("Training complete!")




if __name__ == '__main__':
    main()
