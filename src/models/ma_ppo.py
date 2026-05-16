"""
Multi-Agent Proximal Policy Optimization (MA-PPO) for Traffic Routing

Implements Centralized Training with Decentralized Execution (CTDE):
- Decentralized actors: Each agent has local observation and policy
- Centralized critic: Shared value function with global state access
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque


@dataclass
class RolloutBuffer:
    """Buffer to store rollout data for PPO updates."""
    observations: List[torch.Tensor]
    actions: List[torch.Tensor]
    rewards: List[torch.Tensor]
    dones: List[torch.Tensor]
    log_probs: List[torch.Tensor]
    values: List[torch.Tensor]
    action_masks: List[torch.Tensor]
    global_states: List[torch.Tensor]
    
    def __init__(self):
        self.clear()
    
    def clear(self):
        self.observations = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
        self.action_masks = []
        self.global_states = []
    
    def add(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        action_mask: torch.Tensor,
        global_state: torch.Tensor
    ):
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.action_masks.append(action_mask)
        self.global_states.append(global_state)
    
    def get_batches(
        self,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        batch_size: int
    ) -> DataLoader:
        """Convert buffer to DataLoader for minibatch training."""
        obs = torch.stack(self.observations)
        actions = torch.stack(self.actions)
        old_log_probs = torch.stack(self.log_probs)
        action_masks = torch.stack(self.action_masks)
        global_states = torch.stack(self.global_states)
        
        # Flatten time and agent dimensions for batching
        T, N = obs.shape[:2]
        obs = obs.view(T * N, -1)
        actions = actions.view(T * N)
        old_log_probs = old_log_probs.view(T * N)
        advantages = advantages.view(T * N)
        returns = returns.view(T * N)
        action_masks = action_masks.view(T * N, -1)
        global_states = global_states.view(T * N, -1)
        
        dataset = TensorDataset(
            obs, actions, old_log_probs, advantages, returns, action_masks, global_states
        )
        
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)


class MAPPO:
    """
    Multi-Agent PPO algorithm for traffic routing.
    
    Features:
    - Shared GAT encoder across all agents
    - Centralized value function for stable training
    - PPO clipping for stable policy updates
    - Generalized Advantage Estimation (GAE)
    
    Args:
        actor_critic: ActorCritic module with shared encoder
        lr: Learning rate
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        clip_epsilon: PPO clip parameter
        entropy_coef: Entropy bonus coefficient
        value_coef: Value loss coefficient
        max_grad_norm: Gradient clipping threshold
        num_epochs: PPO epochs per update
        batch_size: Minibatch size for updates
    """
    
    def __init__(
        self,
        actor_critic: nn.Module,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        num_epochs: int = 10,
        batch_size: int = 256,
        device: str = None
    ):
        # Auto-detect device if not specified
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.actor_critic = actor_critic.to(device)
        
        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            actor_critic.parameters(),
            lr=lr,
            eps=1e-5
        )
        
        # Learning rate scheduler
        self.scheduler = None
        
        # Rollout buffer
        self.buffer = RolloutBuffer()
        
        # Logging
        self.train_stats = deque(maxlen=100)
    
    def set_lr_scheduler(self, total_steps: int, schedule: str = "linear"):
        """Set learning rate scheduler."""
        if schedule == "linear":
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.1,
                total_iters=total_steps
            )
        elif schedule == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps
            )
    
    @torch.no_grad()
    def select_actions(
        self,
        obs: torch.Tensor,
        global_state: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select actions for all agents.
        
        Args:
            obs: Agent observations (num_agents, obs_dim)
            global_state: Global state for value estimation
            action_mask: Valid action masks (num_agents, max_actions)
            deterministic: If True, use greedy action selection
            
        Returns:
            actions: Selected actions (num_agents,)
            log_probs: Log probabilities (num_agents,)
            values: State values (num_agents,)
        """
        self.actor_critic.eval()
        
        obs = obs.to(self.device)
        global_state = global_state.to(self.device)
        action_mask = action_mask.to(self.device)
        
        actions, log_probs, _ = self.actor_critic.act(obs, action_mask, deterministic)
        values = self.actor_critic.value(global_state).squeeze(-1)
        
        # Expand values to match number of agents if using centralized critic
        if values.dim() == 0:
            values = values.expand(obs.shape[0])
        
        return actions, log_probs, values
    
    def store_transition(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        log_prob: torch.Tensor,
        value: torch.Tensor,
        action_mask: torch.Tensor,
        global_state: torch.Tensor
    ):
        """Store transition in rollout buffer."""
        self.buffer.add(
            obs.cpu(),
            action.cpu(),
            reward.cpu(),
            done.cpu(),
            log_prob.cpu(),
            value.cpu(),
            action_mask.cpu(),
            global_state.cpu()
        )
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation.
        
        Args:
            rewards: Rewards (T, num_agents)
            values: Value estimates (T, num_agents)
            dones: Done flags (T, num_agents)
            next_value: Bootstrap value (num_agents,)
            
        Returns:
            advantages: GAE advantages (T, num_agents)
            returns: Discounted returns (T, num_agents)
        """
        T = rewards.shape[0]
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            # Mask for non-terminal states
            mask = 1.0 - dones[t].float()
            
            # TD error
            delta = rewards[t] + self.gamma * next_val * mask - values[t]
            
            # GAE
            advantages[t] = delta + self.gamma * self.gae_lambda * mask * last_gae
            last_gae = advantages[t]
        
        returns = advantages + values
        
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """
        Perform PPO update using collected rollout data.
        
        Returns:
            Dictionary of training statistics
        """
        self.actor_critic.train()
        
        # Stack buffer data
        rewards = torch.stack(self.buffer.rewards)
        values = torch.stack(self.buffer.values)
        dones = torch.stack(self.buffer.dones)
        
        # Compute bootstrap value
        with torch.no_grad():
            last_obs = self.buffer.observations[-1].to(self.device)
            last_global = self.buffer.global_states[-1].to(self.device)
            next_value = self.actor_critic.value(last_global).squeeze(-1).cpu()
            if next_value.dim() == 0:
                next_value = next_value.expand(values.shape[1])
        
        # Compute GAE
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Get minibatches
        dataloader = self.buffer.get_batches(advantages, returns, self.batch_size)
        
        # Training statistics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_approx_kl = 0
        num_updates = 0
        
        for epoch in range(self.num_epochs):
            for batch in dataloader:
                (obs, actions, old_log_probs, adv, ret, 
                 action_masks, global_states) = [b.to(self.device) for b in batch]
                
                # Evaluate actions
                log_probs, values, entropy = self.actor_critic.evaluate(
                    obs, actions, global_states, action_masks
                )
                
                # Policy loss with clipping
                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(values, ret)
                
                # Entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss 
                    + self.value_coef * value_loss 
                    + self.entropy_coef * entropy_loss
                )
                
                # Optimization step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), 
                    self.max_grad_norm
                )
                self.optimizer.step()
                
                # Statistics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
                    total_policy_loss += policy_loss.item()
                    total_value_loss += value_loss.item()
                    total_entropy += entropy.mean().item()
                    total_approx_kl += approx_kl.item()
                    num_updates += 1
        
        # Learning rate scheduling
        if self.scheduler is not None:
            self.scheduler.step()
        
        # Clear buffer
        self.buffer.clear()
        
        stats = {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates,
            "approx_kl": total_approx_kl / num_updates,
            "learning_rate": self.optimizer.param_groups[0]["lr"]
        }
        
        self.train_stats.append(stats)
        
        return stats
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            "actor_critic": self.actor_critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint["actor_critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint["scheduler"] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
