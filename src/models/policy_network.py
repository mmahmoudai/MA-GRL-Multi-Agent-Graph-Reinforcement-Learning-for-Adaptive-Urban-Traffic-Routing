"""
Policy and Value Networks for Multi-Agent Traffic Routing

Actor-Critic architecture:
- PolicyNetwork (Actor): Maps observations to action distributions
- ValueNetwork (Critic): Estimates state value for GAE computation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, List, Optional


class PolicyNetwork(nn.Module):
    """
    Policy network (Actor) for vehicle routing decisions.
    
    Maps agent observation (graph embedding + agent state) to action probabilities
    over available next edges.
    
    Args:
        input_dim: Observation dimension (GAT embedding + agent state)
        hidden_dims: List of hidden layer dimensions
        max_actions: Maximum number of actions (outgoing edges at any node)
        activation: Activation function name
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [256, 128],
        max_actions: int = 10,
        activation: str = "relu"
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.max_actions = max_actions
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                self._get_activation(activation),
            ])
            prev_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Output head
        self.action_head = nn.Linear(prev_dim, max_actions)
        
        # Initialize weights
        self._init_weights()
        
    def _get_activation(self, name: str) -> nn.Module:
        activations = {
            "relu": nn.ReLU(),
            "elu": nn.ELU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
        }
        return activations.get(name, nn.ReLU())
    
    def _init_weights(self):
        """Initialize weights using orthogonal initialization with appropriate gains.

        Following PPO best practices:
        - Hidden layers use sqrt(2) gain for ReLU activations
        - Output (action) head uses small gain (0.01) for stable initial policy
        """
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if 'action_head' in name:
                    # Small gain for policy head to start with near-uniform actions
                    nn.init.orthogonal_(m.weight, gain=0.01)
                else:
                    # Standard gain for hidden layers
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self, 
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass to compute action logits and probabilities.
        
        Args:
            obs: Agent observations, shape (batch, input_dim)
            action_mask: Valid actions mask, shape (batch, max_actions)
                        1 = valid action, 0 = invalid
        
        Returns:
            action_probs: Action probabilities, shape (batch, max_actions)
            action_logits: Raw logits, shape (batch, max_actions)
        """
        features = self.mlp(obs)
        action_logits = self.action_head(features)
        
        # Apply action mask (set invalid actions to -inf)
        if action_mask is not None:
            action_logits = action_logits.masked_fill(
                action_mask == 0, float('-inf')
            )
        
        action_probs = F.softmax(action_logits, dim=-1)
        
        return action_probs, action_logits
    
    def get_action(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Args:
            obs: Agent observations
            action_mask: Valid actions mask
            deterministic: If True, take argmax instead of sampling
            
        Returns:
            action: Selected action indices
            log_prob: Log probability of selected actions
            entropy: Entropy of action distribution
        """
        action_probs, action_logits = self.forward(obs, action_mask)
        
        dist = Categorical(probs=action_probs)
        
        if deterministic:
            action = action_probs.argmax(dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy
    
    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probabilities and entropy for given actions.
        
        Args:
            obs: Agent observations
            actions: Actions to evaluate
            action_mask: Valid actions mask
            
        Returns:
            log_prob: Log probability of actions
            entropy: Entropy of distribution
        """
        action_probs, _ = self.forward(obs, action_mask)
        dist = Categorical(probs=action_probs)
        
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return log_prob, entropy


class ValueNetwork(nn.Module):
    """
    Value network (Critic) for state value estimation.
    
    Estimates V(s) for computing advantages in PPO.
    Uses shared graph encoding from GAT.
    
    Args:
        input_dim: State dimension (graph embedding + optional global state)
        hidden_dims: List of hidden layer dimensions
        activation: Activation function name
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [256, 128],
        activation: str = "relu"
    ):
        super().__init__()
        
        self.input_dim = input_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                self._get_activation(activation),
            ])
            prev_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Value head (single scalar output)
        self.value_head = nn.Linear(prev_dim, 1)
        
        self._init_weights()

    def _get_activation(self, name: str) -> nn.Module:
        activations = {
            "relu": nn.ReLU(),
            "elu": nn.ELU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
        }
        return activations.get(name, nn.ReLU())

    def _init_weights(self):
        """Initialize weights using orthogonal initialization.

        Following PPO best practices:
        - Hidden layers use sqrt(2) gain for ReLU activations
        - Value head uses gain of 1.0 for stable value estimates
        """
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if 'value_head' in name:
                    nn.init.orthogonal_(m.weight, gain=1.0)
                else:
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to estimate state value.
        
        Args:
            state: State representation, shape (batch, input_dim)
            
        Returns:
            value: Estimated state value, shape (batch, 1)
        """
        features = self.mlp(state)
        value = self.value_head(features)
        return value


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic module for MA-PPO.
    
    Shares the GAT encoder between actor and critic while maintaining
    separate policy and value heads.
    
    Args:
        gat_encoder: Shared GAT encoder for graph state
        obs_dim: Observation dimension for each agent
        max_actions: Maximum action space size
        hidden_dims: Hidden layer dimensions for policy/value networks
    """
    
    def __init__(
        self,
        gat_encoder: nn.Module,
        obs_dim: int,
        max_actions: int = 10,
        hidden_dims: List[int] = [256, 128],
        share_encoder: bool = True
    ):
        super().__init__()
        
        self.gat_encoder = gat_encoder
        self.share_encoder = share_encoder

        # Policy network (actor): consumes obs_dim directly.
        self.policy = PolicyNetwork(
            input_dim=obs_dim,
            hidden_dims=hidden_dims,
            max_actions=max_actions
        )

        # Centralized critic: consumes pooled graph embedding.
        self.value = ValueNetwork(
            input_dim=gat_encoder.output_dim,
            hidden_dims=hidden_dims
        )
        
    def get_graph_embeddings(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor
    ) -> torch.Tensor:
        """
        Encode graph state using shared GAT encoder.
        
        Args:
            node_features: Node features (|V|, F)
            edge_index: Edge connectivity (2, |E|)
            
        Returns:
            Node embeddings (|V|, D)
        """
        embeddings, _ = self.gat_encoder(node_features, edge_index)
        return embeddings
    
    def get_agent_observation(
        self,
        graph_embeddings: torch.Tensor,
        agent_position: torch.Tensor,
        agent_destination: torch.Tensor,
        progress: torch.Tensor
    ) -> torch.Tensor:
        """
        Construct agent observation from graph embeddings and agent state.
        
        Args:
            graph_embeddings: Full graph embeddings (|V|, D)
            agent_position: Current node indices (num_agents,)
            agent_destination: Destination node indices (num_agents,)
            progress: Normalized progress to destination (num_agents, 1)
            
        Returns:
            Agent observations (num_agents, obs_dim)
        """
        # Get embeddings for current position and destination
        pos_embedding = graph_embeddings[agent_position]  # (num_agents, D)
        dest_embedding = graph_embeddings[agent_destination]  # (num_agents, D)
        
        # Concatenate: [position_embedding, destination_embedding, progress]
        agent_obs = torch.cat([pos_embedding, dest_embedding, progress], dim=-1)
        
        return agent_obs
    
    def act(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Select actions for all agents.
        
        Returns:
            actions, log_probs, entropy
        """
        return self.policy.get_action(obs, action_mask, deterministic)
    
    def evaluate(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        global_state: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions and compute values for PPO update.
        
        Args:
            obs: Agent observations
            actions: Actions taken
            global_state: Global state for centralized critic
            action_mask: Valid action mask
            
        Returns:
            log_probs: Log probabilities of actions
            values: State values
            entropy: Policy entropy
        """
        log_probs, entropy = self.policy.evaluate_actions(obs, actions, action_mask)
        values = self.value(global_state)
        
        return log_probs, values.squeeze(-1), entropy
