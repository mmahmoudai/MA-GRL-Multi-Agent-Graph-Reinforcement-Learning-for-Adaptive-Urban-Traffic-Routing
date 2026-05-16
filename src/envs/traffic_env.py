"""
Multi-Agent Traffic Environment for Reinforcement Learning

Wraps SumoEnvironment with multi-agent interface compatible with MA-PPO.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import gymnasium as gym
from gymnasium import spaces

from .sumo_env import SumoEnvironment


@dataclass
class AgentInfo:
    """Information about a single agent (vehicle)."""
    id: str
    current_edge_idx: int
    destination_edge_idx: int
    progress: float  # 0 to 1
    active: bool


class MultiAgentTrafficEnv(gym.Env):
    """
    Multi-agent Gymnasium environment for traffic routing.
    
    Each vehicle is an agent that:
    - Observes: local graph state around current position
    - Acts: selects next edge from valid options
    - Rewards: negative travel time + coordination bonus
    
    Args:
        sumo_cfg: Path to SUMO config file
        num_agents: Maximum number of concurrent agents
        k_hop: K-hop neighborhood for observations
        max_actions: Maximum action space size
        reward_config: Reward shaping coefficients
    """
    
    def __init__(
        self,
        sumo_cfg: str,
        num_agents: int = 100,
        k_hop: int = 3,
        max_actions: int = 10,
        embedding_dim: int = 64,
        reward_config: Optional[Dict] = None,
        gui: bool = False,
        seed: int = 42
    ):
        super().__init__()
        
        self.num_agents = num_agents
        self.k_hop = k_hop
        self.max_actions = max_actions
        self.reward_config = reward_config or {
            'travel_time_weight': 1.0,
            'coordination_weight': 0.1,
            'emission_weight': 0.05,
            'arrival_bonus': 10.0
        }
        
        # Initialize SUMO environment
        self.sumo_env = SumoEnvironment(
            sumo_cfg=sumo_cfg,
            gui=gui,
            seed=seed
        )
        
        # Agent tracking
        self.agents: Dict[str, AgentInfo] = {}
        self.agent_ids: List[str] = []
        
        # Dimensions
        self.edge_feature_dim = 8
        self.embedding_dim = embedding_dim
        self.obs_dim = 2 * self.embedding_dim + 1  # [pos_emb, dest_emb, progress]
        
        # Action and observation spaces (per agent)
        self.action_space = spaces.Discrete(max_actions)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32
        )
        
        # Graph data cache
        self._edge_features = None
        self._edge_index = None

        # Track agents that have completed (avoid repeated arrival bonus)
        self._done_agents = set()
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        Reset environment to initial state.
        
        Returns:
            observations: Dict mapping agent_id -> observation
            info: Additional information
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Reset SUMO
        state = self.sumo_env.reset()
        
        # Clear agents
        self.agents.clear()
        self.agent_ids.clear()
        self._done_agents.clear()
        
        # Cache graph data
        self._edge_features = state['edge_features']
        self._edge_index = state['edge_index']
        
        # Warm up until we have a stable number of agents (up to num_agents).
        # This avoids variable-N rollouts that break fixed-shape PPO buffers.
        warmup_steps = 0
        max_warmup_steps = 300
        while len(self.agents) < self.num_agents and warmup_steps < max_warmup_steps:
            self._update_agents(state)
            # If we already reached the target agent count, stop.
            if len(self.agents) >= self.num_agents:
                break
            # Step SUMO without control to let more vehicles enter.
            state, _, done, _ = self.sumo_env.step(actions=None)
            warmup_steps += 1
            if done:
                break

        # Initialize/update agents from vehicles after warmup
        self._update_agents(state)
        
        # Get observations
        observations = self._get_observations(state)
        
        info = {
            'num_active_agents': len(self.agents),
            'time_step': state['time_step'],
            'warmup_steps': warmup_steps
        }
        
        return observations, info
    
    def step(
        self,
        actions: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, bool], Dict[str, bool], Dict]:
        """
        Execute actions for all agents.
        
        Args:
            actions: Dict mapping agent_id -> action_idx
            
        Returns:
            observations: New observations per agent
            rewards: Rewards per agent
            terminated: Termination flags per agent
            truncated: Truncation flags per agent
            info: Additional information
        """
        acting_agent_ids = list(actions.keys())

        # Convert action indices to edge IDs
        sumo_actions = {}
        for agent_id, action_idx in actions.items():
            if agent_id in self.agents:
                edge_id = self._action_to_edge(agent_id, action_idx)
                if edge_id:
                    sumo_actions[agent_id] = edge_id
        
        # Step SUMO
        state, sumo_rewards, done, info = self.sumo_env.step(sumo_actions)
        
        # Update graph cache
        self._edge_features = state['edge_features']
        self._edge_index = state['edge_index']
        
        # Track arrived vehicles; only grant arrival bonus once.
        arrived_now = self._get_arrived_agents(state)
        newly_arrived = arrived_now - self._done_agents
        self._done_agents |= arrived_now
        
        # Update agents
        self._update_agents(state)
        
        # Get observations
        observations = self._get_observations(state)
        
        # Compute shaped rewards
        rewards = self._compute_shaped_rewards(sumo_rewards, newly_arrived)
        
        # End episode early if no active agents remain.
        if not any(a.active and (a.id not in self._done_agents) for a in self.agents.values()):
            done = True

        # Termination flags must align with the agents that produced the transition.
        terminated = {aid: aid in self._done_agents for aid in acting_agent_ids}
        truncated = {aid: done for aid in acting_agent_ids}
        
        info.update({
            'num_active_agents': len(self.agents),
            'arrived_agents': list(newly_arrived),
        })
        
        return observations, rewards, terminated, truncated, info
    
    def _update_agents(self, state: Dict):
        """Update agent tracking from SUMO state."""
        vehicle_states = state.get('vehicle_states', {})

        # Mark departed agents inactive (do not remove: keeps agent_ids stable).
        current_ids = set(vehicle_states.keys())
        departed = set(self.agents.keys()) - current_ids
        for aid in departed:
            self.agents[aid].active = False

        # Add new agents (up to limit)
        for veh_id, veh_state in vehicle_states.items():
            if veh_id not in self.agents and len(self.agents) < self.num_agents:
                current_edge = veh_state.edge_id
                dest_edge = veh_state.destination
                
                current_idx = self.sumo_env.edge_to_idx.get(current_edge, 0)
                dest_idx = self.sumo_env.edge_to_idx.get(dest_edge, 0)
                
                # Estimate progress
                route = veh_state.route
                if route and current_edge in route:
                    progress = route.index(current_edge) / len(route)
                else:
                    progress = 0.0
                
                self.agents[veh_id] = AgentInfo(
                    id=veh_id,
                    current_edge_idx=current_idx,
                    destination_edge_idx=dest_idx,
                    progress=progress,
                    active=True
                )
                self.agent_ids.append(veh_id)
            elif veh_id in self.agents:
                # Update existing agent
                agent = self.agents[veh_id]
                agent.active = True
                current_edge = veh_state.edge_id
                agent.current_edge_idx = self.sumo_env.edge_to_idx.get(current_edge, 0)
                
                route = veh_state.route
                if route and current_edge in route:
                    agent.progress = route.index(current_edge) / len(route)
    
    def _get_observations(self, state: Dict) -> Dict[str, np.ndarray]:
        """Get observations for all agents."""
        observations = {}

        for agent_id, agent_info in self.agents.items():
            if not agent_info.active or agent_id in self._done_agents:
                obs = np.zeros(self.obs_dim, dtype=np.float32)
            else:
                obs = self._get_single_observation(agent_info, state)
            observations[agent_id] = obs

        return observations
    
    def _get_single_observation(
        self,
        agent_info: AgentInfo,
        state: Dict
    ) -> np.ndarray:
        """
        Get observation for a single agent.
        
        Observation: [edge_embedding, destination_embedding, progress]
        """
        edge_features = state['edge_features']

        # Placeholder embedding until the training loop injects real GAT embeddings.
        current_features = edge_features[agent_info.current_edge_idx]
        dest_features = edge_features[agent_info.destination_edge_idx]

        current_emb = np.zeros(self.embedding_dim, dtype=np.float32)
        dest_emb = np.zeros(self.embedding_dim, dtype=np.float32)

        # Embed raw edge features into the first dims.
        current_emb[: min(self.edge_feature_dim, self.embedding_dim)] = current_features[: min(self.edge_feature_dim, self.embedding_dim)]
        dest_emb[: min(self.edge_feature_dim, self.embedding_dim)] = dest_features[: min(self.edge_feature_dim, self.embedding_dim)]

        progress = np.array([agent_info.progress], dtype=np.float32)

        return np.concatenate([current_emb, dest_emb, progress])
    
    def _action_to_edge(self, agent_id: str, action_idx: int) -> Optional[str]:
        """Convert action index to edge ID."""
        valid_edges = self.sumo_env.get_valid_actions(agent_id)
        
        if action_idx < len(valid_edges):
            return valid_edges[action_idx]
        elif valid_edges:
            return valid_edges[0]  # Default to first valid edge
        return None
    
    def get_action_mask(self, agent_id: str) -> np.ndarray:
        """Get valid action mask for an agent."""
        mask = np.zeros(self.max_actions, dtype=np.float32)
        valid_edges = self.sumo_env.get_valid_actions(agent_id)
        
        for i in range(min(len(valid_edges), self.max_actions)):
            mask[i] = 1.0
        
        # Ensure at least one action is valid
        if mask.sum() == 0:
            mask[0] = 1.0
        
        return mask
    
    def get_all_action_masks(self) -> Dict[str, np.ndarray]:
        """Get action masks for all agents."""
        return {aid: self.get_action_mask(aid) for aid in self.agent_ids}

    def get_agent_state_arrays(self, agent_ids: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return per-agent (pos_edge_idx, dest_edge_idx, progress) arrays.

        The returned arrays are ordered according to agent_ids.
        """
        if agent_ids is None:
            agent_ids = self.agent_ids

        pos = np.zeros(len(agent_ids), dtype=np.int64)
        dest = np.zeros(len(agent_ids), dtype=np.int64)
        progress = np.zeros((len(agent_ids), 1), dtype=np.float32)

        for i, aid in enumerate(agent_ids):
            info = self.agents.get(aid)
            if info is None:
                continue
            pos[i] = int(info.current_edge_idx)
            dest[i] = int(info.destination_edge_idx)
            progress[i, 0] = float(info.progress)

        return pos, dest, progress
    
    def _get_arrived_agents(self, state: Dict) -> set:
        """Identify agents that arrived at destination."""
        arrived = set()
        vehicle_states = state.get('vehicle_states', {})
        
        for agent_id, agent_info in self.agents.items():
            if agent_id not in vehicle_states:
                arrived.add(agent_id)
            elif agent_info.progress >= 0.99:
                arrived.add(agent_id)
        
        return arrived
    
    def _compute_shaped_rewards(
        self,
        sumo_rewards: Dict[str, float],
        arrived: set
    ) -> Dict[str, float]:
        """Compute shaped rewards with bonuses."""
        rewards = {}
        
        for agent_id in self.agent_ids:
            base_reward = sumo_rewards.get(agent_id, 0.0)
            
            # Apply weights
            reward = base_reward * self.reward_config['travel_time_weight']
            
            # Arrival bonus
            if agent_id in arrived:
                reward += self.reward_config['arrival_bonus']
            
            rewards[agent_id] = reward
        
        return rewards
    
    def get_global_state(self) -> np.ndarray:
        """Get global state for centralized critic."""
        if self._edge_features is not None:
            # Mean pooling over all edges
            return np.mean(self._edge_features, axis=0)
        return np.zeros(self.edge_feature_dim, dtype=np.float32)
    
    def get_graph_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get graph data for GAT encoder."""
        return self._edge_features, self._edge_index
    
    def close(self):
        """Clean up environment."""
        self.sumo_env.close()
    
    @property
    def num_edges(self) -> int:
        return self.sumo_env.num_edges
    
    @property
    def num_nodes(self) -> int:
        return self.sumo_env.num_nodes
