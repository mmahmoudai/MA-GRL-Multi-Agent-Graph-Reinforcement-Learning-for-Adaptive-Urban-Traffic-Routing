"""
SUMO Environment Wrapper for Traffic Simulation

Interfaces with SUMO via TraCI to:
- Control vehicle routing decisions
- Extract traffic state observations
- Compute rewards based on travel time and coordination
"""

import os
import sys
import shutil
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import xml.etree.ElementTree as ET

# SUMO imports
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    if tools not in sys.path:
        sys.path.append(tools)

import traci
import sumolib


@dataclass
class VehicleState:
    """State information for a single vehicle."""
    id: str
    edge_id: str
    position: float
    speed: float
    route: List[str]
    destination: str
    travel_time: float
    waiting_time: float
    co2_emission: float


@dataclass
class EdgeState:
    """State information for a road edge."""
    id: str
    vehicle_count: int
    mean_speed: float
    density: float
    occupancy: float
    travel_time: float
    capacity: int
    length: float
    speed_limit: float


class SumoEnvironment:
    """
    SUMO simulation environment wrapper.
    
    Manages:
    - SUMO simulation lifecycle (start, step, reset, close)
    - Vehicle spawning and routing
    - State observation extraction
    - Reward computation
    
    Args:
        sumo_cfg: Path to SUMO configuration file (.sumocfg)
        net_file: Path to network file (.net.xml)
        route_file: Path to route file (.rou.xml)
        max_steps: Maximum simulation steps per episode
        step_length: Simulation step duration in seconds
        gui: Whether to show SUMO GUI
        seed: Random seed for reproducibility
    """
    
    def __init__(
        self,
        sumo_cfg: str,
        net_file: Optional[str] = None,
        route_file: Optional[str] = None,
        max_steps: int = 3600,
        step_length: float = 1.0,
        gui: bool = False,
        seed: int = 42
    ):
        self.sumo_cfg = sumo_cfg
        self.net_file = net_file
        self.route_file = route_file
        self.max_steps = max_steps
        self.step_length = step_length
        self.gui = gui
        self.seed = seed
        
        # SUMO binary
        self.sumo_binary = self._resolve_sumo_binary(gui)
        
        # Network data
        self.net = None
        self.edges = {}
        self.nodes = {}
        self.edge_to_idx = {}
        self.idx_to_edge = {}
        
        # Simulation state
        self.current_step = 0
        self.vehicles: Dict[str, VehicleState] = {}
        self.edge_states: Dict[str, EdgeState] = {}
        self.completed_vehicles: Dict[str, Dict[str, Any]] = {}
        
        # Connection state
        self._conn = None
        self._is_running = False
        
        # Load network
        self._load_network()

    def _resolve_sumo_binary(self, gui: bool) -> str:
        """Resolve SUMO binary path (Windows-friendly)."""
        bin_name = "sumo-gui" if gui else "sumo"
        sumo_home = os.environ.get('SUMO_HOME')
        if not sumo_home:
            return bin_name

        bin_dir = os.path.join(sumo_home, 'bin')
        candidates = [
            os.path.join(bin_dir, f"{bin_name}.exe"),
            os.path.join(bin_dir, bin_name),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return bin_name
    
    def _load_network(self):
        """Load and parse SUMO network file."""
        if self.net_file:
            self.net = sumolib.net.readNet(self.net_file)
        else:
            # Try to extract from config
            tree = ET.parse(self.sumo_cfg)
            root = tree.getroot()
            for child in root.iter('net-file'):
                net_path = child.get('value')
                cfg_dir = os.path.dirname(self.sumo_cfg)
                self.net_file = os.path.join(cfg_dir, net_path)
                self.net = sumolib.net.readNet(self.net_file)
                break
        
        if self.net is None:
            raise ValueError("Could not load network file")
        
        # Build edge mappings
        for idx, edge in enumerate(self.net.getEdges()):
            edge_id = edge.getID()
            self.edges[edge_id] = {
                'length': edge.getLength(),
                'speed_limit': edge.getSpeed(),
                'lanes': edge.getLaneNumber(),
                'from_node': edge.getFromNode().getID(),
                'to_node': edge.getToNode().getID(),
                'capacity': int(edge.getLaneNumber() * 1800),  # approx capacity
            }
            self.edge_to_idx[edge_id] = idx
            self.idx_to_edge[idx] = edge_id
        
        # Build node mappings
        for node in self.net.getNodes():
            node_id = node.getID()
            outgoing = [e.getID() for e in node.getOutgoing()]
            incoming = [e.getID() for e in node.getIncoming()]
            self.nodes[node_id] = {
                'outgoing': outgoing,
                'incoming': incoming,
                'coords': node.getCoord()
            }
    
    def start(self):
        """Start SUMO simulation."""
        if self.sumo_binary in {"sumo", "sumo-gui"}:
            # Allow if the binary exists on PATH.
            if shutil.which(self.sumo_binary) is None and os.environ.get('SUMO_HOME') is None:
                raise RuntimeError(
                    "SUMO binary not found on PATH and SUMO_HOME is not set. "
                    "Install SUMO and either add SUMO_HOME/bin to PATH or set SUMO_HOME, e.g. "
                    "set SUMO_HOME=C:\\Program Files (x86)\\Eclipse\\Sumo"
                )

        sumo_cmd = [
            self.sumo_binary,
            "-c", self.sumo_cfg,
            "--step-length", str(self.step_length),
            "--seed", str(self.seed),
            "--no-warnings", "true",
            "--no-step-log", "true",
        ]
        
        if self.route_file:
            sumo_cmd.extend(["--route-files", self.route_file])
        
        traci.start(sumo_cmd)
        self._conn = traci
        self._is_running = True
        self.current_step = 0
    
    def reset(self) -> Dict[str, Any]:
        """Reset simulation to initial state."""
        if self._is_running:
            traci.close()
        
        self.start()
        self.vehicles.clear()
        self.edge_states.clear()
        self.completed_vehicles.clear()
        
        # Warm-up steps to populate network
        for _ in range(10):
            traci.simulationStep()
            self.current_step += 1
        
        return self.get_state()
    
    def step(self, actions: Optional[Dict[str, str]] = None) -> Tuple[Dict, Dict, bool, Dict]:
        """
        Execute one simulation step.
        
        Args:
            actions: Dict mapping vehicle_id -> next_edge_id
            
        Returns:
            state: Current state observation
            rewards: Dict of rewards per vehicle
            done: Whether episode is finished
            info: Additional information
        """
        # Apply routing actions
        if actions:
            self._apply_actions(actions)
        
        # Advance simulation
        traci.simulationStep()
        self.current_step += 1
        
        # Get new state
        state = self.get_state()
        
        # Compute rewards
        rewards = self._compute_rewards()
        
        # Check termination
        done = (
            self.current_step >= self.max_steps or
            traci.simulation.getMinExpectedNumber() == 0
        )
        
        info = {
            'step': self.current_step,
            'num_vehicles': len(self.vehicles),
            'mean_speed': np.mean([v.speed for v in self.vehicles.values()]) if self.vehicles else 0,
            'total_waiting_time': sum(v.waiting_time for v in self.vehicles.values()),
        }
        
        return state, rewards, done, info
    
    def _apply_actions(self, actions: Dict[str, str]):
        """Apply routing actions to vehicles."""
        for veh_id, next_edge in actions.items():
            if veh_id in traci.vehicle.getIDList():
                try:
                    current_edge = traci.vehicle.getRoadID(veh_id)
                    current_route = list(traci.vehicle.getRoute(veh_id))
                    
                    # Find current position in route
                    if current_edge in current_route:
                        idx = current_route.index(current_edge)
                        
                        # Compute new route from next_edge to destination
                        dest_edge = current_route[-1]
                        new_route = self._find_route(next_edge, dest_edge)
                        
                        if new_route:
                            # Update route: keep edges up to current + new route
                            updated_route = current_route[:idx+1] + [next_edge] + new_route[1:]
                            traci.vehicle.setRoute(veh_id, updated_route)
                except traci.TraCIException:
                    pass  # Vehicle may have left network
    
    def _find_route(self, from_edge: str, to_edge: str) -> List[str]:
        """Find shortest route between two edges."""
        try:
            route = traci.simulation.findRoute(from_edge, to_edge)
            return list(route.edges)
        except:
            return []
    
    def get_state(self) -> Dict[str, Any]:
        """
        Extract current simulation state.
        
        Returns:
            Dictionary containing:
            - edge_features: Features for each edge
            - vehicle_states: State of each vehicle
            - graph_data: Edge connectivity
        """
        # Update edge states
        self._update_edge_states()
        
        # Update vehicle states
        self._update_vehicle_states()
        
        # Build feature matrices
        num_edges = len(self.edges)
        edge_features = np.zeros((num_edges, 8), dtype=np.float32)
        
        for edge_id, state in self.edge_states.items():
            idx = self.edge_to_idx.get(edge_id)
            if idx is not None:
                edge_features[idx] = [
                    state.capacity / 3600,  # normalized capacity
                    state.speed_limit / 30,  # normalized speed (30 m/s max)
                    state.vehicle_count / 50,  # normalized count
                    state.density / 100,  # normalized density
                    state.mean_speed / state.speed_limit if state.speed_limit > 0 else 0,
                    state.occupancy,
                    (self.current_step % 3600) / 3600,  # time of day (hour)
                    0,  # placeholder for day type
                ]
        
        # Build edge index (graph connectivity)
        edge_index = self._build_edge_index()
        
        return {
            'edge_features': edge_features,
            'edge_index': edge_index,
            'vehicle_states': dict(self.vehicles),
            'edge_states': dict(self.edge_states),
            'time_step': self.current_step,
        }
    
    def _update_edge_states(self):
        """Update traffic state for all edges."""
        for edge_id in self.edges:
            try:
                vehicle_count = traci.edge.getLastStepVehicleNumber(edge_id)
                mean_speed = traci.edge.getLastStepMeanSpeed(edge_id)
                occupancy = traci.edge.getLastStepOccupancy(edge_id)
                travel_time = traci.edge.getTraveltime(edge_id)
                
                edge_info = self.edges[edge_id]
                length = edge_info['length']
                density = (vehicle_count / length * 1000) if length > 0 else 0
                
                self.edge_states[edge_id] = EdgeState(
                    id=edge_id,
                    vehicle_count=vehicle_count,
                    mean_speed=mean_speed,
                    density=density,
                    occupancy=occupancy / 100,  # convert to [0, 1]
                    travel_time=travel_time,
                    capacity=edge_info['capacity'],
                    length=length,
                    speed_limit=edge_info['speed_limit']
                )
            except traci.TraCIException:
                pass
    
    def _update_vehicle_states(self):
        """Update state for all vehicles."""
        current_vehicles = set(traci.vehicle.getIDList())
        
        # Remove departed vehicles
        departed = set(self.vehicles.keys()) - current_vehicles
        for veh_id in departed:
            try:
                prev_state = self.vehicles[veh_id]
                self.completed_vehicles[veh_id] = {
                    'id': veh_id,
                    'origin': prev_state.route[0] if prev_state.route else "",
                    'destination': prev_state.destination,
                    'route': prev_state.route,
                    'travel_time': float(prev_state.travel_time),
                    'waiting_time': float(prev_state.waiting_time),
                    'co2': float(prev_state.co2_emission),
                    'mean_speed': float(prev_state.speed),
                    'completed': True,
                }
            except Exception:
                # If state is partially missing, still delete.
                pass
            del self.vehicles[veh_id]
        
        # Update existing and add new vehicles
        for veh_id in current_vehicles:
            try:
                edge_id = traci.vehicle.getRoadID(veh_id)
                position = traci.vehicle.getLanePosition(veh_id)
                speed = traci.vehicle.getSpeed(veh_id)
                route = list(traci.vehicle.getRoute(veh_id))
                waiting_time = traci.vehicle.getAccumulatedWaitingTime(veh_id)
                co2 = traci.vehicle.getCO2Emission(veh_id)
                
                # Get travel time (time since departure)
                if veh_id in self.vehicles:
                    travel_time = self.vehicles[veh_id].travel_time + self.step_length
                else:
                    travel_time = 0
                
                self.vehicles[veh_id] = VehicleState(
                    id=veh_id,
                    edge_id=edge_id,
                    position=position,
                    speed=speed,
                    route=route,
                    destination=route[-1] if route else "",
                    travel_time=travel_time,
                    waiting_time=waiting_time,
                    co2_emission=co2
                )
            except traci.TraCIException:
                pass
    
    def _build_edge_index(self) -> np.ndarray:
        """Build graph edge index from network topology."""
        edges_list = []
        
        for node_id, node_data in self.nodes.items():
            incoming = node_data['incoming']
            outgoing = node_data['outgoing']
            
            # Connect each incoming edge to each outgoing edge
            for in_edge in incoming:
                for out_edge in outgoing:
                    if in_edge in self.edge_to_idx and out_edge in self.edge_to_idx:
                        src = self.edge_to_idx[in_edge]
                        dst = self.edge_to_idx[out_edge]
                        edges_list.append([src, dst])
        
        if edges_list:
            return np.array(edges_list, dtype=np.int64).T
        else:
            return np.zeros((2, 0), dtype=np.int64)
    
    def _compute_rewards(self) -> Dict[str, float]:
        """
        Compute rewards for each vehicle.
        
        Reward = -travel_time_increment + coordination_bonus - emission_penalty
        """
        rewards = {}
        
        for veh_id, state in self.vehicles.items():
            # Travel time penalty
            travel_penalty = -self.step_length
            
            # Speed bonus (faster = better)
            speed_ratio = state.speed / self.edges.get(state.edge_id, {}).get('speed_limit', 13.89)
            speed_bonus = 0.1 * speed_ratio
            
            # Coordination penalty (penalize being on congested edges)
            edge_state = self.edge_states.get(state.edge_id)
            if edge_state:
                congestion = edge_state.occupancy
                coordination_penalty = -0.1 * max(0, congestion - 0.5)
            else:
                coordination_penalty = 0
            
            # Emission penalty
            emission_penalty = -0.001 * state.co2_emission
            
            rewards[veh_id] = travel_penalty + speed_bonus + coordination_penalty + emission_penalty
        
        return rewards
    
    def get_valid_actions(self, vehicle_id: str) -> List[str]:
        """Get valid next edges for a vehicle."""
        if vehicle_id not in self.vehicles:
            return []
        
        current_edge = self.vehicles[vehicle_id].edge_id
        
        # Get outgoing edges from current edge's end node
        edge_info = self.edges.get(current_edge, {})
        to_node = edge_info.get('to_node')
        
        if to_node and to_node in self.nodes:
            return self.nodes[to_node]['outgoing']
        
        return []
    
    def close(self):
        """Close SUMO simulation."""
        if self._is_running:
            traci.close()
            self._is_running = False
    
    @property
    def num_edges(self) -> int:
        return len(self.edges)
    
    @property
    def num_nodes(self) -> int:
        return len(self.nodes)
