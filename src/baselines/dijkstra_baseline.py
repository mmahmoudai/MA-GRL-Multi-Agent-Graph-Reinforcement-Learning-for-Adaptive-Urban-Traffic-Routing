"""
Dijkstra Shortest Path Baseline for Traffic Routing

Simple baseline that uses shortest path routing without
considering real-time traffic conditions.
"""

import heapq
from typing import List, Dict, Optional, Tuple
from collections import defaultdict


class DijkstraRouter:
    """
    Dijkstra's algorithm for vehicle routing.
    
    Supports multiple weight types:
    - 'distance': Shortest distance path
    - 'time': Shortest time (using speed limits)
    - 'dynamic': Dynamic travel time (considers current traffic)
    
    Args:
        sumo_env: SUMO environment for network access
        weight_type: Type of edge weights to use
    """
    
    def __init__(self, sumo_env, weight_type: str = 'time'):
        self.env = sumo_env
        self.weight_type = weight_type
        
        # Build adjacency list
        self._build_graph()
        
        # Route cache
        self._route_cache: Dict[Tuple[str, str], List[str]] = {}
    
    def _build_graph(self):
        """Build adjacency list from SUMO network."""
        self.graph = defaultdict(list)  # edge_id -> [(neighbor_edge_id, weight), ...]
        
        for node_id, node_data in self.env.nodes.items():
            incoming = node_data.get('incoming', [])
            outgoing = node_data.get('outgoing', [])
            
            for in_edge in incoming:
                for out_edge in outgoing:
                    weight = self._get_edge_weight(out_edge)
                    self.graph[in_edge].append((out_edge, weight))
    
    def _get_edge_weight(self, edge_id: str) -> float:
        """Get weight for an edge based on weight type."""
        edge_info = self.env.edges.get(edge_id, {})
        
        if self.weight_type == 'distance':
            return edge_info.get('length', 100)
        
        elif self.weight_type == 'time':
            length = edge_info.get('length', 100)
            speed = edge_info.get('speed_limit', 13.89)
            return length / speed if speed > 0 else 100
        
        elif self.weight_type == 'dynamic':
            edge_state = self.env.edge_states.get(edge_id)
            if edge_state:
                return edge_state.travel_time
            else:
                length = edge_info.get('length', 100)
                speed = edge_info.get('speed_limit', 13.89)
                return length / speed if speed > 0 else 100
        
        return 1.0
    
    def get_action(self, vehicle_id: str, env) -> int:
        """
        Get routing action for a vehicle using Dijkstra.
        
        Args:
            vehicle_id: Vehicle identifier
            env: Multi-agent environment
            
        Returns:
            Action index (next edge selection)
        """
        if vehicle_id not in env.agents:
            return 0
        
        agent = env.agents[vehicle_id]
        current_edge_idx = agent.current_edge_idx
        dest_edge_idx = agent.destination_edge_idx
        
        current_edge = self.env.idx_to_edge.get(current_edge_idx)
        dest_edge = self.env.idx_to_edge.get(dest_edge_idx)
        
        if not current_edge or not dest_edge:
            return 0
        
        # Get shortest path
        cache_key = (current_edge, dest_edge)
        
        if self.weight_type != 'dynamic' and cache_key in self._route_cache:
            route = self._route_cache[cache_key]
        else:
            route = self.find_shortest_path(current_edge, dest_edge)
            if self.weight_type != 'dynamic':
                self._route_cache[cache_key] = route
        
        # Get valid actions
        valid_edges = self.env.get_valid_actions(vehicle_id)
        
        if not valid_edges:
            return 0
        
        # Find next edge on shortest path
        if len(route) > 1:
            next_edge = route[1]
            if next_edge in valid_edges:
                return valid_edges.index(next_edge)
        
        return 0
    
    def find_shortest_path(self, origin: str, destination: str) -> List[str]:
        """
        Find shortest path using Dijkstra's algorithm.
        
        Args:
            origin: Origin edge ID
            destination: Destination edge ID
            
        Returns:
            List of edge IDs forming the shortest path
        """
        if origin == destination:
            return [origin]
        
        # Priority queue: (distance, edge_id, path)
        pq = [(0, origin, [origin])]
        visited = set()
        
        while pq:
            dist, current, path = heapq.heappop(pq)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            if current == destination:
                return path
            
            # Explore neighbors
            for neighbor, weight in self.graph.get(current, []):
                if neighbor not in visited:
                    new_dist = dist + weight
                    new_path = path + [neighbor]
                    heapq.heappush(pq, (new_dist, neighbor, new_path))
        
        # No path found
        return [origin]
    
    def find_k_shortest_paths(
        self,
        origin: str,
        destination: str,
        k: int = 3
    ) -> List[Tuple[List[str], float]]:
        """
        Find k-shortest paths using Yen's algorithm.
        
        Args:
            origin: Origin edge ID
            destination: Destination edge ID
            k: Number of paths to find
            
        Returns:
            List of (path, cost) tuples
        """
        # First shortest path
        shortest = self.find_shortest_path(origin, destination)
        if not shortest or shortest == [origin]:
            return [(shortest, float('inf'))]
        
        cost = self._compute_path_cost(shortest)
        A = [(shortest, cost)]  # Found paths
        B = []  # Candidate paths
        
        for i in range(1, k):
            for j in range(len(A[-1][0]) - 1):
                spur_node = A[-1][0][j]
                root_path = A[-1][0][:j + 1]
                
                # Remove edges used by previous paths
                removed_edges = set()
                for path, _ in A:
                    if path[:j + 1] == root_path and len(path) > j + 1:
                        # Remove edge from spur_node to next node
                        removed_edges.add((path[j], path[j + 1]))
                
                # Find spur path
                spur_path = self._find_path_avoiding(spur_node, destination, removed_edges)
                
                if spur_path and len(spur_path) > 1:
                    total_path = root_path[:-1] + spur_path
                    total_cost = self._compute_path_cost(total_path)
                    
                    if (total_path, total_cost) not in B:
                        B.append((total_path, total_cost))
            
            if not B:
                break
            
            # Sort candidates by cost
            B.sort(key=lambda x: x[1])
            A.append(B.pop(0))
        
        return A
    
    def _find_path_avoiding(
        self,
        origin: str,
        destination: str,
        avoid_edges: set
    ) -> List[str]:
        """Find path avoiding certain edges."""
        if origin == destination:
            return [origin]
        
        pq = [(0, origin, [origin])]
        visited = set()
        
        while pq:
            dist, current, path = heapq.heappop(pq)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            if current == destination:
                return path
            
            for neighbor, weight in self.graph.get(current, []):
                if neighbor not in visited and (current, neighbor) not in avoid_edges:
                    new_dist = dist + weight
                    new_path = path + [neighbor]
                    heapq.heappush(pq, (new_dist, neighbor, new_path))
        
        return []
    
    def _compute_path_cost(self, path: List[str]) -> float:
        """Compute total cost of a path."""
        if not path:
            return float('inf')
        
        total = 0
        for i in range(len(path) - 1):
            current = path[i]
            next_edge = path[i + 1]
            
            for neighbor, weight in self.graph.get(current, []):
                if neighbor == next_edge:
                    total += weight
                    break
        
        return total
    
    def update_weights(self):
        """Update edge weights for dynamic routing."""
        if self.weight_type == 'dynamic':
            self._build_graph()
            self._route_cache.clear()
    
    def clear_cache(self):
        """Clear the route cache."""
        self._route_cache.clear()
