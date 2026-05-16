"""
Genetic Algorithm Baseline for Traffic Routing

Implements the GA-based routing approach from the reference paper
for comparison with MA-GRL.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import random


@dataclass
class Individual:
    """Represents a route solution (chromosome)."""
    route: List[str]  # Sequence of edge IDs
    fitness: float = 0.0


class GeneticAlgorithmRouter:
    """
    Genetic Algorithm for vehicle routing.

    Implements:
    - Route encoding as edge sequence
    - Fitness based on travel time
    - Tournament selection
    - Single-point crossover
    - Edge mutation

    Args:
        sumo_env: SUMO environment for route validation
        population_size: Number of individuals
        generations: Number of GA iterations
        crossover_rate: Probability of crossover
        mutation_rate: Probability of mutation
        tournament_size: Size of tournament selection
        cache_ttl: Number of steps before cache invalidation (0 = no caching)
    """

    def __init__(
        self,
        sumo_env,
        population_size: int = 50,
        generations: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        tournament_size: int = 5,
        cache_ttl: int = 100
    ):
        self.env = sumo_env
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.cache_ttl = cache_ttl

        # Cache for computed routes with timestamps
        self._route_cache: Dict[Tuple[str, str], List[str]] = {}
        self._cache_timestamps: Dict[Tuple[str, str], int] = {}
        self._current_step = 0
    
    def get_action(self, vehicle_id: str, env) -> int:
        """
        Get routing action for a vehicle using GA optimization.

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

        # Get current and destination edge IDs
        current_edge = self.env.idx_to_edge.get(current_edge_idx)
        dest_edge = self.env.idx_to_edge.get(dest_edge_idx)

        if not current_edge or not dest_edge:
            return 0

        # Check cache with TTL validation
        cache_key = (current_edge, dest_edge)
        cache_valid = (
            cache_key in self._route_cache and
            self.cache_ttl > 0 and
            (self._current_step - self._cache_timestamps.get(cache_key, 0)) < self.cache_ttl
        )

        if cache_valid:
            route = self._route_cache[cache_key]
        else:
            # Run GA to find optimal route
            route = self._optimize_route(current_edge, dest_edge)
            self._route_cache[cache_key] = route
            self._cache_timestamps[cache_key] = self._current_step
        
        # Get valid next edges
        valid_edges = self.env.get_valid_actions(vehicle_id)
        
        if not valid_edges:
            return 0
        
        # Find which valid edge is on the optimal route
        if len(route) > 1:
            next_edge = route[1]  # Next edge in optimal route
            if next_edge in valid_edges:
                return valid_edges.index(next_edge)
        
        # Default to first valid edge
        return 0
    
    def _optimize_route(self, origin: str, destination: str) -> List[str]:
        """
        Run GA to find optimal route between origin and destination.
        
        Args:
            origin: Origin edge ID
            destination: Destination edge ID
            
        Returns:
            Optimal route as list of edge IDs
        """
        # Initialize population
        population = self._initialize_population(origin, destination)
        
        if not population:
            return [origin]
        
        # Evolution
        for gen in range(self.generations):
            # Evaluate fitness
            for ind in population:
                ind.fitness = self._evaluate_fitness(ind.route)
            
            # Sort by fitness (higher is better)
            population.sort(key=lambda x: x.fitness, reverse=True)
            
            # Check convergence
            if gen > 10:
                best_fitness = population[0].fitness
                avg_fitness = np.mean([ind.fitness for ind in population])
                if abs(best_fitness - avg_fitness) < 0.01 * abs(best_fitness):
                    break
            
            # Selection and reproduction
            new_population = []
            
            # Elitism: keep best individual
            new_population.append(population[0])
            
            while len(new_population) < self.population_size:
                # Tournament selection
                parent1 = self._tournament_selection(population)
                parent2 = self._tournament_selection(population)
                
                # Crossover
                if random.random() < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2, destination)
                else:
                    child1, child2 = parent1, parent2
                
                # Mutation
                if random.random() < self.mutation_rate:
                    child1 = self._mutate(child1, destination)
                if random.random() < self.mutation_rate:
                    child2 = self._mutate(child2, destination)
                
                new_population.extend([child1, child2])
            
            population = new_population[:self.population_size]
        
        # Return best route
        for ind in population:
            ind.fitness = self._evaluate_fitness(ind.route)
        
        population.sort(key=lambda x: x.fitness, reverse=True)
        return population[0].route
    
    def _initialize_population(self, origin: str, destination: str) -> List[Individual]:
        """Generate initial population of route solutions."""
        population = []
        
        for _ in range(self.population_size):
            route = self._generate_random_route(origin, destination)
            if route:
                population.append(Individual(route=route))
        
        return population
    
    def _generate_random_route(
        self,
        origin: str,
        destination: str,
        max_hops: int = 100
    ) -> Optional[List[str]]:
        """Generate a random valid route from origin to destination."""
        route = [origin]
        current = origin
        visited = {origin}
        
        for _ in range(max_hops):
            if current == destination:
                return route
            
            # Get adjacent edges
            edge_info = self.env.edges.get(current, {})
            to_node = edge_info.get('to_node')
            
            if not to_node or to_node not in self.env.nodes:
                break
            
            outgoing = self.env.nodes[to_node].get('outgoing', [])
            
            # Filter unvisited edges
            candidates = [e for e in outgoing if e not in visited]
            
            if not candidates:
                # Allow revisiting if stuck
                candidates = outgoing
            
            if not candidates:
                break
            
            # Randomly select next edge (with preference for destination direction)
            next_edge = random.choice(candidates)
            
            route.append(next_edge)
            visited.add(next_edge)
            current = next_edge
        
        # Check if we reached destination
        if current == destination:
            return route
        
        return None
    
    def _evaluate_fitness(self, route: List[str]) -> float:
        """
        Evaluate fitness of a route (higher is better).
        
        Fitness = 1 / (travel_time + penalty)
        """
        if not route:
            return 0.0
        
        total_time = 0.0
        
        for edge_id in route:
            edge_state = self.env.edge_states.get(edge_id)
            if edge_state:
                total_time += edge_state.travel_time
            else:
                # Estimate from edge properties
                edge_info = self.env.edges.get(edge_id, {})
                length = edge_info.get('length', 100)
                speed = edge_info.get('speed_limit', 13.89)
                total_time += length / speed if speed > 0 else 10
        
        # Penalty for long routes
        length_penalty = len(route) * 0.1
        
        if total_time + length_penalty <= 0:
            return 0.0
        
        return 1.0 / (total_time + length_penalty)
    
    def _tournament_selection(self, population: List[Individual]) -> Individual:
        """Select individual using tournament selection."""
        tournament = random.sample(population, min(self.tournament_size, len(population)))
        return max(tournament, key=lambda x: x.fitness)
    
    def _crossover(
        self,
        parent1: Individual,
        parent2: Individual,
        destination: str
    ) -> Tuple[Individual, Individual]:
        """Single-point crossover of two routes."""
        route1 = parent1.route.copy()
        route2 = parent2.route.copy()
        
        # Find common edges
        common = set(route1) & set(route2)
        
        if len(common) < 2:
            return Individual(route=route1), Individual(route=route2)
        
        # Find crossover point (common edge)
        common_list = list(common - {route1[0], destination})
        
        if not common_list:
            return Individual(route=route1), Individual(route=route2)
        
        crossover_edge = random.choice(common_list)
        
        # Find indices
        idx1 = route1.index(crossover_edge) if crossover_edge in route1 else -1
        idx2 = route2.index(crossover_edge) if crossover_edge in route2 else -1
        
        if idx1 > 0 and idx2 > 0:
            child1_route = route1[:idx1] + route2[idx2:]
            child2_route = route2[:idx2] + route1[idx1:]
            return Individual(route=child1_route), Individual(route=child2_route)
        
        return Individual(route=route1), Individual(route=route2)
    
    def _mutate(self, individual: Individual, destination: str) -> Individual:
        """Mutate route by replacing a random edge."""
        route = individual.route.copy()
        
        if len(route) < 3:
            return Individual(route=route)
        
        # Select random position (not origin or destination)
        mut_idx = random.randint(1, len(route) - 2)
        current_edge = route[mut_idx]
        
        # Get previous edge's end node
        prev_edge = route[mut_idx - 1]
        edge_info = self.env.edges.get(prev_edge, {})
        junction = edge_info.get('to_node')
        
        if junction and junction in self.env.nodes:
            alternatives = self.env.nodes[junction].get('outgoing', [])
            alternatives = [e for e in alternatives if e != current_edge]
            
            if alternatives:
                new_edge = random.choice(alternatives)
                
                # Regenerate route from new edge to destination
                suffix = self._generate_random_route(new_edge, destination, max_hops=50)
                
                if suffix:
                    route = route[:mut_idx] + suffix
        
        return Individual(route=route)
    
    def clear_cache(self):
        """Clear the route cache."""
        self._route_cache.clear()
        self._cache_timestamps.clear()
        self._current_step = 0

    def step(self):
        """Advance internal step counter for cache TTL."""
        self._current_step += 1

    def reset(self):
        """Reset for new episode - clears cache and step counter."""
        self.clear_cache()
        self._current_step = 0
