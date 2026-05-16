"""
Graph Utilities for Traffic Network Processing

Functions for building PyTorch Geometric data structures from SUMO networks.
"""

import numpy as np
import torch
from torch_geometric.data import Data, Batch
from typing import Dict, List, Tuple, Optional
import networkx as nx


def build_graph_from_sumo(
    edges: Dict,
    nodes: Dict,
    edge_states: Optional[Dict] = None
) -> nx.DiGraph:
    """
    Build NetworkX graph from SUMO network data.
    
    Args:
        edges: Edge information from SumoEnvironment
        nodes: Node information from SumoEnvironment
        edge_states: Current edge traffic states
        
    Returns:
        NetworkX directed graph
    """
    G = nx.DiGraph()
    
    # Add nodes
    for node_id, node_data in nodes.items():
        G.add_node(node_id, **node_data)
    
    # Add edges
    for edge_id, edge_data in edges.items():
        from_node = edge_data['from_node']
        to_node = edge_data['to_node']
        
        attrs = {
            'edge_id': edge_id,
            'length': edge_data['length'],
            'speed_limit': edge_data['speed_limit'],
            'capacity': edge_data['capacity'],
            'lanes': edge_data['lanes']
        }
        
        # Add current traffic state if available
        if edge_states and edge_id in edge_states:
            state = edge_states[edge_id]
            attrs.update({
                'vehicle_count': state.vehicle_count,
                'mean_speed': state.mean_speed,
                'density': state.density,
                'occupancy': state.occupancy,
                'travel_time': state.travel_time
            })
        
        G.add_edge(from_node, to_node, **attrs)
    
    return G


def create_pyg_data(
    edge_features: np.ndarray,
    edge_index: np.ndarray,
    edge_attr: Optional[np.ndarray] = None
) -> Data:
    """
    Create PyTorch Geometric Data object.
    
    Args:
        edge_features: Node features (num_edges, feature_dim)
                      Note: In traffic networks, edges are treated as nodes
        edge_index: Graph connectivity (2, num_connections)
        edge_attr: Optional edge attributes
        
    Returns:
        PyG Data object
    """
    data = Data(
        x=torch.tensor(edge_features, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long)
    )
    
    if edge_attr is not None:
        data.edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    
    return data


def batch_graphs(graph_list: List[Data]) -> Batch:
    """
    Batch multiple graphs for parallel processing.
    
    Args:
        graph_list: List of PyG Data objects
        
    Returns:
        Batched PyG Data
    """
    return Batch.from_data_list(graph_list)


def extract_k_hop_subgraph(
    node_idx: int,
    k: int,
    edge_index: torch.Tensor,
    num_nodes: int,
    relabel_nodes: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract k-hop subgraph around a node.
    
    Args:
        node_idx: Center node index
        k: Number of hops
        edge_index: Full graph edge index
        num_nodes: Total number of nodes
        relabel_nodes: Whether to relabel node indices
        
    Returns:
        subset: Node indices in subgraph
        sub_edge_index: Edge index for subgraph
        mapping: Mapping from original to new indices
    """
    from torch_geometric.utils import k_hop_subgraph
    
    subset, sub_edge_index, mapping, _ = k_hop_subgraph(
        node_idx=node_idx,
        num_hops=k,
        edge_index=edge_index,
        relabel_nodes=relabel_nodes,
        num_nodes=num_nodes
    )
    
    return subset, sub_edge_index, mapping


def compute_edge_weights(
    edge_states: Dict,
    weight_type: str = 'travel_time'
) -> Dict[str, float]:
    """
    Compute edge weights for routing algorithms.
    
    Args:
        edge_states: Current edge traffic states
        weight_type: Type of weight ('travel_time', 'distance', 'congestion')
        
    Returns:
        Dictionary mapping edge_id to weight
    """
    weights = {}
    
    for edge_id, state in edge_states.items():
        if weight_type == 'travel_time':
            weights[edge_id] = state.travel_time
        elif weight_type == 'distance':
            weights[edge_id] = state.length
        elif weight_type == 'congestion':
            # Higher occupancy = higher weight = less desirable
            weights[edge_id] = state.travel_time * (1 + state.occupancy)
        else:
            weights[edge_id] = state.travel_time
    
    return weights


def normalize_features(
    features: np.ndarray,
    method: str = 'zscore',
    stats: Optional[Dict] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Normalize feature matrix.
    
    Args:
        features: Feature matrix (num_nodes, feature_dim)
        method: Normalization method ('zscore', 'minmax')
        stats: Pre-computed statistics for inference
        
    Returns:
        Normalized features and statistics dict
    """
    if stats is None:
        stats = {}
        
    if method == 'zscore':
        if 'mean' not in stats:
            stats['mean'] = features.mean(axis=0)
            stats['std'] = features.std(axis=0) + 1e-8
        
        normalized = (features - stats['mean']) / stats['std']
        
    elif method == 'minmax':
        if 'min' not in stats:
            stats['min'] = features.min(axis=0)
            stats['max'] = features.max(axis=0)
        
        denom = stats['max'] - stats['min'] + 1e-8
        normalized = (features - stats['min']) / denom
        
    else:
        normalized = features
    
    return normalized, stats


def compute_adjacency_matrix(
    edge_index: np.ndarray,
    num_nodes: int,
    weighted: bool = False,
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compute adjacency matrix from edge index.
    
    Args:
        edge_index: Edge connectivity (2, num_edges)
        num_nodes: Number of nodes
        weighted: Whether to use weights
        weights: Edge weights
        
    Returns:
        Adjacency matrix (num_nodes, num_nodes)
    """
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    
    src, dst = edge_index[0], edge_index[1]
    
    if weighted and weights is not None:
        adj[src, dst] = weights
    else:
        adj[src, dst] = 1.0
    
    return adj
