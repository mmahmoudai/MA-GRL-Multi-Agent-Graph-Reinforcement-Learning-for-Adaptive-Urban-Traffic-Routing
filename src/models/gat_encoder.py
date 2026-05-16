"""
Graph Attention Network Encoder for Traffic Network State Representation

Encodes the road network graph into node embeddings that capture:
- Local traffic conditions (flow, density, speed)
- Spatial dependencies between adjacent road segments
- Multi-hop neighborhood information via stacked attention layers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple


class GATEncoder(nn.Module):
    """
    Graph Attention Network encoder for traffic network state.
    
    Architecture:
        Input (|V| x F) -> GAT Layer 1 -> ... -> GAT Layer L -> Output (|V| x D)
    
    Args:
        input_dim: Dimension of input node features (F)
        hidden_dim: Hidden dimension in GAT layers
        output_dim: Output embedding dimension (D)
        num_layers: Number of GAT layers (L)
        num_heads: Number of attention heads (H)
        dropout: Dropout probability
        concat_heads: If True, concatenate heads; else average
    """
    
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 64,
        output_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        concat_heads: bool = True
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.concat_heads = concat_heads
        
        # Build GAT layers
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        
        # First layer: input_dim -> hidden_dim
        self.gat_layers.append(
            GATv2Conv(
                in_channels=input_dim,
                out_channels=hidden_dim // num_heads if concat_heads else hidden_dim,
                heads=num_heads,
                dropout=dropout,
                concat=concat_heads
            )
        )
        self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        # Middle layers: hidden_dim -> hidden_dim
        for _ in range(num_layers - 2):
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // num_heads if concat_heads else hidden_dim,
                    heads=num_heads,
                    dropout=dropout,
                    concat=concat_heads
                )
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))
        
        # Last layer: hidden_dim -> output_dim (no concat, average heads)
        if num_layers > 1:
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=output_dim,
                    heads=num_heads,
                    dropout=dropout,
                    concat=False  # Average heads in final layer
                )
            )
            self.layer_norms.append(nn.LayerNorm(output_dim))
        
        # Input projection to align dimensions if needed
        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform for better gradient flow."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through GAT encoder.

        Args:
            x: Node features, shape (|V|, F)
            edge_index: Edge connectivity, shape (2, |E|)
            edge_attr: Optional edge features, shape (|E|, E_dim)
            return_attention: If True, return attention weights

        Returns:
            z: Node embeddings, shape (|V|, D)
            attention_weights: Optional attention weights from last layer
        """
        attention_weights = None

        # Project input features to hidden dimension for residual connections
        x_proj = self.input_proj(x)

        for i, (gat_layer, norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            # GAT layer with residual connection (after first layer)
            if return_attention and i == len(self.gat_layers) - 1:
                x_new, (edge_index_out, attention_weights) = gat_layer(
                    x, edge_index, return_attention_weights=True
                )
            else:
                x_new = gat_layer(x, edge_index)
            
            # Layer normalization
            x_new = norm(x_new)
            
            # Residual connection (if dimensions match)
            if x.shape[-1] == x_new.shape[-1]:
                x_new = x_new + x
            elif i == 0 and x_proj.shape[-1] == x_new.shape[-1]:
                # Use projected input for first layer residual
                x_new = x_new + x_proj
            
            # Activation and dropout (except last layer)
            if i < len(self.gat_layers) - 1:
                x_new = F.elu(x_new)
                x_new = F.dropout(x_new, p=self.dropout, training=self.training)
            
            x = x_new
        
        return x, attention_weights
    
    def encode_subgraph(
        self,
        full_embeddings: torch.Tensor,
        node_indices: torch.Tensor,
        k_hop: int = 3
    ) -> torch.Tensor:
        """
        Extract k-hop subgraph embeddings for specific nodes.
        
        Args:
            full_embeddings: Full graph embeddings (|V|, D)
            node_indices: Indices of target nodes
            k_hop: Number of hops (not used here, pre-computed)
            
        Returns:
            Subgraph embeddings for target nodes
        """
        return full_embeddings[node_indices]


class TrafficNodeFeatureExtractor(nn.Module):
    """
    Extracts and normalizes node features for traffic network.
    
    Features per node (road segment):
        0: capacity - max vehicles per hour
        1: free_flow_speed - speed limit (m/s)
        2: current_flow - current vehicles per hour
        3: current_density - vehicles per km
        4: current_speed - average speed (m/s)
        5: occupancy - fraction of capacity used
        6: time_of_day - normalized [0, 1]
        7: day_of_week - one-hot encoded (simplified to weekday/weekend)
    """
    
    def __init__(self, normalize: bool = True):
        super().__init__()
        self.normalize = normalize
        
        # Running statistics for normalization
        self.register_buffer('running_mean', torch.zeros(8))
        self.register_buffer('running_var', torch.ones(8))
        self.register_buffer('count', torch.tensor(0.0))
        
    def forward(self, raw_features: dict, edge_data: dict) -> torch.Tensor:
        """
        Convert raw SUMO data to normalized feature tensor.
        
        Args:
            raw_features: Dict with keys matching feature names
            edge_data: Edge information from SUMO
            
        Returns:
            Feature tensor (|V|, 8)
        """
        num_edges = len(edge_data)
        features = torch.zeros(num_edges, 8)
        
        for i, (edge_id, data) in enumerate(edge_data.items()):
            features[i, 0] = data.get('capacity', 1800)  # veh/hour
            features[i, 1] = data.get('speed_limit', 13.89)  # m/s (50 km/h)
            features[i, 2] = data.get('current_flow', 0)
            features[i, 3] = data.get('density', 0)
            features[i, 4] = data.get('mean_speed', data.get('speed_limit', 13.89))
            features[i, 5] = min(data.get('occupancy', 0), 1.0)
            features[i, 6] = raw_features.get('time_of_day', 0.5)
            features[i, 7] = raw_features.get('is_weekend', 0)
        
        if self.normalize:
            features = self._normalize(features)
        
        return features
    
    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        """Z-score normalization using running statistics."""
        if self.training:
            batch_mean = features.mean(dim=0)
            batch_var = features.var(dim=0)
            
            # Update running stats
            self.count += 1
            delta = batch_mean - self.running_mean
            self.running_mean += delta / self.count
            self.running_var = (
                (self.count - 1) * self.running_var + batch_var
            ) / self.count
        
        return (features - self.running_mean) / (self.running_var.sqrt() + 1e-8)
