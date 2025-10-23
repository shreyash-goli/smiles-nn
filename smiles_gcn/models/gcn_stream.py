"""GCN Stream for molecular graph processing"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv,
    GATConv,
    GINConv,
    SAGEConv,
    global_mean_pool,
    global_max_pool,
    global_add_pool,
    GlobalAttention,
    Set2Set,
)
from typing import List, Optional


class GCNStream(nn.Module):
    """
    Graph Convolutional Network stream for processing molecular graphs

    Supports multiple GNN architectures:
    - GCN (Graph Convolutional Network)
    - GAT (Graph Attention Network)
    - GIN (Graph Isomorphism Network)
    - GraphSAGE
    """

    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int = 0,
        hidden_dims: List[int] = None,
        num_layers: int = 3,
        layer_type: str = "GCN",
        dropout: float = 0.2,
        pooling: str = "mean",
        output_dim: int = 512,
        # GAT-specific parameters
        num_heads: int = 4,
        concat_heads: bool = True,
    ):
        """
        Initialize GCN stream

        Args:
            node_feature_dim: Dimension of node features
            edge_feature_dim: Dimension of edge features
            hidden_dims: List of hidden dimensions for each layer
            num_layers: Number of graph conv layers
            layer_type: Type of GNN layer ('GCN', 'GAT', 'GIN', 'GraphSAGE')
            dropout: Dropout rate
            pooling: Pooling method ('mean', 'max', 'add', 'attention', 'set2set')
            output_dim: Output feature dimension
            num_heads: Number of attention heads (for GAT)
            concat_heads: Whether to concatenate attention heads (for GAT)
        """
        super(GCNStream, self).__init__()

        self.node_feature_dim = node_feature_dim
        self.edge_feature_dim = edge_feature_dim
        self.num_layers = num_layers
        self.layer_type = layer_type
        self.dropout_rate = dropout
        self.pooling = pooling
        self.output_dim = output_dim

        # Default hidden dimensions
        if hidden_dims is None:
            hidden_dims = [128, 256, 512]

        # Ensure we have correct number of hidden dims
        if len(hidden_dims) != num_layers:
            # Repeat last dimension if needed
            while len(hidden_dims) < num_layers:
                hidden_dims.append(hidden_dims[-1])
            hidden_dims = hidden_dims[:num_layers]

        self.hidden_dims = hidden_dims

        # Build graph convolutional layers
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        in_dim = node_feature_dim

        for i, hidden_dim in enumerate(hidden_dims):
            # Create conv layer based on type
            if layer_type == "GCN":
                conv = GCNConv(in_dim, hidden_dim)

            elif layer_type == "GAT":
                # For GAT, output dim is hidden_dim * num_heads if concat
                if i < num_layers - 1 and concat_heads:
                    # Intermediate layers: concatenate heads
                    conv = GATConv(
                        in_dim,
                        hidden_dim // num_heads,
                        heads=num_heads,
                        concat=True,
                        dropout=dropout,
                    )
                    hidden_dim = (hidden_dim // num_heads) * num_heads
                else:
                    # Last layer: average heads
                    conv = GATConv(
                        in_dim,
                        hidden_dim,
                        heads=num_heads,
                        concat=False,
                        dropout=dropout,
                    )

            elif layer_type == "GIN":
                # GIN uses an MLP
                mlp = nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                conv = GINConv(mlp, train_eps=True)

            elif layer_type == "GraphSAGE":
                conv = SAGEConv(in_dim, hidden_dim)

            else:
                raise ValueError(f"Unknown layer type: {layer_type}")

            self.conv_layers.append(conv)

            # Batch normalization
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

            in_dim = hidden_dim

        # Graph pooling
        last_hidden_dim = hidden_dims[-1]

        if pooling == "attention":
            # Learnable attention-based pooling
            gate_nn = nn.Sequential(
                nn.Linear(last_hidden_dim, last_hidden_dim),
                nn.ReLU(),
                nn.Linear(last_hidden_dim, 1),
            )
            self.pool = GlobalAttention(gate_nn)

        elif pooling == "set2set":
            # Set2Set pooling
            self.pool = Set2Set(last_hidden_dim, processing_steps=3)
            last_hidden_dim = last_hidden_dim * 2  # Set2Set doubles the dimension

        # Projection to output dimension
        self.projection = nn.Sequential(
            nn.Linear(last_hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, graph):
        """
        Forward pass

        Args:
            graph: PyTorch Geometric batch of graphs

        Returns:
            Feature tensor [batch_size, output_dim]
        """
        x = graph.x  # Node features
        edge_index = graph.edge_index  # Edge indices
        batch = graph.batch  # Batch assignment vector

        # Apply graph convolutional layers
        for i, (conv, bn) in enumerate(zip(self.conv_layers, self.batch_norms)):
            # Graph convolution
            x = conv(x, edge_index)

            # Batch normalization
            x = bn(x)

            # Activation
            x = F.relu(x)

            # Dropout
            if i < len(self.conv_layers) - 1:  # No dropout after last layer
                x = F.dropout(x, p=self.dropout_rate, training=self.training)

        # Graph-level pooling
        if self.pooling == "mean":
            x = global_mean_pool(x, batch)
        elif self.pooling == "max":
            x = global_max_pool(x, batch)
        elif self.pooling == "add":
            x = global_add_pool(x, batch)
        elif self.pooling in ["attention", "set2set"]:
            x = self.pool(x, batch)
        else:
            raise ValueError(f"Unknown pooling method: {self.pooling}")

        # Project to output dimension
        x = self.projection(x)

        return x

    def get_output_dim(self) -> int:
        """Get output feature dimension"""
        return self.output_dim

    def __repr__(self) -> str:
        return (
            f"GCNStream(\n"
            f"  node_feature_dim={self.node_feature_dim},\n"
            f"  layer_type={self.layer_type},\n"
            f"  num_layers={self.num_layers},\n"
            f"  hidden_dims={self.hidden_dims},\n"
            f"  pooling={self.pooling},\n"
            f"  output_dim={self.output_dim}\n"
            f")"
        )
