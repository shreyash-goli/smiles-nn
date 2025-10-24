"""Fusion layer for combining CNN and GCN features"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionLayer(nn.Module):
    """
    Fusion layer for combining features from CNN and GCN streams

    Supports multiple fusion strategies:
    - Concatenation: Simple concatenation of features
    - Gated: Learnable gating mechanism
    - Attention: Cross-attention between streams
    """

    def __init__(
        self,
        cnn_dim: int,
        gcn_dim: int,
        method: str = "concatenation",
        hidden_dim: int = 1024,
        dropout: float = 0.3,
    ):
        """
        Initialize fusion layer

        Args:
            cnn_dim: Dimension of CNN features
            gcn_dim: Dimension of GCN features
            method: Fusion method ('concatenation', 'gated', 'attention')
            hidden_dim: Hidden dimension for intermediate layers
            dropout: Dropout rate
        """
        super(FusionLayer, self).__init__()

        self.cnn_dim = cnn_dim
        self.gcn_dim = gcn_dim
        self.method = method
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        if method == "concatenation":
            # Simple concatenation
            self.output_dim = cnn_dim + gcn_dim

            # Optional: Add a projection layer
            self.projection = nn.Sequential(
                nn.Linear(self.output_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.output_dim = hidden_dim

        elif method == "gated":
            # Gated fusion with learnable weights
            self.output_dim = max(cnn_dim, gcn_dim)

            # Project features to same dimension
            self.cnn_projection = nn.Linear(cnn_dim, self.output_dim)
            self.gcn_projection = nn.Linear(gcn_dim, self.output_dim)

            # Gate network
            self.gate_network = nn.Sequential(
                nn.Linear(cnn_dim + gcn_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid(),
            )

        elif method == "attention":
            # Cross-attention fusion
            self.output_dim = hidden_dim

            # Attention mechanism
            self.cnn_query = nn.Linear(cnn_dim, hidden_dim)
            self.gcn_key = nn.Linear(gcn_dim, hidden_dim)
            self.gcn_value = nn.Linear(gcn_dim, hidden_dim)

            self.cnn_value = nn.Linear(cnn_dim, hidden_dim)
            self.gcn_query = nn.Linear(gcn_dim, hidden_dim)
            self.cnn_key = nn.Linear(cnn_dim, hidden_dim)

            # Combination layer
            self.combine = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        else:
            raise ValueError(f"Unknown fusion method: {method}")

    def forward(self, cnn_features: torch.Tensor, gcn_features: torch.Tensor):
        """
        Forward pass

        Args:
            cnn_features: Features from CNN stream [batch_size, cnn_dim]
            gcn_features: Features from GCN stream [batch_size, gcn_dim]

        Returns:
            Fused features [batch_size, output_dim]
        """
        if self.method == "concatenation":
            # Concatenate features
            fused = torch.cat([cnn_features, gcn_features], dim=1)

            # Project to hidden dimension
            fused = self.projection(fused)

        elif self.method == "gated":
            # Project to same dimension
            cnn_proj = self.cnn_projection(cnn_features)
            gcn_proj = self.gcn_projection(gcn_features)

            # Compute gate
            gate_input = torch.cat([cnn_features, gcn_features], dim=1)
            gate = self.gate_network(gate_input)

            # Weighted combination
            fused = gate * cnn_proj + (1 - gate) * gcn_proj

        elif self.method == "attention":
            # CNN attends to GCN
            cnn_q = self.cnn_query(cnn_features)  # [batch, hidden]
            gcn_k = self.gcn_key(gcn_features)    # [batch, hidden]
            gcn_v = self.gcn_value(gcn_features)  # [batch, hidden]

            # Compute attention scores
            attn_cnn = torch.sum(cnn_q * gcn_k, dim=1, keepdim=True)  # [batch, 1]
            attn_cnn = F.softmax(attn_cnn / (self.output_dim ** 0.5), dim=1)

            # Apply attention
            cnn_attended = attn_cnn * gcn_v  # [batch, hidden]

            # GCN attends to CNN
            gcn_q = self.gcn_query(gcn_features)  # [batch, hidden]
            cnn_k = self.cnn_key(cnn_features)    # [batch, hidden]
            cnn_v = self.cnn_value(cnn_features)  # [batch, hidden]

            # Compute attention scores
            attn_gcn = torch.sum(gcn_q * cnn_k, dim=1, keepdim=True)  # [batch, 1]
            attn_gcn = F.softmax(attn_gcn / (self.output_dim ** 0.5), dim=1)

            # Apply attention
            gcn_attended = attn_gcn * cnn_v  # [batch, hidden]

            # Combine attended features
            fused = self.combine(torch.cat([cnn_attended, gcn_attended], dim=1))

        return fused

    def get_output_dim(self) -> int:
        """Get output feature dimension"""
        return self.output_dim

    def __repr__(self) -> str:
        return (
            f"FusionLayer(\n"
            f"  method={self.method},\n"
            f"  cnn_dim={self.cnn_dim},\n"
            f"  gcn_dim={self.gcn_dim},\n"
            f"  output_dim={self.output_dim}\n"
            f")"
        )
