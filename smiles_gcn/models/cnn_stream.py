"""1D-CNN Stream for SMILES sequence processing"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any


class CNNStream(nn.Module):
    """
    1D-CNN stream for processing SMILES sequences

    Architecture:
        Embedding → Conv1D blocks → Pooling → Output
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        conv_layers: List[Dict[str, int]] = None,
        dropout: float = 0.2,
        pooling: str = "global_max",
        output_dim: int = 512,
    ):
        """
        Initialize CNN stream

        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Embedding dimension
            conv_layers: List of conv layer configurations
            dropout: Dropout rate
            pooling: Pooling method ('global_max', 'global_avg', 'both')
            output_dim: Output feature dimension
        """
        super(CNNStream, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.dropout_rate = dropout
        self.pooling = pooling
        self.output_dim = output_dim

        # Default conv layer configuration
        if conv_layers is None:
            conv_layers = [
                {'filters': 128, 'kernel_size': 3, 'padding': 1},
                {'filters': 256, 'kernel_size': 5, 'padding': 2},
                {'filters': 512, 'kernel_size': 7, 'padding': 3},
            ]

        self.conv_layers_config = conv_layers

        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,  # Assuming <PAD> token has index 0
        )

        # Build convolutional layers
        self.conv_blocks = nn.ModuleList()
        in_channels = embedding_dim

        for layer_config in conv_layers:
            conv_block = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=layer_config['filters'],
                    kernel_size=layer_config['kernel_size'],
                    padding=layer_config.get('padding', 0),
                ),
                nn.BatchNorm1d(layer_config['filters']),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.conv_blocks.append(conv_block)
            in_channels = layer_config['filters']

        # Calculate pooled feature dimension
        last_conv_filters = conv_layers[-1]['filters']
        if pooling == "both":
            pooled_dim = last_conv_filters * 2  # Concat max and avg
        else:
            pooled_dim = last_conv_filters

        # Projection layer to output_dim
        self.projection = nn.Sequential(
            nn.Linear(pooled_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, smiles_tokens: torch.Tensor, attention_mask: torch.Tensor = None):
        """
        Forward pass

        Args:
            smiles_tokens: Token indices [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length] (optional)

        Returns:
            Feature tensor [batch_size, output_dim]
        """
        # Embed tokens: [batch_size, seq_length] → [batch_size, seq_length, embedding_dim]
        x = self.embedding(smiles_tokens)

        # Transpose for Conv1d: [batch_size, embedding_dim, seq_length]
        x = x.transpose(1, 2)

        # Apply attention mask if provided
        if attention_mask is not None:
            # Expand mask: [batch_size, 1, seq_length]
            mask = attention_mask.unsqueeze(1).float()
            x = x * mask

        # Apply convolutional blocks
        for conv_block in self.conv_blocks:
            x = conv_block(x)

        # Global pooling
        if self.pooling == "global_max":
            # Max pooling: [batch_size, filters, seq_length] → [batch_size, filters]
            x = F.adaptive_max_pool1d(x, 1).squeeze(-1)

        elif self.pooling == "global_avg":
            # Average pooling
            x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)

        elif self.pooling == "both":
            # Concatenate both max and average pooling
            x_max = F.adaptive_max_pool1d(x, 1).squeeze(-1)
            x_avg = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
            x = torch.cat([x_max, x_avg], dim=1)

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
            f"CNNStream(\n"
            f"  vocab_size={self.vocab_size},\n"
            f"  embedding_dim={self.embedding_dim},\n"
            f"  conv_layers={len(self.conv_blocks)},\n"
            f"  pooling={self.pooling},\n"
            f"  output_dim={self.output_dim}\n"
            f")"
        )
