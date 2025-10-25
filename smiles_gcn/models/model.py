"""Complete dual-stream model architecture"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional

from smiles_gcn.models.cnn_stream import CNNStream
from smiles_gcn.models.gcn_stream import GCNStream
from smiles_gcn.models.fusion import FusionLayer
from smiles_gcn.models.prediction_heads import MultiTaskHead


class DualStreamModel(nn.Module):
    """
    Dual-stream neural network for molecular property prediction

    Combines:
    - CNN stream for SMILES sequence processing
    - GCN stream for molecular graph processing
    - Fusion layer for combining features
    - Multi-task prediction heads
    """

    def __init__(
        self,
        vocab_size: int,
        node_feature_dim: int,
        edge_feature_dim: int,
        task_configs: Dict[str, Dict[str, Any]],
        config: Dict[str, Any],
    ):
        """
        Initialize dual-stream model

        Args:
            vocab_size: Size of SMILES vocabulary
            node_feature_dim: Dimension of node features
            edge_feature_dim: Dimension of edge features
            task_configs: Dictionary of task configurations
            config: Model configuration dictionary
        """
        super(DualStreamModel, self).__init__()

        self.vocab_size = vocab_size
        self.node_feature_dim = node_feature_dim
        self.edge_feature_dim = edge_feature_dim
        self.task_configs = task_configs
        self.config = config

        # Extract configurations
        cnn_config = config['model']['cnn_stream']
        gcn_config = config['model']['gcn_stream']
        fusion_config = config['model']['fusion']
        head_config = config['model']['prediction_heads']

        # CNN Stream
        self.cnn_stream = CNNStream(
            vocab_size=vocab_size,
            embedding_dim=cnn_config['embedding_dim'],
            conv_layers=cnn_config['conv_layers'],
            dropout=cnn_config['dropout'],
            pooling=cnn_config.get('pooling', 'global_max'),
            output_dim=cnn_config['output_dim'],
        )

        # GCN Stream
        self.gcn_stream = GCNStream(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            hidden_dims=gcn_config['hidden_dims'],
            num_layers=gcn_config['num_layers'],
            layer_type=gcn_config.get('layer_type', 'GCN'),
            dropout=gcn_config['dropout'],
            pooling=gcn_config.get('pooling', 'mean'),
            output_dim=gcn_config['output_dim'],
            num_heads=gcn_config.get('num_heads', 4),
            concat_heads=gcn_config.get('concat_heads', True),
        )

        # Fusion Layer
        self.fusion = FusionLayer(
            cnn_dim=self.cnn_stream.get_output_dim(),
            gcn_dim=self.gcn_stream.get_output_dim(),
            method=fusion_config['method'],
            hidden_dim=fusion_config.get('hidden_dim', 1024),
            dropout=fusion_config['dropout'],
        )

        # Multi-task Prediction Heads
        self.prediction_head = MultiTaskHead(
            input_dim=self.fusion.get_output_dim(),
            task_configs=task_configs,
            shared_hidden_dim=head_config['shared_hidden_dim'],
            dropout=head_config['dropout'],
        )

    def forward(
        self,
        smiles_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        graph,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass

        Args:
            smiles_tokens: Tokenized SMILES [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            graph: Batched molecular graphs (PyG Batch)

        Returns:
            Dictionary mapping task names to predictions
        """
        # CNN stream forward
        cnn_features = self.cnn_stream(smiles_tokens, attention_mask)

        # GCN stream forward
        gcn_features = self.gcn_stream(graph)

        # Fusion
        fused_features = self.fusion(cnn_features, gcn_features)

        # Multi-task predictions
        predictions = self.prediction_head(fused_features)

        return predictions

    def get_embeddings(
        self,
        smiles_tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        graph,
    ) -> torch.Tensor:
        """
        Get fused embeddings without predictions

        Args:
            smiles_tokens: Tokenized SMILES [batch_size, seq_length]
            attention_mask: Attention mask [batch_size, seq_length]
            graph: Batched molecular graphs

        Returns:
            Fused feature embeddings [batch_size, fusion_output_dim]
        """
        # CNN stream forward
        cnn_features = self.cnn_stream(smiles_tokens, attention_mask)

        # GCN stream forward
        gcn_features = self.gcn_stream(graph)

        # Fusion
        fused_features = self.fusion(cnn_features, gcn_features)

        return fused_features

    def count_parameters(self) -> Dict[str, int]:
        """
        Count parameters in each component

        Returns:
            Dictionary with parameter counts
        """
        counts = {
            'cnn_stream': sum(p.numel() for p in self.cnn_stream.parameters()),
            'gcn_stream': sum(p.numel() for p in self.gcn_stream.parameters()),
            'fusion': sum(p.numel() for p in self.fusion.parameters()),
            'prediction_head': sum(p.numel() for p in self.prediction_head.parameters()),
        }

        counts['total'] = sum(counts.values())
        counts['trainable'] = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return counts

    def __repr__(self) -> str:
        param_counts = self.count_parameters()

        return (
            f"DualStreamModel(\n"
            f"  CNN Stream: {param_counts['cnn_stream']:,} params\n"
            f"  GCN Stream: {param_counts['gcn_stream']:,} params\n"
            f"  Fusion: {param_counts['fusion']:,} params\n"
            f"  Prediction Head: {param_counts['prediction_head']:,} params\n"
            f"  ---\n"
            f"  Total: {param_counts['total']:,} params\n"
            f"  Trainable: {param_counts['trainable']:,} params\n"
            f"  Tasks: {len(self.task_configs)}\n"
            f")"
        )


def create_model(
    vocab_size: int,
    node_feature_dim: int,
    edge_feature_dim: int,
    task_configs: Dict[str, Dict[str, Any]],
    config: Dict[str, Any],
) -> DualStreamModel:
    """
    Factory function to create dual-stream model

    Args:
        vocab_size: Size of SMILES vocabulary
        node_feature_dim: Dimension of node features
        edge_feature_dim: Dimension of edge features
        task_configs: Dictionary of task configurations
        config: Model configuration

    Returns:
        DualStreamModel instance
    """
    model = DualStreamModel(
        vocab_size=vocab_size,
        node_feature_dim=node_feature_dim,
        edge_feature_dim=edge_feature_dim,
        task_configs=task_configs,
        config=config,
    )

    return model
