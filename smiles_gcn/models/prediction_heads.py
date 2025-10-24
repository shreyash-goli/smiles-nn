"""Multi-task prediction heads"""

import torch
import torch.nn as nn
from typing import Dict, Any


class MultiTaskHead(nn.Module):
    """
    Multi-task prediction heads

    Creates task-specific prediction layers with a shared trunk
    """

    def __init__(
        self,
        input_dim: int,
        task_configs: Dict[str, Dict[str, Any]],
        shared_hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        """
        Initialize multi-task prediction heads

        Args:
            input_dim: Input feature dimension
            task_configs: Dictionary of task configurations
            shared_hidden_dim: Hidden dimension for shared layers
            dropout: Dropout rate
        """
        super(MultiTaskHead, self).__init__()

        self.input_dim = input_dim
        self.task_configs = task_configs
        self.shared_hidden_dim = shared_hidden_dim
        self.dropout = dropout

        # Shared trunk
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, shared_hidden_dim * 2),
            nn.BatchNorm1d(shared_hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(shared_hidden_dim * 2, shared_hidden_dim),
            nn.BatchNorm1d(shared_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Task-specific heads
        self.task_heads = nn.ModuleDict()

        for task_name, task_config in task_configs.items():
            self.task_heads[task_name] = self._build_task_head(task_config)

    def _build_task_head(self, task_config: Dict[str, Any]) -> nn.Module:
        """
        Build a task-specific prediction head

        Args:
            task_config: Task configuration

        Returns:
            Task-specific head module
        """
        task_type = task_config['type']

        if task_type == 'regression':
            # Regression head: output single value
            head = nn.Linear(self.shared_hidden_dim, 1)

        elif task_type == 'classification':
            # Classification head: output logits for each class
            num_classes = task_config.get('num_classes', 2)
            head = nn.Linear(self.shared_hidden_dim, num_classes)

        else:
            raise ValueError(f"Unknown task type: {task_type}")

        return head

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass

        Args:
            x: Input features [batch_size, input_dim]

        Returns:
            Dictionary mapping task names to predictions
        """
        # Shared feature extraction
        shared_features = self.shared_layers(x)

        # Task-specific predictions
        predictions = {}

        for task_name, task_head in self.task_heads.items():
            pred = task_head(shared_features)

            # For regression, squeeze last dimension
            if self.task_configs[task_name]['type'] == 'regression':
                pred = pred.squeeze(-1)

            predictions[task_name] = pred

        return predictions

    def __repr__(self) -> str:
        task_names = list(self.task_heads.keys())
        return (
            f"MultiTaskHead(\n"
            f"  input_dim={self.input_dim},\n"
            f"  shared_hidden_dim={self.shared_hidden_dim},\n"
            f"  num_tasks={len(task_names)},\n"
            f"  tasks={task_names[:5]}{'...' if len(task_names) > 5 else ''}\n"
            f")"
        )
