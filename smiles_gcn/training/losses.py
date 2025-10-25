"""Multi-task loss functions"""

import torch
import torch.nn as nn
from typing import Dict, Any


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss that handles different loss types per task

    Supports:
    - Regression tasks (MSE, MAE)
    - Classification tasks (CrossEntropy, BCE)
    - Automatic handling of missing labels
    """

    def __init__(
        self,
        task_configs: Dict[str, Dict[str, Any]],
        loss_weighting: str = "uniform",
    ):
        """
        Initialize multi-task loss

        Args:
            task_configs: Dictionary of task configurations
            loss_weighting: Loss weighting strategy ('uniform', 'uncertainty', 'dynamic')
        """
        super(MultiTaskLoss, self).__init__()

        self.task_configs = task_configs
        self.loss_weighting = loss_weighting

        # Create task-specific loss functions
        self.task_losses = nn.ModuleDict()

        for task_name, config in task_configs.items():
            task_type = config['type']

            if task_type == 'regression':
                # Use MSE loss for regression
                self.task_losses[task_name] = nn.MSELoss(reduction='mean')

            elif task_type == 'classification':
                # Use CrossEntropy for classification
                num_classes = config.get('num_classes', 2)

                if num_classes == 2:
                    # Binary classification: use BCEWithLogitsLoss
                    self.task_losses[task_name] = nn.BCEWithLogitsLoss(reduction='mean')
                else:
                    # Multi-class classification: use CrossEntropyLoss
                    self.task_losses[task_name] = nn.CrossEntropyLoss(reduction='mean')

        # Initialize task weights
        if loss_weighting == "uncertainty":
            # Learnable uncertainty-based weights (Kendall et al., 2018)
            self.log_vars = nn.Parameter(torch.zeros(len(task_configs)))
        else:
            self.log_vars = None

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        task_mask: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute multi-task loss

        Args:
            predictions: Dictionary mapping task names to predictions
            labels: Dictionary mapping task names to labels
            task_mask: Dictionary mapping task names to validity masks

        Returns:
            Tuple of (total_loss, task_losses_dict)
        """
        total_loss = 0.0
        task_losses = {}
        task_weights = {}

        for i, (task_name, task_loss_fn) in enumerate(self.task_losses.items()):
            # Get predictions and labels for this task
            pred = predictions[task_name]
            label = labels[task_name]
            mask = task_mask[task_name]

            # Skip if no valid labels for this task
            if not mask.any():
                task_losses[task_name] = torch.tensor(0.0, device=pred.device)
                continue

            # Filter to only valid samples
            pred_valid = pred[mask]
            label_valid = label[mask]

            # Compute task-specific loss
            task_config = self.task_configs[task_name]

            if task_config['type'] == 'classification' and task_config.get('num_classes', 2) == 2:
                # For binary classification with BCEWithLogitsLoss
                # Convert labels to float and add dimension if needed
                if label_valid.dim() == 1:
                    label_valid = label_valid.float()
                    # If pred has 2 classes, take the positive class logit
                    if pred_valid.dim() > 1 and pred_valid.size(1) == 2:
                        pred_valid = pred_valid[:, 1]
                loss = task_loss_fn(pred_valid, label_valid)
            else:
                loss = task_loss_fn(pred_valid, label_valid)

            task_losses[task_name] = loss

            # Apply task weighting
            if self.loss_weighting == "uncertainty" and self.log_vars is not None:
                # Uncertainty-based weighting
                precision = torch.exp(-self.log_vars[i])
                weighted_loss = precision * loss + self.log_vars[i]
                task_weights[task_name] = precision.item()
            elif self.loss_weighting == "uniform":
                # Uniform weighting
                weighted_loss = loss
                task_weights[task_name] = 1.0
            else:
                weighted_loss = loss
                task_weights[task_name] = 1.0

            total_loss += weighted_loss

        return total_loss, task_losses, task_weights

    def get_task_weights(self) -> Dict[str, float]:
        """Get current task weights"""
        if self.log_vars is None:
            return {name: 1.0 for name in self.task_losses.keys()}

        weights = {}
        for i, name in enumerate(self.task_losses.keys()):
            weights[name] = torch.exp(-self.log_vars[i]).item()

        return weights
