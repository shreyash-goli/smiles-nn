"""Metrics calculation for molecular property prediction"""

import numpy as np
import torch
from typing import Dict, Any, List
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    f1_score,
)
from scipy.stats import pearsonr


class MetricsCalculator:
    """
    Calculates evaluation metrics for different task types
    """

    def __init__(self, task_configs: Dict[str, Dict[str, Any]]):
        """
        Initialize metrics calculator

        Args:
            task_configs: Dictionary of task configurations
        """
        self.task_configs = task_configs

    def compute_regression_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute metrics for regression tasks

        Args:
            predictions: Predicted values
            labels: True labels

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Remove NaN values
        mask = ~(np.isnan(predictions) | np.isnan(labels))
        if not mask.any():
            return {
                'rmse': float('nan'),
                'mae': float('nan'),
                'r2': float('nan'),
                'pearson': float('nan'),
            }

        predictions = predictions[mask]
        labels = labels[mask]

        # RMSE (Root Mean Squared Error)
        mse = mean_squared_error(labels, predictions)
        metrics['rmse'] = np.sqrt(mse)

        # MAE (Mean Absolute Error)
        metrics['mae'] = mean_absolute_error(labels, predictions)

        # R² Score
        metrics['r2'] = r2_score(labels, predictions)

        # Pearson Correlation
        if len(predictions) > 1:
            corr, _ = pearsonr(predictions, labels)
            metrics['pearson'] = corr
        else:
            metrics['pearson'] = float('nan')

        return metrics

    def compute_classification_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        num_classes: int = 2,
    ) -> Dict[str, float]:
        """
        Compute metrics for classification tasks

        Args:
            predictions: Predicted logits or probabilities
            labels: True labels
            num_classes: Number of classes

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Remove NaN values
        mask = ~np.isnan(labels)
        if not mask.any():
            return {
                'accuracy': float('nan'),
                'roc_auc': float('nan'),
                'prc_auc': float('nan'),
                'f1': float('nan'),
            }

        predictions = predictions[mask]
        labels = labels[mask].astype(int)

        if num_classes == 2:
            # Binary classification

            # Convert logits to probabilities if needed
            if predictions.ndim > 1 and predictions.shape[1] == 2:
                # Softmax for 2-class logits
                probs = torch.softmax(torch.tensor(predictions), dim=1).numpy()[:, 1]
            elif predictions.ndim > 1 and predictions.shape[1] == 1:
                # Sigmoid for single logit
                probs = torch.sigmoid(torch.tensor(predictions)).numpy().squeeze()
            else:
                # Already probabilities or single logit
                probs = torch.sigmoid(torch.tensor(predictions)).numpy()

            # Predicted classes
            pred_classes = (probs > 0.5).astype(int)

            # Accuracy
            metrics['accuracy'] = accuracy_score(labels, pred_classes)

            # ROC-AUC
            try:
                metrics['roc_auc'] = roc_auc_score(labels, probs)
            except:
                metrics['roc_auc'] = float('nan')

            # PR-AUC (Average Precision)
            try:
                metrics['prc_auc'] = average_precision_score(labels, probs)
            except:
                metrics['prc_auc'] = float('nan')

            # F1 Score
            metrics['f1'] = f1_score(labels, pred_classes, average='binary', zero_division=0)

        else:
            # Multi-class classification

            # Convert to class predictions
            if predictions.ndim > 1:
                pred_classes = np.argmax(predictions, axis=1)
            else:
                pred_classes = predictions.astype(int)

            # Accuracy
            metrics['accuracy'] = accuracy_score(labels, pred_classes)

            # Multi-class ROC-AUC (macro average)
            try:
                if predictions.ndim > 1:
                    probs = torch.softmax(torch.tensor(predictions), dim=1).numpy()
                    metrics['roc_auc'] = roc_auc_score(
                        labels, probs, multi_class='ovr', average='macro'
                    )
                else:
                    metrics['roc_auc'] = float('nan')
            except:
                metrics['roc_auc'] = float('nan')

            # F1 Score (macro average)
            metrics['f1'] = f1_score(labels, pred_classes, average='macro', zero_division=0)

            metrics['prc_auc'] = float('nan')  # Not applicable for multi-class

        return metrics

    def compute_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        task_name: str,
    ) -> Dict[str, float]:
        """
        Compute metrics for a specific task

        Args:
            predictions: Predicted values
            labels: True labels
            task_name: Task name

        Returns:
            Dictionary of metrics
        """
        task_config = self.task_configs[task_name]
        task_type = task_config['type']

        if task_type == 'regression':
            return self.compute_regression_metrics(predictions, labels)
        elif task_type == 'classification':
            num_classes = task_config.get('num_classes', 2)
            return self.compute_classification_metrics(predictions, labels, num_classes)
        else:
            raise ValueError(f"Unknown task type: {task_type}")

    def compute_all_metrics(
        self,
        all_predictions: Dict[str, np.ndarray],
        all_labels: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute metrics for all tasks

        Args:
            all_predictions: Dictionary mapping task names to predictions
            all_labels: Dictionary mapping task names to labels

        Returns:
            Dictionary mapping task names to their metrics
        """
        results = {}

        for task_name in all_predictions.keys():
            predictions = all_predictions[task_name]
            labels = all_labels[task_name]

            metrics = self.compute_metrics(predictions, labels, task_name)
            results[task_name] = metrics

        return results

    def get_primary_metric(self, task_name: str) -> str:
        """
        Get the primary metric for a task

        Args:
            task_name: Task name

        Returns:
            Primary metric name
        """
        task_config = self.task_configs[task_name]
        task_type = task_config['type']

        if task_type == 'regression':
            return 'rmse'  # Lower is better
        elif task_type == 'classification':
            return 'roc_auc'  # Higher is better
        else:
            return 'loss'
