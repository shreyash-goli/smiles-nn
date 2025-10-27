"""Visualization utilities"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    save_path: Optional[str] = None,
):
    """
    Plot training and validation loss curves

    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")

    plt.show()


def plot_predictions(
    predictions: np.ndarray,
    labels: np.ndarray,
    task_name: str,
    task_type: str = 'regression',
    save_path: Optional[str] = None,
):
    """
    Plot predictions vs actual values

    Args:
        predictions: Predicted values
        labels: True labels
        task_name: Name of the task
        task_type: 'regression' or 'classification'
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(8, 8))

    if task_type == 'regression':
        # Scatter plot for regression
        plt.scatter(labels, predictions, alpha=0.5, s=20)

        # Perfect prediction line
        min_val = min(labels.min(), predictions.min())
        max_val = max(labels.max(), predictions.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')

        plt.xlabel('Actual Values', fontsize=12)
        plt.ylabel('Predicted Values', fontsize=12)
        plt.title(f'{task_name} - Predictions vs Actual', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)

    else:
        # Confusion matrix for classification
        from sklearn.metrics import confusion_matrix

        # Get predicted classes
        if predictions.ndim > 1:
            pred_classes = np.argmax(predictions, axis=1)
        else:
            pred_classes = (predictions > 0.5).astype(int)

        cm = confusion_matrix(labels.astype(int), pred_classes)

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        plt.title(f'{task_name} - Confusion Matrix', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved prediction plot to {save_path}")

    plt.show()


def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
):
    """
    Plot comparison of metrics across tasks

    Args:
        metrics_dict: Dictionary mapping task names to their metrics
        save_path: Path to save figure (optional)
    """
    # Extract metric names and values
    tasks = list(metrics_dict.keys())
    metric_names = set()
    for metrics in metrics_dict.values():
        metric_names.update(metrics.keys())

    metric_names = sorted(list(metric_names))

    # Create subplots
    n_metrics = len(metric_names)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))

    if n_metrics == 1:
        axes = [axes]

    for i, metric_name in enumerate(metric_names):
        values = []
        task_labels = []

        for task in tasks:
            if metric_name in metrics_dict[task]:
                value = metrics_dict[task][metric_name]
                if not np.isnan(value):
                    values.append(value)
                    task_labels.append(task)

        if len(values) > 0:
            axes[i].barh(task_labels, values)
            axes[i].set_xlabel(metric_name.upper(), fontsize=10)
            axes[i].set_title(f'{metric_name.upper()} by Task', fontsize=12)
            axes[i].grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved metrics comparison to {save_path}")

    plt.show()
