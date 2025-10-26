"""Training pipeline for dual-stream model"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm
import numpy as np
from collections import defaultdict
import json

from smiles_gcn.training.losses import MultiTaskLoss
from smiles_gcn.training.metrics import MetricsCalculator


class Trainer:
    """
    Handles model training, validation, and checkpointing
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optimizer,
        scheduler: Optional[_LRScheduler],
        loss_fn: MultiTaskLoss,
        metrics_calculator: MetricsCalculator,
        config: Dict[str, Any],
        device: torch.device,
        wandb_run=None,
    ):
        """
        Initialize trainer

        Args:
            model: Neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            loss_fn: Multi-task loss function
            metrics_calculator: Metrics calculator
            config: Training configuration
            device: Device to train on
            wandb_run: Weights & Biases run object (optional)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.metrics = metrics_calculator
        self.config = config['training']
        self.device = device
        self.wandb_run = wandb_run

        # Move model to device
        self.model.to(self.device)

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_metrics = {}
        self.patience_counter = 0

        # History
        self.train_loss_history = []
        self.val_loss_history = []
        self.val_metrics_history = []

        # Paths
        self.checkpoint_dir = Path(config['paths']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self) -> float:
        """
        Train for one epoch

        Returns:
            Average training loss
        """
        self.model.train()
        epoch_loss = 0.0
        task_losses_sum = defaultdict(float)
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1} [Train]")

        for batch in pbar:
            # Move batch to device
            batch = self._to_device(batch)

            # Forward pass
            predictions = self.model(
                batch['smiles_tokens'],
                batch['attention_mask'],
                batch['graph'],
            )

            # Compute loss
            loss, task_losses, task_weights = self.loss_fn(
                predictions,
                batch['labels'],
                batch['task_mask'],
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            max_grad_norm = self.config.get('gradient_clip_max_norm', 1.0)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=max_grad_norm,
                )

            self.optimizer.step()

            # Accumulate losses
            epoch_loss += loss.item()
            for task_name, task_loss in task_losses.items():
                task_losses_sum[task_name] += task_loss.item()

            num_batches += 1

            # Update progress bar
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # Average losses
        avg_loss = epoch_loss / num_batches
        avg_task_losses = {
            task: total / num_batches
            for task, total in task_losses_sum.items()
        }

        return avg_loss, avg_task_losses

    def validate(self) -> tuple[float, Dict[str, Dict[str, float]]]:
        """
        Validate the model

        Returns:
            Tuple of (average_val_loss, metrics_dict)
        """
        self.model.eval()
        val_loss = 0.0
        num_batches = 0

        # Collect all predictions and labels
        all_predictions = defaultdict(list)
        all_labels = defaultdict(list)

        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch + 1} [Val]")

        with torch.no_grad():
            for batch in pbar:
                # Move batch to device
                batch = self._to_device(batch)

                # Forward pass
                predictions = self.model(
                    batch['smiles_tokens'],
                    batch['attention_mask'],
                    batch['graph'],
                )

                # Compute loss
                loss, _, _ = self.loss_fn(
                    predictions,
                    batch['labels'],
                    batch['task_mask'],
                )

                val_loss += loss.item()
                num_batches += 1

                # Collect predictions and labels for metrics
                for task_name in predictions.keys():
                    mask = batch['task_mask'][task_name]
                    if mask.any():
                        pred = predictions[task_name][mask].cpu().numpy()
                        label = batch['labels'][task_name][mask].cpu().numpy()

                        all_predictions[task_name].append(pred)
                        all_labels[task_name].append(label)

                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # Average loss
        avg_loss = val_loss / num_batches

        # Concatenate predictions and labels
        for task_name in all_predictions.keys():
            all_predictions[task_name] = np.concatenate(all_predictions[task_name])
            all_labels[task_name] = np.concatenate(all_labels[task_name])

        # Compute metrics
        metrics = self.metrics.compute_all_metrics(all_predictions, all_labels)

        return avg_loss, metrics

    def fit(self):
        """
        Complete training loop
        """
        print(f"\nStarting training for {self.config['num_epochs']} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.count_parameters()['total']:,}")
        print("=" * 80)

        for epoch in range(self.config['num_epochs']):
            self.current_epoch = epoch

            # Train
            train_loss, train_task_losses = self.train_epoch()
            self.train_loss_history.append(train_loss)

            # Validate
            val_loss, val_metrics = self.validate()
            self.val_loss_history.append(val_loss)
            self.val_metrics_history.append(val_metrics)

            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # Log metrics
            self._log_epoch(epoch, train_loss, train_task_losses, val_loss, val_metrics)

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_metrics = val_metrics
                self.save_checkpoint('best_model.pt')
                self.patience_counter = 0
                print(f"  ✓ New best model saved (val_loss: {val_loss:.4f})")
            else:
                self.patience_counter += 1

            # Early stopping
            early_stopping_patience = self.config.get('early_stopping_patience', 15)
            if self.patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

            # Periodic checkpointing
            save_every = self.config.get('save_every_n_epochs', 5)
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pt')

            print()

        # Load best model
        print(f"\nTraining completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Loading best model...")
        self.load_checkpoint('best_model.pt')

        return self.model

    def _log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_task_losses: Dict[str, float],
        val_loss: float,
        val_metrics: Dict[str, Dict[str, float]],
    ):
        """Log epoch metrics"""
        print(f"\nEpoch {epoch + 1}/{self.config['num_epochs']}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")

        # Log to W&B if available
        if self.wandb_run is not None:
            log_dict = {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
            }

            # Add task losses
            for task_name, task_loss in train_task_losses.items():
                log_dict[f'train_{task_name}_loss'] = task_loss

            # Add validation metrics
            for task_name, metrics in val_metrics.items():
                for metric_name, metric_value in metrics.items():
                    if not np.isnan(metric_value):
                        log_dict[f'val_{task_name}_{metric_name}'] = metric_value

            self.wandb_run.log(log_dict)

        # Print sample metrics
        print(f"  Sample metrics:")
        for i, (task_name, metrics) in enumerate(val_metrics.items()):
            if i >= 3:  # Show first 3 tasks
                print(f"    ... ({len(val_metrics)} tasks total)")
                break

            metric_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items() if not np.isnan(v)])
            print(f"    {task_name}: {metric_str}")

    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'train_loss_history': self.train_loss_history,
            'val_loss_history': self.val_loss_history,
        }

        torch.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        checkpoint_path = self.checkpoint_dir / filename

        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            return

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_loss_history = checkpoint.get('train_loss_history', [])
        self.val_loss_history = checkpoint.get('val_loss_history', [])

        print(f"Loaded checkpoint from epoch {self.current_epoch}")

    def _to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move batch to device"""
        batch['smiles_tokens'] = batch['smiles_tokens'].to(self.device)
        batch['attention_mask'] = batch['attention_mask'].to(self.device)
        batch['graph'] = batch['graph'].to(self.device)

        for task_name in batch['labels'].keys():
            batch['labels'][task_name] = batch['labels'][task_name].to(self.device)
            batch['task_mask'][task_name] = batch['task_mask'][task_name].to(self.device)

        return batch
