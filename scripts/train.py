"""Main training script"""

import sys
from pathlib import Path
import torch
import torch.optim as optim

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from smiles_gcn.utils.config import load_config
from smiles_gcn.data import DataModule
from smiles_gcn.models import create_model
from smiles_gcn.training import MultiTaskLoss, MetricsCalculator, Trainer


def setup_device(config):
    """Setup training device"""
    device_name = config['training'].get('device', 'mps')

    if device_name == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif device_name == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple Silicon (MPS)")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    return device


def setup_optimizer(model, config):
    """Setup optimizer"""
    training_config = config['training']
    optimizer_name = training_config.get('optimizer', 'adamw')
    lr = training_config.get('learning_rate', 0.001)
    weight_decay = training_config.get('weight_decay', 1e-5)

    if optimizer_name == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    elif optimizer_name == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=training_config.get('betas', (0.9, 0.999)),
        )
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.9,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    return optimizer


def setup_scheduler(optimizer, config):
    """Setup learning rate scheduler"""
    training_config = config['training']
    scheduler_name = training_config.get('scheduler', 'reduce_on_plateau')

    if scheduler_name == 'reduce_on_plateau':
        params = training_config.get('scheduler_params', {})
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=params.get('mode', 'min'),
            factor=params.get('factor', 0.5),
            patience=params.get('patience', 5),
            min_lr=params.get('min_lr', 1e-6),
        )
    elif scheduler_name == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=training_config.get('num_epochs', 100),
        )
    elif scheduler_name == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=30,
            gamma=0.1,
        )
    else:
        scheduler = None

    return scheduler


def setup_wandb(config):
    """Setup Weights & Biases logging"""
    wandb_config = config.get('wandb', {})

    if not wandb_config.get('enabled', True):
        return None

    try:
        import wandb

        # Initialize W&B
        run = wandb.init(
            project=wandb_config.get('project', 'smiles-gcn'),
            entity=wandb_config.get('entity'),
            name=wandb_config.get('name'),
            tags=wandb_config.get('tags', []),
            notes=wandb_config.get('notes', ''),
            config=config,
        )

        print(f"Weights & Biases initialized: {run.url}")
        return run

    except ImportError:
        print("Weights & Biases not installed. Skipping W&B logging.")
        print("Install with: pip install wandb")
        return None


def main():
    """Main training function"""
    print("=" * 80)
    print("SMILES-GCN Multi-Task Molecular Property Prediction")
    print("=" * 80)

    # Load configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    config = load_config(str(config_path))
    print(f"\nLoaded configuration from {config_path}")

    # Setup device
    device = setup_device(config)

    # Setup data
    print("\n" + "=" * 80)
    print("Loading and preprocessing data...")
    print("=" * 80)

    data_module = DataModule(config)
    train_loader, val_loader, test_loader = data_module.setup()

    # Get task configurations and feature dimensions
    task_configs = data_module.get_task_configs()
    vocab_size, node_dim, edge_dim = data_module.get_feature_dims()

    print(f"\nDataset summary:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Node feature dim: {node_dim}")
    print(f"  Edge feature dim: {edge_dim}")
    print(f"  Number of tasks: {len(task_configs)}")

    # Create model
    print("\n" + "=" * 80)
    print("Creating model...")
    print("=" * 80)

    model = create_model(
        vocab_size=vocab_size,
        node_feature_dim=node_dim,
        edge_feature_dim=edge_dim,
        task_configs=task_configs,
        config=config,
    )

    print(f"\n{model}")

    # Setup training components
    optimizer = setup_optimizer(model, config)
    scheduler = setup_scheduler(optimizer, config)

    loss_fn = MultiTaskLoss(
        task_configs=task_configs,
        loss_weighting=config['training'].get('loss_weighting', 'uniform'),
    )

    metrics_calculator = MetricsCalculator(task_configs)

    # Setup W&B logging
    wandb_run = setup_wandb(config)

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        metrics_calculator=metrics_calculator,
        config=config,
        device=device,
        wandb_run=wandb_run,
    )

    # Train model
    print("\n" + "=" * 80)
    print("Training...")
    print("=" * 80)

    trained_model = trainer.fit()

    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)

    # Save final results
    results_path = Path(config['paths']['checkpoint_dir']) / 'training_results.json'
    import json

    results = {
        'best_val_loss': trainer.best_val_loss,
        'best_val_metrics': trainer.best_val_metrics,
        'train_loss_history': trainer.train_loss_history,
        'val_loss_history': trainer.val_loss_history,
    }

    # Convert numpy values to float for JSON serialization
    def convert_to_serializable(obj):
        import numpy as np
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results = convert_to_serializable(results)

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved training results to {results_path}")

    # Close W&B run
    if wandb_run is not None:
        wandb_run.finish()

    print("\nDone!")


if __name__ == '__main__':
    main()
