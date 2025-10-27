"""Script to test data loading and preprocessing"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from smiles_gcn.utils.config import load_config
from smiles_gcn.data import DataModule


def main():
    # Load configuration
    config_path = Path(__file__).parent.parent / 'configs' / 'default_config.yaml'
    config = load_config(str(config_path))

    # Create data module
    print("="*80)
    print("Testing Data Loading Pipeline")
    print("="*80)

    data_module = DataModule(config)

    # Setup data (load, preprocess, create splits)
    train_loader, val_loader, test_loader = data_module.setup()

    # Print summary
    print("\n" + "="*80)
    print("Data Loading Summary")
    print("="*80)

    print(f"\nDataLoader sizes:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # Get feature dimensions
    vocab_size, node_dim, edge_dim = data_module.get_feature_dims()
    print(f"\nFeature dimensions:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Node feature dim: {node_dim}")
    print(f"  Edge feature dim: {edge_dim}")

    # Get task configs
    task_configs = data_module.get_task_configs()
    print(f"\nTask configurations:")
    for task_name, task_config in task_configs.items():
        print(f"  {task_name}: {task_config['type']}")

    # Test one batch
    print("\n" + "="*80)
    print("Testing Batch Processing")
    print("="*80)

    batch = next(iter(train_loader))

    print(f"\nBatch contents:")
    print(f"  SMILES tokens shape: {batch['smiles_tokens'].shape}")
    print(f"  Attention mask shape: {batch['attention_mask'].shape}")
    print(f"  Graph num nodes: {batch['graph'].num_nodes}")
    print(f"  Graph num edges: {batch['graph'].num_edges}")
    print(f"  Graph node features shape: {batch['graph'].x.shape}")
    if batch['graph'].edge_attr is not None:
        print(f"  Graph edge features shape: {batch['graph'].edge_attr.shape}")

    print(f"\nLabels:")
    for task_name, labels in batch['labels'].items():
        n_valid = batch['task_mask'][task_name].sum().item()
        print(f"  {task_name}: shape={labels.shape}, valid={n_valid}/{len(labels)}")

    print("\n" + "="*80)
    print("Data loading test completed successfully!")
    print("="*80)


if __name__ == '__main__':
    main()
