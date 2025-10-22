"""Data module for loading and managing all datasets"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader

from smiles_gcn.data.tokenizer import SMILESTokenizer
from smiles_gcn.data.graph_builder import MoleculeGraphBuilder
from smiles_gcn.data.dataset import MolecularDataset, collate_molecular_batch
from smiles_gcn.utils.chemistry import validate_smiles, canonicalize_smiles


class DataModule:
    """
    Handles loading, preprocessing, and batching of all molecular datasets
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize data module

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.data_config = config['data']
        self.training_config = config['training']

        # Initialize tokenizer and graph builder
        self.tokenizer = SMILESTokenizer(
            max_length=self.data_config.get('max_smiles_length', 200),
            padding=self.data_config.get('padding', 'max_length'),
        )

        self.graph_builder = MoleculeGraphBuilder(
            node_feature_types=self.data_config.get('node_features'),
            edge_feature_types=self.data_config.get('edge_features'),
        )

        # Storage for datasets
        self.train_dataset: Optional[MolecularDataset] = None
        self.val_dataset: Optional[MolecularDataset] = None
        self.test_dataset: Optional[MolecularDataset] = None

        # Task configurations
        self.task_configs: Dict[str, Dict[str, Any]] = {}

    def load_dataset(
        self,
        dataset_config: Dict[str, Any],
        data_dir: Path
    ) -> Tuple[List[str], Dict[str, np.ndarray], List[str]]:
        """
        Load a single dataset

        Args:
            dataset_config: Dataset configuration
            data_dir: Data directory path

        Returns:
            Tuple of (smiles_list, labels_dict, molecule_ids)
        """
        dataset_path = data_dir / dataset_config['path']
        dataset_name = dataset_config['name']

        print(f"Loading {dataset_name} from {dataset_path}")

        # Load CSV
        if dataset_path.suffix == '.gz':
            df = pd.read_csv(dataset_path, compression='gzip')
        else:
            df = pd.read_csv(dataset_path)

        print(f"  Original size: {len(df)} molecules")

        # Extract SMILES column
        smiles_column = dataset_config['smiles_column']
        smiles_list = df[smiles_column].tolist()

        # Canonicalize and validate SMILES
        valid_indices = []
        canonical_smiles = []

        for idx, smiles in enumerate(smiles_list):
            if pd.isna(smiles):
                continue

            # Canonicalize
            canon_smiles = canonicalize_smiles(str(smiles))
            if canon_smiles is not None and validate_smiles(canon_smiles):
                valid_indices.append(idx)
                canonical_smiles.append(canon_smiles)

        print(f"  Valid SMILES: {len(valid_indices)} ({len(valid_indices)/len(df)*100:.1f}%)")

        # Filter dataframe
        df = df.iloc[valid_indices].reset_index(drop=True)
        smiles_list = canonical_smiles

        # Extract labels
        labels_dict = {}
        dataset_type = dataset_config['type']

        if dataset_type == 'multi_classification':
            # Multiple classification tasks (e.g., Tox21)
            target_columns = dataset_config['target_columns']

            for col in target_columns:
                if col in df.columns:
                    # Convert to float, keeping NaN for missing values
                    task_labels = pd.to_numeric(df[col], errors='coerce').values

                    # Create task config
                    task_name = f"{dataset_name}_{col}"
                    self.task_configs[task_name] = {
                        'type': 'classification',
                        'num_classes': dataset_config.get('num_classes', 2),
                        'dataset': dataset_name,
                        'column': col,
                    }

                    labels_dict[task_name] = task_labels

        else:
            # Single task
            target_column = dataset_config['target_column']
            task_labels = pd.to_numeric(df[target_column], errors='coerce').values

            # Create task config
            self.task_configs[dataset_name] = {
                'type': dataset_type,
                'dataset': dataset_name,
                'column': target_column,
            }

            if dataset_type == 'classification':
                self.task_configs[dataset_name]['num_classes'] = dataset_config.get('num_classes', 2)

            labels_dict[dataset_name] = task_labels

        # Generate molecule IDs
        if 'mol_id' in df.columns:
            molecule_ids = df['mol_id'].tolist()
        elif 'Compound ID' in df.columns:
            molecule_ids = df['Compound ID'].tolist()
        elif 'CMPD_CHEMBLID' in df.columns:
            molecule_ids = df['CMPD_CHEMBLID'].tolist()
        else:
            molecule_ids = [f"{dataset_name}_{i}" for i in range(len(df))]

        print(f"  Tasks: {list(labels_dict.keys())}")
        print(f"  Labels shape: {[(k, v.shape) for k, v in labels_dict.items()]}")

        return smiles_list, labels_dict, molecule_ids

    def load_all_datasets(self):
        """Load all datasets and combine them"""
        data_dir = Path(self.config['paths']['data_dir'])
        datasets_config = self.data_config['datasets']

        all_smiles = []
        all_labels = {}
        all_molecule_ids = []

        # Load each dataset
        for dataset_config in datasets_config:
            smiles_list, labels_dict, molecule_ids = self.load_dataset(
                dataset_config, data_dir
            )

            all_smiles.extend(smiles_list)
            all_molecule_ids.extend(molecule_ids)

            # Add labels (with NaN for molecules not in this dataset)
            for task_name, task_labels in labels_dict.items():
                if task_name not in all_labels:
                    # Initialize with NaN for all previous molecules
                    all_labels[task_name] = np.full(len(all_smiles) - len(task_labels), np.nan)

                all_labels[task_name] = np.concatenate([
                    all_labels[task_name],
                    task_labels
                ])

            # Fill NaN for tasks not in current dataset
            for task_name in all_labels:
                if task_name not in labels_dict:
                    # Add NaN for new molecules
                    n_new = len(smiles_list)
                    all_labels[task_name] = np.concatenate([
                        all_labels[task_name],
                        np.full(n_new, np.nan)
                    ])

        print(f"\nCombined dataset:")
        print(f"  Total molecules: {len(all_smiles)}")
        print(f"  Total tasks: {len(all_labels)}")
        print(f"  Task names: {list(all_labels.keys())}")

        # Build vocabulary from all SMILES
        print("\nBuilding vocabulary...")
        self.tokenizer.build_vocab(all_smiles)
        print(f"  Vocabulary size: {len(self.tokenizer)}")

        # Save vocabulary
        vocab_path = Path(self.config['paths']['data_dir']) / 'vocabulary.json'
        self.tokenizer.save_vocabulary(str(vocab_path))
        print(f"  Saved vocabulary to {vocab_path}")

        return all_smiles, all_labels, all_molecule_ids

    def create_splits(
        self,
        smiles_list: List[str],
        labels: Dict[str, np.ndarray],
        molecule_ids: List[str]
    ) -> Tuple[MolecularDataset, MolecularDataset, MolecularDataset]:
        """
        Create train/val/test splits

        Args:
            smiles_list: List of SMILES strings
            labels: Dictionary of labels
            molecule_ids: List of molecule IDs

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        n_total = len(smiles_list)
        train_ratio = self.data_config.get('train_ratio', 0.8)
        val_ratio = self.data_config.get('val_ratio', 0.1)
        test_ratio = self.data_config.get('test_ratio', 0.1)
        random_seed = self.data_config.get('random_seed', 42)

        print(f"\nCreating splits (train={train_ratio}, val={val_ratio}, test={test_ratio})...")

        # Create indices
        indices = np.arange(n_total)

        # First split: separate test set
        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=random_seed,
        )

        # Second split: separate train and val
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_ratio / (train_ratio + val_ratio),
            random_state=random_seed,
        )

        print(f"  Train: {len(train_indices)} molecules")
        print(f"  Val: {len(val_indices)} molecules")
        print(f"  Test: {len(test_indices)} molecules")

        # Create datasets
        def create_dataset_from_indices(indices):
            split_smiles = [smiles_list[i] for i in indices]
            split_labels = {task: labels[task][indices] for task in labels}
            split_ids = [molecule_ids[i] for i in indices]

            return MolecularDataset(
                smiles_list=split_smiles,
                labels=split_labels,
                task_configs=self.task_configs,
                tokenizer=self.tokenizer,
                graph_builder=self.graph_builder,
                molecule_ids=split_ids,
            )

        self.train_dataset = create_dataset_from_indices(train_indices)
        self.val_dataset = create_dataset_from_indices(val_indices)
        self.test_dataset = create_dataset_from_indices(test_indices)

        return self.train_dataset, self.val_dataset, self.test_dataset

    def get_dataloaders(
        self,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create dataloaders for train/val/test

        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        batch_size = self.training_config.get('batch_size', 64)
        num_workers = self.training_config.get('num_workers', 4)
        pin_memory = self.training_config.get('pin_memory', True)

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_molecular_batch,
        )

        val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_molecular_batch,
        )

        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_molecular_batch,
        )

        return train_loader, val_loader, test_loader

    def setup(self):
        """
        Setup complete data pipeline

        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Load all datasets
        smiles_list, labels, molecule_ids = self.load_all_datasets()

        # Create splits
        self.create_splits(smiles_list, labels, molecule_ids)

        # Create dataloaders
        return self.get_dataloaders()

    def get_task_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get task configurations"""
        return self.task_configs

    def get_feature_dims(self) -> Tuple[int, int, int]:
        """
        Get feature dimensions

        Returns:
            Tuple of (vocab_size, node_feature_dim, edge_feature_dim)
        """
        return (
            len(self.tokenizer),
            self.graph_builder.node_feature_dim,
            self.graph_builder.edge_feature_dim,
        )
