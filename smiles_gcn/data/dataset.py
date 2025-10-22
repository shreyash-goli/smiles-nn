"""PyTorch Dataset for molecular data"""

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np

from smiles_gcn.data.tokenizer import SMILESTokenizer
from smiles_gcn.data.graph_builder import MoleculeGraphBuilder


class MolecularDataset(Dataset):
    """
    Dataset for molecular property prediction

    Combines SMILES tokenization and molecular graph construction
    """

    def __init__(
        self,
        smiles_list: List[str],
        labels: Dict[str, np.ndarray],
        task_configs: Dict[str, Dict[str, Any]],
        tokenizer: SMILESTokenizer,
        graph_builder: MoleculeGraphBuilder,
        molecule_ids: Optional[List[str]] = None,
    ):
        """
        Initialize dataset

        Args:
            smiles_list: List of SMILES strings
            labels: Dictionary mapping task names to label arrays
            task_configs: Dictionary of task configurations
            tokenizer: SMILES tokenizer
            graph_builder: Molecular graph builder
            molecule_ids: Optional list of molecule identifiers
        """
        self.smiles_list = smiles_list
        self.labels = labels
        self.task_configs = task_configs
        self.tokenizer = tokenizer
        self.graph_builder = graph_builder

        if molecule_ids is None:
            molecule_ids = [f"mol_{i}" for i in range(len(smiles_list))]
        self.molecule_ids = molecule_ids

        # Preprocess: filter invalid SMILES
        self._validate_data()

    def _validate_data(self):
        """Validate and filter invalid SMILES"""
        valid_indices = []

        for idx, smiles in enumerate(self.smiles_list):
            # Try to build graph to validate
            graph = self.graph_builder.build_graph(smiles)
            if graph is not None:
                valid_indices.append(idx)

        # Filter data to keep only valid molecules
        n_invalid = len(self.smiles_list) - len(valid_indices)
        if n_invalid > 0:
            print(f"Filtered out {n_invalid} invalid SMILES")

            self.smiles_list = [self.smiles_list[i] for i in valid_indices]
            self.molecule_ids = [self.molecule_ids[i] for i in valid_indices]

            # Filter labels
            for task_name in self.labels:
                self.labels[task_name] = self.labels[task_name][valid_indices]

    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.smiles_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single data sample

        Args:
            idx: Sample index

        Returns:
            Dictionary containing:
                - smiles: SMILES string
                - smiles_tokens: Tokenized SMILES (tensor)
                - attention_mask: Attention mask for padding (tensor)
                - graph: Molecular graph (PyG Data object)
                - labels: Dictionary of labels for all tasks
                - task_mask: Dictionary of boolean masks indicating label availability
                - molecule_id: Molecule identifier
        """
        smiles = self.smiles_list[idx]

        # Tokenize SMILES
        token_ids, attention_mask = self.tokenizer.encode(smiles)
        smiles_tokens = torch.tensor(token_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        # Build molecular graph
        graph = self.graph_builder.build_graph(smiles)

        # Get labels and create task masks
        labels_dict = {}
        task_mask_dict = {}

        for task_name, task_labels in self.labels.items():
            label = task_labels[idx]

            # Check if label is missing (NaN)
            if isinstance(label, (np.ndarray, list)):
                # Multi-dimensional label
                is_valid = ~np.isnan(label).any()
                labels_dict[task_name] = torch.tensor(label, dtype=torch.float)
            else:
                # Single value label
                is_valid = not np.isnan(label)
                task_config = self.task_configs[task_name]

                if task_config['type'] == 'classification':
                    # For classification, use placeholder value if NaN (will be masked out)
                    if is_valid:
                        labels_dict[task_name] = torch.tensor(int(label), dtype=torch.long)
                    else:
                        labels_dict[task_name] = torch.tensor(0, dtype=torch.long)  # Placeholder
                else:
                    labels_dict[task_name] = torch.tensor(float(label), dtype=torch.float)

            task_mask_dict[task_name] = is_valid

        return {
            'smiles': smiles,
            'smiles_tokens': smiles_tokens,
            'attention_mask': attention_mask,
            'graph': graph,
            'labels': labels_dict,
            'task_mask': task_mask_dict,
            'molecule_id': self.molecule_ids[idx],
        }


def collate_molecular_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for batching molecular data

    Args:
        batch: List of samples from MolecularDataset

    Returns:
        Batched dictionary
    """
    from torch_geometric.data import Batch

    # Stack SMILES tokens and attention masks
    smiles_tokens = torch.stack([item['smiles_tokens'] for item in batch])
    attention_masks = torch.stack([item['attention_mask'] for item in batch])

    # Batch molecular graphs
    graphs = [item['graph'] for item in batch]
    batched_graph = Batch.from_data_list(graphs)

    # Collect labels and task masks
    task_names = list(batch[0]['labels'].keys())
    labels_dict = {}
    task_mask_dict = {}

    for task_name in task_names:
        task_labels = [item['labels'][task_name] for item in batch]
        task_masks = [item['task_mask'][task_name] for item in batch]

        labels_dict[task_name] = torch.stack(task_labels)
        task_mask_dict[task_name] = torch.tensor(task_masks, dtype=torch.bool)

    # Collect molecule IDs and SMILES
    molecule_ids = [item['molecule_id'] for item in batch]
    smiles_list = [item['smiles'] for item in batch]

    return {
        'smiles': smiles_list,
        'smiles_tokens': smiles_tokens,
        'attention_mask': attention_masks,
        'graph': batched_graph,
        'labels': labels_dict,
        'task_mask': task_mask_dict,
        'molecule_ids': molecule_ids,
    }
