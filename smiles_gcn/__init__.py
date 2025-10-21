"""SMILES-GCN: Dual-Stream Molecular Property Predictor"""

__version__ = "1.0.0"
__author__ = "Your Name"

from smiles_gcn.models import DualStreamModel
from smiles_gcn.data import MolecularDataset, DataModule
from smiles_gcn.training import Trainer

__all__ = [
    "DualStreamModel",
    "MolecularDataset",
    "DataModule",
    "Trainer",
]
