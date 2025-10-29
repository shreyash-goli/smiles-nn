"""Molecular graph construction from SMILES"""

from typing import Optional, List, Dict, Any
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data


class MoleculeGraphBuilder:
    """
    Builds molecular graphs from SMILES strings for GCN processing
    """

    # Atom feature configurations
    ATOM_FEATURES = {
        'atomic_num': list(range(1, 119)),  # All elements
        'degree': [0, 1, 2, 3, 4, 5, 6],
        'formal_charge': [-3, -2, -1, 0, 1, 2, 3],
        'hybridization': [
            Chem.rdchem.HybridizationType.S,
            Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3,
            Chem.rdchem.HybridizationType.SP3D,
            Chem.rdchem.HybridizationType.SP3D2,
            Chem.rdchem.HybridizationType.UNSPECIFIED,
        ],
        'num_hs': [0, 1, 2, 3, 4],
        'chirality': [
            Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
            Chem.rdchem.ChiralType.CHI_OTHER,
        ],
    }

    # Bond feature configurations
    BOND_FEATURES = {
        'bond_type': [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
            Chem.rdchem.BondType.AROMATIC,
        ],
        'stereo': [
            Chem.rdchem.BondStereo.STEREONONE,
            Chem.rdchem.BondStereo.STEREOANY,
            Chem.rdchem.BondStereo.STEREOZ,
            Chem.rdchem.BondStereo.STEREOE,
            Chem.rdchem.BondStereo.STEREOCIS,
            Chem.rdchem.BondStereo.STEREOTRANS,
        ],
    }

    def __init__(
        self,
        node_feature_types: Optional[List[str]] = None,
        edge_feature_types: Optional[List[str]] = None,
        use_edge_features: bool = True,
    ):
        """
        Initialize graph builder

        Args:
            node_feature_types: List of node feature types to include
            edge_feature_types: List of edge feature types to include
            use_edge_features: Whether to include edge features
        """
        if node_feature_types is None:
            node_feature_types = [
                'atomic_num', 'degree', 'formal_charge', 'hybridization',
                'is_aromatic', 'total_num_hs', 'chirality', 'in_ring'
            ]

        if edge_feature_types is None:
            edge_feature_types = ['bond_type', 'is_conjugated', 'in_ring', 'stereo']

        self.node_feature_types = node_feature_types
        self.edge_feature_types = edge_feature_types
        self.use_edge_features = use_edge_features

        # Calculate feature dimensions
        self.node_feature_dim = self._calculate_node_feature_dim()
        self.edge_feature_dim = self._calculate_edge_feature_dim() if use_edge_features else 0

    def _calculate_node_feature_dim(self) -> int:
        """Calculate total node feature dimension"""
        dim = 0

        for feat_type in self.node_feature_types:
            if feat_type in self.ATOM_FEATURES:
                dim += len(self.ATOM_FEATURES[feat_type])
            elif feat_type == 'total_num_hs':
                dim += len(self.ATOM_FEATURES['num_hs'])  # Uses num_hs encoding
            elif feat_type in ['is_aromatic', 'in_ring']:
                dim += 1  # Boolean features

        return dim

    def _calculate_edge_feature_dim(self) -> int:
        """Calculate total edge feature dimension"""
        if not self.use_edge_features:
            return 0

        dim = 0

        for feat_type in self.edge_feature_types:
            if feat_type in self.BOND_FEATURES:
                dim += len(self.BOND_FEATURES[feat_type])
            elif feat_type in ['is_conjugated', 'in_ring']:
                dim += 1  # Boolean features

        return dim

    def _one_hot_encode(self, value: Any, allowable_set: List[Any]) -> List[int]:
        """One-hot encode a value"""
        encoding = [0] * len(allowable_set)

        try:
            idx = allowable_set.index(value)
            encoding[idx] = 1
        except ValueError:
            # Value not in allowable set, all zeros
            pass

        return encoding

    def _get_atom_features(self, atom: Chem.Atom) -> np.ndarray:
        """
        Extract features for a single atom

        Args:
            atom: RDKit Atom object

        Returns:
            Feature vector as numpy array
        """
        features = []

        for feat_type in self.node_feature_types:
            if feat_type == 'atomic_num':
                features.extend(
                    self._one_hot_encode(
                        atom.GetAtomicNum(),
                        self.ATOM_FEATURES['atomic_num']
                    )
                )
            elif feat_type == 'degree':
                features.extend(
                    self._one_hot_encode(
                        atom.GetDegree(),
                        self.ATOM_FEATURES['degree']
                    )
                )
            elif feat_type == 'formal_charge':
                features.extend(
                    self._one_hot_encode(
                        atom.GetFormalCharge(),
                        self.ATOM_FEATURES['formal_charge']
                    )
                )
            elif feat_type == 'hybridization':
                features.extend(
                    self._one_hot_encode(
                        atom.GetHybridization(),
                        self.ATOM_FEATURES['hybridization']
                    )
                )
            elif feat_type == 'is_aromatic':
                features.append(int(atom.GetIsAromatic()))
            elif feat_type == 'total_num_hs':
                features.extend(
                    self._one_hot_encode(
                        atom.GetTotalNumHs(),
                        self.ATOM_FEATURES['num_hs']
                    )
                )
            elif feat_type == 'chirality':
                features.extend(
                    self._one_hot_encode(
                        atom.GetChiralTag(),
                        self.ATOM_FEATURES['chirality']
                    )
                )
            elif feat_type == 'in_ring':
                features.append(int(atom.IsInRing()))

        return np.array(features, dtype=np.float32)

    def _get_bond_features(self, bond: Chem.Bond) -> np.ndarray:
        """
        Extract features for a single bond

        Args:
            bond: RDKit Bond object

        Returns:
            Feature vector as numpy array
        """
        if not self.use_edge_features:
            return np.array([], dtype=np.float32)

        features = []

        for feat_type in self.edge_feature_types:
            if feat_type == 'bond_type':
                features.extend(
                    self._one_hot_encode(
                        bond.GetBondType(),
                        self.BOND_FEATURES['bond_type']
                    )
                )
            elif feat_type == 'is_conjugated':
                features.append(int(bond.GetIsConjugated()))
            elif feat_type == 'in_ring':
                features.append(int(bond.IsInRing()))
            elif feat_type == 'stereo':
                features.extend(
                    self._one_hot_encode(
                        bond.GetStereo(),
                        self.BOND_FEATURES['stereo']
                    )
                )

        return np.array(features, dtype=np.float32)

    def build_graph(self, smiles: str) -> Optional[Data]:
        """
        Build molecular graph from SMILES string

        Args:
            smiles: SMILES string

        Returns:
            PyTorch Geometric Data object or None if invalid SMILES
        """
        try:
            # Convert SMILES to RDKit molecule
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            # Add hydrogens for complete graph
            # mol = Chem.AddHs(mol)  # Optional: uncomment to include explicit Hs

            # Extract node features
            node_features = []
            for atom in mol.GetAtoms():
                node_features.append(self._get_atom_features(atom))

            x = torch.tensor(np.array(node_features), dtype=torch.float)

            # Extract edge indices and features
            edge_indices = []
            edge_features = []

            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()

                # Add both directions for undirected graph
                edge_indices.append([i, j])
                edge_indices.append([j, i])

                # Add edge features for both directions
                bond_feat = self._get_bond_features(bond)
                edge_features.append(bond_feat)
                edge_features.append(bond_feat)  # Same features for both directions

            # Handle edge_index - empty if no bonds
            if len(edge_indices) > 0:
                edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)

            # Create Data object - always include edge_attr for consistent batching
            if self.use_edge_features and len(edge_features) > 0:
                edge_attr = torch.tensor(np.array(edge_features), dtype=torch.float)
            else:
                # Empty edge_attr with correct shape
                edge_attr = torch.empty((0, self.edge_feature_dim), dtype=torch.float)

            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

            # Add SMILES as attribute
            data.smiles = smiles

            return data

        except Exception as e:
            print(f"Error building graph for SMILES {smiles}: {e}")
            return None

    def __repr__(self) -> str:
        return f"MoleculeGraphBuilder(node_dim={self.node_feature_dim}, edge_dim={self.edge_feature_dim})"
