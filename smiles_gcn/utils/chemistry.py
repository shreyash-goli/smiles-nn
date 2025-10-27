"""Chemistry utility functions"""

from typing import Optional, Dict, Any
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski
import numpy as np


def validate_smiles(smiles: str) -> bool:
    """
    Validate if a SMILES string is chemically valid

    Args:
        smiles: SMILES string

    Returns:
        True if valid, False otherwise
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except:
        return False


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """
    Convert SMILES to canonical form

    Args:
        smiles: SMILES string

    Returns:
        Canonical SMILES or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except:
        return None


def compute_molecular_descriptors(smiles: str) -> Optional[Dict[str, Any]]:
    """
    Compute molecular descriptors for a SMILES string

    Args:
        smiles: SMILES string

    Returns:
        Dictionary of molecular descriptors or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        descriptors = {
            'molecular_weight': Descriptors.MolWt(mol),
            'logp': Crippen.MolLogP(mol),
            'num_h_donors': Lipinski.NumHDonors(mol),
            'num_h_acceptors': Lipinski.NumHAcceptors(mol),
            'num_rotatable_bonds': Lipinski.NumRotatableBonds(mol),
            'num_aromatic_rings': Descriptors.NumAromaticRings(mol),
            'num_aliphatic_rings': Descriptors.NumAliphaticRings(mol),
            'num_rings': Descriptors.RingCount(mol),
            'tpsa': Descriptors.TPSA(mol),
            'num_atoms': mol.GetNumAtoms(),
            'num_heavy_atoms': mol.GetNumHeavyAtoms(),
        }

        return descriptors
    except:
        return None


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    """
    Convert SMILES to RDKit Mol object

    Args:
        smiles: SMILES string

    Returns:
        RDKit Mol object or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None


def get_smiles_length(smiles: str) -> int:
    """
    Get the length of a SMILES string

    Args:
        smiles: SMILES string

    Returns:
        Length of SMILES string
    """
    return len(smiles)


def remove_salts(smiles: str) -> Optional[str]:
    """
    Remove salts from SMILES string

    Args:
        smiles: SMILES string

    Returns:
        SMILES without salts or None if invalid
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        # Remove salts (keep largest fragment)
        from rdkit.Chem.SaltRemover import SaltRemover
        remover = SaltRemover()
        mol = remover.StripMol(mol)

        return Chem.MolToSmiles(mol)
    except:
        return None
