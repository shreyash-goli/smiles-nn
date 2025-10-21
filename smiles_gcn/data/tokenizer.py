"""SMILES tokenizer for converting SMILES strings to token sequences"""

import re
import json
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import numpy as np


class SMILESTokenizer:
    """
    Tokenizer for SMILES strings

    Supports character-level and atom-level tokenization
    """

    # SMILES-specific tokens
    SMILES_REGEX_PATTERN = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"

    def __init__(
        self,
        max_length: int = 200,
        padding: str = "max_length",
        truncation: bool = True,
    ):
        """
        Initialize SMILES tokenizer

        Args:
            max_length: Maximum sequence length
            padding: Padding strategy ('max_length' or 'longest')
            truncation: Whether to truncate sequences longer than max_length
        """
        self.max_length = max_length
        self.padding = padding
        self.truncation = truncation

        # Special tokens
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.start_token = "<START>"
        self.end_token = "<END>"

        # Vocabulary
        self.token_to_idx: Dict[str, int] = {}
        self.idx_to_token: Dict[int, str] = {}
        self.vocab_size = 0

        # Initialize with special tokens
        self._add_special_tokens()

    def _add_special_tokens(self):
        """Add special tokens to vocabulary"""
        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.start_token,
            self.end_token,
        ]

        for token in special_tokens:
            if token not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[token] = idx
                self.idx_to_token[idx] = token

        self.vocab_size = len(self.token_to_idx)

    def tokenize_smiles(self, smiles: str) -> List[str]:
        """
        Tokenize SMILES string into tokens

        Args:
            smiles: SMILES string

        Returns:
            List of tokens
        """
        # Use regex to split SMILES into tokens
        tokens = re.findall(self.SMILES_REGEX_PATTERN, smiles)
        return tokens

    def build_vocab(self, smiles_list: List[str]) -> None:
        """
        Build vocabulary from list of SMILES strings

        Args:
            smiles_list: List of SMILES strings
        """
        # Collect all unique tokens
        all_tokens = set()

        for smiles in smiles_list:
            tokens = self.tokenize_smiles(smiles)
            all_tokens.update(tokens)

        # Add to vocabulary (special tokens already added)
        for token in sorted(all_tokens):
            if token not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[token] = idx
                self.idx_to_token[idx] = token

        self.vocab_size = len(self.token_to_idx)

    def encode(
        self,
        smiles: str,
        add_special_tokens: bool = True,
    ) -> Tuple[List[int], List[int]]:
        """
        Encode SMILES string to token indices

        Args:
            smiles: SMILES string
            add_special_tokens: Whether to add START and END tokens

        Returns:
            Tuple of (token_ids, attention_mask)
        """
        # Tokenize
        tokens = self.tokenize_smiles(smiles)

        # Add special tokens
        if add_special_tokens:
            tokens = [self.start_token] + tokens + [self.end_token]

        # Truncate if needed
        if self.truncation and len(tokens) > self.max_length:
            tokens = tokens[: self.max_length]

        # Convert to indices
        token_ids = [
            self.token_to_idx.get(token, self.token_to_idx[self.unk_token])
            for token in tokens
        ]

        # Create attention mask (1 for real tokens, 0 for padding)
        attention_mask = [1] * len(token_ids)

        # Pad if needed
        if self.padding == "max_length":
            padding_length = self.max_length - len(token_ids)
            if padding_length > 0:
                token_ids.extend([self.token_to_idx[self.pad_token]] * padding_length)
                attention_mask.extend([0] * padding_length)

        return token_ids, attention_mask

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token indices back to SMILES string

        Args:
            token_ids: List of token indices
            skip_special_tokens: Whether to skip special tokens

        Returns:
            SMILES string
        """
        tokens = []

        special_tokens = {
            self.token_to_idx[self.pad_token],
            self.token_to_idx[self.unk_token],
            self.token_to_idx[self.start_token],
            self.token_to_idx[self.end_token],
        }

        for idx in token_ids:
            if skip_special_tokens and idx in special_tokens:
                continue
            if idx in self.idx_to_token:
                tokens.append(self.idx_to_token[idx])

        return "".join(tokens)

    def batch_encode(
        self,
        smiles_list: List[str],
        add_special_tokens: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode batch of SMILES strings

        Args:
            smiles_list: List of SMILES strings
            add_special_tokens: Whether to add special tokens

        Returns:
            Tuple of (token_ids_array, attention_mask_array)
        """
        all_token_ids = []
        all_attention_masks = []

        for smiles in smiles_list:
            token_ids, attention_mask = self.encode(smiles, add_special_tokens)
            all_token_ids.append(token_ids)
            all_attention_masks.append(attention_mask)

        return np.array(all_token_ids), np.array(all_attention_masks)

    def save_vocabulary(self, save_path: str) -> None:
        """
        Save vocabulary to JSON file

        Args:
            save_path: Path to save vocabulary
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        vocab_data = {
            "token_to_idx": self.token_to_idx,
            "idx_to_token": {int(k): v for k, v in self.idx_to_token.items()},
            "vocab_size": self.vocab_size,
            "max_length": self.max_length,
            "padding": self.padding,
        }

        with open(save_path, "w") as f:
            json.dump(vocab_data, f, indent=2)

    @classmethod
    def from_vocabulary(cls, vocab_path: str) -> "SMILESTokenizer":
        """
        Load tokenizer from saved vocabulary

        Args:
            vocab_path: Path to vocabulary JSON file

        Returns:
            SMILESTokenizer instance
        """
        with open(vocab_path, "r") as f:
            vocab_data = json.load(f)

        tokenizer = cls(
            max_length=vocab_data["max_length"],
            padding=vocab_data["padding"],
        )

        tokenizer.token_to_idx = vocab_data["token_to_idx"]
        tokenizer.idx_to_token = {
            int(k): v for k, v in vocab_data["idx_to_token"].items()
        }
        tokenizer.vocab_size = vocab_data["vocab_size"]

        return tokenizer

    def __len__(self) -> int:
        """Return vocabulary size"""
        return self.vocab_size

    def __repr__(self) -> str:
        return f"SMILESTokenizer(vocab_size={self.vocab_size}, max_length={self.max_length})"
