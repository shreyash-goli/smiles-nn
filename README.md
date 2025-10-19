# SMILES-GCN: Dual-Stream Molecular Property Predictor

A dual-stream neural network combining 1D-CNN (for SMILES sequences) and Graph Convolutional Networks (for molecular graphs) to predict multiple molecular properties simultaneously.

## Datasets

This project uses 5 MoleculeNet datasets:

1. **BBBP** - Blood-Brain Barrier Permeability (Classification)
2. **Lipophilicity** - Lipophilicity prediction (Regression)
3. **SAMPL (FreeSolv)** - Solvation free energy (Regression)
4. **ESOL (Delaney)** - Aqueous solubility (Regression)
5. **Tox21** - 12 toxicity endpoints (Multi-task Classification)

## Project Structure

```
sMLles/
├── smiles_gcn/           # Main package
│   ├── models/           # Model architectures
│   ├── data/             # Data loading and preprocessing
│   ├── training/         # Training pipeline
│   ├── inference/        # Inference and prediction
│   └── utils/            # Utility functions
├── tests/                # Unit tests
├── notebooks/            # Jupyter notebooks for analysis
├── configs/              # Configuration files
├── scripts/              # Training/evaluation scripts
├── checkpoints/          # Saved models
└── figures/              # Generated plots

```

## Installation

```bash
# Create conda environment
conda create -n smiles-gcn python=3.9
conda activate smiles-gcn

# Install PyTorch for Apple Silicon
pip install torch torchvision

# Install PyTorch Geometric
pip install torch-geometric

# Install RDKit
conda install -c conda-forge rdkit

# Install other dependencies
pip install -r requirements.txt
```

## Quick Start

```python
from smiles_gcn.data import DataLoader
from smiles_gcn.models import DualStreamModel
from smiles_gcn.training import Trainer

# Load data
data_loader = DataLoader()
train_data, val_data, test_data = data_loader.load_all_datasets()

# Create model
model = DualStreamModel(config)

# Train
trainer = Trainer(model, train_data, val_data)
trainer.fit()

# Evaluate
results = trainer.evaluate(test_data)
```

## Model Architecture

```
SMILES Input → CNN Stream (1D Conv layers) →
                                              → Fusion Layer → Multi-Task Heads → Predictions
Molecular Graph → GCN Stream (Graph Conv) →
```

## Training

```bash
python scripts/train.py --config configs/default_config.yaml
```

## Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

## Results

Results will be updated after training completion.

## Citation

If you use this code, please cite:
```
[To be added]
```

## License

MIT License
