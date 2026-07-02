# BHT-HDA

**B**idirectional **H**ypergraph **T**ransformer for **H**erb-**D**isease **A**ssociation prediction.

## Quick Start

```bash
pip install -r requirements.txt
cd src && python main.py
```

## Model

```
Herb ──(HC)──> Compound ──(CP)──> Protein ──(PD)──> Disease
```

- **BCA**: masked bidirectional cross-attention between compounds and proteins before hypergraph propagation
- **Hypergraph Transformer**: 3-layer, single-head, Pre-LN, residual connections
- **Hierarchical Aggregation**: Gated Jumping Knowledge with learnable per-layer weights

## Structure

```
src/
├── main.py                 # Entry point
├── crossattentioncp.py     # Core model
├── base/                   # Recommender base classes
├── util/                   # Config, I/O, data split
config/
├── crossattentioncp.conf   # Hyperparameters
dataset/                    # HC/CP/PD/HD associations + embeddings
```

## Requirements

`tensorflow>=2.0,<2.17` (compat.v1 API), numpy, scipy, pandas, scikit-learn.
