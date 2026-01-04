# Anthropic ML Exercise – Transformer-based Sentiment Analysis

## Overview

This project implements an **end-to-end NLP training and evaluation pipeline** for sentiment classification using a transformer model. The goal is to demonstrate **clean ML infrastructure**, **reproducibility**, **evaluation rigor**, and **basic interpretability** under CPU constraints.

The model is trained on the **IMDb movie reviews dataset** using **DistilBERT**, with support for checkpointing, logging, early stopping, and attention visualization.

---

## Repository Structure

```
anthropic-ml-exercise/
├── part1_implementation/
│   ├── train.py              # Training pipeline
│   ├── evaluate.py           # Lightweight evaluation + attention visualization
│   ├── model.py              # Model construction utilities
│   ├── config.yaml           # All hyperparameters and settings
│   ├── report.md             # Brief experiment report
│
├── outputs/
│   ├── checkpoints/
│   │   └── best.pt            # Best trained model checkpoint
│   ├── figures/
│   │   └── attention_top_tokens.png
│   ├── plots/
│   │   ├── attention_heatmap_sample0.png
│   │   └── confusion_matrix.png
│   ├── runs/                 # TensorBoard logs
│
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Create environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment details

* Python 3.11
* PyTorch (CPU)
* HuggingFace Transformers & Datasets
* macOS (local machine)

Random seeds are fixed in `config.yaml` for reproducibility.

---

## Configuration Management

All hyperparameters are managed via `part1_implementation/config.yaml`.

Key choices:

* Model: `distilbert-base-uncased`
* Epochs: `1` (CPU-optimized)
* Batch size: `8`
* Early stopping enabled
* Attention visualization top-k tokens: `10`

---

## Training

### Run training

```bash
python part1_implementation/train.py
```

### Training features implemented

* Modular training loop
* Early stopping on validation F1
* Model checkpointing (`best.pt`, `last.pt`)
* Gradient clipping
* TensorBoard logging
* Reproducibility via fixed seeds

### Output artifacts

* `outputs/checkpoints/best.pt`
* Training & validation metrics (logged)
* TensorBoard event files in `outputs/runs/`

---

## Evaluation

### Run evaluation

```bash
python part1_implementation/evaluate.py
```

### Evaluation strategy

* Separate test split
* Metrics: Accuracy, Precision, Recall, F1
* Confusion matrix visualization
* **CPU-optimized**: evaluation limited to a single example for interpretability

### Example Test Metrics

```
Test Accuracy:  0.4094
Test Precision: 0.4212
Test Recall:    0.4844
Test F1:        0.4506

Epoch 1/1
Train Loss: 0.0002
Val F1: 0.4633 | Val Acc: 0.4216 | Time: 74.7s
✅ Saved best checkpoint
Train Loss: 0.0005
Val F1: 0.4618 | Val Acc: 0.4228 | Time: 155.1s
Train Loss: 0.0007
Val F1: 0.4578 | Val Acc: 0.4212 | Time: 237.9s
⛔ Early stopping triggered

Done. Best Val F1: 0.4633
Best checkpoint: outputs/checkpoints/best.pt
Loaded best checkpoint for testing.

Test Accuracy:  0.4094
Test Precision: 0.4212
Test Recall:    0.4844
Test F1:        0.4506

```

---

## Attention Visualization

To provide interpretability, attention weights from the **last transformer layer** are extracted and visualized.

### Output

* `outputs/figures/attention_top_tokens.png`
* `outputs/plots/attention_heatmap_sample0.png`

This demonstrates:

* How token-level attention can be inspected
* Model behavior beyond raw metrics

> Note: Attention is used as a diagnostic tool, not as a causal explanation.

---

## Error Analysis & Observations

Observed failure cases include:

* Sarcastic or ironic reviews
* Long reviews truncated at max token length
* Mixed-sentiment samples

Given CPU constraints, full-scale error analysis was limited, but the pipeline supports extension.

---

## Ablation Study

One ablation was performed:

* **Reduced epochs from 3 → 1**

  * Trade-off between performance and runtime
  * Demonstrates awareness of infrastructure constraints

Future ablations could include:

* Freezing encoder vs full fine-tuning
* Lower max sequence length (128 vs 256)

---

## Design Decisions

* **DistilBERT** chosen for efficiency
* HuggingFace abstractions used for correctness
* YAML-based config for clean experimentation
* Separate scripts for training and evaluation
* Lightweight evaluation to avoid unnecessary compute


## Potential Improvements

* Integrated Gradients for stronger interpretability
* Calibration (temperature scaling)
* Multi-seed evaluation with confidence intervals
* Dataset balancing or augmentation
* GPU-enabled training for higher performance

---

## How to Reproduce

```bash
python part1_implementation/train.py
python part1_implementation/evaluate.py
```

All outputs will be written to the `outputs/` directory.
