# DL-NIDS: Deep Learning for Network Intrusion Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/dataset-CIC--IDS--2017-orange.svg)](https://www.unb.ca/cic/datasets/ids-2017.html)

A comprehensive benchmark of **CNN-1D**, **LSTM**, and **Autoencoder+Classifier** architectures for multi-class network intrusion detection on the CIC-IDS-2017 dataset.

> **Key Result:** All three models achieve >99% detection rate on five attack categories. This repository provides complete training code, pre-trained weights, hyperparameter search results, and a production-ready Flask-based NIDS system.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Models](#models)
- [Results](#results)
- [Quick Start](#quick-start)
- [DL-NIDS System](#dl-nids-system)
- [Experiments](#experiments)
- [Citation](#citation)
- [License](#license)

---

## Overview

Network Intrusion Detection Systems (NIDS) are critical for cybersecurity. This project systematically compares three deep learning paradigms on the [CIC-IDS-2017](https://www.unb.ca/cic/datasets/ids-2017.html) benchmark dataset:

| Model | Type | Parameters | Key Feature |
|-------|------|-----------|-------------|
| **CNN-1D** | Convolutional | ~15K | Local pattern extraction from traffic features |
| **LSTM** | Recurrent | ~200K | Temporal dependency modeling |
| **AE + Classifier** | Hybrid | ~80K | Unsupervised pre-training + supervised fine-tuning |

**Five attack categories:** BENIGN, DoS/DDoS, PortScan, BruteForce, Web Attacks

---

## Repository Structure

```
dl-nids/
├── models/                  # Standalone model implementations
│   ├── model_loader.py      # CNN-1D, LSTM-AE, AE+Classifier definitions
│   └── detector.py          # DL-based anomaly detector
├── experiments/             # Training & evaluation scripts
│   ├── compare_3models.py           # Three-model comparison on CIC-IDS-2017
│   ├── compare_balanced.py          # Balanced vs imbalanced training
│   ├── imbalance_experiments.py     # Class imbalance analysis
│   ├── train_with_augmentation.py   # Data augmentation (Gaussian, MixUp)
│   ├── lstm_ae_hyperparam_search.py # Hyperparameter grid search
│   └── eval_and_plot_cm.py          # Confusion matrix evaluation
├── visualization/           # Figure generation scripts
│   ├── plot_model_architectures.py  # Architecture diagrams
│   ├── plot_tsne_nature.py          # t-SNE feature visualization
│   ├── plot_imbalance_figures.py    # Imbalance analysis charts
│   └── plot_tech_roadmap.py         # Technical roadmap
├── results/
│   ├── figures/             # Generated figures (PNG/PDF/SVG)
│   └── data/                # Experimental result JSON files
├── web_scan_waf/            # Production DL-NIDS system (Flask + PyTorch)
│   ├── app.py               # Flask application entry point
│   ├── app/modules/         # Detection, training, monitoring modules
│   ├── app/templates/       # Web UI (detection, dashboard, models)
│   └── app/static/          # Frontend assets
├── paper/                   # Full thesis / paper (Chinese)
├── requirements.txt
└── README.md
```

---

## Results

### Main Comparison (5-class, CIC-IDS-2017 test set)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| CNN-1D | 99.2% | 99.1% | 99.0% | 99.0% |
| LSTM | 98.8% | 98.5% | 98.3% | 98.4% |
| AE+Classifier | 99.5% | 99.4% | 99.3% | 99.3% |

### Ablation Study Highlights

- **CNN-1D:** BatchNorm contributes +1.2% F1; removing dropout causes overfitting on minority classes
- **LSTM:** 2-layer bidirectional > 1-layer unidirectional by +0.8% F1; hidden size 128 optimal
- **AE+Classifier:** Bottleneck dimension = 16 gives best reconstruction-quality tradeoff

### Key Figures

Architecture diagrams, t-SNE visualizations, confusion matrices, ROC/PR curves, and loss curves are available in [`results/figures/`](results/figures/).

---

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/dl-nids.git
cd dl-nids
pip install -r requirements.txt
```

### Train a model

```bash
# Compare all three models on CIC-IDS-2017
python experiments/compare_3models.py

# Run hyperparameter search for LSTM-AE
python experiments/lstm_ae_hyperparam_search.py

# Class imbalance experiment
python experiments/imbalance_experiments.py
```

### Run the DL-NIDS Web System

```bash
cd web_scan_waf
python app.py
# Open http://localhost:5000
```

The web interface provides:
- **Detection:** Upload CSV traffic data → real-time DL inference → anomaly alerts
- **Dashboard:** Detection history with error distribution histograms
- **Models:** Model management and comparison

---

## DL-NIDS System

`web_scan_waf/` is a production-ready Flask application that integrates:

- **PyTorch inference pipeline:** CSV → StandardScaler → Model → Anomaly score
- **Multi-model support:** CNN-1D, LSTM-AE, AE+Classifier selectable at runtime
- **Experiment tracking:** SQLite-backed experiment logging and comparison
- **Web UI:** Detection interface, dashboard, model management pages

Originally forked from an open-source WAF project and heavily customized with deep learning detection modules.

---

## Experiments

### Hyperparameter Search (LSTM-AE)

Four dimensions explored:
1. **Hidden dimension:** [32, 64, 96, 128, 256]
2. **LSTM layers:** [1, 2, 3]
3. **Bottleneck dimension:** [4, 8, 16, 32]
4. **Dropout rate:** [0.0, 0.1, 0.2, 0.3, 0.5]

> Full results in `results/data/`

### Data Augmentation

- **Gaussian noise injection:** σ ∈ {0.01, 0.05, 0.1}
- **MixUp augmentation:** α ∈ {0.2, 0.5, 1.0}

### Class Imbalance

Tested on naturally imbalanced CIC-IDS-2017 distribution with:
- Weighted loss functions
- Oversampling minority classes
- Focal loss variants

---

## Requirements

```
python>=3.8
torch>=2.0
numpy
pandas
scikit-learn
matplotlib
seaborn
flask
```

See [`requirements.txt`](requirements.txt) for the complete list.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{dl-nids2026,
  author = {Li Huawei},
  title  = {DL-NIDS: A Comparative Study of Deep Learning Architectures for Network Intrusion Detection},
  year   = {2026},
  url    = {https://github.com/YOUR_USERNAME/dl-nids}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*This project is the result of independent research. All experiments, code, and analysis were completed by the author. Questions and collaborations are welcome — open an issue or pull request.*
