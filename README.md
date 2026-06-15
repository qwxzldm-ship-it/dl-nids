# DL-NIDS: Deep Learning for Network Intrusion Detection

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/dataset-CIC--IDS--2017-orange.svg)](https://www.unb.ca/cic/datasets/ids-2017.html)

**CNN-1D** and **LSTM** for multi-class network intrusion detection on CIC-IDS-2017 — a rigorous ablation study with honest results.

> ⚠️ **This is ongoing work.** Binary detection works well. Multi-class balanced accuracy on minority attack types is the open challenge. See [Current Limitations](#current-limitations).

---

## Why This Repo

Most NIDS papers report 99%+ accuracy. That number is misleading — it's driven by the massive class imbalance in CIC-IDS-2017 (normal traffic dominates). This project uses **two-tier evaluation** to expose the real story:

| Tier | What it measures | Best Result |
|------|-----------------|-------------|
| **Binary** | Attack vs. Normal detection | F1 = 0.986 (LSTM) |
| **5-Class** | Per-class balanced accuracy across all attack types | Balanced Acc = 0.697 (LSTM) |

The gap between these two numbers is the real research problem.

---

## Latest Experiment: Two-Tier Ablation Study

**Setup:** ~1.3M CIC-IDS-2017 flow samples, 77 features, 5 classes (Normal, DoS, DDoS, Bot, Web Attack). 16 model variants trained — 8 CNN-1D + 8 LSTM — each 30 epochs, batch size 8192, Adam optimizer.

**Evaluation script:** [`experiments/eval_two_tier.py`](experiments/eval_two_tier.py)
**Full results:** [`results/data/two_tier_results.json`](results/data/two_tier_results.json)

### Best Models (by balanced accuracy)

#### Tier 1 — Binary Detection (Attack vs Normal)

| Model | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| **LSTM Baseline** | 0.986 | 0.979 | **0.983** |
| LSTM Hidden 256 | 0.992 | 0.981 | 0.987 |
| CNN-1D Baseline | 0.982 | 0.946 | 0.964 |

✅ Both architectures reliably separate attack from normal traffic.

#### Tier 2 — 5-Class Per-Category Breakdown

| Model | DoS F1 | DDoS F1 | Bot F1 | Web Attack F1 | Bal Acc |
|-------|--------|---------|--------|---------------|---------|
| **LSTM Baseline** | 0.979 | 0.998 | 0.610 | 0.066 | **0.697** |
| LSTM No Dropout | 0.977 | 0.997 | 0.632 | 0.066 | 0.692 |
| LSTM Hidden 256 | 0.986 | 0.998 | 0.629 | 0.069 | 0.697 |
| CNN-1D Baseline | 0.956 | 0.987 | **0.000** | **0.000** | 0.583 |
| CNN-1D No Dropout | 0.956 | 0.989 | 0.000 | 0.000 | 0.583 |

### What This Tells Us

1. **DoS/DDoS detection is solid.** Both architectures score F1 > 0.95 on high-volume attacks.
2. **CNN-1D completely fails on minority classes.** Bot (432 samples) and Web Attack (643 samples) get zero detection across all 8 CNN variants — the model learns to ignore them entirely.
3. **LSTM partially handles rarity.** Bot reaches ~0.63 F1. Web Attack remains near-zero (best: 0.13).
4. **The real bottleneck is data, not architecture.** 55.9万 normal vs. 432 Bot = **1294:1 imbalance ratio**.

### Full Ablation Matrix

**CNN-1D variants** (8 configs tested):

| Variant | Binary F1 | 5-Macro F1 | Bal Acc | Bot F1 | Web F1 |
|---------|-----------|------------|---------|--------|--------|
| Baseline (64d, BN, 3conv, 0.3drop) | 0.964 | 0.587 | 0.583 | 0.000 | 0.000 |
| No BatchNorm | 0.941 | 0.578 | 0.568 | 0.000 | 0.000 |
| 2 Conv layers | 0.921 | 0.569 | 0.552 | 0.000 | 0.000 |
| No Dropout | 0.964 | 0.588 | 0.583 | 0.000 | 0.000 |
| LR = 0.01 | 0.816 | 0.511 | 0.543 | 0.000 | 0.000 |
| LR = 0.0001 | 0.946 | 0.580 | 0.571 | 0.000 | 0.000 |
| Hidden = 32 | 0.893 | 0.556 | 0.526 | 0.000 | 0.000 |
| Hidden = 128 | 0.949 | 0.583 | 0.571 | 0.000 | 0.000 |

**LSTM variants** (8 configs tested):

| Variant | Binary F1 | 5-Macro F1 | Bal Acc | Bot F1 | Web F1 |
|---------|-----------|------------|---------|--------|--------|
| Baseline (128d, 2L, Bi, 0.3drop) | **0.983** | 0.730 | **0.697** | 0.610 | 0.066 |
| Unidirectional | 0.982 | 0.728 | 0.699 | 0.601 | 0.066 |
| 1 Layer | 0.974 | 0.729 | 0.691 | 0.614 | 0.075 |
| No Dropout | 0.981 | 0.734 | 0.692 | **0.632** | 0.066 |
| LR = 0.01 | 0.979 | 0.738 | **0.700** | 0.595 | **0.127** |
| LR = 0.0001 | 0.967 | 0.589 | 0.585 | 0.000 | 0.000 |
| Hidden = 64 | 0.982 | 0.727 | 0.697 | 0.595 | 0.066 |
| Hidden = 256 | 0.987 | 0.736 | 0.697 | 0.629 | 0.069 |

---

## Current Limitations

These are **known problems**, not hidden ones:

| Problem | Severity | Status |
|---------|----------|--------|
| Bot class (432 samples) undetected by CNN | Critical | 🔴 Open |
| Web Attack class (643 samples) near-zero F1 for all models | Critical | 🔴 Open |
| 1294:1 class imbalance renders standard training ineffective | Structural | 🟡 Investigating |
| Balanced accuracy capped at ~70% even for best model | Moderate | 🟡 Investigating |
| No separate validation set for hyperparameter tuning | Methodological | 🟢 To fix |

### Planned Improvements

- [ ] **Focal Loss** — down-weight easy (Normal) examples, force model to focus on hard minority classes
- [ ] **Oversampling strategies** — SMOTE, ADASYN, or simple duplication for Bot/Web Attack
- [ ] **Class-weighted sampling** — balanced mini-batches during training
- [ ] **Two-stage detection** — binary detector → specialized minority-class classifiers
- [ ] **Data augmentation** — Gaussian noise / MixUp targeted at minority classes
- [ ] **Transfer learning** — pre-train on synthetic minority data

---

## Repository Structure

```
dl-nids/
├── experiments/             # Training & evaluation
│   ├── eval_two_tier.py             # ⭐ Main: two-tier ablation (CNN+LSTM, 16 variants)
│   ├── compare_3models.py           # Three-model comparison
│   ├── imbalance_experiments.py     # Class imbalance analysis
│   ├── train_with_augmentation.py   # Data augmentation
│   ├── lstm_ae_hyperparam_search.py # Hyperparameter grid search
│   └── ...
├── models/                  # Standalone model definitions
│   ├── model_loader.py      # CNN-1D, LSTM-AE, AE+Classifier
│   └── detector.py          # DL-based anomaly detector
├── visualization/           # Figure generation
│   ├── plot_tsne_nature.py          # t-SNE feature visualization
│   ├── plot_model_architectures.py  # Architecture diagrams
│   └── ...
├── results/
│   ├── data/two_tier_results.json   # ⭐ Full 16-variant ablation results
│   └── figures/                     # Architecture / t-SNE / confusion matrices
├── web_scan_waf/            # Flask-based DL-NIDS system (90 files)
├── paper/                   # Full thesis (Chinese)
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/dl-nids.git
cd dl-nids
pip install -r requirements.txt
```

### Reproduce the two-tier experiment

```bash
python experiments/eval_two_tier.py
```

Requires CIC-IDS-2017 data preprocessed into `.npz` format under `实验生成数据/multiclass/`. See the script for data format details.

### Run the Web System

```bash
cd web_scan_waf
python app.py
# Open http://localhost:5000
```

---

## Citation

```bibtex
@misc{dl-nids2026,
  author = {Li Huawei},
  title  = {DL-NIDS: A Two-Tier Ablation Study of CNN and LSTM for Network Intrusion Detection},
  year   = {2026},
  url    = {https://github.com/YOUR_USERNAME/dl-nids}
}
```

---

## License

MIT. See [LICENSE](LICENSE).

---

*Honest research, warts and all. If you have ideas for fixing the minority-class problem, open an issue or PR.*
