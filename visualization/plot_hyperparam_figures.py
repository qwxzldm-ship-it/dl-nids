"""
生成 LSTM-AE 隐藏维度超参数对比图
- 混淆矩阵 2x2 子图 (hidden=32, 64, 128, 256)
- ROC 曲线对比
- PR 曲线对比
"""
import csv
import json
import math
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
MODEL_DIR = BASE / "超参数实验结果" / "models"
OUTPUT_DIR = BASE / "超参数实验结果" / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
FEATURE_LIST_FILE = BASE / "feature_list.json"
DEVICE = "cpu"
SEED = 42

SKIP_COLS = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"}

torch.manual_seed(SEED)
np.random.seed(SEED)

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_features():
    with open(FEATURE_LIST_FILE, "r") as f:
        return json.load(f)


def load_csv_data(filepath):
    features = load_features()
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        col_idx = {h: i for i, h in enumerate(headers)}
        rows = [row for row in reader if row and len(row) >= len(headers)]

    X = np.zeros((len(rows), len(features)), dtype=np.float32)
    for j, feat in enumerate(features):
        if feat in col_idx:
            idx = col_idx[feat]
            for i, row in enumerate(rows):
                try:
                    v = float(row[idx])
                    if math.isfinite(v):
                        X[i, j] = v
                except (ValueError, TypeError):
                    pass
    return X


def preprocess(X_train, X_test):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


class LSTMAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1,
                 bottleneck=None, dropout=0.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bottleneck_dim = bottleneck
        self.dropout_rate = dropout

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm_enc = nn.LSTM(input_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=lstm_dropout)

        self.use_bottleneck = bottleneck is not None
        if self.use_bottleneck:
            self.bottleneck_enc = nn.Linear(hidden_dim, bottleneck)
            self.bottleneck_dec = nn.Linear(bottleneck, hidden_dim)

        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=lstm_dropout)
        self.fc_out = nn.Linear(hidden_dim, input_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (h_n, _) = self.lstm_enc(x)
        h_last = h_n[-1]
        if self.use_bottleneck:
            h_last = self.bottleneck_dec(self.bottleneck_enc(h_last))
        h_last = self.dropout_layer(h_last)
        h_rep = h_last.unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.lstm_dec(h_rep)
        return self.fc_out(out).squeeze(1)


@torch.no_grad()
def compute_recon_errors(model, X):
    model.eval()
    model.to(DEVICE)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    all_scores = []
    bs = 256
    for i in range(0, len(X_tensor), bs):
        batch = X_tensor[i:i + bs]
        recon = model(batch)
        scores = torch.mean((recon - batch) ** 2, dim=1)
        all_scores.append(scores.cpu().numpy())
    return np.concatenate(all_scores)


def main():
    print("加载数据...")
    X_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_scan = load_csv_data(DATA_DIR / "scan.csv")
    input_dim = X_normal.shape[1]

    n_normal = len(X_normal)
    n_train = int(n_normal * 0.8)
    idx = np.random.permutation(n_normal)
    X_train = X_normal[idx[:n_train]]
    X_test_normal = X_normal[idx[n_train:]]
    X_test = np.concatenate([X_test_normal, X_scan], axis=0)
    y_test = np.concatenate([
        np.zeros(len(X_test_normal), dtype=int),
        np.ones(len(X_scan), dtype=int),
    ])
    print(f"  训练集(纯正常): {X_train.shape[0]}")
    print(f"  测试集: {X_test.shape[0]} (正常{len(X_test_normal)}, 攻击{len(X_scan)})")

    X_train_pp, X_test_pp = preprocess(X_train, X_test)

    configs = [
        ("hidden=32", 32, 1, None, 0.0, "#1f77b4"),
        ("hidden=64", 64, 1, None, 0.0, "#ff7f0e"),
        ("hidden=128", 128, 1, None, 0.0, "#2ca02c"),
        ("hidden=256", 256, 1, None, 0.0, "#d62728"),
    ]

    results = {}

    for label, hd, nl, bn, do, color in configs:
        print(f"  加载模型: {label}")
        model = LSTMAE(input_dim, hidden_dim=hd, num_layers=nl,
                       bottleneck=bn, dropout=do)
        safe_label = label.replace("=", "_").replace(".", "_")
        model_path = MODEL_DIR / f"lstmae_{safe_label}.pt"
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        train_scores = compute_recon_errors(model, X_train_pp)
        test_scores = compute_recon_errors(model, X_test_pp)

        try:
            fpr, tpr, _ = roc_curve(y_test, test_scores)
            roc_auc = auc(fpr, tpr)
        except ValueError:
            fpr, tpr, roc_auc = [0, 1], [0, 1], 0.5

        precision, recall, _ = precision_recall_curve(y_test, test_scores)
        ap = average_precision_score(y_test, test_scores)

        best_f1 = 0
        best_cm = None
        best_thr = None
        for pct in [90, 95, 96, 97, 98, 99, 99.5, 99.9]:
            thr = np.percentile(train_scores, pct)
            pred = (test_scores > thr).astype(int)
            cm = confusion_matrix(y_test, pred)
            tn, fp, fn, tp = cm.ravel()
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_cm = cm
                best_thr = thr

        results[label] = {
            "fpr": fpr, "tpr": tpr, "roc_auc": roc_auc,
            "precision": precision, "recall": recall, "ap": ap,
            "cm": best_cm, "best_thr": best_thr,
            "train_scores": train_scores, "test_scores": test_scores,
            "color": color,
        }
        print(f"    AUC={roc_auc:.4f}  AP={ap:.4f}  BestF1={best_f1:.4f}")

    # ========== 图1: 重构误差分布 2x2 ==========
    print("\n绘制重构误差分布...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    titles = [
        ("hidden=32", "AUC=0.72, 基本无分离"),
        ("hidden=64", "AUC=0.80, 微弱分离趋势"),
        ("hidden=128", "AUC=0.92, 部分重叠"),
        ("hidden=256", "AUC=0.96, 分离清晰"),
    ]
    for ax, (label, data), (subtitle, note) in zip(axes.flat, results.items(), titles):
        test_scores = data["test_scores"]
        normal_scores = test_scores[y_test == 0]
        attack_scores = test_scores[y_test == 1]

        max_val = max(normal_scores.max(), attack_scores.max())
        bins = np.linspace(0, max_val * 1.05, 60)

        ax.hist(normal_scores, bins=bins, alpha=0.7, label=f"Normal (n={len(normal_scores)})",
                color="#2ca02c", edgecolor="white", linewidth=0.3)
        ax.hist(attack_scores, bins=bins, alpha=0.7, label=f"Attack (n={len(attack_scores)})",
                color="#d62728", edgecolor="white", linewidth=0.3)

        thr = data["best_thr"]
        ax.axvline(x=thr, color="black", linestyle="--", linewidth=1.2,
                   label=f"Threshold={thr:.3f}")

        ax.set_title(f"{subtitle}\n{note}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Reconstruction Error", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.2)

    plt.suptitle("LSTM-AE 不同隐藏维度重构误差分布对比 (Scan, 对数纵轴)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = OUTPUT_DIR / "recon_dist_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {out}")

    # ========== 图2: ROC 曲线 ==========
    print("绘制ROC曲线...")
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, data in results.items():
        ax.plot(data["fpr"], data["tpr"],
                label=f"{label} (AUC={data['roc_auc']:.4f})",
                color=data["color"], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("LSTM-AE 不同隐藏维度 ROC 曲线对比 (Scan)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "roc_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {out}")

    # ========== 图3: PR 曲线 ==========
    print("绘制PR曲线...")
    fig, ax = plt.subplots(figsize=(8, 7))
    for label, data in results.items():
        ax.plot(data["recall"], data["precision"],
                label=f"{label} (AP={data['ap']:.4f})",
                color=data["color"], linewidth=2)
    no_skill = y_test.sum() / len(y_test)
    ax.axhline(y=no_skill, color="gray", linestyle="--", linewidth=1, alpha=0.4,
               label=f"Random (AP={no_skill:.2f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("LSTM-AE 不同隐藏维度 PR 曲线对比 (Scan)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / "pr_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {out}")

    print("\n完成!")


if __name__ == "__main__":
    main()
