"""
生成导师要求的所有 LSTM-AE 超参数对比图（scan + ssh 双场景）
1. 训练损失曲线 (4 hidden dims)
2-4. Scan: 重构误差分布 + ROC + PR
5-7. SSH: 重构误差分布 + ROC + PR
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
    roc_curve, auc, roc_auc_score,
    precision_recall_curve, average_precision_score,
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
EPOCHS = 200
LR = 1e-3
BATCH_SIZE = 64

SKIP_COLS = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"}

torch.manual_seed(SEED)
np.random.seed(SEED)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "hidden=32": "#1f77b4",
    "hidden=64": "#ff7f0e",
    "hidden=128": "#2ca02c",
    "hidden=256": "#d62728",
}
LABELS = ["hidden=32", "hidden=64", "hidden=128", "hidden=256"]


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


def train_model_with_history(model, X_train, epochs, lr, batch_size):
    model.train()
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.MSELoss()

    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    loss_curve = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.size(0)
        scheduler.step()
        loss_curve.append(epoch_loss / len(X_train))
    return loss_curve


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


def evaluate_scenario(model, X_train_pp, X_test_pp, y_test):
    train_scores = compute_recon_errors(model, X_train_pp)
    test_scores = compute_recon_errors(model, X_test_pp)

    auc_val = roc_auc_score(y_test, test_scores)
    fpr, tpr, _ = roc_curve(y_test, test_scores)
    precision, recall, _ = precision_recall_curve(y_test, test_scores)
    ap = average_precision_score(y_test, test_scores)

    # best threshold from training percentiles
    best_f1, best_thr = 0, 0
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
            best_thr = thr

    return {
        "fpr": fpr, "tpr": tpr, "auc": auc_val,
        "precision": precision, "recall": recall, "ap": ap,
        "test_scores": test_scores, "best_thr": best_thr, "best_f1": best_f1,
        "train_scores": train_scores,
    }


def plot_loss_curves(all_losses):
    """图1: 训练损失曲线"""
    print("  绘制训练损失曲线...")
    fig, ax = plt.subplots(figsize=(9, 6))
    for label in LABELS:
        ax.plot(all_losses[label], color=COLORS[label], linewidth=1.5,
                label=label, alpha=0.9)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title("LSTM-AE 不同隐藏维度训练损失曲线", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    plt.tight_layout()
    out = OUTPUT_DIR / "loss_curve_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    -> {out}")


def plot_recon_dist(results, scenario_name, n_normal, n_attack):
    """重构误差分布"""
    print(f"  绘制 {scenario_name} 重构误差分布...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    subtitles = [
        f"hidden=32 (F1={results['hidden=32']['best_f1']:.4f})",
        f"hidden=64 (F1={results['hidden=64']['best_f1']:.4f})",
        f"hidden=128 (F1={results['hidden=128']['best_f1']:.4f})",
        f"hidden=256 (F1={results['hidden=256']['best_f1']:.4f})",
    ]
    for ax, label, subtitle in zip(axes.flat, LABELS, subtitles):
        data = results[label]
        scores = data["test_scores"]
        # We need y_test to split - stored separately
        normal_scores = scores[:n_normal]
        attack_scores = scores[n_normal:]

        max_val = max(normal_scores.max(), attack_scores.max())
        bins = np.linspace(0, max_val * 1.05, 50)

        ax.hist(normal_scores, bins=bins, alpha=0.7, label=f"Normal (n={n_normal})",
                color="#2ca02c", edgecolor="white", linewidth=0.3)
        ax.hist(attack_scores, bins=bins, alpha=0.7, label=f"Attack (n={n_attack})",
                color="#d62728", edgecolor="white", linewidth=0.3)

        thr = data["best_thr"]
        ax.axvline(x=thr, color="black", linestyle="--", linewidth=1.2,
                   label=f"Thr={thr:.4f}")
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.set_xlabel("Reconstruction Error", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.2)

    plt.suptitle(f"LSTM-AE 重构误差分布 — {scenario_name}",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = OUTPUT_DIR / f"recon_dist_{scenario_name.lower()}_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    -> {out}")


def plot_roc(results, scenario_name):
    """ROC 曲线"""
    print(f"  绘制 {scenario_name} ROC 曲线...")
    fig, ax = plt.subplots(figsize=(8, 7))
    for label in LABELS:
        data = results[label]
        ax.plot(data["fpr"], data["tpr"],
                label=f"{label} (AUC={data['auc']:.4f})",
                color=COLORS[label], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"LSTM-AE ROC 曲线 — {scenario_name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="lower right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / f"roc_{scenario_name.lower()}_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    -> {out}")


def plot_pr(results, scenario_name, attack_ratio):
    """PR 曲线"""
    print(f"  绘制 {scenario_name} PR 曲线...")
    fig, ax = plt.subplots(figsize=(8, 7))
    for label in LABELS:
        data = results[label]
        ax.plot(data["recall"], data["precision"],
                label=f"{label} (AP={data['ap']:.4f})",
                color=COLORS[label], linewidth=2)
    ax.axhline(y=attack_ratio, color="gray", linestyle="--", linewidth=1, alpha=0.4,
               label=f"Random baseline (AP={attack_ratio:.2f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"LSTM-AE PR 曲线 — {scenario_name}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper right")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUTPUT_DIR / f"pr_{scenario_name.lower()}_hidden_compare.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"    -> {out}")


def main():
    print("=" * 60)
    print("  加载数据...")
    X_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_scan = load_csv_data(DATA_DIR / "scan.csv")
    X_ssh = load_csv_data(DATA_DIR / "ssh_bruteforce.csv")
    input_dim = X_normal.shape[1]
    print(f"  normal: {len(X_normal)}, scan: {len(X_scan)}, ssh: {len(X_ssh)}, dim={input_dim}")

    # 划分训练/测试
    n_normal = len(X_normal)
    n_train = int(n_normal * 0.8)
    idx = np.random.permutation(n_normal)
    X_train = X_normal[idx[:n_train]]
    X_test_normal = X_normal[idx[n_train:]]

    # Scan 测试集
    X_test_scan = np.concatenate([X_test_normal, X_scan], axis=0)
    y_test_scan = np.concatenate([
        np.zeros(len(X_test_normal), dtype=int),
        np.ones(len(X_scan), dtype=int),
    ])

    # SSH 测试集
    X_test_ssh = np.concatenate([X_test_normal, X_ssh], axis=0)
    y_test_ssh = np.concatenate([
        np.zeros(len(X_test_normal), dtype=int),
        np.ones(len(X_ssh), dtype=int),
    ])

    print(f"  训练集(纯正常): {X_train.shape[0]}")
    print(f"  Scan测试集: {len(X_test_scan)} (正常{len(X_test_normal)}, 攻击{len(X_scan)})")
    print(f"  SSH测试集: {len(X_test_ssh)} (正常{len(X_test_normal)}, 攻击{len(X_ssh)})")

    X_train_pp, X_test_scan_pp = preprocess(X_train, X_test_scan)
    _, X_test_ssh_pp = preprocess(X_train, X_test_ssh)

    configs = [
        ("hidden=32", 32),
        ("hidden=64", 64),
        ("hidden=128", 128),
        ("hidden=256", 256),
    ]

    # ==================== 训练 + 记录 loss ====================
    print("\n" + "=" * 60)
    print("  训练 4 个模型并记录损失曲线...")
    all_losses = {}
    for label, hd in configs:
        print(f"    训练 {label} ...", end=" ", flush=True)
        model = LSTMAE(input_dim, hidden_dim=hd, num_layers=1,
                       bottleneck=None, dropout=0.0)
        loss_curve = train_model_with_history(model, X_train_pp, EPOCHS, LR, BATCH_SIZE)
        all_losses[label] = loss_curve
        # 保存模型
        torch.save(model.state_dict(), MODEL_DIR / f"lstmae_{label.replace('=', '_')}.pt")
        print(f"final loss={loss_curve[-1]:.6f}")

    # ==================== 评估 ====================
    print("\n" + "=" * 60)
    print("  评估...")
    scan_results = {}
    ssh_results = {}

    for label, hd in configs:
        print(f"    加载 {label} ...")
        model = LSTMAE(input_dim, hidden_dim=hd, num_layers=1,
                       bottleneck=None, dropout=0.0)
        model_path = MODEL_DIR / f"lstmae_{label.replace('=', '_')}.pt"
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        scan_results[label] = evaluate_scenario(model, X_train_pp, X_test_scan_pp, y_test_scan)
        ssh_results[label] = evaluate_scenario(model, X_train_pp, X_test_ssh_pp, y_test_ssh)
        print(f"      Scan: AUC={scan_results[label]['auc']:.4f}  F1={scan_results[label]['best_f1']:.4f}")
        print(f"      SSH:  AUC={ssh_results[label]['auc']:.4f}  F1={ssh_results[label]['best_f1']:.4f}")

    # ==================== 出图 ====================
    print("\n" + "=" * 60)
    print("  生成图表...")

    # 图1: 训练损失曲线
    plot_loss_curves(all_losses)

    # Scan 三张
    plot_recon_dist(scan_results, "Scan", len(X_test_normal), len(X_scan))
    plot_roc(scan_results, "Scan")
    plot_pr(scan_results, "Scan", len(X_scan) / len(X_test_scan))

    # SSH 三张
    plot_recon_dist(ssh_results, "SSH Brute Force", len(X_test_normal), len(X_ssh))
    plot_roc(ssh_results, "SSH Brute Force")
    plot_pr(ssh_results, "SSH Brute Force", len(X_ssh) / len(X_test_ssh))

    print("\n  全部完成!")


if __name__ == "__main__":
    main()
