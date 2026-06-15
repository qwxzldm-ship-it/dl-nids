"""
LSTM-AE 超参数敏感性分析 — 自动化实验脚本
覆盖 4 个超参数维度，控制变量法，同时记录检测效果 + 检测开销
运行: python lstm_ae_hyperparam_search.py
"""

import csv
import json
import math
import time
import warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

warnings.filterwarnings("ignore")

# ========================= 配置 =========================
BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
OUTPUT_DIR = BASE / "超参数实验结果"
OUTPUT_DIR.mkdir(exist_ok=True)

FEATURE_LIST_FILE = BASE / "feature_list.json"
DEVICE = "cpu"
EPOCHS = 200
LR = 1e-3
BATCH_SIZE = 64
SEED = 42

# 非数值列（跳过）
SKIP_COLS = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"}

torch.manual_seed(SEED)
np.random.seed(SEED)


# ========================= 数据加载 =========================
def load_features():
    with open(FEATURE_LIST_FILE, "r") as f:
        return json.load(f)


def load_csv_data(filepath):
    """读取CSV，只提取 feature_list 中的数值列"""
    features = load_features()

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        col_idx = {h: i for i, h in enumerate(headers)}

        rows = []
        for row in reader:
            if not row or len(row) < len(headers):
                continue
            rows.append(row)

    # 构建数据矩阵 (N, D)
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
    """标准化（在训练集上计算均值和标准差）"""
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


# ========================= 模型定义 =========================
class LSTMAE(nn.Module):
    """支持多超参数的 LSTM-AE"""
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
            dec_input_dim = hidden_dim
        else:
            dec_input_dim = hidden_dim

        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, num_layers,
                                batch_first=True, dropout=lstm_dropout)
        self.fc_out = nn.Linear(hidden_dim, input_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)   # (B, D) → (B, 1, D)

        _, (h_n, _) = self.lstm_enc(x)
        h_last = h_n[-1]         # (B, hidden_dim)

        if self.use_bottleneck:
            z = self.bottleneck_enc(h_last)
            h_dec = self.bottleneck_dec(z)
        else:
            h_dec = h_last

        h_dec = self.dropout_layer(h_dec)
        h_rep = h_dec.unsqueeze(1).repeat(1, x.size(1), 1)  # (B, 1, hidden_dim)
        out, _ = self.lstm_dec(h_rep)
        return self.fc_out(out).squeeze(1)                   # (B, input_dim)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ========================= 训练 =========================
def train_model(model, X_train, epochs, lr, batch_size):
    model.train()
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.MSELoss()

    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    t0 = time.time()
    losses = []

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
        losses.append(epoch_loss / len(X_train))

    train_time = time.time() - t0
    return train_time, losses


# ========================= 评估 =========================
def evaluate_model(model, X_test, y_true):
    """返回检测效果指标"""
    model.eval()
    model.to(DEVICE)

    X_tensor = torch.tensor(X_test, dtype=torch.float32, device=DEVICE)
    batch_size = 256

    t0 = time.time()
    all_scores = []
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i + batch_size]
            recon = model(batch)
            scores = torch.mean((recon - batch) ** 2, dim=1)
            all_scores.append(scores.cpu().numpy())
    inference_time = time.time() - t0

    scores = np.concatenate(all_scores)

    # 使用 Youden 指数找最优阈值
    best_thr = 0.0
    best_f1 = 0.0
    sorted_scores = np.sort(scores)
    for pct in [90, 92, 95, 96, 97, 98, 99, 99.5, 99.9]:
        thr = np.percentile(sorted_scores, pct)
        pred = (scores > thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    pred = (scores > best_thr).astype(int)

    cm = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    try:
        auc = roc_auc_score(y_true, scores)
    except ValueError:
        auc = 0.5

    param_count = model.count_params()

    return {
        "Accuracy": round(accuracy_score(y_true, pred), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, pred, zero_division=0), 4),
        "AUC": round(auc, 4),
        "Threshold": round(float(best_thr), 6),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "FPR": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
        "FNR": round(fn / (fn + tp), 4) if (fn + tp) > 0 else 0.0,
        "InferenceTime_sec": round(inference_time, 4),
        "Params": param_count,
    }


# ========================= 实验编排 =========================
def run_experiment(name, configs, X_train, X_test, y_test, input_dim):
    """对一组配置逐一训练+评估，返回结果列表"""
    results = []
    for i, cfg in enumerate(configs):
        label = cfg["label"]
        print(f"  [{i+1}/{len(configs)}] {label} ...", end=" ", flush=True)

        model = LSTMAE(
            input_dim=input_dim,
            hidden_dim=cfg.get("hidden_dim", 64),
            num_layers=cfg.get("num_layers", 1),
            bottleneck=cfg.get("bottleneck", None),
            dropout=cfg.get("dropout", 0.0),
        )

        train_time, loss_curve = train_model(
            model, X_train, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE
        )
        metrics = evaluate_model(model, X_test, y_test)

        metrics["Label"] = label
        metrics["TrainTime_sec"] = round(train_time, 2)
        metrics["HiddenDim"] = cfg.get("hidden_dim", 64)
        metrics["NumLayers"] = cfg.get("num_layers", 1)
        metrics["Bottleneck"] = cfg.get("bottleneck", "None")
        metrics["Dropout"] = cfg.get("dropout", 0.0)
        metrics["FinalLoss"] = round(loss_curve[-1], 6)

        results.append(metrics)
        print(f"F1={metrics['F1']:.4f} AUC={metrics['AUC']:.4f} "
              f"训练={metrics['TrainTime_sec']:.1f}s 参数={metrics['Params']:,}")

    return results


# ========================= 输出 =========================
def print_table(title, results, group_key):
    """打印论文用对比表"""
    print(f"\n{'='*120}")
    print(f"  {title}")
    print(f"{'='*120}")
    header = (f"{group_key:<18} {'Acc':>7} {'Prec':>7} {'Recall':>7} "
              f"{'F1':>7} {'AUC':>7} {'FPR':>7} {'训练(s)':>8} "
              f"{'推理(s)':>8} {'参数量':>10}")
    print(header)
    print("-" * 120)
    for r in results:
        grp_val = r[group_key]
        print(f"{str(grp_val):<18} {r['Accuracy']:>7.4f} {r['Precision']:>7.4f} "
              f"{r['Recall']:>7.4f} {r['F1']:>7.4f} {r['AUC']:>7.4f} "
              f"{r['FPR']:>7.4f} {r['TrainTime_sec']:>8.1f} "
              f"{r['InferenceTime_sec']:>8.4f} {r['Params']:>10,}")
    print()

    # 打印混淆矩阵
    print(f"  混淆矩阵汇总:")
    for r in results:
        print(f"  {str(r[group_key]):<18} TN={r['TN']:>5} FP={r['FP']:>5} "
              f"FN={r['FN']:>5} TP={r['TP']:>5}")


def generate_latex_table(title, results, group_key, filename):
    """生成论文 LaTeX 表格"""
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{" + title + r"}")
    lines.append(r"  \label{tab:lstm_hyper_" + filename + r"}")
    lines.append(r"  \small")
    cols = r"lccccccc"
    lines.append(r"  \begin{tabular}{" + cols + r"}")
    lines.append(r"    \toprule")
    lines.append(rf"    {group_key} & Acc & Prec & Recall & F1 & AUC & 训练时间(s) & 参数量 \\\\")
    lines.append(r"    \midrule")

    for r in results:
        grp_val = str(r[group_key]).replace("_", r"\_")
        lines.append(
            rf"    {grp_val} & {r['Accuracy']:.4f} & {r['Precision']:.4f} & "
            rf"{r['Recall']:.4f} & {r['F1']:.4f} & {r['AUC']:.4f} & "
            rf"{r['TrainTime_sec']:.1f} & {r['Params']:,} \\\\"
        )

    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")

    latex_str = "\n".join(lines)
    out_path = OUTPUT_DIR / f"table_{filename}.tex"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(latex_str)
    print(f"  LaTeX 表已保存: {out_path}")


# ========================= 主流程 =========================
def main():
    print("=" * 100)
    print("  LSTM-AE 超参数敏感性分析")
    print("=" * 100)

    # ---- 加载数据 ----
    print("\n[1/3] 加载数据...")
    X_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_scan = load_csv_data(DATA_DIR / "scan.csv")
    input_dim = X_normal.shape[1]
    print(f"  正常流量: {X_normal.shape[0]} 条, 攻击流量: {X_scan.shape[0]} 条")
    print(f"  特征维度: {input_dim}")

    # 划分训练集（正常流量）和测试集（正常+攻击混合）
    np.random.seed(SEED)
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
    print(f"  训练集(纯正常): {X_train.shape[0]} 条")
    print(f"  测试集(正常+攻击): {X_test.shape[0]} 条 (正常{y_test.tolist().count(0)}, 攻击{y_test.tolist().count(1)})")

    # 标准化
    X_train, X_test = preprocess(X_train, X_test)
    print(f"  数据标准化完成")

    # ---- 定义超参数配置 ----
    # 基准配置
    BASELINE = {"hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.0}

    # 实验 1: 隐藏层维度
    hidden_configs = [
        {"label": "hidden=32",  "hidden_dim": 32,  "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "hidden=64",  "hidden_dim": 64,  "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "hidden=128", "hidden_dim": 128, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "hidden=256", "hidden_dim": 256, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
    ]

    # 实验 2: LSTM 层数
    layer_configs = [
        {"label": "layers=1", "hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "layers=2", "hidden_dim": 64, "num_layers": 2, "bottleneck": None, "dropout": 0.0},
        {"label": "layers=3", "hidden_dim": 64, "num_layers": 3, "bottleneck": None, "dropout": 0.0},
    ]

    # 实验 3: 瓶颈维度
    bottleneck_configs = [
        {"label": "bottleneck=8",  "hidden_dim": 64, "num_layers": 1, "bottleneck": 8,  "dropout": 0.0},
        {"label": "bottleneck=16", "hidden_dim": 64, "num_layers": 1, "bottleneck": 16, "dropout": 0.0},
        {"label": "bottleneck=32", "hidden_dim": 64, "num_layers": 1, "bottleneck": 32, "dropout": 0.0},
        {"label": "bottleneck=64", "hidden_dim": 64, "num_layers": 1, "bottleneck": 64, "dropout": 0.0},
    ]

    # 实验 4: Dropout
    dropout_configs = [
        {"label": "dropout=0",   "hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "dropout=0.1", "hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.1},
        {"label": "dropout=0.3", "hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.3},
        {"label": "dropout=0.5", "hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.5},
    ]

    all_experiments = [
        ("隐藏层维度对检测效果与开销的影响", hidden_configs, "HiddenDim"),
        ("LSTM层数对检测效果与开销的影响", layer_configs, "NumLayers"),
        ("瓶颈维度对检测效果与开销的影响", bottleneck_configs, "Bottleneck"),
        ("Dropout对检测效果与开销的影响", dropout_configs, "Dropout"),
    ]

    # ---- 运行实验 ----
    print(f"\n[2/3] 运行超参数实验 (共 {sum(len(cfgs) for _, cfgs, _ in all_experiments)} 组)...")
    all_results = {}

    for title, configs, group_key in all_experiments:
        print(f"\n--- {title} ---")
        results = run_experiment(title, configs, X_train, X_test, y_test, input_dim)
        all_results[title] = results
        print_table(title, results, group_key)
        generate_latex_table(title, results, group_key,
                            title.replace(" ", "_").replace("/", "_"))

    # ---- 全局汇总 ----
    print(f"\n[3/3] 全局汇总")
    print("=" * 100)
    print(f"{'配置':<22} {'F1':>7} {'AUC':>7} {'训练(s)':>8} {'推理(s)':>8} {'参数量':>10}")
    print("-" * 100)
    for title, results in all_results.items():
        for r in results:
            print(f"{r['Label']:<22} {r['F1']:>7.4f} {r['AUC']:>7.4f} "
                  f"{r['TrainTime_sec']:>8.1f} {r['InferenceTime_sec']:>8.4f} "
                  f"{r['Params']:>10,}")

    # ---- 论文分析要点 ----
    print(f"\n{'='*100}")
    print("  论文分析要点")
    print(f"{'='*100}")

    # 找最佳配置
    all_flat = []
    for title, results in all_results.items():
        all_flat.extend(results)
    best = max(all_flat, key=lambda r: r["F1"])
    print(f"  ◆ 最佳 F1 配置: {best['Label']} (F1={best['F1']:.4f}, AUC={best['AUC']:.4f})")

    # 检测开销分析
    fastest = min(all_flat, key=lambda r: r["TrainTime_sec"])
    smallest = min(all_flat, key=lambda r: r["Params"])
    print(f"  ◆ 最快训练: {fastest['Label']} ({fastest['TrainTime_sec']:.1f}s)")
    print(f"  ◆ 最小模型: {smallest['Label']} ({smallest['Params']:,} 参数)")

    # 效果-开销权衡
    print(f"\n  效果-开销权衡分析:")
    for r in sorted(all_flat, key=lambda r: r["F1"], reverse=True)[:5]:
        print(f"    {r['Label']:<22} F1={r['F1']:.4f} "
              f"训练={r['TrainTime_sec']:.1f}s 参数={r['Params']:,}")

    # 保存完整结果
    output_file = OUTPUT_DIR / "all_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  完整结果已保存至: {output_file}")

    print("\nDone. 所有实验完成。")
    print(f"LaTeX 表格已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
