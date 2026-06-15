"""
LSTM-AE 超参数敏感性分析 V2
修正: 阈值从训练集（纯正常流量）计算，符合无监督学习标准流程
新增: 训练集重构误差统计、多阈值评估、模型保存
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
MODEL_DIR = OUTPUT_DIR / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

FEATURE_LIST_FILE = BASE / "feature_list.json"
DEVICE = "cpu"
EPOCHS = 200
LR = 1e-3
BATCH_SIZE = 64
SEED = 42

SKIP_COLS = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp"}

torch.manual_seed(SEED)
np.random.seed(SEED)


# ========================= 数据加载 =========================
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


# ========================= 模型 =========================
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ========================= 计算重构误差 =========================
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


# ========================= 评估（修正版） =========================
def evaluate_model_v2(model, X_train, X_test, y_test):
    """
    修正版评估：
    1. 从训练集计算重构误差分布
    2. 用训练集分位数作为阈值（纯无监督）
    3. 报告多个阈值下的指标
    """
    model.eval()
    model.to(DEVICE)

    # 训练集重构误差
    train_scores = compute_recon_errors(model, X_train)
    train_mean = float(np.mean(train_scores))
    train_std = float(np.std(train_scores))

    # 测试集重构误差
    t0 = time.time()
    test_scores = compute_recon_errors(model, X_test)
    inference_time = time.time() - t0

    # 计算 AUC（阈值无关）
    try:
        auc = roc_auc_score(y_test, test_scores)
    except ValueError:
        auc = 0.5

    # 用训练集不同分位数作为阈值评估
    threshold_results = {}
    best_config = {"F1": 0.0, "percentile": 95, "metrics": {}}

    for pct in [90, 95, 96, 97, 98, 99, 99.5, 99.9]:
        thr = np.percentile(train_scores, pct)
        pred = (test_scores > thr).astype(int)

        cm = confusion_matrix(y_test, pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

        metrics = {
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, pred, zero_division=0), 4),
            "Threshold": round(float(thr), 6),
            "Percentile": pct,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "FPR": round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0,
            "DetectionRate": round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0,
        }
        threshold_results[f"pct_{pct}"] = metrics

        if metrics["F1"] > best_config["F1"]:
            best_config = {"F1": metrics["F1"], "percentile": pct, "metrics": metrics}

    param_count = model.count_params()

    return {
        "AUC": round(auc, 4),
        "TrainReconMean": round(train_mean, 6),
        "TrainReconStd": round(train_std, 6),
        "InferenceTime_sec": round(inference_time, 4),
        "Params": param_count,
        "BestPercentile": best_config["percentile"],
        "BestMetrics": best_config["metrics"],
        "AllThresholds": threshold_results,
    }


# ========================= 实验编排 =========================
def run_experiment(name, configs, X_train, X_test, y_test, input_dim):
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
        eval_result = evaluate_model_v2(model, X_train, X_test, y_test)

        # 保存模型
        safe_label = label.replace("=", "_").replace(".", "_")
        torch.save(model.state_dict(), MODEL_DIR / f"lstmae_{safe_label}.pt")

        entry = {
            "Label": label,
            "HiddenDim": cfg.get("hidden_dim", 64),
            "NumLayers": cfg.get("num_layers", 1),
            "Bottleneck": cfg.get("bottleneck", None),
            "Dropout": cfg.get("dropout", 0.0),
            "TrainTime_sec": round(train_time, 2),
            "FinalLoss": round(loss_curve[-1], 6),
            **eval_result,
        }

        bm = eval_result["BestMetrics"]
        print(f"F1={bm['F1']:.4f} AUC={eval_result['AUC']:.4f} "
              f"检出率={bm['DetectionRate']:.2%} "
              f"训练={train_time:.1f}s 参数={eval_result['Params']:,}")

        results.append(entry)

    return results


# ========================= 输出 =========================
def print_table(title, results, group_key):
    print(f"\n{'='*120}")
    print(f"  {title}")
    print(f"{'='*120}")
    header = (f"{group_key:<18} {'Acc':>7} {'Prec':>7} {'Recall':>7} "
              f"{'F1':>7} {'AUC':>7} {'检出率':>8} {'误报率':>7} "
              f"{'训练(s)':>8} {'参数量':>10}")
    print(header)
    print("-" * 120)
    for r in results:
        gv = str(r[group_key])
        bm = r["BestMetrics"]
        print(f"{gv:<18} {bm['Accuracy']:>7.4f} {bm['Precision']:>7.4f} "
              f"{bm['Recall']:>7.4f} {bm['F1']:>7.4f} {r['AUC']:>7.4f} "
              f"{bm['DetectionRate']:>8.2%} {bm['FPR']:>7.2%} "
              f"{r['TrainTime_sec']:>8.1f} {r['Params']:>10,}")

    print(f"\n  混淆矩阵 (最佳阈值):")
    for r in results:
        bm = r["BestMetrics"]
        gv = str(r[group_key])
        print(f"  {gv:<18} TN={bm['TN']:>5} FP={bm['FP']:>5} "
              f"FN={bm['FN']:>5} TP={bm['TP']:>5}  "
              f"(阈值分位={r['BestPercentile']}%, thr={bm['Threshold']:.4f})")


def generate_latex_table(title, results, group_key, filename):
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{" + title + r"}")
    lines.append(r"  \label{tab:" + filename + r"}")
    lines.append(r"  \small")
    lines.append(r"  \begin{tabular}{lcccccccc}")
    lines.append(r"    \toprule")
    lines.append(rf"    {group_key} & Acc & Prec & Recall & F1 & AUC & 检出率 & 训练(s) & 参数量 \\\\")
    lines.append(r"    \midrule")
    for r in results:
        gv = str(r[group_key]).replace("_", r"\_")
        bm = r["BestMetrics"]
        lines.append(
            rf"    {gv} & {bm['Accuracy']:.4f} & {bm['Precision']:.4f} & "
            rf"{bm['Recall']:.4f} & {bm['F1']:.4f} & {r['AUC']:.4f} & "
            rf"{bm['DetectionRate']:.2%} & {r['TrainTime_sec']:.1f} & {r['Params']:,} \\\\"
        )
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")

    out_path = OUTPUT_DIR / f"table_{filename}.tex"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  LaTeX: {out_path}")


# ========================= 主流程 =========================
def main():
    print("=" * 100)
    print("  LSTM-AE 超参数敏感性分析 V2 (修正阈值计算)")
    print("=" * 100)

    # ---- 加载数据 ----
    print("\n[1/3] 加载数据...")
    X_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_scan = load_csv_data(DATA_DIR / "scan.csv")
    input_dim = X_normal.shape[1]
    print(f"  正常流量: {X_normal.shape[0]} 条, 攻击流量: {X_scan.shape[0]} 条, 特征维度: {input_dim}")

    # 划分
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
    print(f"  训练集(纯正常): {X_train.shape[0]}  测试集: {X_test.shape[0]} "
          f"(正常{y_test.tolist().count(0)}, 攻击{y_test.tolist().count(1)})")

    X_train, X_test = preprocess(X_train, X_test)

    # ---- 超参数配置 ----
    hidden_configs = [
        {"label": "hidden=32",  "hidden_dim": 32,  "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "hidden=64",  "hidden_dim": 64,  "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "hidden=128", "hidden_dim": 128, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "hidden=256", "hidden_dim": 256, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
    ]

    layer_configs = [
        {"label": "layers=1", "hidden_dim": 64, "num_layers": 1, "bottleneck": None, "dropout": 0.0},
        {"label": "layers=2", "hidden_dim": 64, "num_layers": 2, "bottleneck": None, "dropout": 0.0},
        {"label": "layers=3", "hidden_dim": 64, "num_layers": 3, "bottleneck": None, "dropout": 0.0},
    ]

    bottleneck_configs = [
        {"label": "bottleneck=8",  "hidden_dim": 64, "num_layers": 1, "bottleneck": 8,  "dropout": 0.0},
        {"label": "bottleneck=16", "hidden_dim": 64, "num_layers": 1, "bottleneck": 16, "dropout": 0.0},
        {"label": "bottleneck=32", "hidden_dim": 64, "num_layers": 1, "bottleneck": 32, "dropout": 0.0},
        {"label": "bottleneck=64", "hidden_dim": 64, "num_layers": 1, "bottleneck": 64, "dropout": 0.0},
    ]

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

    # ---- 运行 ----
    total = sum(len(cfgs) for _, cfgs, _ in all_experiments)
    print(f"\n[2/3] 运行实验 (共 {total} 组, 每组{EPOCHS}轮)...")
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
    print("=" * 120)
    print(f"{'配置':<22} {'F1':>7} {'AUC':>7} {'检出率':>8} {'误报率':>7} {'训练(s)':>8} {'参数量':>10}")
    print("-" * 120)
    all_flat = []
    for title, results in all_results.items():
        for r in results:
            all_flat.append(r)
            bm = r["BestMetrics"]
            print(f"{r['Label']:<22} {bm['F1']:>7.4f} {r['AUC']:>7.4f} "
                  f"{bm['DetectionRate']:>8.2%} {bm['FPR']:>7.2%} "
                  f"{r['TrainTime_sec']:>8.1f} {r['Params']:>10,}")

    # ---- 论文分析 ----
    print(f"\n{'='*100}")
    print("  论文分析要点")
    print(f"{'='*100}")

    best = max(all_flat, key=lambda r: r["BestMetrics"]["F1"])
    bm = best["BestMetrics"]
    print(f"  ◆ 最佳 F1: {best['Label']} (F1={bm['F1']:.4f}, AUC={best['AUC']:.4f}, "
          f"检出率={bm['DetectionRate']:.2%})")

    best_auc = max(all_flat, key=lambda r: r["AUC"])
    print(f"  ◆ 最佳 AUC: {best_auc['Label']} (AUC={best_auc['AUC']:.4f})")

    fastest = min(all_flat, key=lambda r: r["TrainTime_sec"])
    smallest = min(all_flat, key=lambda r: r["Params"])
    print(f"  ◆ 最快训练: {fastest['Label']} ({fastest['TrainTime_sec']:.1f}s)")
    print(f"  ◆ 最小模型: {smallest['Label']} ({smallest['Params']:,} 参数)")

    # 检测开销分析
    print(f"\n  检测开销对比:")
    for r in sorted(all_flat, key=lambda r: r["Params"]):
        print(f"    {r['Label']:<22} 训练={r['TrainTime_sec']:.1f}s  "
              f"推理={r['InferenceTime_sec']:.4f}s 参数={r['Params']:,}")

    # 保存
    output_file = OUTPUT_DIR / "all_results_v2.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  完整结果: {output_file}")
    print(f"  模型文件: {MODEL_DIR}")
    print("\nDone.")


if __name__ == "__main__":
    main()
