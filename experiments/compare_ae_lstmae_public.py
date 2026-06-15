"""AE vs LSTM-AE 公开数据集训练对比：检测三种攻击
训练: CIC-IDS-2017 BENIGN (公开数据集)
测试: CIC-IDS-2017 PortScan / DDoS / DoS Hulk (公开数据集自带攻击)
"""
import csv, json, math, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
CICIDS_DIR = BASE / "MachineLearningCVE"
FEATURE_LIST_FILE = BASE / "feature_list.json"
DEVICE = "cpu"
SEED = 42
EPOCHS = 200
LR = 1e-3
BATCH_SIZE = 256
MAX_TRAIN_BENIGN = 12000
MAX_TEST_BENIGN = 3000
MAX_ATTACK = 3000

torch.manual_seed(SEED)
np.random.seed(SEED)

NAME_MAP = {
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "CWR Flag Count": "CWE Flag Count",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}


def load_features():
    with open(FEATURE_LIST_FILE, "r") as f:
        return json.load(f)


def load_cicids(filepath, target_labels, max_per_label):
    """从CIC-IDS-2017 CSV流式读取指定标签的数据。
    target_labels: dict {标签名: 最大读取条数}
    返回: dict {标签名: np.array}
    """
    features = load_features()
    label_counts = {l: 0 for l in target_labels}
    rows_dict = {l: [] for l in target_labels}
    limits = {l: target_labels[l] for l in target_labels}

    print(f"  读取 {filepath.name} ...", end=" ", flush=True)
    t0 = time.time()

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]

        # 找 Label 列
        label_idx = None
        for i, h in enumerate(headers):
            if h == "Label":
                label_idx = i
                break

        # 列映射
        reverse_map = {v: k for k, v in NAME_MAP.items()}
        col_indices = {}
        for i, h in enumerate(headers):
            if h in features:
                col_indices[h] = i
            elif h in reverse_map and reverse_map[h] in features:
                col_indices[reverse_map[h]] = i

        for row in reader:
            if not row or len(row) < len(headers):
                continue
            label = row[label_idx].strip() if label_idx is not None and label_idx < len(row) else ""
            if label in target_labels and label_counts[label] < limits[label]:
                rows_dict[label].append(row)
                label_counts[label] += 1

            # 全部达到上限则停止
            if all(label_counts[l] >= limits[l] for l in target_labels):
                break

    elapsed = time.time() - t0
    matched = len(col_indices)
    print(f"{elapsed:.1f}s, 特征匹配={matched}/{len(features)}")

    # 构建矩阵
    def build_matrix(rows):
        X = np.zeros((len(rows), len(features)), dtype=np.float32)
        for j, feat in enumerate(features):
            if feat in col_indices:
                idx = col_indices[feat]
                for i, row in enumerate(rows):
                    try:
                        v = float(row[idx])
                        if math.isfinite(v):
                            X[i, j] = v
                    except (ValueError, TypeError):
                        pass
            elif feat == "Protocol":
                X[:, j] = 6.0
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X

    return {l: build_matrix(rows_dict[l]) for l in target_labels}


def preprocess(X_train, X_test):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


# ==================== AE ====================
class AE(nn.Module):
    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(hidden, input_dim))

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==================== LSTM-AE ====================
class LSTMAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=1):
        super().__init__()
        self.lstm_enc = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.lstm_dec = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (h_n, _) = self.lstm_enc(x)
        h_last = h_n[-1]
        h_rep = h_last.unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.lstm_dec(h_rep)
        return self.fc_out(out).squeeze(1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


@torch.no_grad()
def compute_recon_errors(model, X):
    model.eval()
    model.to(DEVICE)
    X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    scores = np.zeros(len(X_tensor), dtype=np.float32)
    bs = 512
    for i in range(0, len(X_tensor), bs):
        batch = X_tensor[i:i + bs]
        recon = model(batch)
        scores[i:i + bs] = torch.mean((recon - batch) ** 2, dim=1).cpu().numpy()
    return scores


def train_model(model, X_train, epochs, lr):
    model.train()
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.MSELoss()
    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tensor),
        batch_size=BATCH_SIZE, shuffle=True
    )
    t0 = time.time()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return time.time() - t0


def evaluate(model, X_train_pp, X_test_pp, y_test):
    train_scores = compute_recon_errors(model, X_train_pp)
    test_scores = compute_recon_errors(model, X_test_pp)
    try:
        auc_val = roc_auc_score(y_test, test_scores)
    except ValueError:
        auc_val = 0.5

    best_f1, best = 0, {}
    for pct in [90, 95, 96, 97, 98, 99, 99.5, 99.9]:
        thr = np.percentile(train_scores, pct)
        pred = (test_scores > thr).astype(int)
        cm = confusion_matrix(y_test, pred)
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = 0
        m = {
            "Accuracy": float(accuracy_score(y_test, pred)),
            "Precision": float(precision_score(y_test, pred, zero_division=0)),
            "Recall": float(recall_score(y_test, pred, zero_division=0)),
            "F1": float(f1_score(y_test, pred, zero_division=0)),
            "FPR": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        }
        if m["F1"] > best_f1:
            best_f1 = m["F1"]
            best = m
    best["AUC"] = float(auc_val)
    return best


def main():
    print("=" * 90)
    print("  AE vs LSTM-AE 公开数据集(CIC-IDS-2017)训练 → 同域检测三种攻击")
    print("=" * 90)

    # ============ 1. 加载训练 BENIGN ============
    print("\n[1/5] 加载训练数据 (CIC-IDS-2017 BENIGN)...")
    portscan_file = CICIDS_DIR / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
    result = load_cicids(portscan_file, {"BENIGN": MAX_TRAIN_BENIGN}, {})
    X_all_benign = result["BENIGN"]
    input_dim = X_all_benign.shape[1]
    print(f"  BENIGN={len(X_all_benign)}, 特征维度={input_dim}")

    # 划分训练/测试正常
    n_train = int(len(X_all_benign) * 0.8)
    idx = np.random.permutation(len(X_all_benign))
    X_train = X_all_benign[idx[:n_train]]
    X_test_benign = X_all_benign[idx[n_train:]]

    # ============ 2. 加载三种攻击 ============
    print("\n[2/5] 加载三种公开数据集攻击...")

    # PortScan (同文件)
    result = load_cicids(portscan_file, {"PortScan": MAX_ATTACK}, {})
    X_portscan = result["PortScan"]
    print(f"  PortScan: {len(X_portscan)}")

    # DDoS
    ddos_file = CICIDS_DIR / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    result = load_cicids(ddos_file, {"DDoS": MAX_ATTACK}, {})
    X_ddos = result["DDoS"]
    print(f"  DDoS: {len(X_ddos)}")

    # DoS Hulk
    wed_file = CICIDS_DIR / "Wednesday-workingHours.pcap_ISCX.csv"
    result = load_cicids(wed_file, {"DoS Hulk": MAX_ATTACK}, {})
    X_dos_hulk = result["DoS Hulk"]
    print(f"  DoS Hulk: {len(X_dos_hulk)}")

    # ============ 3. 标准化 ============
    print("\n[3/5] 标准化...")
    X_train_pp, _ = preprocess(X_train, X_train)
    print(f"  训练集: {X_train_pp.shape[0]} 条")

    # ============ 4. 训练 ============
    print(f"\n[4/5] 训练模型 (epochs={EPOCHS}, lr={LR})...")

    print("  训练 AE (77→64→77)...")
    ae = AE(input_dim, hidden=64)
    t_ae = train_model(ae, X_train_pp, EPOCHS, LR)
    print(f"    AE 完成: {t_ae:.1f}s, params={ae.count_params():,}")

    print("  训练 LSTM-AE (77→256, 1层)...")
    lstmae = LSTMAE(input_dim, hidden_dim=256, num_layers=1)
    t_lstm = train_model(lstmae, X_train_pp, EPOCHS, LR)
    print(f"    LSTM-AE 完成: {t_lstm:.1f}s, params={lstmae.count_params():,}")

    # ============ 5. 评估 ============
    print(f"\n[5/5] 评估三种攻击检测效果...")

    attacks = [
        ("PortScan", X_portscan),
        ("DDoS", X_ddos),
        ("DoS Hulk", X_dos_hulk),
    ]

    # 每个攻击用所有测试正常 + 对应攻击
    json_results = []
    table_results = []
    for atk_name, X_attack in attacks:
        n_normal = min(len(X_test_benign), MAX_TEST_BENIGN)
        n_attack = min(len(X_attack), MAX_ATTACK)
        X_test = np.concatenate([X_test_benign[:n_normal], X_attack[:n_attack]], axis=0)
        y_test = np.concatenate([np.zeros(n_normal), np.ones(n_attack)])
        _, X_test_pp = preprocess(X_train, X_test)

        ae_m = evaluate(ae, X_train_pp, X_test_pp, y_test)
        lstm_m = evaluate(lstmae, X_train_pp, X_test_pp, y_test)

        print(f"\n  [{atk_name}] 正常{n_normal} + 攻击{n_attack}")
        print(f"    AE:       Acc={ae_m['Accuracy']:.4f}  Prec={ae_m['Precision']:.4f}  "
              f"Recall={ae_m['Recall']:.4f}  F1={ae_m['F1']:.4f}  AUC={ae_m['AUC']:.4f}  FPR={ae_m['FPR']:.4f}")
        print(f"    LSTM-AE:  Acc={lstm_m['Accuracy']:.4f}  Prec={lstm_m['Precision']:.4f}  "
              f"Recall={lstm_m['Recall']:.4f}  F1={lstm_m['F1']:.4f}  AUC={lstm_m['AUC']:.4f}  FPR={lstm_m['FPR']:.4f}")

        table_results.append((atk_name, n_normal, n_attack, ae_m, lstm_m))

    # ============ 汇总表格 ============
    print("\n" + "=" * 100)
    print("  汇总: AE vs LSTM-AE 公开数据集训练 → 三种攻击检测 (同域)")
    print("=" * 100)
    print()
    print("| 攻击类型 | 模型 | Acc | Prec | Recall | F1 | AUC | FPR | 参数量 |")
    print("|---|---|---|---|---|---|---|---|---|")

    for atk_name, n_normal, n_attack, ae_m, lstm_m in table_results:
        print(f"| {atk_name} | AE | {ae_m['Accuracy']:.4f} | {ae_m['Precision']:.4f} | "
              f"{ae_m['Recall']:.4f} | {ae_m['F1']:.4f} | {ae_m['AUC']:.4f} | "
              f"{ae_m['FPR']:.4f} | {ae.count_params():,} |")
        print(f"|  | LSTM-AE | {lstm_m['Accuracy']:.4f} | {lstm_m['Precision']:.4f} | "
              f"{lstm_m['Recall']:.4f} | {lstm_m['F1']:.4f} | {lstm_m['AUC']:.4f} | "
              f"{lstm_m['FPR']:.4f} | {lstmae.count_params():,} |")

    print()
    print(f"  训练数据: CIC-IDS-2017 BENIGN ({X_train.shape[0]} 条)")
    print(f"  测试数据: CIC-IDS-2017 BENIGN ({MAX_TEST_BENIGN} 条) + 三种CICIDS攻击")
    print(f"  AE: {ae.count_params():,} 参数 | LSTM-AE: {lstmae.count_params():,} 参数")
    print(f"  Epochs: {EPOCHS} | LR: {LR} | Seed: {SEED}")
    print()

    # 保存 JSON
    for atk_name, n_normal, n_attack, ae_m, lstm_m in table_results:
        for model_name, model_obj, metrics in [
            ("AE", ae, ae_m),
            ("LSTM-AE", lstmae, lstm_m),
        ]:
            json_results.append({
                "scenario": atk_name,
                "model": model_name,
                "test_normal": n_normal,
                "test_attack": n_attack,
                "params": model_obj.count_params(),
                **metrics,
            })

    output = {
        "experiment": "AE vs LSTM-AE 公开数据集训练→同域三种攻击检测",
        "training": f"CIC-IDS-2017 BENIGN ({X_train.shape[0]}条)",
        "test": f"每种攻击: BENIGN({MAX_TEST_BENIGN}条) + 对应攻击(最多{MAX_ATTACK}条)",
        "config": {"epochs": EPOCHS, "lr": LR, "batch_size": BATCH_SIZE, "seed": SEED},
        "results": json_results,
    }
    json_path = BASE / "ae_vs_lstmae_public_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"结果已保存: {json_path}")


if __name__ == "__main__":
    main()
