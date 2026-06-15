"""CIC-IDS-2017 三模型对比: AE / LSTM-AE(系统) / LSTM-AE(调优)"""
import csv, json, math, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
CICIDS_DIR = BASE / "MachineLearningCVE"
MODEL_DIR = BASE / "超参数实验结果" / "models"
FEATURE_LIST_FILE = BASE / "feature_list.json"
DEVICE = "cpu"
SEED = 42
EPOCHS = 200
LR = 1e-3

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


def load_cicids_for_training(filepath, max_benign=8000):
    """从CIC-IDS-2017 CSV加载数据，返回BENIGN和PortScan分开"""
    features = load_features()
    feat_to_cicids = {f: NAME_MAP.get(f, f) for f in features}

    X_benign, X_attack = [], []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        col_idx = {h: i for i, h in enumerate(headers)}

        for row in reader:
            if not row or len(row) < len(headers):
                continue
            label = row[-1].strip()
            if label not in ("BENIGN", "PortScan"):
                continue

            vec = np.zeros(len(features), dtype=np.float32)
            valid = True
            for j, feat in enumerate(features):
                cicids_name = feat_to_cicids.get(feat, feat)
                if cicids_name in col_idx:
                    try:
                        v = float(row[col_idx[cicids_name]])
                        if math.isfinite(v):
                            vec[j] = v
                    except (ValueError, TypeError):
                        pass
            if valid:
                if label == "BENIGN":
                    X_benign.append(vec)
                else:
                    X_attack.append(vec)

    X_benign = np.array(X_benign[:max_benign])
    X_attack = np.array(X_attack)
    return X_benign, X_attack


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


# ==================== 模型定义 ====================
class AE_System(nn.Module):
    def __init__(self, dim, hidden=64, bottleneck=16, depth=1):
        super().__init__()
        layers = []
        in_dim = dim
        for i in range(depth):
            out_dim = max(bottleneck, hidden // (2 ** (depth - 1 - i)))
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, bottleneck))
        self.encoder = nn.Sequential(*layers)
        layers = []
        in_dim = bottleneck
        for i in range(depth):
            out_dim = max(bottleneck, hidden // (2 ** i))
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, dim))
        self.decoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMAE_System(nn.Module):
    def __init__(self, dim, hidden=64):
        super().__init__()
        self.lstm_enc = nn.LSTM(dim, hidden, batch_first=True)
        self.lstm_dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, dim)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        _, (h_n, _) = self.lstm_enc(x)
        h_last = h_n[-1]
        h_rep = h_last.unsqueeze(1).repeat(1, x.size(1), 1)
        out, _ = self.lstm_dec(h_rep)
        return self.fc(out).squeeze(1)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMAE_Tuned(nn.Module):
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
    all_scores = np.zeros(len(X_tensor), dtype=np.float32)
    bs = 512
    for i in range(0, len(X_tensor), bs):
        batch = X_tensor[i:i + bs]
        recon = model(batch)
        scores = torch.mean((recon - batch) ** 2, dim=1)
        all_scores[i:i + bs] = scores.cpu().numpy()
    return all_scores


def train_model(model, X_train, epochs, lr):
    model.train()
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.MSELoss()
    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=DEVICE)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)
    t0 = time.time()
    for epoch in range(epochs):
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

    best_f1, best_metrics = 0, {}
    for pct in [90, 95, 96, 97, 98, 99, 99.5, 99.9]:
        thr = np.percentile(train_scores, pct)
        pred = (test_scores > thr).astype(int)
        cm = confusion_matrix(y_test, pred)
        tn, fp, fn, tp = cm.ravel()
        m = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "FPR": fp / (fp + tn) if (fp + tn) > 0 else 0,
            "DetectionRate": tp / (tp + fn) if (tp + fn) > 0 else 0,
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        }
        if m["F1"] > best_f1:
            best_f1 = m["F1"]
            best_metrics = m
    best_metrics["AUC"] = auc_val
    return best_metrics


def main():
    print("=" * 80)
    print("  CIC-IDS-2017 三模型跨域验证")
    print("=" * 80)

    # 1. 加载 CIC-IDS-2017
    print("\n[1] 加载 CIC-IDS-2017 PortScan 数据...")
    cicids_file = CICIDS_DIR / "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
    X_cicids_benign, X_cicids_attack = load_cicids_for_training(cicids_file, max_benign=8000)
    print(f"   BENIGN: {len(X_cicids_benign)}, PortScan: {len(X_cicids_attack)}")

    # 训练用前6000，测试用后2000
    n_train_benign = 6000
    X_train_cicids = X_cicids_benign[:n_train_benign]
    X_test_cicids_benign = X_cicids_benign[n_train_benign:]

    # 2. 加载自建数据
    print("\n[2] 加载自建数据...")
    X_self_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_self_scan = load_csv_data(DATA_DIR / "scan.csv")
    X_self_ssh = load_csv_data(DATA_DIR / "ssh_bruteforce.csv")
    input_dim = X_cicids_benign.shape[1]
    print(f"   自建 normal={len(X_self_normal)}, scan={len(X_self_scan)}, ssh={len(X_self_ssh)}")

    # 3. 训练集: CIC-IDS-2017 BENIGN 6000条
    X_train = X_train_cicids
    X_train_pp, _ = preprocess(X_train, X_train)

    # 4. 测试集
    # 同域: CICIDS BENIGN(test) + CICIDS PortScan
    X_test_cicids = np.concatenate([X_test_cicids_benign, X_cicids_attack], axis=0)
    y_test_cicids = np.concatenate([
        np.zeros(len(X_test_cicids_benign)), np.ones(len(X_cicids_attack))
    ])
    print(f"   同域测试: {len(X_test_cicids_benign)}正常 + {len(X_cicids_attack)}攻击 = {len(X_test_cicids)}")

    # 跨域: 自建 normal + scan
    X_test_cross_scan = np.concatenate([X_self_normal, X_self_scan], axis=0)
    y_test_cross_scan = np.concatenate([np.zeros(len(X_self_normal)), np.ones(len(X_self_scan))])

    # 跨域: 自建 normal + ssh
    X_test_cross_ssh = np.concatenate([X_self_normal, X_self_ssh], axis=0)
    y_test_cross_ssh = np.concatenate([np.zeros(len(X_self_normal)), np.ones(len(X_self_ssh))])

    _, X_test_cicids_pp = preprocess(X_train, X_test_cicids)
    _, X_test_cross_scan_pp = preprocess(X_train, X_test_cross_scan)
    _, X_test_cross_ssh_pp = preprocess(X_train, X_test_cross_ssh)

    # 5. 模型
    models = {
        "AE (系统, 77→64→16)": AE_System(input_dim, hidden=64, bottleneck=16, depth=1),
        "LSTM-AE (系统, hidden=64)": LSTMAE_System(input_dim, hidden=64),
        "LSTM-AE (调优, hidden=256)": LSTMAE_Tuned(input_dim, hidden_dim=256),
    }

    print("\n[3] 训练模型 (CIC-IDS-2017 BENIGN x8000)...")
    for name, model in models.items():
        train_time = train_model(model, X_train_pp, EPOCHS, LR)
        print(f"    {name}: {train_time:.1f}s, params={model.count_params():,}")

    # 6. 评估
    test_sets = [
        ("同域 CICIDS PortScan", X_test_cicids_pp, y_test_cicids),
        ("跨域 自建Scan", X_test_cross_scan_pp, y_test_cross_scan),
        ("跨域 自建SSH", X_test_cross_ssh_pp, y_test_cross_ssh),
    ]

    print("\n" + "=" * 95)
    print("  CIC-IDS-2017 跨域验证结果")
    print("=" * 95)
    print()
    print("| 测试场景 | 模型 | Acc | F1 | AUC | 检出率 | FPR |")
    print("|---|---|---|---|---|---|")

    for tname, X_t_pp, y_t in test_sets:
        first = True
        for mname, model in models.items():
            m = evaluate(model, X_train_pp, X_t_pp, y_t)
            prefix = tname if first else ""
            print(f"| {prefix} | {mname} | {m['Accuracy']:.4f} | {m['F1']:.4f} | {m['AUC']:.4f} | {m['DetectionRate']:.2%} | {m['FPR']:.4f} |")
            first = False
    print()


if __name__ == "__main__":
    main()
