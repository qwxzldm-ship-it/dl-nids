"""系统 balanced 阈值模式下的 AE vs LSTM-AE 对比"""
import csv, json, math, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

BASE = Path(r"D:\Claude  deepseek")
DATA_DIR = BASE / "实验生成数据"
MODEL_DIR = BASE / "超参数实验结果" / "models"
DEVICE = "cpu"
SEED = 42
EPOCHS = 200
LR = 1e-3

torch.manual_seed(SEED)
np.random.seed(SEED)


def load_features():
    with open(BASE / "feature_list.json", "r") as f:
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


# ==== AE (系统: hidden=64, bottleneck=16, depth=1) ====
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


# ==== LSTM-AE (系统: hidden=64) ====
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


# ==== LSTM-AE (调优: hidden=256) ====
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
    bs = 256
    idx = 0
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
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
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
    return epoch_loss / len(X_train)


def find_balanced_threshold(train_scores, val_normal, val_attack):
    """系统 balanced 模式: 在混合验证集上用 Youden Index 找最优阈值"""
    val_scores = np.concatenate([
        compute_recon_errors(model, val_normal) if 'model' in dir() else val_normal,
    ])
    # Actually we need the model here. Let me restructure.
    pass


def evaluate_balanced(model, X_train_pp, X_val_pp, y_val, X_test_pp, y_test):
    """系统 balanced 评估流程:
    1. 在验证集(混合正常+攻击)上计算重构误差
    2. 用 Youden Index 找最优阈值
    3. 在测试集上用该阈值评估
    """
    model.eval()
    # 验证集重构误差
    val_scores = compute_recon_errors(model, X_val_pp)

    # Youden Index: max(TPR - FPR)
    thresholds = np.unique(val_scores)
    if len(thresholds) > 500:
        thresholds = np.percentile(val_scores, np.linspace(0, 100, 500))

    best_j, best_thr = 0, 0
    for thr in thresholds:
        pred = (val_scores > thr).astype(int)
        cm = confusion_matrix(y_val, pred)
        if cm.size == 4:
            tn, fp, fn, tp = cm.ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            j = tpr - fpr
            if j > best_j:
                best_j = j
                best_thr = thr

    # 测试集评估
    test_scores = compute_recon_errors(model, X_test_pp)
    pred = (test_scores > best_thr).astype(int)
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "AUC": roc_auc_score(y_test, test_scores),
        "FPR": fp / (fp + tn) if (fp + tn) > 0 else 0,
        "TPR": tp / (tp + fn) if (tp + fn) > 0 else 0,
        "Threshold": best_thr,
        "YoudenJ": best_j,
    }


def main():
    print("加载数据...")
    X_normal = load_csv_data(DATA_DIR / "normal.csv")
    X_scan = load_csv_data(DATA_DIR / "scan.csv")
    X_ssh = load_csv_data(DATA_DIR / "ssh_bruteforce.csv")
    X_syn = load_csv_data(DATA_DIR / "syn_flood.csv")
    input_dim = X_normal.shape[1]
    print(f"  normal={len(X_normal)}, scan={len(X_scan)}, ssh={len(X_ssh)}, syn={len(X_syn)}, dim={input_dim}")

    # 数据划分 (模拟系统 balanced 模式)
    # 训练: 80% normal (纯无监督训练)
    # 验证: 10% normal + 等量 attack (找 balanced 阈值)
    # 测试: 10% normal + 等量 attack (评估)
    np.random.seed(SEED)
    n = len(X_normal)
    idx = np.random.permutation(n)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)

    X_train = X_normal[idx[:n_train]]
    X_val_normal = X_normal[idx[n_train:n_train + n_val]]
    X_test_normal = X_normal[idx[n_train + n_val:]]

    X_train_pp, X_train_pp2 = preprocess(X_train, X_train)

    # 三个模型
    models = {
        "AE (系统: 77→64→16)": ("ae",
            AE_System(input_dim, hidden=64, bottleneck=16, depth=1)),
        "LSTM-AE (系统: hidden=64)": ("lstm_sys",
            LSTMAE_System(input_dim, hidden=64)),
        "LSTM-AE (调优: hidden=256)": ("lstm_tuned",
            LSTMAE_Tuned(input_dim, hidden_dim=256)),
    }

    for name, (key, model) in models.items():
        if key == "lstm_tuned":
            model.load_state_dict(torch.load(MODEL_DIR / "lstmae_hidden_256.pt", map_location=DEVICE))
            print(f"  加载: {name}  params={model.count_params():,}")
        else:
            final_loss = train_model(model, X_train_pp, EPOCHS, LR)
            print(f"  训练: {name}  loss={final_loss:.6f}  params={model.count_params():,}")

    # 评估两个场景
    scenarios = [
        ("Scan", X_scan),
        ("SSH Brute Force", X_ssh),
        ("SYN Flood", X_syn),
    ]

    print("\n" + "=" * 100)
    print("  AE vs LSTM-AE (Balanced 阈值模式)")
    print("  训练集: 纯正常 | 验证集: 24正常+24攻击(Youden阈值) | 测试集: 25正常+25攻击 | 三场景: Scan/SSH/SYN")
    print("=" * 100)
    print()
    print("| 场景 | 模型 | Acc | Prec | Recall | F1 | AUC | FPR | 参数量 |")
    print("|---|---|---|---|---|---|---|---|")

    all_results = []
    for scenario_name, X_attack in scenarios:
        n_attack = len(X_attack)
        np.random.seed(SEED)
        att_idx = np.random.permutation(n_attack)
        n_val_att = min(n_val, n_attack // 2)
        n_test_att = min(len(X_test_normal), n_attack - n_val_att)

        X_val_attack = X_attack[att_idx[:n_val_att]]
        X_test_attack = X_attack[att_idx[n_val_att:n_val_att + n_test_att]]

        # 构造验证集和测试集
        X_val = np.concatenate([X_val_normal[:n_val_att], X_val_attack], axis=0)
        y_val = np.concatenate([np.zeros(n_val_att), np.ones(n_val_att)])
        X_test = np.concatenate([X_test_normal[:n_test_att], X_test_attack], axis=0)
        y_test = np.concatenate([np.zeros(n_test_att), np.ones(n_test_att)])

        _, X_val_pp = preprocess(X_train, X_val)
        _, X_test_pp = preprocess(X_train, X_test)

        first = True
        for mname, (key, model) in models.items():
            m = evaluate_balanced(model, X_train_pp, X_val_pp, y_val, X_test_pp, y_test)

            prefix = f"{scenario_name} (测试{n_test_att}正常+{n_test_att}攻击)"
            if not first:
                prefix = ""
            print(f"| {prefix} | {mname} | {m['Accuracy']:.4f} | {m['Precision']:.4f} | {m['Recall']:.4f} | {m['F1']:.4f} | {m['AUC']:.4f} | {m['FPR']:.4f} | {model.count_params():,} |")
            first = False
            all_results.append({
                "scenario": scenario_name,
                "model": mname,
                "test_normal": int(n_test_att),
                "test_attack": int(n_test_att),
                "params": model.count_params(),
                **{k: round(float(v), 6) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else v)
                   for k, v in m.items()},
            })
    print()

    # 保存 JSON
    output = {
        "experiment": "AE vs LSTM-AE 三场景对比 (Balanced阈值模式)",
        "training": f"{int(n_train)}条纯正常流量 (无监督)",
        "validation": "Youden Index 在验证集上自动选取最优阈值",
        "test": "均衡采样: 25正常+25攻击 (随机种子42)",
        "config": {"epochs": EPOCHS, "lr": LR, "seed": SEED},
        "results": all_results,
    }
    json_path = BASE / "ae_vs_lstmae_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"结果已保存: {json_path}")


if __name__ == "__main__":
    main()
